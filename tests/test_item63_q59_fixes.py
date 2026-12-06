"""Unit & regression tests for CARBON_DECISIONS.md Item 63 (Q59.2, Q59.3, Q59.6) and CD-V93-05 / CD-V93-04 polish."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import aldebaran as ald
from tools import run_q61_n_inv_cohort as q61


class TestQ592SecondarySameZoneShadowing(unittest.TestCase):
    """Q59.2 (CODEX-H1): a high-SNR shallow window must not shadow a deeper qualifying window in the same zone."""

    def _build_shadowed_lc(self, *, zone: str):
        period = 4.0
        t0 = 0.0
        dur = 0.10
        primary_depth_ppm = 10_000.0  # 10% threshold = 1000 ppm
        # Construct 6 orbits with uniform 2-min cadence; add dense low-noise ripple at shallow depth (<1000 ppm)
        # in one phase window and a deeper qualifying dip (>1500 ppm) in another window of the SAME zone.
        rng = np.random.default_rng(12345)
        t_parts = []
        for k in range(6):
            t_parts.append(t0 + k * period + np.linspace(0.0, period, 2000, endpoint=False))
        t = np.concatenate(t_parts)
        f = 1.0 + rng.normal(0.0, 2.0e-4, size=t.size)
        ph = ((t - t0) / period) % 1.0

        if zone == "ecc":
            # Dense extra samples at phi=0.25 with shallow dip (600 ppm < 1000 ppm): SNR >> qualifying dip's SNR, fails depth
            t_extra = np.concatenate([t0 + k * period + (0.25 + np.linspace(-0.006, 0.006, 1200)) * period for k in range(6)])
            f_extra = 1.0 - 600e-6 + rng.normal(0.0, 1e-5, size=t_extra.size)
            t = np.concatenate([t, t_extra])
            f = np.concatenate([f, f_extra])
            _, idx = np.unique(t, return_index=True)
            t, f = t[idx], f[idx]
            ph = ((t - t0) / period) % 1.0
            # Qualifying eccentric dip at phi=0.72 (1500 ppm >= 1000 ppm, lower SNR than dense shallow dip)
            f[np.abs(ph - 0.72) < 0.012] -= 1500e-6
        else:
            # Circular zone |phi - 0.50| <= 0.04:
            # Lower base noise so both windows clear z_crit_circ under red-noise; dense shallow dip (700 ppm < 1000 ppm)
            # at phi=0.468 has higher SNR than qualifying deeper dip (1600 ppm >= 1000 ppm) at phi=0.532.
            f = 1.0 + rng.normal(0.0, 5.0e-5, size=t.size)
            t_extra = np.concatenate([t0 + k * period + (0.468 + np.linspace(-0.004, 0.004, 800)) * period for k in range(6)])
            f_extra = 1.0 - 700e-6 + rng.normal(0.0, 1e-5, size=t_extra.size)
            t = np.concatenate([t, t_extra])
            f = np.concatenate([f, f_extra])
            _, idx = np.unique(t, return_index=True)
            t, f = t[idx], f[idx]
            ph = ((t - t0) / period) % 1.0
            f[np.abs(ph - 0.532) < 0.010] -= 1600e-6
        return t, f, period, t0, dur, primary_depth_ppm

    def test_eccentric_qualifying_window_not_shadowed_when_rednoise_active(self):
        t, f, period, t0, dur, pdepth = self._build_shadowed_lc(zone="ecc")
        # Switch OFF (v9.2 legacy path): shallow higher-SNR window shadows deeper qualifying window -> False
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"A2"})):
            det_off = {}
            is_eb_off, *_ = ald._scan_full_orbit_secondary_eclipse_cp(
                t, f, period, t0, dur, pdepth, details=det_off, archival_loo=False
            )
            self.assertFalse(is_eb_off)
            self.assertNotIn("ecc_qual_snr", det_off)
        # Switch ON (V93_REDNOISE_VETTING): deeper qualifying window is caught -> True
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"A2", "V93_REDNOISE_VETTING"})):
            det_on = {}
            is_eb_on, snr_on, depth_on, phi_on, _ = ald._scan_full_orbit_secondary_eclipse_cp(
                t, f, period, t0, dur, pdepth, details=det_on, archival_loo=False
            )
            self.assertTrue(is_eb_on)
            self.assertGreaterEqual(depth_on, 0.10 * pdepth)
            self.assertAlmostEqual(phi_on, 0.72, delta=0.03)
            self.assertIsNotNone(det_on["ecc_qual_snr"])
            self.assertIsNotNone(det_on["ecc_qual_depth"])
            self.assertIsNotNone(det_on["ecc_qual_phi"])

    def test_circular_qualifying_window_not_shadowed_when_rednoise_active(self):
        t, f, period, t0, dur, pdepth = self._build_shadowed_lc(zone="circ")
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"A2"})):
            is_eb_off, *_ = ald._scan_full_orbit_secondary_eclipse_cp(
                t, f, period, t0, dur, pdepth, details={}, archival_loo=False
            )
            self.assertFalse(is_eb_off)
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"A2", "V93_REDNOISE_VETTING"})):
            det_on = {}
            is_eb_on, snr_on, depth_on, phi_on, _ = ald._scan_full_orbit_secondary_eclipse_cp(
                t, f, period, t0, dur, pdepth, details=det_on, archival_loo=False
            )
            self.assertTrue(is_eb_on)
            self.assertEqual(phi_on, 0.50)
            self.assertGreaterEqual(depth_on, 0.10 * pdepth)
            self.assertIsNotNone(det_on["circ_qual_snr"])
            self.assertIsNotNone(det_on["circ_qual_depth"])


class TestQ593MultisectorTPFFallback(unittest.TestCase):
    """Q59.3 (CODEX-H7): vr_tpf_decide inside _order continues past NOT_EVALUATED and restores _first_not_eval."""

    def _fake_tpf(self, seed=0):
        t = np.linspace(0.0, 20.0, 200)
        f = np.ones((200, 5, 5), dtype=float) * (1000.0 + seed)
        ap = np.zeros((5, 5), dtype=bool)
        ap[1:4, 1:4] = True
        return SimpleNamespace(time=t, flux=f, pipeline_mask=ap, hdu=None)

    def _fake_maps(self, val=1.0):
        arr = np.full((5, 5), val, dtype=float)
        return {"dI": arr, "sigma": np.ones((5, 5), dtype=float), "z": arr}

    def test_not_evaluated_sector_falls_through_to_later_decisive_sector(self):
        tpf_a = self._fake_tpf(1)
        tpf_b = self._fake_tpf(2)
        maps_a = self._fake_maps(1.0)
        maps_b = self._fake_maps(2.0)

        def fake_search(query, mission=None, author=None, sector=None, exptime=None):
            return [SimpleNamespace(sector=sector)]

        def fake_dl(item, tic_id, download_all=False):
            return tpf_a if item.sector == 40 else tpf_b

        call_idx = {"n": 0}
        def fake_maps(*a, **k):
            call_idx["n"] += 1
            return maps_a if call_idx["n"] == 1 else maps_b

        decisions = [
            ("NOT_EVALUATED", "TPF_DEGENERATE_APERTURE", {"sec": 40}),
            ("REJECT", "Off-target centroid", {"sec": 41}),
        ]
        dec_idx = {"n": 0}
        def fake_decide(*a, **k):
            out = decisions[dec_idx["n"]]
            dec_idx["n"] += 1
            return out

        details = {}
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"V93_MULTISECTOR_JOINT"})), \
             mock.patch.object(ald, "RC2_RECORD_ALL_GATES", False), \
             mock.patch.object(ald.lk, "search_targetpixelfile", side_effect=fake_search), \
             mock.patch.object(ald, "safe_download", side_effect=fake_dl), \
             mock.patch.object(ald, "vr_tpf_maps", side_effect=fake_maps), \
             mock.patch.object(ald, "vr_tpf_decide", side_effect=fake_decide):
            ok, reason, diff_img, ap = ald._verify_and_filter_tpf_cp(
                "1", 40, 3.0, 1.0, 0.2, details=details, joint_sectors=[40, 41]
            )
        self.assertFalse(ok)
        self.assertEqual(reason, "Off-target centroid")
        self.assertEqual(details["tpf_evaluated_sector"], 41)
        self.assertEqual(details["tpf_skipped_not_evaluated"], [(40, "TPF_DEGENERATE_APERTURE")])
        self.assertEqual(float(diff_img[0, 0]), 2.0)

    def test_restores_first_not_eval_when_later_sector_missing_on_mast(self):
        tpf_a = self._fake_tpf(1)
        maps_a = self._fake_maps(3.5)

        def fake_search(query, mission=None, author=None, sector=None, exptime=None):
            return [SimpleNamespace(sector=40)] if sector == 40 else []

        details = {}
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"V93_MULTISECTOR_JOINT"})), \
             mock.patch.object(ald, "RC2_RECORD_ALL_GATES", False), \
             mock.patch.object(ald.lk, "search_targetpixelfile", side_effect=fake_search), \
             mock.patch.object(ald, "safe_download", return_value=tpf_a), \
             mock.patch.object(ald, "vr_tpf_maps", return_value=maps_a), \
             mock.patch.object(ald, "vr_tpf_decide", return_value=("NOT_EVALUATED", "TPF_DEGENERATE_APERTURE", {"k": 1})):
            ok, reason, diff_img, ap = ald._verify_and_filter_tpf_cp(
                "1", 40, 3.0, 1.0, 0.2, details=details, joint_sectors=[40, 41]
            )
        self.assertTrue(ok)
        self.assertEqual(reason, "REVIEW_TPF_NOT_EVALUATED: TPF_DEGENERATE_APERTURE")
        self.assertEqual(details["tpf_evaluated_sector"], 40)
        self.assertEqual(details["tpf_skipped_not_evaluated"], [(40, "TPF_DEGENERATE_APERTURE")])
        self.assertEqual(details["vr_tpf_outcome"], "NOT_EVALUATED")
        self.assertIsNotNone(diff_img)
        self.assertEqual(float(diff_img[0, 0]), 3.5)
        self.assertIsNotNone(ap)


class TestQ596ArchivalFailureJointSupportPreservation(unittest.TestCase):
    """Q59.6: Stage-0 query failure & unreadable-sector failure preserve joint_supported_sectors."""

    def _curve(self):
        t = np.concatenate([np.linspace(0.0, 10.0, 500), np.linspace(30.0, 40.0, 500)])
        f = np.ones_like(t)
        sid = np.concatenate([np.full(500, 40, dtype=int), np.full(500, 41, dtype=int)])
        return t, f, sid

    def test_stage0_query_failure_preserves_joint_supported_sectors(self):
        t, f, sid = self._curve()
        with mock.patch.object(ald.lk, "search_lightcurve", side_effect=RuntimeError("MAST timeout")):
            ok, status, diag = ald.verify_multi_epoch(
                "1", 40, t, f, np.full(len(t), 1e-4), 3.0, 1.0, 0.2, 2000.0, 10.0,
                exclude_sectors=frozenset({40, 41}), sector_id=sid,
            )
        self.assertIsNone(ok)
        self.assertEqual(diag["archival_failure_state"], "INCOMPLETE_ARCHIVAL_UNAVAILABLE")
        self.assertEqual(diag["joint_supported_sectors"], [40, 41])

    def test_unreadable_sector_failure_preserves_joint_supported_sectors(self):
        t, f, sid = self._curve()
        with mock.patch.object(ald.lk, "search_lightcurve", return_value=[SimpleNamespace(mission="bad")]):
            ok, status, diag = ald.verify_multi_epoch(
                "1", 40, t, f, np.full(len(t), 1e-4), 3.0, 1.0, 0.2, 2000.0, 10.0,
                exclude_sectors=frozenset({40, 41}), sector_id=sid,
            )
        self.assertIsNone(ok)
        self.assertEqual(diag["archival_failure_state"], "INCOMPLETE_ARCHIVAL_UNAVAILABLE")
        self.assertEqual(diag["joint_supported_sectors"], [40, 41])


class TestAntaresImportNoSideEffectAndGaiaTier3Bound(unittest.TestCase):
    """CD-V93-04 P3 (antares import no-mkdir) & CD-V93-05 §3.2(2) (verified Tier-3 DR3 absence in gaia_cache_bound)."""

    def test_antares_refusal_does_not_create_tess_results_dir(self):
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [sys.executable, str(ROOT / "antares.py"), "--tic", "46314221"],
                cwd=td,
                capture_output=True,
                text=True,
                env={k: v for k, v in os.environ.items() if k != "ALDEBARAN_ALLOW_UNCALIBRATED_LEGACY"},
            )
            self.assertEqual(res.returncode, 2)
            self.assertFalse((Path(td) / "tess_results").exists())

    def test_gaia_cache_bound_allows_multi_mirror_verified_dr3_absence_only(self):
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "gaia_cache.json"
            payload = {
                "hosts": {
                    "111": {
                        "ipd_frac_multi_peak": 0.0,
                        "astrometric_excess_noise_sig": 0.0,
                        "ruwe": 1.0,
                        "neighbours": [],
                        "neighbours_42arcsec_complete": True,
                    },
                    "222": {
                        "ipd_frac_multi_peak": None,
                        "astrometric_excess_noise_sig": None,
                        "ruwe": None,
                        "neighbours": [],
                        "neighbours_42arcsec_complete": True,
                        "gaia_target_status": "GENUINE_DR3_ABSENT_OR_NULL_ASTROMETRY",
                        "mirrors_verified": ["ari_heidelberg", "cds_vizier"],
                    },
                }
            }
            gp.write_text(json.dumps(payload), encoding="utf-8")
            sha = hashlib.sha256(gp.read_bytes()).hexdigest()

            fake_ald = SimpleNamespace(
                rc2_switches=lambda: ald.V93_CELL_A_SWITCHES,
                V93_CELL_A_SWITCHES=ald.V93_CELL_A_SWITCHES,
                V93_MULTISECTOR_SDE_THRESHOLD=float(ald.V93_CELL_A_MULTISECTOR_SDE),
                V93_CELL_A_MULTISECTOR_SDE=ald.V93_CELL_A_MULTISECTOR_SDE,
                _single_sde_threshold=lambda: None,
                RC2_RECORD_ALL_GATES=True,
                V93_GAIA_CACHE_PATH=str(gp),
                V93_GAIA_CACHE_SHA256=sha,
            )
            out = q61._verify_effective_cell_a(fake_ald, required_tics=["111", "222"])
            self.assertTrue(out["gaia_cache_bound"], out)
            self.assertEqual(out["gaia_cache_status"], "VERIFIED")

            # Single-mirror claim must still FAIL closed
            payload["hosts"]["222"]["mirrors_verified"] = ["ari_heidelberg"]
            gp.write_text(json.dumps(payload), encoding="utf-8")
            fake_ald.V93_GAIA_CACHE_SHA256 = hashlib.sha256(gp.read_bytes()).hexdigest()
            out_fail = q61._verify_effective_cell_a(fake_ald, required_tics=["111", "222"])
            self.assertFalse(out_fail["gaia_cache_bound"])
            self.assertIn("222:MISSING_GAIA_FIELDS", out_fail["gaia_cache_status"])

            # Duplicate mirror names must also FAIL closed (Opus Q52 P3)
            payload["hosts"]["222"]["mirrors_verified"] = ["ari_heidelberg", "ARI_HEIDELBERG"]
            gp.write_text(json.dumps(payload), encoding="utf-8")
            fake_ald.V93_GAIA_CACHE_SHA256 = hashlib.sha256(gp.read_bytes()).hexdigest()
            out_dup = q61._verify_effective_cell_a(fake_ald, required_tics=["111", "222"])
            self.assertFalse(out_dup["gaia_cache_bound"])
            self.assertIn("222:MISSING_GAIA_FIELDS", out_dup["gaia_cache_status"])


class TestOpusBlindCouncilAdditionalInvariants(unittest.TestCase):
    """Opus Q52 Blind Council P2-A / P3 additional unit checks."""

    def test_q592_rednoise_qualifying_tracking_is_monotone_non_decreasing(self):
        """With V93_REDNOISE_VETTING, if the max-SNR window qualifies, is_eb_on is always True (never relaxes EB catch)."""
        rng = np.random.default_rng(77)
        period, t0, dur, pdepth = 3.5, 0.2, 0.09, 8000.0
        t = np.concatenate([t0 + k * period + np.linspace(0.0, period, 1500, endpoint=False) for k in range(7)])
        f = 1.0 + rng.normal(0.0, 1.5e-4, size=t.size)
        ph = ((t - t0) / period) % 1.0
        f[np.abs(ph - 0.50) < 0.012] -= 2500e-6
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset({"A2", "V93_REDNOISE_VETTING"})):
            is_eb, snr, depth, phi, _ = ald._scan_full_orbit_secondary_eclipse_cp(
                t, f, period, t0, dur, pdepth, details={}, archival_loo=False
            )
        self.assertTrue(is_eb)
        self.assertGreaterEqual(depth, 0.10 * pdepth)

    def test_q593_single_sector_order_len_1_exact_parity(self):
        """When len(_order)==1, Q59.3 behaves identically to legacy single-sector NOT_EVALUATED return."""
        t = np.linspace(0.0, 20.0, 200)
        f = np.ones((200, 5, 5), dtype=float) * 1000.0
        ap = np.zeros((5, 5), dtype=bool)
        ap[1:4, 1:4] = True
        tpf = SimpleNamespace(time=t, flux=f, pipeline_mask=ap, hdu=None)
        maps = {"dI": np.full((5, 5), 4.2), "sigma": np.ones((5, 5)), "z": np.full((5, 5), 4.2)}
        details = {}
        with mock.patch.object(ald, "rc2_switches", return_value=frozenset()), \
             mock.patch.object(ald, "RC2_RECORD_ALL_GATES", False), \
             mock.patch.object(ald.lk, "search_targetpixelfile", return_value=[SimpleNamespace(sector=40)]), \
             mock.patch.object(ald, "safe_download", return_value=tpf), \
             mock.patch.object(ald, "vr_tpf_maps", return_value=maps), \
             mock.patch.object(ald, "vr_tpf_decide", return_value=("NOT_EVALUATED", "TPF_LOW_CADENCE", {"k": 9})):
            ok, reason, diff_img, out_ap = ald._verify_and_filter_tpf_cp("1", 40, 3.0, 1.0, 0.2, details=details)
        self.assertTrue(ok)
        self.assertEqual(reason, "REVIEW_TPF_NOT_EVALUATED: TPF_LOW_CADENCE")
        self.assertNotIn("tpf_evaluated_sector", details)
        self.assertNotIn("tpf_skipped_not_evaluated", details)
        self.assertEqual(details["vr_tpf_outcome"], "NOT_EVALUATED")
        self.assertEqual(float(diff_img[0, 0]), 4.2)
        self.assertIsNotNone(out_ap)

    def test_upgrade_gaia_cache_pm60_haversine_sub_arcsec_precision(self):
        """Verify TIC J2000 + 16yr PM -> J2016 haversine separation matches real high-PM host TIC 129383 to ~1 mas."""
        from tools import upgrade_gaia_cache_pm60 as up
        # TIC 129383 (Gaia DR3 6229442835525861120): PM = (-944.6229, -431.6243) mas/yr
        sep_raw = up.haversine_arcsec(222.918604703076, -24.304132284669, 222.91399817021, -24.30605061487)
        sep_pm = up.pm_propagated_sep_j2016_arcsec(
            222.918604703076, -24.304132284669,
            222.91399817021, -24.30605061487,
            -944.6228532369731, -431.62432004066306,
        )
        self.assertGreater(sep_raw, 16.0)
        self.assertLess(sep_pm, 0.05)
        self.assertGreater(sep_pm, 0.0)


if __name__ == "__main__":
    unittest.main()
