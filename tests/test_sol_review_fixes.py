"""Regression tests reproducing every finding and counterexample from SOL_REVIEW_V93_RC.md
(9 P1, 8 P2, 2 P3) on branch v0.9.3-rc."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_coupled_lc_tpf(
    root: Path,
    *,
    missing_tpf_row0: bool = False,
    tpf_time_shift: float = 0.0,
    include_identity_headers: bool = True,
):
    """Exact Sol P1-06 / P2-02 minimal counterexample: 401 rows, NaN pixel at 100, +30 flare at 200."""
    rng = np.random.default_rng(7)
    n = 401
    t = np.arange(n, dtype=float) / 720.0
    cad = np.arange(5000, 5000 + n, dtype=np.int64)
    qual = np.zeros(n, dtype=np.int32)
    p1 = np.linspace(20.0, 60.0, n, dtype=np.float32)
    p2 = (np.linspace(70.0, 40.0, n) ** 1.04).astype(np.float32)
    cube = np.zeros((n, 1, 2), dtype=np.float32)
    cube[:, 0, 0] = p1
    cube[:, 0, 1] = p2
    cube[100, 0, 1] = np.nan
    cube[200, 0, 0] += np.float32(30.0)
    sap = np.nansum(cube, axis=(1, 2)).astype(np.float32)
    pdc = (100.0 + rng.normal(0.0, 0.02, size=n)).astype(np.float32)
    pdc[200] += np.float32(30.0)
    err = np.full(n, 0.02, dtype=np.float32)
    cube_err = np.full_like(cube, 0.02)

    lc_path = root / "tic123_s0001_lc.fits"
    tpf_path = root / "tic123_s0001_tp.fits"
    lc_cols = [
        fits.Column(name="TIME", format="D", array=t),
        fits.Column(name="CADENCENO", format="J", array=cad),
        fits.Column(name="QUALITY", format="J", array=qual),
        fits.Column(name="PDCSAP_FLUX", format="E", array=pdc),
        fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=err),
        fits.Column(name="SAP_FLUX", format="E", array=sap),
        fits.Column(name="SAP_FLUX_ERR", format="E", array=err),
    ]
    lc_hdu0 = fits.PrimaryHDU()
    lc_hdu1 = fits.BinTableHDU.from_columns(lc_cols, name="LIGHTCURVE")
    if include_identity_headers:
        lc_hdu0.header["TICID"] = 123
        lc_hdu0.header["SECTOR"] = 1
        lc_hdu1.header["TICID"] = 123
        lc_hdu1.header["SECTOR"] = 1
    fits.HDUList([lc_hdu0, lc_hdu1]).writeto(lc_path, overwrite=True, checksum=True)

    sl = slice(1, None) if missing_tpf_row0 else slice(None)
    tpf_cols = [
        fits.Column(name="TIME", format="D", array=t[sl] + tpf_time_shift),
        fits.Column(name="CADENCENO", format="J", array=cad[sl]),
        fits.Column(name="QUALITY", format="J", array=qual[sl]),
        fits.Column(name="FLUX", format="2E", dim="(2,1)", array=cube[sl]),
        fits.Column(name="FLUX_ERR", format="2E", dim="(2,1)", array=cube_err[sl]),
    ]
    tp_hdu0 = fits.PrimaryHDU()
    tp_hdu1 = fits.BinTableHDU.from_columns(tpf_cols, name="TARGETTABLES")
    if include_identity_headers:
        tp_hdu0.header["TICID"] = 123
        tp_hdu0.header["SECTOR"] = 1
        tp_hdu1.header["TICID"] = 123
        tp_hdu1.header["SECTOR"] = 1
    ap_hdu = fits.ImageHDU(data=np.array([[3, 3]], dtype=np.int32), name="APERTURE")
    fits.HDUList([tp_hdu0, tp_hdu1, ap_hdu]).writeto(tpf_path, overwrite=True, checksum=True)
    return lc_path, tpf_path


class TestSolReviewFixes(unittest.TestCase):
    def test_p1_01_p1_02_pilot_env_child_sector_output_and_cell_a_profile(self):
        from tools import run_pilot_sector as rps
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pilot_out"
            env = rps.build_pilot_env(93, output_dir=out_dir)
            self.assertNotIn("PBS_ARRAY_INDEX", env)
            self.assertEqual(env["ALDEBARAN_SECTOR"], "93")
            self.assertEqual(env["ALDEBARAN_PROTECTED_SECTORS"], "108")
            self.assertEqual(env["ALDEBARAN_V93_PROFILE"], "1")
            self.assertEqual(Path(env["ALDEBARAN_OUTPUT_DIR"]), out_dir.resolve())

            code = (
                "import json, aldebaran as ald\n"
                "ald.Observations.query_criteria = lambda **kw: {'target_name': ['123']}\n"
                "ald.get_known_planets_set = lambda: set()\n"
                "ald.get_known_eb_set = lambda: set()\n"
                "ald.get_known_tois_set = lambda: set()\n"
                "ald.PRIORITY_TICS = ['999999']\n"
                "sec, tics = ald.select_latest_sector_and_targets(ald.PREFERRED_SECTORS, 5)\n"
                "print(json.dumps({'sec': sec, 'tics': tics, 'out': ald.OUTPUT_DIR, "
                "'switches': sorted(ald.rc2_switches()), 'sde': ald.V93_MULTISECTOR_SDE_THRESHOLD, "
                "'protected': sorted(ald.PROTECTED_SECTORS)}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(data["sec"], 93)
            self.assertEqual(data["tics"], ["123"])  # off-sector PRIORITY_TICS excluded (P2-07)
            self.assertEqual(Path(data["out"]), out_dir.resolve())
            self.assertEqual(len(data["switches"]), 18)
            self.assertEqual(data["sde"], 8.5)
            self.assertIn(108, data["protected"])

    def test_p1_01_p2_07_protected_sector_108_and_invalid_limit_rejected(self):
        import aldebaran as ald
        from tools import run_pilot_sector as rps
        with self.assertRaises(ValueError):
            rps.build_pilot_env(108)
        with self.assertRaises(ValueError):
            ald.select_latest_sector_and_targets([93], 0)
        with self.assertRaises(ValueError):
            ald.select_latest_sector_and_targets([93], -5)

    def test_p1_03_pilot_pbs_no_scratch_exclusion_copy_and_lf_endings(self):
        for name in ("run_v93_pilot01.pbs", "run_q61_n_inv.pbs", "run_aldebaran.pbs"):
            raw = (REPO_ROOT / "cluster" / name).read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{name} must use LF line endings")
        pilot_pbs = (REPO_ROOT / "cluster" / "run_v93_pilot01.pbs").read_text(encoding="utf-8")
        self.assertIn("set -uo pipefail", pilot_pbs)
        self.assertIn('--exclusion-file "$EXCLUSION_FILE"', pilot_pbs)
        self.assertNotIn('|| echo "[WARN]', pilot_pbs)
        q61_pbs = (REPO_ROOT / "cluster" / "run_q61_n_inv.pbs").read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", q61_pbs)
        self.assertIn("routing.run_case", q61_pbs)
        self.assertIn("RUN_OUT_DIR", q61_pbs)

    def test_p1_04_q61_runner_dry_run_empty_manifest_and_sector_108_guard(self):
        from m_harness import nulls_n_inv as ninv
        from tools import run_q61_n_inv_cohort as q61
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            manifest_ok = tmp_p / "manifest.json"
            manifest_ok.write_text(
                json.dumps({
                    "cohorts": {
                        "M4": [{
                            "tic_id": "123",
                            "sector": 1,
                            "source_fits": lc_p.name,
                            "source_sha256": ninv.sha256_file(lc_p),
                            "tpf_fits": tp_p.name,
                            "tpf_sha256": ninv.sha256_file(tp_p),
                            "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": ninv.sha256_file(lc_p)}],
                            "stellar": {"r_star": 1.0, "m_star": 1.0, "teff": 5778.0, "ruwe": 1.0},
                            "known_transits": [],
                        }]
                    }
                }),
                encoding="utf-8",
            )
            # Dry run must withhold candidate_ub95 (None) and certification_valid=False
            summary_dry = q61.run_q61_n_inv(
                manifest_ok, tmp_p, tmp_p / "out_dry", dry_run_transform_only=True
            )
            self.assertFalse(summary_dry["certification_valid"])
            self.assertIsNone(summary_dry["candidate_ub95"])
            self.assertEqual(summary_dry["status_counts"], {"TRANSFORM_OK": 1})

            # Empty manifest must raise & CLI must exit nonzero
            empty_m = tmp_p / "empty.json"
            empty_m.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                q61.run_q61_n_inv(empty_m, tmp_p, tmp_p / "out_empty", dry_run_transform_only=True)
            rc = q61.main(["--manifest", str(empty_m), "--root", str(tmp_p), "--out", str(tmp_p / "out_cli"), "--dry-run-transform-only"])
            self.assertNotEqual(rc, 0)

            # Sector 108 host must be refused
            s108_m = tmp_p / "s108.json"
            s108_m.write_text(json.dumps([{"tic_id": "999", "sector": 108, "lightcurves": []}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                q61.run_q61_n_inv(s108_m, tmp_p, tmp_p / "out_108", dry_run_transform_only=True)

            # Non-dry run calls real routing.run_case (not nonexistent runner.run_case)
            import aldebaran as ald
            saved_env = os.environ.get("ALDEBARAN_V93_PROFILE")
            saved_gaia = os.environ.get("ALDEBARAN_V93_GAIA_CACHE")
            saved_gaia_sha = os.environ.get("ALDEBARAN_V93_GAIA_CACHE_SHA256")
            saved_cfg = ald.run_config()
            gaia_p = tmp_p / "gaia_cache.json"
            gaia_p.write_text(
                json.dumps({
                    "hosts": {
                        "123": {
                            "ipd_frac_multi_peak": 0.0,
                            "astrometric_excess_noise_sig": 0.0,
                            "ruwe": 1.0,
                            "neighbours": [],
                        }
                    }
                }) + "\n",
                encoding="utf-8",
            )
            gaia_sha = ninv.sha256_file(gaia_p)
            fake_rec = {"status": "EMPTY_LOW_SDE", "message": "ok", "candidate": None, "peaks": [], "journal": [], "routing": {"consumed": []}}
            fake_gate_pass = {"status": "PASS", "blocks_m4": False}
            fake_gate_fail = {"status": "FAIL", "blocks_m4": True}
            try:
                os.environ["ALDEBARAN_V93_GAIA_CACHE"] = str(gaia_p)
                os.environ["ALDEBARAN_V93_GAIA_CACHE_SHA256"] = gaia_sha
                with mock.patch("tools.run_q61_n_inv_cohort.routing.run_case", return_value=fake_rec) as m_run, \
                     mock.patch("tools.run_q61_n_inv_cohort.routing.verify_routing", return_value={"passed": True, "problems": []}), \
                     mock.patch("lightkurve.read", return_value=mock.MagicMock()), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.production_arrays", return_value=(np.arange(300)/720.0, np.zeros(300))), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.fidelity_gate", return_value=fake_gate_pass):
                    summary_live = q61.run_q61_n_inv(
                        manifest_ok, tmp_p, tmp_p / "out_live",
                        dry_run_transform_only=False, allow_empty_exclusion_snapshot=True,
                    )
                    self.assertTrue(m_run.called, summary_live)
                    self.assertTrue(summary_live["certification_valid"], summary_live)
                    self.assertIsNotNone(summary_live["candidate_ub95"])
                    ev_file = Path(summary_live["rows"][0]["evidence_path"])
                    self.assertTrue(ev_file.is_file())
                    ev_data = json.loads(ev_file.read_text(encoding="utf-8"))
                    self.assertIsNotNone(ev_data["fidelity_row"])  # R3-12

                # R3-01: Empty {} Gaia cache with valid SHA must NOT certify
                empty_gaia = tmp_p / "empty_gaia.json"
                empty_gaia.write_text("{}\n", encoding="utf-8")
                os.environ["ALDEBARAN_V93_GAIA_CACHE"] = str(empty_gaia)
                os.environ["ALDEBARAN_V93_GAIA_CACHE_SHA256"] = ninv.sha256_file(empty_gaia)
                with mock.patch("tools.run_q61_n_inv_cohort.routing.run_case", return_value=fake_rec), \
                     mock.patch("tools.run_q61_n_inv_cohort.routing.verify_routing", return_value={"passed": True, "problems": []}), \
                     mock.patch("lightkurve.read", return_value=mock.MagicMock()), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.production_arrays", return_value=(np.arange(300)/720.0, np.zeros(300))), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.fidelity_gate", return_value=fake_gate_pass):
                    summary_eg = q61.run_q61_n_inv(
                        manifest_ok, tmp_p, tmp_p / "out_eg",
                        dry_run_transform_only=False, allow_empty_exclusion_snapshot=True,
                    )
                    self.assertFalse(summary_eg["certification_valid"])
                    self.assertIsNone(summary_eg["candidate_ub95"])
                os.environ["ALDEBARAN_V93_GAIA_CACHE"] = str(gaia_p)
                os.environ["ALDEBARAN_V93_GAIA_CACHE_SHA256"] = gaia_sha

                # R3-01: v93_single_sde_threshold=999 config must be refused
                cfg_999 = tmp_p / "cfg_999.json"
                cfg_999.write_text(json.dumps({
                    "rc2_switches": sorted(ald.V93_CELL_A_SWITCHES),
                    "rc2_record_all_gates": True,
                    "v93_multisector_sde_threshold": 8.5,
                    "v93_single_sde_threshold": 999.0,
                }), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Q61_INVALID_CELL_A_CONFIG"):
                    q61.run_q61_n_inv(manifest_ok, tmp_p, tmp_p / "out_999", config_path=cfg_999, dry_run_transform_only=False)
                ald.V93_SINGLE_SDE_THRESHOLD = None

                # R3-02: Duplicate physical host aliases "123" and "0123" must be rejected
                dup_m = tmp_p / "dup_alias.json"
                row_a = json.loads(manifest_ok.read_text(encoding="utf-8"))["cohorts"]["M4"][0]
                row_b = dict(row_a, tic_id="0123")
                dup_m.write_text(json.dumps([row_a, row_b]), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "DUPLICATE_PHYSICAL_HOST"):
                    q61.run_q61_n_inv(dup_m, tmp_p, tmp_p / "out_dup", dry_run_transform_only=True)

                # R2-01: INCOMPLETE_TPF_UNAVAILABLE must NOT certify
                incomp_rec = dict(fake_rec, status="INCOMPLETE_TPF_UNAVAILABLE")
                with mock.patch("tools.run_q61_n_inv_cohort.routing.run_case", return_value=incomp_rec), \
                     mock.patch("tools.run_q61_n_inv_cohort.routing.verify_routing", return_value={"passed": True, "problems": []}), \
                     mock.patch("lightkurve.read", return_value=mock.MagicMock()), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.production_arrays", return_value=(np.arange(300)/720.0, np.zeros(300))), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.fidelity_gate", return_value=fake_gate_pass):
                    summary_inc = q61.run_q61_n_inv(manifest_ok, tmp_p, tmp_p / "out_inc", dry_run_transform_only=False)
                    self.assertFalse(summary_inc["certification_valid"])
                    self.assertIsNone(summary_inc["candidate_ub95"])

                # R2-01: Failed noise pre-gate must block detector AND withhold certification
                with mock.patch("tools.run_q61_n_inv_cohort.routing.run_case", return_value=fake_rec) as m_blocked, \
                     mock.patch("lightkurve.read", return_value=mock.MagicMock()), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.production_arrays", return_value=(np.arange(300)/720.0, np.zeros(300))), \
                     mock.patch("tools.run_q61_n_inv_cohort.fidelity.fidelity_gate", return_value=fake_gate_fail):
                    summary_ng = q61.run_q61_n_inv(manifest_ok, tmp_p, tmp_p / "out_ng", dry_run_transform_only=False)
                    self.assertFalse(m_blocked.called)
                    self.assertTrue(summary_ng["noise_gate_blocked"])
                    self.assertFalse(summary_ng["certification_valid"])
                    self.assertIsNone(summary_ng["candidate_ub95"])

                # R2-01: Bad --config (empty switches) must be rejected fail-closed
                bad_cfg = tmp_p / "bad_cfg.json"
                bad_cfg.write_text(json.dumps({"rc2_switches": [], "rc2_record_all_gates": False, "v93_multisector_sde_threshold": 10}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Q61_INVALID_CELL_A_CONFIG"):
                    q61.run_q61_n_inv(manifest_ok, tmp_p, tmp_p / "out_badcfg", config_path=bad_cfg, dry_run_transform_only=False)
            finally:
                ald.apply_run_config(saved_cfg)
                for k, v in (("ALDEBARAN_V93_PROFILE", saved_env), ("ALDEBARAN_V93_GAIA_CACHE", saved_gaia), ("ALDEBARAN_V93_GAIA_CACHE_SHA256", saved_gaia_sha)):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_p1_07_n_inv_gap_sinusoid_flattop_isolated_and_deep_pair(self):
        from m_harness import nulls_n_inv as ninv
        # 1. 0.8 d sinusoid across 0.22 d EM2 gap -> 0 false flares, exact sign flip
        t = np.arange(1800, dtype=float) / 720.0
        g = t + 0.22 * (t >= 1.25)
        f = 1.0 + 0.025 * np.sin(2.0 * np.pi * (g - 1.23) / 0.8)
        f_inv, fl, diag = ninv.invert_flux_array(g, f)
        self.assertEqual(int(np.sum(fl)), 0)
        self.assertTrue(np.allclose(f_inv, 2.0 * np.median(f) - f, atol=1e-12))

        # 2. Long 160-cadence +20% flat-top flare -> clipped, no downward dip created
        t2 = np.arange(1000, dtype=float) / 720.0
        f2 = np.ones(1000, dtype=float)
        f2[400:560] += 0.2
        f2_inv, fl2, _ = ninv.invert_flux_array(t2, f2)
        self.assertEqual(int(np.sum(fl2[400:560])), 160)
        self.assertGreaterEqual(float(np.min(f2_inv)), 0.99)

        # 3. Isolated single flare spike -> clipped, never floored to 0.05
        t3 = np.r_[np.arange(50, dtype=float) / 720.0, 1.0]
        f3 = np.r_[np.ones(50, dtype=float), 9.0]
        f3_inv, fl3, diag3 = ninv.invert_flux_array(t3, f3)
        self.assertTrue(bool(fl3[-1]))
        self.assertEqual(diag3["n_floored"], 0)
        self.assertGreater(float(f3_inv[-1]), 0.9)

        # 4. Deep transit (-0.2) + deep flare (+0.2) pair -> 0 false transit-shoulder flares, flare clipped
        rng = np.random.default_rng(17)
        t4 = np.arange(1800, dtype=float) / 720.0
        f4 = 1.0 + rng.normal(0.0, 1e-4, size=1800)
        f4[890:898] -= 0.2
        f4[1400:1408] += 0.2
        f4_inv, fl4, _ = ninv.invert_flux_array(t4, f4)
        self.assertEqual(int(np.sum(fl4[875:915])), 0, "No false flares on deep transit shoulders")
        self.assertEqual(int(np.sum(fl4[1400:1408])), 8, "All 8 flare cadences must be clipped")
        self.assertGreater(float(np.min(f4_inv[1400:1408])), 0.995)

    def test_p1_06_p2_02_coupled_fits_nan_pixel_flare_time_mismatch_and_atomicity(self):
        from m_harness import nulls_n_inv as ninv
        # 1. Exact SAP-TPF coupling on BOTH row 100 (intermittent NaN) and row 200 (flare)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            case = {
                "case_id": "c1", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": ninv.sha256_file(lc_p),
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": ninv.sha256_file(lc_p)}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["sap_tpf_coupling"]["coupled"])
            with fits.open(lc_p, memmap=False) as hlc, fits.open(tp_p, memmap=False) as htp:
                sap_inv = np.asarray(hlc[1].data["SAP_FLUX"], dtype=float)
                ap_inv = np.nansum(np.asarray(htp[1].data["FLUX"], dtype=float), axis=(1, 2))
            sap_c = sap_inv - float(np.median(sap_inv))
            ap_c = ap_inv - float(np.median(ap_inv))
            self.assertLess(abs(sap_c[100] - ap_c[100]), 1e-4)
            self.assertLess(abs(sap_c[200] - ap_c[200]), 1e-4)

        # 2. Missing TPF row 0 -> fails atomically without mutating LC or case hashes
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p, missing_tpf_row0=True)
            orig_lc_sha = ninv.sha256_file(lc_p)
            orig_tp_sha = ninv.sha256_file(tp_p)
            case = {
                "case_id": "c2", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": orig_tp_sha,
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "LC_VALID_CADENCE_MISSING_IN_TPF")
            self.assertEqual(ninv.sha256_file(lc_p), orig_lc_sha)
            self.assertEqual(case["source_sha256"], orig_lc_sha)

        # 3. TPF TIME shifted by +10 d -> rejected as TIME_MISMATCH_LC_TPF atomically
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p, tpf_time_shift=10.0)
            orig_lc_sha = ninv.sha256_file(lc_p)
            case = {
                "case_id": "c3", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "TIME_MISMATCH_LC_TPF")
            self.assertEqual(ninv.sha256_file(lc_p), orig_lc_sha)

    def test_p1_08_multi_planet_same_tic_preserved_across_tier1_and_membership(self):
        import aldebaran as ald
        import candidate_membership as cm
        import pleiades
        # Disjoint-epoch close-period signals on same TIC preserved in Tier-1 merge
        r1 = {"tic_id": "1001", "period_days": 10.0, "t0_btjd": 100.0, "duration_hours": 3.0, "bls_sde": 12.0}
        r2 = {"tic_id": "1001", "period_days": 10.1, "t0_btjd": 105.0, "duration_hours": 3.0, "bls_sde": 11.0}
        merged = ald._merge_candidate_records([r1], [r2])
        self.assertEqual(len(merged), 2)

        # candidate_membership preserves both signals on same TIC and pairs each Tier-2 row cleanly
        df_t1 = pd.DataFrame([
            {"tic_id": "1001", "period_days": 5.0, "t0_btjd": 100.0, "status": "CANDIDATE"},
            {"tic_id": "1001", "period_days": 12.4, "t0_btjd": 103.5, "status": "CANDIDATE"},
        ])
        df_t2 = pd.DataFrame([
            {"tic_id": "1001", "input_period_days": 5.0, "input_t0_btjd": 100.0, "disposition": "TIER-2 VETTED CANDIDATE"},
            {"tic_id": "1001", "input_period_days": 12.4, "input_t0_btjd": 103.5, "disposition": "TIER-2 VETTED CANDIDATE"},
            {"tic_id": "1001", "input_period_days": 9.9, "input_t0_btjd": 101.0, "disposition": "TIER-2 VETTED CANDIDATE"},
        ])
        v1, _, m2, d2 = cm.filter_same_run_tier1_and_tier2(df_t1, df_t2)
        self.assertEqual(len(v1), 2)
        self.assertEqual(len(m2), 2)
        self.assertEqual(len(d2), 1)
        joined = cm.merge_tier1_and_tier2(m2, v1, left_is_tier2=True)
        self.assertEqual(len(joined), 2)
        self.assertEqual(sorted(joined["period_days"].tolist()), [5.0, 12.4])
        self.assertNotEqual(
            pleiades.pleiades_signal_tag("1001", 5.0, 100.0, multi_signal=True),
            pleiades.pleiades_signal_tag("1001", 12.4, 103.5, multi_signal=True),
        )

    def test_p1_09_stage3a_rejects_secondary_not_evaluated_even_when_is_clean_false(self):
        import antares_packager as ap
        from vps_contract import compute_vps_ledger
        ledger = compute_vps_ledger(
            b_fit=0.84,
            sec_center_phi=0.50,
            sec_snr=0.0,
            is_sec_eb=False,
            is_tess_eb=False,
            is_gaia_nss=False,
            neb_capable_stars=0,
            contamination_ratio=0.01,
            dur_ratio_kepler=1.0,
            ruwe=1.0,
            stitched_primary_snr=15.0,
        )
        base_t1 = {
            "tic_id": "55555", "period_days": 4.2, "t0_btjd": 2000.5, "duration_hours": 2.4,
            "depth_ppm": 1200.0, "r_star_sun": 1.0, "m_star_sun": 1.0, "teff_k": 5700.0,
            "status": "CANDIDATE",
        }
        base_t2 = {
            "tic_id": "55555", "operational_status": "SUCCESS", "fit_status": "CONVERGED",
            "disposition": "SUSPECT / GRAZING OR V-SHAPED TRANSIT (b=0.84)",
            "vps_version": ledger["version"], "vps_producer": ledger["producer"],
            "vps_score": ledger["final_score"], "fp_risk_percent": ledger["final_score"],
            "vps_unclipped_total": ledger["unclipped_total"], "vps_ledger_json": json.dumps(ledger),
            "input_period_days": 4.2, "input_t0_btjd": 2000.5,
            "refined_period_days": 4.2, "refined_t0_btjd": 2000.5,
            "fitted_depth_ppm": 1200.0, "fitted_duration_hours": 2.4, "fitted_rp_earth": 3.5,
            "impact_param_b": 0.84, "dur_to_kepler_max": 1.0, "stitched_primary_snr": 15.0,
            "secondary_snr_sigma": 0.0, "sec_eclipse_phase": 0.50,
            "is_known_tess_eb": False, "gaia_nss_type": "", "flux_contam_percent": 1.0,
            "neb_capable_neighbors": 0, "sectors_stitched": "1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            t1_p = Path(tmp) / "t1.csv"
            t2_bad = Path(tmp) / "t2_bad.csv"
            t2_ok = Path(tmp) / "t2_ok.csv"
            pd.DataFrame([base_t1]).to_csv(t1_p, index=False)
            pd.DataFrame([dict(base_t2, secondary_not_evaluated_reason="ZERO_OOT_BINS")]).to_csv(t2_bad, index=False)
            pd.DataFrame([dict(base_t2, secondary_not_evaluated_reason="")]).to_csv(t2_ok, index=False)

            surv_bad, rej_bad = ap.run_stage_3a_filter(str(t1_p), str(t2_bad))
            self.assertEqual(len(surv_bad), 0)
            self.assertEqual(len(rej_bad), 1)
            self.assertEqual(rej_bad.iloc[0]["stage_3a_status"], "REVIEW_SECONDARY_NOT_EVALUATED")

            surv_ok, rej_ok = ap.run_stage_3a_filter(str(t1_p), str(t2_ok))
            self.assertEqual(len(surv_ok), 1)
            self.assertEqual(len(rej_ok), 0)

    def test_p2_01_gaia_int64_source_id_preserved_exact_19_digits(self):
        import aldebaran as ald
        exact_id = 4658367385143462528  # > 2^53: float64 rounds this!
        self.assertNotEqual(int(float(exact_id)), exact_id)
        self.assertEqual(ald._extract_exact_gaia_id_str(np.int64(exact_id)), str(exact_id))
        self.assertEqual(ald._extract_exact_gaia_id_str(str(exact_id)), str(exact_id))
        self.assertIsNone(ald._extract_exact_gaia_id_str(float(exact_id)))

    def test_p2_04_triceratops_sap_normalization_three_sol_cases(self):
        import validate_triceratops as vt
        # 1. Short transit on fast 0.5 d sinusoid
        t = np.r_[np.arange(0.0, 0.55, 1.0 / 720.0), np.arange(1.0, 1.55, 1.0 / 720.0)]
        base = 1.0 + 0.015 * np.sin(2.0 * np.pi * t / 0.5)
        tr_short = np.maximum(0.0, 1.0 - np.abs(t - 0.20) / 0.015)
        f_short = base * (1.0 - 0.02 * tr_short)
        fn_short, _, _ = vt._normalize_sap_sector(t, f_short, np.full_like(t, 1e-4), 0.20, 2.0, 0.03)
        in_win = np.abs(t - 0.20) <= 0.06
        err_short = float(np.max(np.abs(fn_short[in_win] - f_short[in_win] / base[in_win])))
        self.assertLess(err_short, 1.5e-3)

        # 2. Leaked ingress (triangle centered at 0.265, nominal center 0.20, T14=0.10)
        tr_leak = np.maximum(0.0, 1.0 - np.abs(t - 0.265) / 0.05)
        f_leak = base * (1.0 - 0.02 * tr_leak)
        fn_leak, _, _ = vt._normalize_sap_sector(t, f_leak, np.full_like(t, 1e-4), 0.20, 2.0, 0.10)
        in_win2 = np.abs(t - 0.20) <= 0.20
        err_leak = float(np.max(np.abs(fn_leak[in_win2] - f_leak[in_win2] / base[in_win2])))
        self.assertLess(err_leak, 1.5e-3)

        # 3. One-sided edge transit on fast 0.5 d rotator ([0, 0.6), amp 0.02, center 0.01, T14=0.06):
        #    unbounded one-sided curvature leverage is refused fail-closed (R3-11), while gentle slope passes.
        t3 = np.arange(0.0, 0.60, 1.0 / 720.0)
        base3 = 1.0 + 0.02 * np.sin(2.0 * np.pi * t3 / 0.5)
        tr_edge = np.maximum(0.0, 1.0 - np.abs(t3 - 0.01) / 0.03)
        f_edge = base3 * (1.0 - 0.02 * tr_edge)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t3, f_edge, np.full_like(t3, 1e-4), 0.01, 2.0, 0.06)

        base_quiet = 1.0 + 0.002 * t3
        f_edge_q = base_quiet * (1.0 - 0.02 * tr_edge)
        fn_edge_q, _, _ = vt._normalize_sap_sector(t3, f_edge_q, np.full_like(t3, 1e-4), 0.01, 2.0, 0.06)
        in_win3 = np.abs(t3 - 0.01) <= 0.03
        err_edge_q = float(np.max(np.abs(fn_edge_q[in_win3] - f_edge_q[in_win3] / base_quiet[in_win3])))
        self.assertLess(err_edge_q, 1e-4)

    def test_p2_05_locked_csv_header_alignment(self):
        import aldebaran as ald
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cand.csv"
            pd.DataFrame([{"a": 1, "b": 2}]).to_csv(p, index=False)
            ald._locked_append_csv_rows(str(p), [{"b": 20, "a": 10}])
            df = pd.read_csv(p)
            self.assertEqual(df["a"].tolist(), [1, 10])
            self.assertEqual(df["b"].tolist(), [2, 20])

    def test_p3_02_no_trailing_blank_lines(self):
        for rel in (".gitattributes", "m_harness/nulls_n_inv.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertFalse(txt.endswith("\n\n"), f"{rel} has trailing blank line")

    def test_r2_02_s108_header_decoy_tic_mismatch_and_discovery_worker_guard(self):
        import aldebaran as ald
        from m_harness import nulls_n_inv as ninv
        from types import SimpleNamespace

        # Direct discovery worker rejects protected Sector 108 before Lightkurve query
        saved_prot = ald.PROTECTED_SECTORS
        try:
            ald.PROTECTED_SECTORS = frozenset({108})
            host = SimpleNamespace(ledger=None, tic_id="123")
            with self.assertRaisesRegex(ValueError, "PROTECTED_SECTOR_FORBIDDEN"):
                ald._load_discovery_light_curve(host, 108)
        finally:
            ald.PROTECTED_SECTORS = saved_prot

        # FITS header SECTOR=108 decoy under manifest label sector=1 is rejected
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            with fits.open(lc_p, mode="update", memmap=False) as hdul:
                hdul[0].header["SECTOR"] = 108
                hdul[1].header["SECTOR"] = 108
            case = {
                "case_id": "decoy", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": ninv.sha256_file(lc_p),
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": ninv.sha256_file(lc_p)}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])
            self.assertIn("108", res["reason"])

        # LC TICID=123/S1 vs TPF TICID=124/S2 mismatch is rejected
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            with fits.open(lc_p, mode="update", memmap=False) as hdul:
                hdul[0].header["TICID"] = 123
                hdul[0].header["SECTOR"] = 1
            with fits.open(tp_p, mode="update", memmap=False) as hdul:
                hdul[0].header["TICID"] = 124
                hdul[0].header["SECTOR"] = 2
            case = {
                "case_id": "mismatch", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": ninv.sha256_file(lc_p),
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": ninv.sha256_file(lc_p)}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])

    def test_r2_03_r2_04_commit_rollback_excluded_sap_and_sap_tpf_mismatch_fail_closed(self):
        from m_harness import nulls_n_inv as ninv
        # 1. Commit-time failure on second os.replace rolls back LC so BOTH files keep original SHA
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            orig_lc_sha = ninv.sha256_file(lc_p)
            orig_tp_sha = ninv.sha256_file(tp_p)
            case = {
                "case_id": "rb", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": orig_tp_sha,
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            real_replace = os.replace
            def _fail_tpf_replace(src, dst):
                if Path(dst).name == tp_p.name and str(src).endswith(".ninv_staged"):
                    raise OSError("simulated rename failure on TPF")
                return real_replace(src, dst)
            with mock.patch("m_harness.nulls_n_inv.os.replace", side_effect=_fail_tpf_replace):
                with self.assertRaises(OSError):
                    ninv.transform_case(case, tmp_p)
            self.assertEqual(ninv.sha256_file(lc_p), orig_lc_sha)
            self.assertEqual(ninv.sha256_file(tp_p), orig_tp_sha)
            self.assertEqual(case["source_sha256"], orig_lc_sha)

        # 2. Mutating excluded SAP_FLUX fails verify_fits_invariants
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, _ = _make_coupled_lc_tpf(tmp_p)
            with fits.open(lc_p, mode="update", memmap=False) as hdul:
                hdul[1].data["QUALITY"][40] = 16
            inv_p = tmp_p / "inv_lc.fits"
            ninv.transform_lc_fits(lc_p, out_path=inv_p, quality_bitmask=16)
            with fits.open(inv_p, memmap=False) as hdul:
                hdul[1].data["SAP_FLUX"][40] = 999.0
                ninv._write_fits_preserving_checksum(inv_p, hdul)
            inv = ninv.verify_fits_invariants(lc_p, inv_p, is_tpf=False, quality_bitmask=16)
            self.assertFalse(inv["invalid_sap_bytes_equal"])
            self.assertFalse(inv["passed"])

        # 3. Input SAP multiplied by 1.03 fails closed in transform_case
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            with fits.open(lc_p, memmap=False) as hdul:
                hdul[1].data["SAP_FLUX"][:] = hdul[1].data["SAP_FLUX"] * np.float32(1.03)
                ninv._write_fits_preserving_checksum(lc_p, hdul)
            orig_lc_sha = ninv.sha256_file(lc_p)
            case = {
                "case_id": "uncoupled", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])
            self.assertIn("SAP_TPF_COUPLING_FAILED", res["reason"])
            self.assertEqual(ninv.sha256_file(lc_p), orig_lc_sha)

    def test_r2_05_modest_1pct_and_2pct_flattop_plateaus_clipped(self):
        from m_harness import nulls_n_inv as ninv
        t = np.arange(1000, dtype=float) / 720.0
        for amp in (0.01, 0.02, 0.03, 0.20):
            f = np.ones(1000, dtype=float)
            f[400:560] += amp
            f_inv, fl, _ = ninv.invert_flux_array(t, f)
            self.assertEqual(int(np.sum(fl[400:560])), 160, f"amp={amp}")
            self.assertGreaterEqual(float(np.min(f_inv)), 0.999, f"amp={amp}")

    def test_r2_06_unified_short_period_epoch_tolerance(self):
        import aldebaran as ald
        import candidate_membership as cm
        r1 = {"tic_id": "777", "period_days": 1.000, "t0_btjd": 100.00, "duration_hours": 0.48, "status": "CANDIDATE"}
        r2 = {"tic_id": "777", "period_days": 1.005, "t0_btjd": 100.18, "duration_hours": 0.48, "status": "CANDIDATE"}
        self.assertEqual(len(ald._merge_candidate_records([r1], [r2])), 2)
        v1, _ = cm.filter_valid_tier1(pd.DataFrame([r1, r2]))
        self.assertEqual(len(v1), 2)

    def test_r2_07_r2_08_pilot_stale_identity_reconciliation_smoke_cap_and_unpinned_head(self):
        from tools import run_pilot_sector as rps
        # Smoke cap > 1000 refused
        with self.assertRaises(ValueError):
            rps.build_pilot_env(93, mode="smoke", limit=15001)
        # Unpinned PILOT_GIT_HEAD='unknown' refused
        with tempfile.TemporaryDirectory() as tmp:
            saved = os.environ.get("PILOT_GIT_HEAD")
            try:
                os.environ["PILOT_GIT_HEAD"] = "unknown"
                with self.assertRaisesRegex(ValueError, "PILOT_GIT_HEAD_REQUIRED"):
                    rps.record_pilot_sector_exclusion(93, exclusion_path=Path(tmp) / "excl.json")
            finally:
                if saved is None:
                    os.environ.pop("PILOT_GIT_HEAD", None)
                else:
                    os.environ["PILOT_GIT_HEAD"] = saved
        # Stale / INCOMPLETE run_identity fails verification; candidate reconciliation drops ERROR-final TIC
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            rid = "v93_pilot01_s93_smoke_test"
            (out_p / f"run_identity_{rid}.json").write_text(
                json.dumps({"run_id": rid, "status": "INCOMPLETE", "input_spec": {"active_sector": 93}}),
                encoding="utf-8",
            )
            ok, msg = rps._verify_child_run_identity(out_p, rid, 93)
            self.assertFalse(ok)
            self.assertIn("INCOMPLETE", msg)

            pd.DataFrame([{"tic_id": "101", "run_id": rid, "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n"
                + json.dumps({"tic_id": "101", "run_id": rid, "final_status": "ERROR"}) + "\n",
                encoding="utf-8",
            )
            summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
            self.assertEqual(summ["n_candidate_rows"], 0)
            self.assertEqual(summ["n_candidate_rows_unreconciled"], 1)
            self.assertEqual(summ["n_error_hosts"], 1)

    def test_r2_10_triceratops_one_sided_edge_shifted_phase(self):
        import validate_triceratops as vt
        t = np.arange(0.0, 0.60, 1.0 / 720.0)
        base = 1.0 + 0.02 * np.sin(2.0 * np.pi * (t + 0.2) / 0.5)
        tr = np.maximum(0.0, 1.0 - np.abs(t - 0.002) / 0.05)
        f = base * (1.0 - 0.02 * tr)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t, f, np.full_like(t, 1e-4), 0.002, 2.0, 0.10)

    def test_r2_11_unified_crowdsap_validator(self):
        import aldebaran as ald
        for bad in (0.0, "0.0", "bad", 0.699, 1.2, float("nan"), True):
            ok, _, _ = ald._validate_crowdsap_value({"CROWDSAP": bad})
            self.assertFalse(ok, f"Expected reject for {bad!r}")
        for good in (0.70, "0.70", 0.95, 1.0, None):
            ok, _, _ = ald._validate_crowdsap_value({"CROWDSAP": good})
            self.assertTrue(ok, f"Expected accept for {good!r}")

    def test_r3_04_r3_05_failed_rollback_preserves_backups_and_local_sap_mismatch_rejected(self):
        from m_harness import nulls_n_inv as ninv
        # R3-04: Failed restoration preserves .ninv_backup recovery files on disk
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            case = {
                "case_id": "rb2", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": ninv.sha256_file(lc_p),
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": ninv.sha256_file(lc_p)}],
            }
            real_replace = os.replace
            real_copy = ninv.shutil.copyfile
            def _fail_tpf_replace(src, dst):
                if Path(dst).name == tp_p.name and str(src).endswith(".ninv_staged"):
                    raise OSError("rename fail")
                return real_replace(src, dst)
            def _fail_restore_copy(src, dst):
                if str(src).endswith(".ninv_backup"):
                    raise OSError("restore fail")
                return real_copy(src, dst)
            with mock.patch("m_harness.nulls_n_inv.os.replace", side_effect=_fail_tpf_replace), \
                 mock.patch("m_harness.nulls_n_inv.shutil.copyfile", side_effect=_fail_restore_copy):
                with self.assertRaisesRegex(RuntimeError, "ATOMIC_COMMIT_AND_ROLLBACK_FAILED"):
                    ninv.transform_case(case, tmp_p)
            self.assertTrue(lc_p.with_name(lc_p.name + ".ninv_backup").is_file())

        # R3-05: Local SAP_FLUX[80:120] *= 1.10 fails closed
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            with fits.open(lc_p, memmap=False) as hdul:
                hdul[1].data["SAP_FLUX"][80:120] = hdul[1].data["SAP_FLUX"][80:120] * np.float32(1.10)
                ninv._write_fits_preserving_checksum(lc_p, hdul)
            orig_lc_sha = ninv.sha256_file(lc_p)
            case = {
                "case_id": "local_bad", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": ninv.sha256_file(tp_p),
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            res = ninv.transform_case(case, tmp_p)
            self.assertFalse(res["ok"])
            self.assertIn("INPUT_SAP_LOCAL_MISMATCH", res["reason"])
            self.assertEqual(ninv.sha256_file(lc_p), orig_lc_sha)

    def test_r3_06_combined_2pct_plateau_and_20pct_dip(self):
        from m_harness import nulls_n_inv as ninv
        t = np.arange(1000, dtype=float) / 720.0
        f = np.ones(1000, dtype=float)
        f[400:560] += 0.02
        f[650:710] -= 0.20
        f_inv, fl, _ = ninv.invert_flux_array(t, f)
        self.assertEqual(int(np.sum(fl[400:560])), 160)
        self.assertGreaterEqual(float(f_inv[480]), 0.999)

    def test_r3_07_unequal_duration_symmetry_and_trace_multi_signal_tags(self):
        import aldebaran as ald
        import candidate_membership as cm
        from tools import generate_dossier as gd
        old_c = {"tic_id": "777", "period_days": 1.0, "t0_btjd": 100.00, "duration_hours": 3.0, "status": "CANDIDATE"}
        new_c = {"tic_id": "777", "period_days": 1.0, "t0_btjd": 100.18, "duration_hours": 0.48, "status": "CANDIDATE"}
        self.assertEqual(len(ald._merge_candidate_records([old_c], [new_c])), 2)
        v1, _ = cm.filter_valid_tier1(pd.DataFrame([old_c, new_c]))
        self.assertEqual(len(v1), 2)

        rec = {
            "tic_id": "777",
            "status": "CANDIDATE",
            "peaks": [
                {"peak_rank": 1, "disposition": "CANDIDATE"},
                {"peak_rank": 2, "disposition": "CANDIDATE"},
            ],
            "all_gate_traces": [
                {"peak_rank": 1, "period_days": 3.0, "t0_btjd": 101.0, "duration_days": 0.1, "sde": 12.0, "gates": []},
                {"peak_rank": 2, "period_days": 5.0, "t0_btjd": 102.5, "duration_days": 0.12, "sde": 10.0, "gates": []},
            ],
        }
        bundles = gd.bundles_from_trace_record(rec)
        self.assertEqual(len(bundles), 2)
        self.assertNotEqual(bundles[0]["signal_tag"], bundles[1]["signal_tag"])

    def test_r3_08_r3_09_pilot_wrong_queue_empty_vetting_unique_id_and_bad_git_sha(self):
        from tools import run_pilot_sector as rps
        # Unique run_ids back-to-back
        id1 = rps._new_run_id(93, "smoke")
        id2 = rps._new_run_id(93, "smoke")
        self.assertNotEqual(id1, id2)

        # Reject non-40-hex git SHA
        saved = os.environ.get("PILOT_GIT_HEAD")
        try:
            os.environ["PILOT_GIT_HEAD"] = "not-a-git-sha"
            with self.assertRaisesRegex(ValueError, "PILOT_GIT_HEAD_REQUIRED"):
                rps._git_head()
        finally:
            if saved is None:
                os.environ.pop("PILOT_GIT_HEAD", None)
            else:
                os.environ["PILOT_GIT_HEAD"] = saved

        # Wrong queue n_targets/sha rejected by verifier; candidate without vetting ledger rejected
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            rid = "v93_pilot01_s93_smoke_qcheck"
            (out_p / f"run_identity_{rid}.json").write_text(
                json.dumps({
                    "run_id": rid, "status": "COMPLETE",
                    "input_spec": {"active_sector": 93, "n_targets": 1, "target_list_sha256": "0" * 64},
                }),
                encoding="utf-8",
            )
            ok, _ = rps._verify_child_run_identity(
                out_p, rid, 93, expected_n_targets=2, expected_target_list_sha256="a" * 64
            )
            self.assertFalse(ok)
            pd.DataFrame([{"tic_id": "101", "run_id": rid, "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
            self.assertFalse(summ["artifacts_valid"])
            self.assertEqual(summ["pilot_status"], "INVALID_ARTIFACTS")
            self.assertIsNone(summ["n_candidate_rows"])
            self.assertEqual(summ["n_candidate_rows_unreconciled"], 1)

    def test_r3_11_triceratops_one_sided_edge_all_continuum_phases(self):
        import validate_triceratops as vt
        t = np.arange(0.0, 0.60, 1.0 / 720.0)
        tr = np.maximum(0.0, 1.0 - np.abs(t - 0.002) / 0.05)
        for phase_off in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45):
            base = 1.0 + 0.02 * np.sin(2.0 * np.pi * (t + phase_off) / 0.5)
            f = base * (1.0 - 0.02 * tr)
            with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
                vt._normalize_sap_sector(t, f, np.full_like(t, 1e-4), 0.002, 2.0, 0.10)

    def test_r4_01_malformed_exclusion_ledger_rejected_and_sha_bound(self):
        import aldebaran as ald
        from aldebaran_core.pilot_exclusions import parse_pilot_exclusion_ledger
        from m_harness import cohort_run as cr
        from tools import run_pilot_sector as rps, run_q61_n_inv_cohort as q61
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            bad_ledger = tmp_p / "bad_excl.json"
            bad_ledger.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "INVALID_PILOT_EXCLUSION_LEDGER"):
                parse_pilot_exclusion_ledger(bad_ledger)
            with self.assertRaisesRegex(ValueError, "INVALID_PILOT_EXCLUSION_LEDGER"):
                ald.load_excluded_pilot_sectors(str(bad_ledger))
            with self.assertRaisesRegex(ValueError, "INVALID_PILOT_EXCLUSION_LEDGER"):
                q61._load_excluded_sectors(bad_ledger)

            good_ledger = tmp_p / "good_excl.json"
            rps.record_pilot_sector_exclusion(93, exclusion_path=good_ledger)
            parsed = parse_pilot_exclusion_ledger(good_ledger)
            self.assertEqual(parsed["sectors"], frozenset({93}))
            self.assertEqual(len(parsed["sha256"]), 64)
            secs, bound, src, sha = q61._load_excluded_sectors(good_ledger)
            self.assertEqual(secs, frozenset({93}))
            self.assertTrue(bound)
            self.assertEqual(sha, parsed["sha256"])

            # Shared cohort_run.load_inputs refuses default missing ledger AND refuses '{}' ledger
            from tests.test_m_harness_cohort_run import make_fixture
            _, args = make_fixture(tmp_p / "fx")
            cfg_no_excl = cr.read(args["config_path"])
            cfg_no_excl.pop("pilot_exclusion_empty_snapshot", None)
            with self.assertRaisesRegex(cr.ControlFailure, "PILOT_EXCLUSION_LEDGER_REQUIRED"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"], cfg_no_excl)
            cfg_bad_excl = dict(cfg_no_excl, pilot_exclusion_ledger=str(bad_ledger))
            with self.assertRaisesRegex(cr.ControlFailure, "INVALID_PILOT_EXCLUSION_LEDGER"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"], cfg_bad_excl)
            cfg_good_excl = dict(cfg_no_excl, pilot_exclusion_ledger=str(good_ledger))
            _, _, _, _, inputs = cr.load_inputs(args["manifest_path"], args["draws_dir"], cfg_good_excl)
            self.assertIn(str(good_ledger), inputs)
            self.assertEqual(cfg_good_excl["pilot_exclusion_ledger_bound_sha256"], parsed["sha256"])

    def test_r4_02_longer_negative_dip_still_clips_bright_plateau_and_preserves_sinusoid(self):
        from m_harness import nulls_n_inv as ninv
        t = np.arange(1000, dtype=float) / 720.0
        for dip_len in (60, 120, 150, 180, 250):
            f = np.ones(1000, dtype=float)
            f[400:560] += 0.02
            f[650:650 + dip_len] -= 0.20
            f_inv, fl, _ = ninv.invert_flux_array(t, f)
            self.assertEqual(int(np.sum(fl[400:560])), 160, f"dip_len={dip_len}")
            self.assertGreaterEqual(float(np.min(f_inv[400:560])), 0.999, f"dip_len={dip_len}")

        # Control: 0.8 d +/-2.5% sinusoid with 0.22 d gap must still clip 0 false flares
        t_sin = np.concatenate([np.arange(0.0, 2.0, 1.0 / 720.0), np.arange(2.22, 4.5, 1.0 / 720.0)])
        f_sin = 1.0 + 0.025 * np.sin(2.0 * np.pi * t_sin / 0.8)
        _, fl_sin, _ = ninv.invert_flux_array(t_sin, f_sin)
        self.assertEqual(int(np.sum(fl_sin)), 0)

    def test_r4_03_trace_cli_and_triage_emit_separate_dossiers_per_signal(self):
        from tools import generate_dossier as gd
        rec_multi = {
            "case_id": "case_multi_777",
            "tic_id": "777",
            "signal_tag": "TIC_777",  # record-level generic tag must NOT be reused for both peaks
            "status": "CANDIDATE",
            "peaks": [
                {"peak_rank": 1, "disposition": "CANDIDATE"},
                {"peak_rank": 2, "disposition": "CANDIDATE"},
            ],
            "all_gate_traces": [
                {"peak_rank": 1, "period_days": 3.0, "t0_btjd": 101.0, "duration_days": 0.1, "sde": 12.0, "gates": []},
                {"peak_rank": 2, "period_days": 5.0, "t0_btjd": 102.0, "duration_days": 0.12, "sde": 10.0, "gates": []},
            ],
        }
        rec_a = {
            "case_id": "case_777_a", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.0, "t0_btjd": 101.0, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec_b = {
            "case_id": "case_777_b", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 5.0, "t0_btjd": 102.0, "duration_days": 0.12, "sde": 10.0, "gates": []}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1. Multi-CANDIDATE single record via CLI --trace-record & --trace-jsonl triage
            tr_multi = tmp_p / "multi.jsonl"
            tr_multi.write_text(json.dumps(rec_multi) + "\n", encoding="utf-8")
            out_multi = tmp_p / "out_multi"
            res_multi = gd.main(["--trace-record", str(tr_multi), "--case-id", "case_multi_777", "--out", str(out_multi)])
            self.assertEqual(res_multi["n_dossiers"], 2)
            dossiers_written = sorted(p.parent.name for p in out_multi.glob("*/dossier.json"))
            self.assertEqual(len(dossiers_written), 2)
            self.assertTrue(dossiers_written[0].startswith("TIC_777_P3.0000_T101.000_"))
            self.assertTrue(dossiers_written[1].startswith("TIC_777_P5.0000_T102.000_"))
            ix = gd.triage_index([rec_multi])
            self.assertEqual(len(ix["candidates"]), 2)
            self.assertEqual(sorted(c["signal_tag"] for c in ix["candidates"]), dossiers_written)

            # 2. Two separate single-CANDIDATE records for the same TIC into the same --out dir
            tr_sep = tmp_p / "sep.jsonl"
            tr_sep.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n", encoding="utf-8")
            out_sep = tmp_p / "out_sep"
            gd.main(["--trace-record", str(tr_sep), "--case-id", "case_777_a", "--out", str(out_sep)])
            gd.main(["--trace-record", str(tr_sep), "--case-id", "case_777_b", "--out", str(out_sep)])
            sep_written = sorted(p.parent.name for p in out_sep.glob("*/dossier.json"))
            self.assertEqual(len(sep_written), 2)
            self.assertTrue(sep_written[0].startswith("TIC_777_P3.0000_T101.000_"))
            self.assertTrue(sep_written[1].startswith("TIC_777_P5.0000_T102.000_"))

    def test_r4_04_pilot_reconciliation_fails_closed_on_missing_csv_identity_columns(self):
        from tools import run_pilot_sector as rps
        rid = "v93_pilot01_s93_smoke_r404"
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            # Case A: CSV missing tic_id column -> INVALID_ARTIFACTS, candidate & workload counts withheld
            pd.DataFrame([{"run_id": rid, "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            summ_a = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
            self.assertFalse(summ_a["artifacts_valid"])
            self.assertEqual(summ_a["pilot_status"], "INVALID_ARTIFACTS")
            self.assertIsNone(summ_a["n_candidate_rows"])
            self.assertIsNone(summ_a["n_unique_candidate_tics"])
            self.assertIsNone(summ_a["rates_per_1000_hosts"])
            self.assertIsNone(summ_a["estimated_human_review_hours"])
            self.assertTrue(any("tic_id" in e for e in summ_a["artifact_errors"]))

            # Case B: CSV missing run_id column while scoped to run_id -> INVALID_ARTIFACTS, counts withheld
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n",
                encoding="utf-8",
            )
            pd.DataFrame([{"tic_id": "101", "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            summ_b = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
            self.assertFalse(summ_b["artifacts_valid"])
            self.assertEqual(summ_b["pilot_status"], "INVALID_ARTIFACTS")
            self.assertIsNone(summ_b["n_candidate_rows"])
            self.assertIsNone(summ_b["estimated_human_review_hours"])
            self.assertTrue(any("run_id" in e for e in summ_b["artifact_errors"]))

    def test_r4_05_triceratops_masks_unbounded_edge_in_mixed_sector_and_rejects_thin_shoulder(self):
        import validate_triceratops as vt
        # 1. Mixed sector: unbounded edge epoch [0, 0.6) + supported two-sided epoch [1.75, 2.28)
        t1 = np.arange(0.0, 0.60, 1.0 / 720.0)
        t2 = np.arange(1.75, 2.28, 1.0 / 720.0)
        t_mix = np.concatenate([t1, t2])
        base_mix = 1.0 + 0.02 * np.sin(2.0 * np.pi * t_mix / 0.5)
        phase_dt = ((t_mix - 0.002 + 1.0) % 2.0) - 1.0
        tr_mix = np.maximum(0.0, 1.0 - np.abs(phase_dt) / 0.05)
        f_mix = base_mix * (1.0 - 0.02 * tr_mix)
        fn_mix, en_mix, _ = vt._normalize_sap_sector(t_mix, f_mix, np.full_like(t_mix, 1e-4), 0.002, 2.0, 0.10)
        edge_in = np.abs(t_mix - 0.002) <= 0.05
        interior_in = np.abs(t_mix - 2.002) <= 0.05
        # Unbounded edge cadences MUST be masked as NaN; supported interior cadences remain finite & accurate
        self.assertTrue(np.all(np.isnan(fn_mix[edge_in])))
        self.assertTrue(np.all(np.isnan(en_mix[edge_in])))
        self.assertTrue(np.all(np.isfinite(fn_mix[interior_in])))
        err_int = float(np.max(np.abs(fn_mix[interior_in] - f_mix[interior_in] / base_mix[interior_in])))
        self.assertLess(err_int, 1.5e-3)

        # 2. Thin local shoulder (6 points at [0.064, 0.072) + distant OOT [0.23, 0.60)) -> fail closed
        t_thin = np.concatenate([
            np.arange(0.0, 0.052, 1.0 / 720.0),
            np.linspace(0.064, 0.071, 6),
            np.arange(0.23, 0.60, 1.0 / 720.0),
        ])
        base_thin = 1.0 + 0.02 * np.sin(2.0 * np.pi * t_thin / 0.5)
        tr_thin = np.maximum(0.0, 1.0 - np.abs(t_thin - 0.002) / 0.05)
        f_thin = base_thin * (1.0 - 0.02 * tr_thin)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t_thin, f_thin, np.full_like(t_thin, 1e-4), 0.002, 2.0, 0.10)

    def test_r4_06_retry_after_failed_rollback_refuses_and_preserves_original_backups(self):
        from m_harness import nulls_n_inv as ninv
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_p, tp_p = _make_coupled_lc_tpf(tmp_p)
            orig_lc_sha = ninv.sha256_file(lc_p)
            orig_tp_sha = ninv.sha256_file(tp_p)
            case = {
                "case_id": "rb_retry", "tic_id": "123", "sector": 1,
                "source_fits": lc_p.name, "source_sha256": orig_lc_sha,
                "tpf_fits": tp_p.name, "tpf_sha256": orig_tp_sha,
                "lightcurves": [{"sector": 1, "path": lc_p.name, "sha256": orig_lc_sha}],
            }
            real_replace = os.replace
            real_copy = ninv.shutil.copyfile
            def _fail_tpf_replace(src, dst):
                if Path(dst).name == tp_p.name and str(src).endswith(".ninv_staged"):
                    raise OSError("rename fail")
                return real_replace(src, dst)
            def _fail_restore_copy(src, dst):
                if str(src).endswith(".ninv_backup"):
                    raise OSError("restore fail")
                return real_copy(src, dst)
            with mock.patch("m_harness.nulls_n_inv.os.replace", side_effect=_fail_tpf_replace), \
                 mock.patch("m_harness.nulls_n_inv.shutil.copyfile", side_effect=_fail_restore_copy):
                with self.assertRaisesRegex(RuntimeError, "ATOMIC_COMMIT_AND_ROLLBACK_FAILED"):
                    ninv.transform_case(case, tmp_p)
            lc_bak = lc_p.with_name(lc_p.name + ".ninv_backup")
            tp_bak = tp_p.with_name(tp_p.name + ".ninv_backup")
            self.assertEqual(ninv.sha256_file(lc_bak), orig_lc_sha)
            self.assertEqual(ninv.sha256_file(tp_bak), orig_tp_sha)

            # Unchanged retry MUST refuse and keep both recovery backups intact!
            with self.assertRaisesRegex(RuntimeError, "UNRESOLVED_RECOVERY_BACKUP_PRESENT"):
                ninv.transform_case(case, tmp_p)
            self.assertTrue(lc_bak.is_file())
            self.assertTrue(tp_bak.is_file())
            self.assertEqual(ninv.sha256_file(lc_bak), orig_lc_sha)
            self.assertEqual(ninv.sha256_file(tp_bak), orig_tp_sha)

    def test_r4_08_gaia_soft_flags_rejects_bools_and_dict_neighbours(self):
        from aldebaran_core import pixel_gaia as pg
        bad_entry = {
            "ipd_frac_multi_peak": True,
            "astrometric_excess_noise_sig": False,
            "ruwe": False,
            "neighbours": {},
        }
        res_bad = pg.gaia_soft_flags(bad_entry)
        self.assertEqual(res_bad["status"], "NOT_EVALUATED")
        bad_nb = {
            "ipd_frac_multi_peak": 0.0,
            "astrometric_excess_noise_sig": 0.0,
            "ruwe": 1.0,
            "neighbours": {},
        }
        self.assertEqual(pg.gaia_soft_flags(bad_nb)["status"], "NOT_EVALUATED")
        bad_nb_bool = {
            "ipd_frac_multi_peak": 0.0,
            "astrometric_excess_noise_sig": 0.0,
            "ruwe": 1.0,
            "neighbours": [{"separation_arcsec": True, "delta_g": 1.0}],
        }
        self.assertEqual(pg.gaia_soft_flags(bad_nb_bool)["status"], "NOT_EVALUATED")
        good_entry = {
            "ipd_frac_multi_peak": 0.0,
            "astrometric_excess_noise_sig": 0.0,
            "ruwe": 1.0,
            "neighbours": [],
        }
        self.assertEqual(pg.gaia_soft_flags(good_entry)["status"], "ASSESSED")

    def test_r5_01_typed_empty_snapshot_and_pilot_writer_prepublication_validation(self):
        from m_harness import cohort_run as cr
        from tests.test_m_harness_cohort_run import make_fixture
        from tools import run_pilot_sector as rps
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            _, args = make_fixture(tmp_p / "fx")
            cfg = cr.read(args["config_path"])
            cfg.pop("pilot_exclusion_empty_snapshot", None)
            # String "false" MUST be rejected as non-boolean type
            with self.assertRaisesRegex(cr.ControlFailure, "INVALID_PILOT_EXCLUSION_EMPTY_SNAPSHOT_TYPE"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"], dict(cfg, pilot_exclusion_empty_snapshot="false"))
            # require_pilot_exclusion_ledger=False without literal empty snapshot MUST be refused
            with self.assertRaisesRegex(cr.ControlFailure, "PILOT_EXCLUSION_LEDGER_REQUIRED"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"], dict(cfg, require_pilot_exclusion_ledger=False))
            # Literal True records explicit admission mode
            cfg_empty = dict(cfg, pilot_exclusion_empty_snapshot=True)
            cr.load_inputs(args["manifest_path"], args["draws_dir"], cfg_empty)
            self.assertEqual(cfg_empty["pilot_exclusion_admission_mode"], "EXPLICIT_EMPTY_SNAPSHOT")
            # Pilot writer refuses invalid proposed entry (pilot_id=" ", note=None) before writing file
            excl_p = tmp_p / "excl.json"
            with self.assertRaisesRegex(ValueError, "INVALID_PILOT_EXCLUSION_LEDGER"):
                rps.record_pilot_sector_exclusion(93, exclusion_path=excl_p, pilot_id=" ", note=None)
            self.assertFalse(excl_p.exists())

    def test_r5_02_gapped_positive_plateau_clipped_and_sinusoid_periods_preserved(self):
        from m_harness import nulls_n_inv as ninv
        # Sol R5-02: 160-cadence +2% plateau flanked by 0.22 d gaps (with & without deep dips)
        for gap_lo, gap_hi in ((400, 560), (380, 580)):
            for dip_len in (0, 120, 180, 250):
                t = np.arange(1000, dtype=float) / 720.0
                t[gap_lo:] += 0.22
                t[gap_hi:] += 0.22
                f = np.ones(1000, dtype=float)
                f[400:560] += 0.02
                if dip_len > 0:
                    f[650:650 + dip_len] -= 0.20
                f_inv, fl, _ = ninv.invert_flux_array(t, f)
                self.assertEqual(int(np.sum(fl[400:560])), 160, f"gaps=({gap_lo},{gap_hi}) dip={dip_len}")
                self.assertGreaterEqual(float(np.min(f_inv[400:560])), 0.999, f"gaps=({gap_lo},{gap_hi}) dip={dip_len}")
        # Multi-period gapped +/-2.5% sinusoids clip 0 false flares
        t0 = np.arange(1800, dtype=float) / 720.0
        g = t0 + 0.22 * (t0 >= 1.25)
        for p_rot in (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
            f_sin = 1.0 + 0.025 * np.sin(2.0 * np.pi * (g - 1.23) / p_rot)
            _, fl_sin, _ = ninv.invert_flux_array(g, f_sin)
            self.assertEqual(int(np.sum(fl_sin)), 0, f"p_rot={p_rot}")

    def test_r5_03_cross_record_legacy_tag_and_rounded_ephemeris_never_overwrite(self):
        from aldebaran_core import dossier
        from tools import generate_dossier as gd
        rec1 = {
            "case_id": "c_run1", "tic_id": "777", "signal_tag": "TIC_777_RUN_A", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.0, "t0_btjd": 101.0, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec2 = {
            "case_id": "c_run2", "tic_id": "777", "signal_tag": "TIC_777_RUN_A", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 5.0, "t0_btjd": 102.0, "duration_days": 0.1, "sde": 11.0, "gates": []}],
        }
        rec_near1 = {
            "case_id": "near_1", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.000011, "t0_btjd": 101.00010, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec_near2 = {
            "case_id": "near_2", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.000039, "t0_btjd": 101.00039, "duration_days": 0.1, "sde": 11.5, "gates": []}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            tr = tmp_p / "tr.jsonl"
            tr.write_text("\n".join(json.dumps(r) for r in (rec1, rec2, rec_near1, rec_near2)) + "\n", encoding="utf-8")
            out_dir = tmp_p / "out"
            for cid in ("c_run1", "c_run2", "near_1", "near_2"):
                gd.main(["--trace-record", str(tr), "--case-id", cid, "--out", str(out_dir)])
            written = sorted(p.parent.name for p in out_dir.glob("*/dossier.json"))
            self.assertEqual(len(written), 4)
            ix = gd.triage_index([rec1, rec2, rec_near1, rec_near2])
            self.assertEqual(sorted(c["signal_tag"] for c in ix["candidates"]), written)

            # Direct forced tag collision against existing directory MUST raise DOSSIER_IDENTITY_CONFLICT
            b_a = gd.bundle_from_trace_record(rec1, signal_tag="FORCED_SAME_DIR")
            b_b = gd.bundle_from_trace_record(rec2, signal_tag="FORCED_SAME_DIR")
            dossier.build_dossier(b_a, out_dir)
            with self.assertRaisesRegex(FileExistsError, "DOSSIER_IDENTITY_CONFLICT"):
                dossier.build_dossier(b_b, out_dir)

    def test_r5_04_pilot_blank_run_id_absent_or_empty_csv_with_final_candidate_and_withheld_counts(self):
        from tools import run_pilot_sector as rps
        rid = "v93_pilot01_s93_smoke_r504"
        for mode_case in ("blank_run_id", "zero_byte_csv", "absent_csv", "mixed_valid_and_blank_tic"):
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp)
                (out_p / "experimental_v2_vetting.jsonl").write_text(
                    json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n",
                    encoding="utf-8",
                )
                csv_p = out_p / "candidates_report.csv"
                if mode_case == "blank_run_id":
                    csv_p.write_text("run_id,tic_id,period_days\n,101,3\n", encoding="utf-8")
                elif mode_case == "zero_byte_csv":
                    csv_p.write_text("", encoding="utf-8")
                elif mode_case == "mixed_valid_and_blank_tic":
                    csv_p.write_text(f"run_id,tic_id,period_days\n{rid},101,3\n{rid},,4\n", encoding="utf-8")
                summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
                self.assertFalse(summ["artifacts_valid"], mode_case)
                self.assertEqual(summ["pilot_status"], "INVALID_ARTIFACTS", mode_case)
                self.assertIsNone(summ["n_candidate_rows"], mode_case)
                self.assertIsNone(summ["estimated_human_review_hours"], mode_case)

        # Absent CSV IS legitimate when there are no final candidate hosts
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n",
                encoding="utf-8",
            )
            summ_ok = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid)
            self.assertTrue(summ_ok["artifacts_valid"])
            self.assertEqual(summ_ok["pilot_status"], "COMPLETE")
            self.assertEqual(summ_ok["n_candidate_rows"], 0)

    def test_r5_05_triceratops_short_edge_sector_and_tiny_9pt_chunk_never_leak(self):
        import validate_triceratops as vt
        # 1. 44-cadence edge-only sector ([0, 0.052) + 6 shoulder points [0.064, 0.071]) -> fail closed
        t_short = np.concatenate([np.arange(0.0, 0.052, 1.0 / 720.0), np.linspace(0.064, 0.071, 6)])
        base_s = 1.0 + 0.02 * np.sin(2.0 * np.pi * t_short / 0.5)
        tr_s = np.maximum(0.0, 1.0 - np.abs(t_short - 0.002) / 0.05)
        f_s = base_s * (1.0 - 0.02 * tr_s)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t_short, f_s, np.full_like(t_short, 1e-4), 0.002, 2.0, 0.10)

        # 2. Mixed sector: 9-cadence edge chunk [0, 0.012) + supported interior chunk [1.75, 2.28)
        t_tiny = np.arange(0.0, 0.012, 1.0 / 720.0)
        t_int = np.arange(1.75, 2.28, 1.0 / 720.0)
        t_mix = np.concatenate([t_tiny, t_int])
        base_m = 1.0 + 0.02 * np.sin(2.0 * np.pi * t_mix / 0.5)
        ph = ((t_mix - 0.002 + 1.0) % 2.0) - 1.0
        f_m = base_m * (1.0 - 0.02 * np.maximum(0.0, 1.0 - np.abs(ph) / 0.05))
        fn_m, en_m, _ = vt._normalize_sap_sector(t_mix, f_m, np.full_like(t_mix, 1e-4), 0.002, 2.0, 0.10)
        self.assertTrue(np.all(np.isnan(fn_m[:t_tiny.size])))
        self.assertTrue(np.all(np.isnan(en_m[:t_tiny.size])))
        self.assertTrue(np.all(np.isfinite(fn_m[t_tiny.size:])))

    def test_r5_06_gaia_neighbour_rejects_strings_and_bool_with_null_pair(self):
        from aldebaran_core import pixel_gaia as pg
        base = {"ipd_frac_multi_peak": 0.0, "astrometric_excess_noise_sig": 0.0, "ruwe": 1.0}
        self.assertEqual(pg.gaia_soft_flags(dict(base, neighbours=[{"separation_arcsec": "5", "delta_g": 0}]))["status"], "NOT_EVALUATED")
        self.assertEqual(pg.gaia_soft_flags(dict(base, neighbours=[{"separation_arcsec": None, "delta_g": True}]))["status"], "NOT_EVALUATED")
        self.assertEqual(pg.gaia_soft_flags(dict(base, neighbours=[{"separation_arcsec": -1.0, "delta_g": 0.0}]))["status"], "NOT_EVALUATED")
        # Documented unknown measurement (None) with valid paired float still passes
        self.assertEqual(pg.gaia_soft_flags(dict(base, neighbours=[{"separation_arcsec": None, "delta_g": 1.5}]))["status"], "ASSESSED")

    def test_r6_01_contradictory_empty_snapshot_and_spoofed_derived_binding_rejected(self):
        from m_harness import cohort_run as cr
        from tests.test_m_harness_cohort_run import make_fixture
        with tempfile.TemporaryDirectory() as tmp:
            _, args = make_fixture(Path(tmp) / "fx")
            base_cfg = cr.read(args["config_path"])
            # 1. empty_snapshot=True + orphan pilot_exclusion_ledger_sha256 -> refused
            with self.assertRaisesRegex(cr.ControlFailure, "CONTRADICTORY_PILOT_EXCLUSION_CONFIG"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"],
                               dict(base_cfg, pilot_exclusion_ledger_sha256="a" * 64))
            # 2. Pre-populated derived binding metadata -> refused
            with self.assertRaisesRegex(cr.ControlFailure, "CONTRADICTORY_PILOT_EXCLUSION_CONFIG"):
                cr.load_inputs(args["manifest_path"], args["draws_dir"],
                               dict(base_cfg, pilot_exclusion_ledger_bound_path="/nonexistent/excl.json"))
            # 3. Clean empty_snapshot=True sets only admission_mode and NO bound ledger keys
            clean_cfg = dict(base_cfg)
            cr.load_inputs(args["manifest_path"], args["draws_dir"], clean_cfg)
            self.assertEqual(clean_cfg["pilot_exclusion_admission_mode"], "EXPLICIT_EMPTY_SNAPSHOT")
            self.assertNotIn("pilot_exclusion_ledger_bound_path", clean_cfg)
            self.assertNotIn("pilot_exclusion_ledger_bound_sha256", clean_cfg)

    def test_r6_02_sparsely_flanked_positive_plateau_clipped_and_rotation_preserved(self):
        from m_harness import nulls_n_inv as ninv
        # Exact Sol R6-02 counterexample (1000 cadences) AND embedded inside a 10,000-cadence sector
        t = np.arange(1000, dtype=float) / 720.0
        t[390:] += 2.0
        t[400:] += 0.55
        t[560:] += 0.55
        t[570:] += 2.0
        f = np.ones(1000, dtype=float)
        f[400:560] = 1.02
        f_inv, fl, _ = ninv.invert_flux_array(t, f)
        self.assertEqual(int(np.sum(fl[400:560])), 160)
        self.assertGreaterEqual(float(np.min(f_inv[400:560])), 0.999)

        # Embedded in a long 10,000-cadence sector where n_win < n
        t_long = np.arange(10000, dtype=float) / 720.0
        t_long[4390:] += 2.0
        t_long[4400:] += 0.55
        t_long[4560:] += 0.55
        t_long[4570:] += 2.0
        f_long = np.ones(10000, dtype=float)
        f_long[4400:4560] = 1.02
        f_long_inv, fl_long, _ = ninv.invert_flux_array(t_long, f_long)
        self.assertEqual(int(np.sum(fl_long[4400:4560])), 160)
        self.assertGreaterEqual(float(np.min(f_long_inv[4400:4560])), 0.999)

    def test_r6_03_subrounding_ephemerides_and_singleton_rank_change_never_collide(self):
        from aldebaran_core import dossier
        from tools import generate_dossier as gd
        rec_a = {
            "case_id": "same", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.0000110001, "t0_btjd": 101.0001001, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec_b = {
            "case_id": "same", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.0000110003, "t0_btjd": 101.0001003, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec_r2 = {
            "case_id": "same", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 2, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 2, "period_days": 3.0000110001, "t0_btjd": 101.0001001, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "out"
            for idx, r in enumerate((rec_a, rec_b, rec_r2)):
                tr = tmp_p / f"tr_{idx}.jsonl"
                tr.write_text(json.dumps(r) + "\n", encoding="utf-8")
                gd.main(["--trace-record", str(tr), "--case-id", "same", "--out", str(out_dir)])
            written = sorted(p.parent.name for p in out_dir.glob("*/dossier.json"))
            self.assertEqual(len(written), 3)
            ix = gd.triage_index([rec_a, rec_b, rec_r2])
            self.assertEqual(sorted(c["signal_tag"] for c in ix["candidates"]), written)
            # Forced same tag on sub-rounding difference MUST raise DOSSIER_IDENTITY_CONFLICT
            dossier.build_dossier(gd.bundle_from_trace_record(rec_a, signal_tag="FORCED_SUB"), out_dir)
            with self.assertRaisesRegex(FileExistsError, "DOSSIER_IDENTITY_CONFLICT"):
                dossier.build_dossier(gd.bundle_from_trace_record(rec_b, signal_tag="FORCED_SUB"), out_dir)

    def test_r6_04_missing_or_unscoped_vetting_ledger_refuses_complete(self):
        from tools import run_pilot_sector as rps
        rid = "v93_pilot01_s93_smoke_r604"
        # 1. Missing vetting ledger with same-run CSV row -> INVALID_ARTIFACTS
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            pd.DataFrame([{"run_id": rid, "tic_id": "101", "period_days": 3.0}]).to_csv(
                out_p / "candidates_report.csv", index=False
            )
            summ1 = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
            self.assertFalse(summ1["artifacts_valid"])
            self.assertEqual(summ1["pilot_status"], "INVALID_ARTIFACTS")
            self.assertIsNone(summ1["n_candidate_rows"])

        # 2. Blank-run-ID CANDIDATE ledger row + valid rejection for TIC 102 -> INVALID_ARTIFACTS
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            pd.DataFrame([{"run_id": rid, "tic_id": "101", "period_days": 3.0}]).to_csv(
                out_p / "candidates_report.csv", index=False
            )
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": "", "final_status": "CANDIDATE"}) + "\n"
                + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n",
                encoding="utf-8",
            )
            summ2 = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
            self.assertFalse(summ2["artifacts_valid"])
            self.assertEqual(summ2["pilot_status"], "INVALID_ARTIFACTS")
            self.assertIsNone(summ2["n_candidate_rows"])
            self.assertTrue(any("EMPTY_RUN_ID" in e for e in summ2["artifact_errors"]))

    def test_r6_05_single_oot_point_refused_and_cannot_take_flat_shortcut(self):
        import validate_triceratops as vt
        t_one = np.concatenate([np.arange(0.0, 0.052, 1.0 / 720.0), np.array([0.064])])
        base = 1.0 + 0.02 * np.sin(2.0 * np.pi * t_one / 0.5)
        tr = np.maximum(0.0, 1.0 - np.abs(t_one - 0.002) / 0.05)
        f_one = base * (1.0 - 0.02 * tr)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t_one, f_one, np.full_like(t_one, 1e-4), 0.002, 2.0, 0.10)

    def test_r6_06_empty_scoped_cohort_rejected_by_verifier(self):
        import aldebaran as ald
        from tools import run_q61_n_inv_cohort as q61
        saved = ald.run_config()
        try:
            ald.apply_v93_cell_a_profile()
            with self.assertRaisesRegex(ValueError, "Q61_EMPTY_COHORT"):
                q61._verify_effective_cell_a(ald, required_tics=[])
        finally:
            ald.apply_run_config(saved)

    def test_r7_01_r7_06_multi_island_heterogeneous_boundary_plateaus_and_84_rotations(self):
        from m_harness import nulls_n_inv as ninv
        # R7-01a: two 380-pt +2% islands (0.526 d each, 80.8% quiescent) -> 760/760 clipped
        t1 = np.concatenate([np.arange(1600) / 720.0, 5.0 + np.arange(380) / 720.0,
                             5.65 + np.arange(380) / 720.0, 9.0 + np.arange(1600) / 720.0])
        f1 = np.ones_like(t1)
        f1[1600:2360] = 1.02
        fi1, fl1, diag1 = ninv.invert_flux_array(t1, f1)
        self.assertEqual(int(np.sum(fl1[1600:2360])), 760)
        self.assertGreaterEqual(float(np.min(fi1)), 0.999)
        # R7-05 / R9-01: bumped version & module SHA-256 bound in diagnostics
        self.assertEqual(diag1["version"], "V93-NINV-V6")
        self.assertEqual(diag1["n_inv_module_sha256"], ninv.N_INV_MODULE_SHA256)
        self.assertEqual(len(diag1["n_inv_module_sha256"]), 64)

        # R7-01b: heterogeneous 10-min + 2-min cadence with 160-pt +2% island -> 160/160 clipped
        t2 = np.concatenate([np.arange(500) / 144.0, 6.0 + np.arange(160) / 720.0, 9.0 + np.arange(500) / 144.0])
        f2 = np.ones_like(t2)
        f2[500:660] = 1.02
        fi2, fl2, _ = ninv.invert_flux_array(t2, f2)
        self.assertEqual(int(np.sum(fl2[500:660])), 160)
        self.assertGreaterEqual(float(np.min(fi2)), 0.999)

        # R7-01c: 540-pt uniform boundary island -> 540/540 clipped
        t3 = np.concatenate([np.arange(1600) / 720.0, 5.0 + np.arange(540) / 720.0, 9.0 + np.arange(1600) / 720.0])
        f3 = np.ones_like(t3)
        f3[1600:2140] = 1.02
        fi3, fl3, _ = ninv.invert_flux_array(t3, f3)
        self.assertEqual(int(np.sum(fl3[1600:2140])), 540)
        self.assertGreaterEqual(float(np.min(fi3)), 0.999)

        # R7-06: full 84-fixture rotation differential sweep (3 gap pos x 2 gap lens x 7 periods x 2 phases) -> 0 clipped
        for gap_idx in (300, 750, 1350):
            for gap_len in (0.22, 2.0):
                for p_rot in (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
                    for phase in (0.0, 1.23):
                        tr = np.arange(1800, dtype=float) / 720.0
                        tr[gap_idx:] += gap_len
                        fr = 1.0 + 0.025 * np.sin(2.0 * np.pi * (tr - phase) / p_rot)
                        f_inv_r, fl_r, _ = ninv.invert_flux_array(tr, fr)
                        self.assertEqual(int(np.sum(fl_r)), 0, f"gap=({gap_idx},{gap_len}) P={p_rot} ph={phase}")
                        self.assertTrue(np.allclose(f_inv_r, 2.0 * np.median(fr) - fr, atol=1e-12))

    def test_r7_02_96bit_digest_separates_former_32bit_collision_pair(self):
        from tools import generate_dossier as gd
        rec1 = {
            "case_id": "same", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.00000192691, "t0_btjd": 101.0001001, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        rec2 = {
            "case_id": "same", "tic_id": "777", "status": "CANDIDATE",
            "peaks": [{"peak_rank": 1, "disposition": "CANDIDATE"}],
            "all_gate_traces": [{"peak_rank": 1, "period_days": 3.00000292751, "t0_btjd": 101.0001001, "duration_days": 0.1, "sde": 12.0, "gates": []}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_dir = tmp_p / "out"
            for idx, r in enumerate((rec1, rec2)):
                tr = tmp_p / f"tr_{idx}.jsonl"
                tr.write_text(json.dumps(r) + "\n", encoding="utf-8")
                gd.main(["--trace-record", str(tr), "--case-id", "same", "--out", str(out_dir)])
            written = sorted(p.parent.name for p in out_dir.glob("*/dossier.json"))
            self.assertEqual(len(written), 2)
            self.assertEqual(len(written[0].rsplit("_", 1)[-1]), 24)
            ix = gd.triage_index([rec1, rec2])
            self.assertEqual(sorted(c["signal_tag"] for c in ix["candidates"]), written)

    def test_r7_03_pilot_invalid_final_status_unexpected_tic_and_alias_spelling_refused(self):
        from tools import run_pilot_sector as rps
        rid = "v93_pilot01_s93_smoke_r703"
        # 1. Missing or null final_status cannot supersede a candidate
        for bad_row in (
            {"tic_id": "101", "run_id": rid},
            {"tic_id": "101", "run_id": rid, "final_status": None},
            {"tic_id": "101", "run_id": rid, "final_status": "UNKNOWN"},
        ):
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp)
                pd.DataFrame([{"run_id": rid, "tic_id": "101", "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
                (out_p / "experimental_v2_vetting.jsonl").write_text(
                    json.dumps(bad_row) + "\n"
                    + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n",
                    encoding="utf-8",
                )
                summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
                self.assertFalse(summ["artifacts_valid"])
                self.assertEqual(summ["pilot_status"], "INVALID_ARTIFACTS")
                self.assertIsNone(summ["n_candidate_rows"])

        # 2. Extra out-of-queue TIC 999 -> INVALID_ARTIFACTS
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            pd.DataFrame([{"run_id": rid, "tic_id": "999", "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n"
                + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n"
                + json.dumps({"tic_id": "999", "run_id": rid, "final_status": "CANDIDATE"}) + "\n",
                encoding="utf-8",
            )
            summ_extra = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
            self.assertFalse(summ_extra["artifacts_valid"])
            self.assertIsNone(summ_extra["n_candidate_rows"])

        # 3. Alias spelling 000101 alongside 101 -> INVALID_ARTIFACTS (no 3-host inflation)
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            pd.DataFrame([{"run_id": rid, "tic_id": "000101", "period_days": 3.0}]).to_csv(out_p / "candidates_report.csv", index=False)
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "000101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n"
                + json.dumps({"tic_id": "101", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n"
                + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "REJECT_LOW_SDE"}) + "\n",
                encoding="utf-8",
            )
            summ_alias = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
            self.assertFalse(summ_alias["artifacts_valid"])
            self.assertEqual(summ_alias["n_hosts_processed"], 2)
            self.assertIsNone(summ_alias["n_candidate_rows"])

    def test_r7_04_distant_flat_oot_island_cannot_bypass_local_edge_validation(self):
        import validate_triceratops as vt
        t = np.concatenate([np.arange(0.0, 0.052, 1.0 / 720.0), np.array([0.064]), np.arange(0.23, 0.40, 1.0 / 720.0)])
        base = np.where(t < 0.06, 1.0 + 0.018 * (np.cos(np.pi * t / 0.12) ** 2), 1.0)
        tr = np.maximum(0.0, 1.0 - np.abs(t - 0.002) / 0.05)
        f = base * (1.0 - 0.02 * tr)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t, f, np.full_like(t, 1e-4), 0.002, 2.0, 0.10)

    def test_r8_01_r8_02_r8_06_ambiguous_gap_islands_refused_fail_closed_and_empty_provenance(self):
        from m_harness import nulls_n_inv as ninv
        # R8-01 / R9-01: gap-isolated elevated chunk on varying 1.2 d sinusoidal baseline -> fail-closed refusal
        t81 = np.concatenate([np.arange(1600) / 720.0, 5.0 + np.arange(160) / 720.0, 9.0 + np.arange(1600) / 720.0])
        for amp in (0.0035, 0.004):
            f81 = 1.0 + amp * np.sin(2.0 * np.pi * t81 / 1.2)
            f81[1600:1760] = 1.02
            with self.assertRaisesRegex(ValueError, "AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND"):
                ninv.invert_flux_array(t81, f81)

        # R8-02 / R9-01: 20 d cosine with gap-isolated elevated crest (k=1100) -> fail-closed refusal (never silently clips)
        g = lambda k: np.arange(k, dtype=float) / 720.0 - k / 1440.0
        t82 = np.concatenate([g(2200), 10.0 + g(1100), 20.0 + g(2200)])
        for amp in (0.0025, 0.001):
            f82 = 1.0 - amp * np.cos(2.0 * np.pi * t82 / 20.0)
            with self.assertRaisesRegex(ValueError, "AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND"):
                ninv.invert_flux_array(t82, f82)

        # R8-06: empty array diagnostics still include version and n_inv_module_sha256
        _, fl_e, diag_e = ninv.invert_flux_array(np.array([]), np.array([]))
        self.assertEqual(fl_e.size, 0)
        self.assertEqual(diag_e["version"], ninv.N_INV_VERSION)
        self.assertEqual(diag_e["n_inv_module_sha256"], ninv.N_INV_MODULE_SHA256)

    def test_r9_01_r9_02_r9_03_ambiguous_crest_refusal_embedded_plateau_and_tpf_diagnostic_rejection(self):
        from m_harness import nulls_n_inv as ninv
        from tools import run_pilot_sector as rps
        g = lambda k: np.arange(k, dtype=float) / 720.0 - k / 1440.0

        # R9-01a: both sides of former 0.75 d boundary (k=540, 541, 542) and 17 d 380-pt cosine refuse fail-closed
        for P, n_out, t_mid, ks in (
            (20.0, 2200, 10.0, (540, 541, 542)),
            (17.0, 5355, 8.5, (380,)),
        ):
            for k in ks:
                t_c = np.concatenate([g(n_out), t_mid + g(k), 2.0 * t_mid + g(n_out)])
                for amp in (0.0025, 0.001):
                    f_c = 1.0 - amp * np.cos(2.0 * np.pi * t_c / P)
                    with self.assertRaisesRegex(ValueError, "AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND"):
                        ninv.invert_flux_array(t_c, f_c)

        # R9-01b: FITS transform_lc_fits returns ok=False without mutating src or leaving partial dst
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            t_c = np.concatenate([g(2200), 10.0 + g(540), 20.0 + g(2200)])
            f_c = 1.0 - 0.0025 * np.cos(2.0 * np.pi * t_c / 20.0)
            lc_p = tmp_p / "r901_lc.fits"
            out_p = tmp_p / "r901_out.fits"
            cols = [
                fits.Column(name="TIME", format="D", array=t_c),
                fits.Column(name="CADENCENO", format="J", array=np.arange(t_c.size, dtype=np.int32)),
                fits.Column(name="QUALITY", format="J", array=np.zeros(t_c.size, dtype=np.int32)),
                fits.Column(name="PDCSAP_FLUX", format="E", array=f_c.astype(np.float32)),
                fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=np.full(t_c.size, 1e-4, dtype=np.float32)),
                fits.Column(name="SAP_FLUX", format="E", array=f_c.astype(np.float32)),
                fits.Column(name="SAP_FLUX_ERR", format="E", array=np.full(t_c.size, 1e-4, dtype=np.float32)),
            ]
            ph = fits.PrimaryHDU()
            ph.header["TICID"] = 123456
            ph.header["SECTOR"] = 50
            th = fits.BinTableHDU.from_columns(cols)
            th.header["TICID"] = 123456
            th.header["SECTOR"] = 50
            fits.HDUList([ph, th]).writeto(lc_p, overwrite=True, checksum=True)
            src_sha = ninv.sha256_file(lc_p)
            res = ninv.transform_lc_fits(lc_p, out_path=out_p)
            self.assertFalse(res["ok"])
            self.assertIn("AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND", res["reason"])
            self.assertEqual(ninv.sha256_file(lc_p), src_sha)
            self.assertFalse(out_p.exists())

        # R9-02: 0.6 d +2% plateau inside a 2.1 d positive rotational lobe clips 432/432 across amplitudes
        t92 = np.arange(3600, dtype=float) / 720.0
        in_p = (t92 >= 0.2) & (t92 < 0.8)
        for amp in (0.0004, 0.001, 0.004, 0.005):
            f92 = 1.0 + amp * np.sin(2.0 * np.pi * t92 / 5.0)
            f92[in_p] = 1.02
            fi92, fl92, _ = ninv.invert_flux_array(t92, f92)
            self.assertEqual(int(np.sum(fl92[in_p])), 432, f"amp={amp}")
            self.assertGreaterEqual(float(np.min(fi92[in_p])), 1.0 - amp - 1e-3, f"amp={amp}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            f92 = 1.0 + 0.0004 * np.sin(2.0 * np.pi * t92 / 5.0)
            f92[in_p] = 1.02
            lc_p = tmp_p / "r902_lc.fits"
            out_p = tmp_p / "r902_out.fits"
            cols = [
                fits.Column(name="TIME", format="D", array=t92),
                fits.Column(name="CADENCENO", format="J", array=np.arange(t92.size, dtype=np.int32)),
                fits.Column(name="QUALITY", format="J", array=np.zeros(t92.size, dtype=np.int32)),
                fits.Column(name="PDCSAP_FLUX", format="E", array=f92.astype(np.float32)),
                fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=np.full(t92.size, 1e-4, dtype=np.float32)),
                fits.Column(name="SAP_FLUX", format="E", array=f92.astype(np.float32)),
                fits.Column(name="SAP_FLUX_ERR", format="E", array=np.full(t92.size, 1e-4, dtype=np.float32)),
            ]
            ph = fits.PrimaryHDU()
            ph.header["TICID"] = 654321
            ph.header["SECTOR"] = 50
            th = fits.BinTableHDU.from_columns(cols)
            th.header["TICID"] = 654321
            th.header["SECTOR"] = 50
            fits.HDUList([ph, th]).writeto(lc_p, overwrite=True, checksum=True)
            res92 = ninv.transform_lc_fits(lc_p, out_path=out_p)
            self.assertTrue(res92["ok"])
            inv92 = ninv.verify_fits_invariants(lc_p, out_p, is_tpf=False)
            self.assertTrue(inv92["passed"])
            with fits.open(out_p, memmap=False) as hdul:
                self.assertEqual(int(np.sum(hdul[1].data["PDCSAP_FLUX"][in_p] < 0.999)), 0)
                self.assertEqual(int(np.sum(hdul[1].data["SAP_FLUX"][in_p] < 0.999)), 0)

        # R9-03: internal TPF diagnostic labels & peak-only vetting_holds cannot supersede a valid candidate
        rid = "v93_pilot01_s93_smoke_r903"
        for non_host_label in (
            "EMPTY_APERTURE",
            "EMPTY_SPOC_APERTURE",
            "REVIEW_TPF_NOT_EVALUATED",
            "REVIEW_DIFF_IMAGE_CENTROID",
            "REVIEW_CORE_VS_HALO_GHOST",
            "REVIEW_JOINT_SINGLE_SECTOR_SUPPORT",
            "REVIEW_ARCHIVAL_SINGLE_EPOCH_SECONDARY",
        ):
            self.assertNotIn(non_host_label, rps.VALID_TERMINAL_STATUSES)
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp)
                pd.DataFrame([{"run_id": rid, "tic_id": "101", "period_days": 3.0, "t0_btjd": 101.0}]).to_csv(
                    out_p / "candidates_report.csv", index=False
                )
                (out_p / "experimental_v2_vetting.jsonl").write_text(
                    json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n"
                    + json.dumps({"tic_id": "101", "run_id": rid, "final_status": non_host_label}) + "\n"
                    + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "SKIP_NO_DATA"}) + "\n",
                    encoding="utf-8",
                )
                summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
                self.assertFalse(summ["artifacts_valid"], non_host_label)
                self.assertEqual(summ["pilot_status"], "INVALID_ARTIFACTS", non_host_label)
                self.assertIsNone(summ["n_candidate_rows"], non_host_label)

    def test_r8_03_r8_04_pilot_invented_terminal_status_and_duplicate_alias_csv_rejected(self):
        from tools import run_pilot_sector as rps
        rid = "v93_pilot01_s93_smoke_r803"
        # R8-03: invented statuses with recognized prefixes MUST NOT supersede a valid candidate
        for bogus in ("REJECTED_BOGUS", "REJECT_LOW_SDEx", "REVIEW-NONSENSE", "INCOMPLETE_UNREGISTERED"):
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp)
                pd.DataFrame([{"run_id": rid, "tic_id": "101", "period_days": 3.0, "t0_btjd": 101.0}]).to_csv(
                    out_p / "candidates_report.csv", index=False
                )
                (out_p / "experimental_v2_vetting.jsonl").write_text(
                    json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n"
                    + json.dumps({"tic_id": "101", "run_id": rid, "final_status": bogus}) + "\n"
                    + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "REJECT_BASELINE"}) + "\n",
                    encoding="utf-8",
                )
                summ = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
                self.assertFalse(summ["artifacts_valid"], bogus)
                self.assertEqual(summ["pilot_status"], "INVALID_ARTIFACTS", bogus)
                self.assertIsNone(summ["n_candidate_rows"], bogus)

        # R8-04: duplicate canonical signal across TIC aliases (101 and 000101) -> INVALID_ARTIFACTS
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp)
            pd.DataFrame([
                {"run_id": rid, "tic_id": "101", "period_days": 3.0, "t0_btjd": 101.0},
                {"run_id": rid, "tic_id": "000101", "period_days": 3.0, "t0_btjd": 101.0},
            ]).to_csv(out_p / "candidates_report.csv", index=False)
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                json.dumps({"tic_id": "101", "run_id": rid, "final_status": "CANDIDATE"}) + "\n"
                + json.dumps({"tic_id": "102", "run_id": rid, "final_status": "SKIP_NO_DATA"}) + "\n",
                encoding="utf-8",
            )
            summ_dup = rps.summarize_pilot_outputs(out_p, sector=93, mode="smoke", run_id=rid, expected_targets=["101", "102"])
            self.assertFalse(summ_dup["artifacts_valid"])
            self.assertIsNone(summ_dup["n_candidate_rows"])

    def test_r8_05_triceratops_repeated_timestamps_cannot_fake_shoulder_support(self):
        import validate_triceratops as vt
        t = np.concatenate([
            np.arange(0.0, 0.052, 1.0 / 720.0),
            np.repeat([0.064, 0.099, 0.134], 4),
            np.arange(0.23, 0.40, 1.0 / 720.0),
        ])
        base = np.where(t < 0.06, 1.0 + 0.018 * (np.cos(np.pi * t / 0.12) ** 2), 1.0)
        tr = np.maximum(0.0, 1.0 - np.abs(t - 0.002) / 0.05)
        f = base * (1.0 - 0.02 * tr)
        with self.assertRaisesRegex(ValueError, "ONE_SIDED_EDGE_TRANSIT_UNBOUNDED_EXTRAPOLATION"):
            vt._normalize_sap_sector(t, f, np.full_like(t, 1e-4), 0.002, 2.0, 0.10)


if __name__ == "__main__":
    unittest.main()
