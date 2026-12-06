"""Offline unit and production-path integration tests for V93-P2a (aldebaran_core and multi-sector joint search)."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import aldebaran as ald
from aldebaran_core import multisector as v93_ms, preprocess as v93_pre, search as v93_search
from m_harness import fixtures, routing, runner
import run_identity as ri


def _make_two_orbit_times(sector_index=0, cadence_days=2.0 / 1440.0):
    t0 = 1325.3 + 27.4 * sector_index
    seg1 = np.arange(t0, t0 + 13.1, cadence_days)
    seg2 = np.arange(t0 + 13.7, t0 + 26.8, cadence_days)
    return np.concatenate([seg1, seg2])


def _inject_box(t, f, period, t0, duration, depth):
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    f_out = np.array(f, dtype=float, copy=True)
    f_out[np.abs(ph) <= 0.5 * duration] -= depth
    return f_out


class RunIdentitySubpackageTests(unittest.TestCase):
    def test_discover_local_code_dependencies_finds_all_aldebaran_core_modules(self):
        repo_root = Path(ald.__file__).resolve().parent
        deps = ri.discover_local_code_dependencies(repo_root, ["aldebaran.py"])
        rel = {Path(p).resolve().relative_to(repo_root).as_posix() for p in deps}
        for expected in (
            "aldebaran.py",
            "aldebaran_core/__init__.py",
            "aldebaran_core/preprocess.py",
            "aldebaran_core/search.py",
            "aldebaran_core/multisector.py",
        ):
            self.assertIn(expected, rel)

    def test_code_sha256_changes_when_subpackage_file_changes_and_handles_relative_imports(self):
        with tempfile.TemporaryDirectory(prefix="p2a-ri-") as tmp:
            root = Path(tmp)
            pkg = root / "aldebaran_core"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("from . import helper\n", encoding="utf-8")
            (pkg / "helper.py").write_text("import top_extra\nX = 1\n", encoding="utf-8")
            (root / "top_extra.py").write_text("Y = 2\n", encoding="utf-8")
            (root / "main_entry.py").write_text("from aldebaran_core.helper import X\n", encoding="utf-8")

            deps = ri.discover_local_code_dependencies(root, ["main_entry.py"])
            rel = {Path(p).resolve().relative_to(root).as_posix() for p in deps}
            self.assertEqual(
                rel,
                {"main_entry.py", "top_extra.py", "aldebaran_core/__init__.py", "aldebaran_core/helper.py"},
            )
            hashes_before = ri.compute_code_sha256(deps, base_dir=root)
            (pkg / "helper.py").write_text("import top_extra\nX = 99\n", encoding="utf-8")
            hashes_after = ri.compute_code_sha256(deps, base_dir=root)
            self.assertNotEqual(hashes_before["aldebaran_core/helper.py"], hashes_after["aldebaran_core/helper.py"])


class PreprocessAndBiweightTests(unittest.TestCase):
    def test_quality_175_reaches_the_fits_reader_on_the_production_path(self):
        from astropy.io import fits

        saved_switches = ald.RC2_SWITCHES
        try:
            ald.RC2_SWITCHES = frozenset({'V93_PREPROCESS'})
            with tempfile.TemporaryDirectory(prefix='p2a-quality-reader-') as tmp:
                root = Path(tmp) / 'inputs'
                host = fixtures.synthetic_host(root, 940002, 40, archival_sectors=(), seed=930203)
                path = root / host['source_fits']
                with fits.open(path, mode='update', memmap=False) as hdul:
                    hdul[1].data['QUALITY'][300:320] = 16  # kept by 175, rejected by current Lightkurve defaults
                    flagged_times = np.array(hdul[1].data['TIME'][300:320], copy=True)
                host['source_sha256'] = ri.sha256_file(path)
                host['lightcurves'][0]['sha256'] = host['source_sha256']
                out = Path(tmp) / 'detector'
                record = routing.run_case(ald, runner._case_from_host(host, 'reader_175'), root, out, 'p2a_reader_175')
                self.assertIsNotNone(record['search']['times_file'])
                used = np.load(out / record['search']['times_file'])
                self.assertGreater(np.intersect1d(used, flagged_times).size, 0,
                                   'The reader discarded cadences which the approved QUALITY=175 mask keeps')
        finally:
            ald.RC2_SWITCHES = saved_switches

    def test_quality_default_bitmask_175_vs_strict_zero(self):
        # Bits in 175 (1,2,4,8,32,128) must be rejected; bit 256 or 512 outside 175 is kept under V93_PREPROCESS.
        qual = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512], dtype=int)
        v92_mask = v93_pre.quality_valid(qual, v93_preprocess=False)
        v93_mask = v93_pre.quality_valid(qual, v93_preprocess=True)
        self.assertEqual(v92_mask.tolist(), [True, False, False, False, False, False, False, False, False, False, False])
        self.assertEqual(v93_mask.tolist(), [True, False, False, False, False, True, False, True, False, True, True])

    def test_gap_trim_ignores_006d_non_orbital_gap_and_trims_050d_orbital_gap(self):
        dt_cad = 2.0 / 1440.0
        s1 = np.arange(0.0, 5.0, dt_cad)
        s2 = np.arange(5.06, 13.0, dt_cad)     # 0.06 d non-orbital gap (86 min)
        s3 = np.arange(13.56, 26.0, dt_cad)    # 0.50 d orbital gap
        t = np.concatenate([s1, s2, s3])

        # Transit right after the 0.06 d gap at t = 5.10 d, and artifact near the 0.50 d gap at t = 13.60 d
        near_small_gap = (t >= 5.06) & (t <= 5.15)
        near_orbit_gap = (t >= 13.56) & (t <= 13.65)

        keep_v92 = v93_pre.gap_trim_mask(t, edge_trim_days=0.10, gap_days=0.04)
        keep_v93 = v93_pre.gap_trim_mask(t, edge_trim_days=0.10, gap_days=v93_pre.ORBIT_GAP_DAYS)

        self.assertEqual(int(np.sum(keep_v92 & near_small_gap)), 0, "v9.2 trims transits near a 0.06 d gap")
        self.assertGreater(int(np.sum(keep_v93 & near_small_gap)), 50, "V93_PREPROCESS keeps transits near a 0.06 d gap")
        self.assertEqual(int(np.sum(keep_v93 & near_orbit_gap)), 0, "V93_PREPROCESS still trims +-0.10 d around a 0.50 d gap")

    def test_active_rotating_star_with_flare_preserves_rotation_and_clips_only_flare_on_residuals(self):
        rng = np.random.default_rng(20261120)
        t = _make_two_orbit_times(0)
        # Active rotating star with asymmetric active-region crests > 5 * MAD + upward flare + downward transits
        phase_rot = 2.0 * np.pi * t / 5.5
        rot = 0.0020 * np.sin(phase_rot) + 0.0120 * np.maximum(0.0, np.cos(phase_rot)) ** 4
        noise = rng.normal(0.0, 4.0e-4, len(t))
        f = 1.0 + rot + noise
        f = _inject_box(t, f, period=3.5, t0=1326.5, duration=0.12, depth=0.0020)
        in_transit = np.abs(((t - 1326.5 + 1.75) % 3.5) - 1.75) <= 0.06
        flare_idx = np.arange(1500, 1512)
        f[flare_idx] += 0.035  # sharp +35,000 ppm flare
        ferr = np.full_like(f, 4.0e-4)

        # Old pre-detrend raw +3 sigma clip chops off the rotation crests (> 200 non-flare points lost!)
        t_old, f_old, _ = ald.clip_upper_outliers(t, f, ferr)
        crest_lost_old = len(t) - len(t_old) - len(flare_idx)
        self.assertGreater(crest_lost_old, 200, "Raw pre-detrend +3*MAD clip must chop rotation crests on >5*MAD rotator")

        # V93_PREPROCESS + V93_BIWEIGHT detrends first with wotan biweight and clips flares only on residuals
        trend = v93_pre.biweight_trend(t, f, window_days=0.5)
        keep_v93 = v93_pre.flare_keep(f / trend)
        self.assertFalse(np.any(keep_v93[flare_idx]), "All flare points must be clipped on residuals")
        self.assertTrue(np.all(keep_v93[in_transit]), "No negative in-transit cadence may be clipped by flare_keep")
        non_flare_kept_frac = float(np.mean(keep_v93[np.setdiff1d(np.arange(len(t)), flare_idx)]))
        self.assertGreater(non_flare_kept_frac, 0.995, "Rotation crests must stay intact (>99.5% kept)")

    def test_long_duration_transit_024d_recovered_by_biweight_and_search_grid_vs_sg601_loss(self):
        rng = np.random.default_rng(930201)
        t = _make_two_orbit_times(0)
        period, t0, dur, depth = 6.25, 1327.2, 0.24, 0.0016  # 1600 ppm, T14 = 0.24 d (> 0.18 d old cap)
        f = 1.0 + 0.0015 * np.sin(2.0 * np.pi * t / 5.0) + rng.normal(0.0, 2.5e-4, len(t))
        f = _inject_box(t, f, period=period, t0=t0, duration=dur, depth=depth)
        dy = np.full_like(f, 2.5e-4)
        ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
        in_tr = np.abs(ph) <= 0.45 * dur
        out_tr = np.abs(ph) > 0.65 * dur

        # Old v9.2 SG-601 unmasked attenuates ~50% of a T14 = 0.24 d transit
        tr_sg = ald.piecewise_savgol_detrend(t, f, mask=None, max_win=601)
        flat_sg = f / tr_sg
        depth_sg_ppm = float((np.median(flat_sg[out_tr]) - np.mean(flat_sg[in_tr])) * 1e6)
        self.assertLess(depth_sg_ppm, 0.60 * depth * 1e6, "Unmasked SG-601 attenuates ~50% of T14=0.24d depth")

        # V93_BIWEIGHT (W >= 3 * T14 -> 1.0 d) + V93_SEARCH_GRID (up to 0.35 d)
        w = v93_pre.window_for_duration(dur)
        self.assertGreaterEqual(w, 3.0 * dur)
        tr_bw = v93_pre.biweight_trend(t, f, window_days=w)
        self.assertEqual(int(np.sum(~np.isfinite(tr_bw))), 0)
        flat_bw = f / tr_bw
        periods, _ = v93_search.log_period_grid(1.0, 12.0, float(t[-1] - t[0]))
        durs = v93_search.duration_grid(12.0, 1.25, 1.0, window_days=max(v93_pre.BIWEIGHT_BANK_DAYS))
        self.assertGreater(float(np.max(durs)), 0.24)
        res = v93_search.bls_capped(t, flat_bw, dy, periods, durs, 1.25, 1.0)
        sde, _ = v93_search.scale_invariant_sde(res.power, res.duration, periods)
        best_idx = int(np.argmax(sde))
        self.assertAlmostEqual(float(res.period[best_idx]), period, delta=0.02)
        self.assertGreater(float(res.duration[best_idx]), 0.20)

        # Refined trend (Site 2) with transit mask recovers full depth
        tr_ref = v93_pre.biweight_trend(t, f, window_days=w, mask=np.abs(ph) < 0.6 * dur)
        flat_ref = f / tr_ref
        depth_bw_ppm = float((np.median(flat_ref[out_tr]) - np.mean(flat_ref[in_tr])) * 1e6)
        self.assertGreater(depth_bw_ppm, 0.88 * depth * 1e6)
        self.assertGreater(depth_bw_ppm, 1.45 * depth_sg_ppm)

    def test_sci65_short_segment_and_multi_window_bank_zero_nan(self):
        t = np.concatenate([np.linspace(0.0, 0.30, 40), np.linspace(1.0, 5.0, 600)])
        f = 1.0 + 0.001 * np.sin(t)
        bank_trends = v93_pre.multi_window_biweight_trends(t, f, iterative_mask=True)
        self.assertEqual(sorted(bank_trends.keys()), [0.5, 1.0, 1.5])
        for w, tr in bank_trends.items():
            self.assertEqual(len(tr), len(t))
            self.assertTrue(np.all(np.isfinite(tr)), f"NaN in biweight trend for W={w}")
            self.assertAlmostEqual(float(np.std(tr[:40])), 0.0, places=12, msg="Short segment <0.5d must use constant median")


class SearchAndDiagnosticTests(unittest.TestCase):
    def test_tls_stellar_bounds_include_massive_and_dwarf_stars(self):
        from transitleastsquares.validate import validate_args

        t = np.linspace(0.0, 10.0, 200)
        f = 1.0 + 1e-4 * np.sin(t)
        dy = np.full_like(t, 1e-3)
        for radius, mass in ((1.7, 1.6), (0.25, 0.2), (np.nan, np.nan),
                             (1e-4, 1e-4), (1e6, 1e6)):
            with self.subTest(radius=radius, mass=mass):
                def checked_power(**kwargs):
                    # Use TLS's real validator so its implicit defaults catch the original bug.
                    validate_args(SimpleNamespace(), kwargs)
                    for name, value, lo, hi in (("R_star", radius, 0.01, 10000.0),
                                                ("M_star", mass, 0.01, 1000.0)):
                        expected = np.clip(value, lo, hi) if np.isfinite(value) and value > 0 else 1.0
                        self.assertEqual(kwargs[name], expected)
                        self.assertLessEqual(kwargs[name + "_min"], kwargs[name])
                        self.assertGreaterEqual(kwargs[name + "_max"], kwargs[name])
                    return SimpleNamespace(periods=np.array([2.0, 3.0]), power=np.array([1.0, 2.0]))

                with patch("transitleastsquares.transitleastsquares.power", side_effect=checked_power) as power:
                    periods, sde = v93_search.tls_search(t, f, dy, 1.0, 4.0, radius, mass)
                power.assert_called_once()
                np.testing.assert_array_equal(periods, [2.0, 3.0])
                np.testing.assert_array_equal(sde, [1.0, 2.0])

    def test_orbit_gap_artifact_137d_distinguishes_true_planet_from_gap_edge_artifact(self):
        t = np.concatenate([
            np.arange(0.0, 13.2, 2.0 / 1440.0),
            np.arange(13.8, 27.0, 2.0 / 1440.0),
            np.arange(27.6, 40.8, 2.0 / 1440.0),
        ])
        # Real 13.7 d planet transiting inside the smooth middle of each orbit (t0 = 6.0 d)
        real_planet = v93_search.orbit_gap_artifact(t, period=13.7, t0=6.0, duration=0.15)
        self.assertTrue(real_planet["period_near_orbit"])
        self.assertFalse(real_planet["flag"], "Genuine 13.7 d planet away from orbit gaps must have flag=False")
        self.assertEqual(real_planet["n_epochs_at_gap"], 0)

        # 13.7 d artifact sitting on the orbit gap edges (t0 = 13.78 d -> epochs at 0.08, 13.78, 27.48)
        gap_artifact = v93_search.orbit_gap_artifact(t, period=13.7, t0=13.78, duration=0.15)
        self.assertTrue(gap_artifact["period_near_orbit"])
        self.assertTrue(gap_artifact["flag"], "13.7 d signal on orbit gap edges must have flag=True")
        self.assertGreaterEqual(gap_artifact["n_epochs_at_gap"], 2)

    def test_harmonic_dedup_module_filters_2p_half_p_and_4pct_neighbors(self):
        periods = np.array([2.00, 2.05, 4.01, 1.002, 5.30])
        powers = np.array([15.0, 12.0, 11.0, 10.5, 9.0])
        top = v93_search.select_distinct_peaks(periods, powers, max_peaks=3)
        self.assertEqual([float(periods[i]) for i in top], [2.00, 5.30])

    def test_switch_validation_fails_closed_on_unknown_or_conflicting_switches(self):
        saved_sw = ald.RC2_SWITCHES
        saved_th = ald.V93_MULTISECTOR_SDE_THRESHOLD
        try:
            ald.RC2_SWITCHES = frozenset({"UNKNOWN_V93_FLAG"})
            with self.assertRaises(ValueError):
                ald.rc2_switches()

            ald.RC2_SWITCHES = frozenset({"V93_ENGINE_BLS", "V93_ENGINE_TLS"})
            with self.assertRaises(ValueError):
                ald.rc2_switches()

            ald.V93_MULTISECTOR_SDE_THRESHOLD = None
            ald.RC2_SWITCHES = frozenset({"V93_MULTISECTOR_JOINT"})
            with self.assertRaises(ValueError):
                ald.rc2_switches()

            ald.V93_MULTISECTOR_SDE_THRESHOLD = 6.5
            self.assertIn("V93_MULTISECTOR_JOINT", ald.rc2_switches())
        finally:
            ald.RC2_SWITCHES = saved_sw
            ald.V93_MULTISECTOR_SDE_THRESHOLD = saved_th


class MultiSectorAndPerturbationStabilityTests(unittest.TestCase):
    def test_select_joint_sectors_caps_multi_year_gaps_and_lifts_3_sector_limit(self):
        # 8 sectors in Cycle 1 (1..8) plus 2 sectors 6 years later (85, 86)
        avail = [1, 2, 3, 4, 5, 6, 7, 8, 85, 86]
        chosen = v93_ms.select_joint_sectors(avail, discovery_sector=4, max_sectors=10, max_span_days=400.0)
        self.assertEqual(chosen, [1, 2, 3, 4, 5, 6, 7, 8], "Must take all 8 Cycle 1 sectors (>3 cap) and drop 6-yr gap sectors")

    def test_multisector_joint_recovers_weak_snr4_transit_invisible_in_single_sector(self):
        with tempfile.TemporaryDirectory(prefix="p2a-ms-") as tmp:
            root = Path(tmp) / "hosts"
            out_single = Path(tmp) / "out_single"
            out_joint = Path(tmp) / "out_joint"
            # Build a 5-sector host with a weak transit (depth 520 ppm, sigma 1.5e-3 -> single-sector SNR ~ 4.1 < SDE 6)
            host = fixtures.synthetic_host(
                root, 9300001, 20, archival_sectors=(21, 22, 23, 24),
                seed=93002, sigma=2.0e-3, crowdsap=0.95, n_segments=2,
            )
            truth = dict(period=7.85, t0=1867.2, duration=0.14, depth=5.5e-4)
            from astropy.io import fits
            for lc_row in host["lightcurves"]:
                p = root / lc_row["path"]
                with fits.open(p, memmap=False) as hdul:
                    t = np.asarray(hdul[1].data["TIME"], float)
                    f = np.asarray(hdul[1].data["PDCSAP_FLUX"], float)
                    med = float(np.nanmedian(f))
                    ph = ((t - truth["t0"] + 0.5 * truth["period"]) % truth["period"]) - 0.5 * truth["period"]
                    f[np.abs(ph) <= 0.5 * truth["duration"]] -= truth["depth"] * med
                    hdul[1].data["PDCSAP_FLUX"] = f.astype(np.float32)
                    tmp_p = p.with_name(p.name + ".partial")
                    hdul.writeto(tmp_p, overwrite=True)
                tmp_p.replace(p)
                lc_row["sha256"] = fixtures.sha256_file(p)
                if int(lc_row["sector"]) == int(host["sector"]):
                    host["source_sha256"] = lc_row["sha256"]
            # Inject matching signal in discovery TPF aperture so Filter 6 passes
            tpf_p = root / host["tpf_fits"]
            with fits.open(tpf_p, memmap=False) as hdul:
                t = np.asarray(hdul[1].data["TIME"], float)
                fl = np.asarray(hdul[1].data["FLUX"], float)
                ap = np.asarray(hdul[2].data, int) > 0
                ph = ((t - truth["t0"] + 0.5 * truth["period"]) % truth["period"]) - 0.5 * truth["period"]
                in_tr = np.abs(ph) <= 0.5 * truth["duration"]
                fl[np.ix_(in_tr, ap[:, 0] if ap.ndim == 1 else np.ones(fl.shape[1], bool))] *= (1.0 - truth["depth"])
                hdul[1].data["FLUX"] = fl.astype(np.float32)
                tmp_t = tpf_p.with_name(tpf_p.name + ".partial")
                hdul.writeto(tmp_t, overwrite=True)
            tmp_t.replace(tpf_p)
            host["tpf_sha256"] = fixtures.sha256_file(tpf_p)

            case = dict(
                tic_id=host["tic_id"], case_id="ms_weak_test", sector=host["sector"],
                source_fits=host["source_fits"], source_sha256=host["source_sha256"],
                tpf_fits=host["tpf_fits"], tpf_sha256=host["tpf_sha256"],
                stellar=host["stellar"], known_transits=[], lightcurves=host["lightcurves"],
            )
            saved_sw, saved_th = ald.RC2_SWITCHES, ald.V93_MULTISECTOR_SDE_THRESHOLD
            try:
                # 1. Single-sector search: SNR ~ 4.1 in discovery sector alone -> SDE < 6.0 (not recovered)
                ald.RC2_SWITCHES = frozenset({"A2", "ARCHIVAL_COVERAGE", "V_SHAPE_FLAG", "DEPTH_UPPER"})
                rec_single = routing.run_case(ald, case, root, out_single, run_id="p2a_single")
                self.assertNotEqual(rec_single["status"], "CANDIDATE")
                self.assertTrue(
                    all(abs(p["period_days"] - truth["period"]) > 0.2 for p in rec_single["search"]["top_peaks"]),
                    "Weak SNR~4 signal must be invisible in 1 sector alone",
                )

                # 2. Multi-Sector Joint search across 5 stitched sectors -> SDE > 7.5 and CANDIDATE!
                ald.V93_MULTISECTOR_SDE_THRESHOLD = 6.5
                ald.RC2_SWITCHES = frozenset({
                    "A2", "ARCHIVAL_COVERAGE", "V_SHAPE_FLAG", "DEPTH_UPPER",
                    "V93_PREPROCESS", "V93_BIWEIGHT", "V93_SEARCH_GRID", "V93_SCALE_SDE",
                    "V93_ENGINE_BLS", "V93_MULTISECTOR_JOINT",
                })
                rec_joint = routing.run_case(ald, case, root, out_joint, run_id="p2a_joint")
                self.assertEqual(rec_joint["status"], "CANDIDATE", rec_joint["message"])
                self.assertGreater(rec_joint["candidate"]["sde"], 7.0)
                self.assertAlmostEqual(rec_joint["candidate"]["discovery_period_days"], truth["period"], delta=0.01)
                self.assertTrue(routing.verify_routing(rec_joint, case)["passed"])
            finally:
                ald.RC2_SWITCHES = saved_sw
                ald.V93_MULTISECTOR_SDE_THRESHOLD = saved_th

    def test_1e12_flux_perturbation_stability_across_preprocess_c1_c2_and_multisector(self):
        rng = np.random.default_rng(20261146)
        t = np.concatenate([_make_two_orbit_times(0), _make_two_orbit_times(1)])
        f0 = 1.0 + 0.001 * np.sin(2.0 * np.pi * t / 4.0) + rng.normal(0.0, 3.0e-4, len(t))
        f0 = _inject_box(t, f0, period=4.75, t0=1326.8, duration=0.14, depth=0.0018)
        dy = np.full_like(f0, 3.0e-4)
        f1 = f0 * (1.0 + 1e-12)

        # Preprocess + biweight stability
        tr0 = v93_pre.biweight_trend(t, f0, 1.0)
        tr1 = v93_pre.biweight_trend(t, f1, 1.0)
        k0 = v93_pre.flare_keep(f0 / tr0)
        k1 = v93_pre.flare_keep(f1 / tr1)
        self.assertTrue(np.array_equal(k0, k1))
        flat0, flat1 = (f0 / tr0)[k0], (f1 / tr1)[k1]
        t_k, dy_k = t[k0], dy[k0]

        # C1 (BLS + scale_invariant_sde) stability on 2-sector stitched curve
        periods, _ = v93_search.log_period_grid(1.5, 10.0, float(t_k[-1] - t_k[0]))
        durs = v93_search.duration_grid(10.0, 1.0, 1.0, window_days=1.5)
        r0 = v93_search.bls_capped(t_k, flat0, dy_k, periods, durs, 1.0, 1.0)
        r1 = v93_search.bls_capped(t_k, flat1, dy_k, periods, durs, 1.0, 1.0)
        sde0, _ = v93_search.scale_invariant_sde(r0.power, r0.duration, periods)
        sde1, _ = v93_search.scale_invariant_sde(r1.power, r1.duration, periods)
        i0, i1 = int(np.argmax(sde0)), int(np.argmax(sde1))
        self.assertEqual(i0, i1)
        self.assertEqual(float(r0.period[i0]), float(r1.period[i1]))
        self.assertEqual(float(r0.duration[i0]), float(r1.duration[i1]))
        self.assertAlmostEqual(float(sde0[i0]), float(sde1[i1]), places=9)

        # C2 (CPU TLS) stability on 1-sector subset
        s1_m = t_k < 1353.0
        p_tls0, sde_tls0 = v93_search.tls_search(t_k[s1_m], flat0[s1_m], dy_k[s1_m], 2.0, 8.0, 1.0, 1.0, threads=1)
        p_tls1, sde_tls1 = v93_search.tls_search(t_k[s1_m], flat1[s1_m], dy_k[s1_m], 2.0, 8.0, 1.0, 1.0, threads=1)
        j0, j1 = int(np.argmax(sde_tls0)), int(np.argmax(sde_tls1))
        self.assertEqual(j0, j1)
        self.assertEqual(float(p_tls0[j0]), float(p_tls1[j1]))
        self.assertAlmostEqual(float(sde_tls0[j0]), float(sde_tls1[j1]), places=7)


if __name__ == "__main__":
    unittest.main()
