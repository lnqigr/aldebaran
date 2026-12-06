"""Regression tests for Independent Scientific Audit Group B fixes (#6-#9).

Covers:
- #6: Multi-planet preservation in aldebaran.py (_peak_disposition, _peak_candidate,
      AnalysisResult.extra_candidates, _merge_candidate_records).
- #7: Non-EB RV/CTOI host retention in select_latest_sector_and_targets and
      offline batch TIC+Gaia local cache in get_stellar_and_gaia_params /
      prefetch_sector_stellar_gaia_cache.
- #8: Tier 2 (pleiades.py + antares_packager.py) sync with v0.9.3: >4 sector stitching,
      SPOC bitmask 175, duration-scaled detrend window & 0.35 d BLS cap, raw secondary
      scan fully decoupled from VPS/is_clean, and Stage 3A dur_ratio aligned to [0.35, 1.38].
- #9: Tier 4 (validate_triceratops.py) transit-masked local out-of-transit SAP_FLUX
      detrending on spotted/drifting stars while staying exact on flat curves.
"""
import contextlib
import glob
import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, HERE)

import aldebaran as ald
import antares_packager as pack
import pleiades
import validate_triceratops as tric
import vps_contract
import test_char_pleiades_deep_vet as char_vet
from test_cp_default_all_ranks_journal import DetectorFixture


class TestAuditB6MultiPlanetPreservation(unittest.TestCase):
    def test_multiplanet_second_independent_candidate_preserved_and_plotted(self):
        result, journal, _evidence, td = DetectorFixture().run(dict(review_event_link=lambda *a, **k: None))
        self.assertEqual(result[1], "CANDIDATE")
        self.assertEqual(result[3]["period_days"], 3.0)
        self.assertEqual(len(result.extra_candidates), 1)
        self.assertEqual(result.extra_candidates[0]["period_days"], 1.5)
        self.assertEqual(len(result.all_candidates), 2)
        plots = sorted(glob.glob(os.path.join(td, "candidate_TIC_*.png")))
        self.assertEqual(len(plots), 2)
        self.assertTrue(any("_p2" in os.path.basename(p) for p in plots))
        # Pickle round-trip preserves extra_candidates for ProcessPoolExecutor workers
        restored = pickle.loads(pickle.dumps(result))
        self.assertEqual(len(restored.extra_candidates), 1)
        self.assertEqual(restored.extra_candidates[0]["period_days"], 1.5)

    def test_merge_candidate_records_keeps_distinct_periods_replaces_same_period(self):
        existing = [
            {"tic_id": "1001", "period_days": 3.00, "sde": 9.0},
            {"tic_id": "1001", "period_days": 7.50, "sde": 8.0},
            {"tic_id": "2002", "period_days": 4.20, "sde": 10.0},
        ]
        # Re-run of 3.00 d (within 2%) + brand new 3rd planet at 11.40 d on same TIC 1001
        new_rows = [
            {"tic_id": "1001", "period_days": 3.01, "sde": 9.5},
            {"tic_id": "1001", "period_days": 11.40, "sde": 7.8},
        ]
        merged = ald._merge_candidate_records(existing, new_rows)
        tic1001 = sorted(r["period_days"] for r in merged if r["tic_id"] == "1001")
        self.assertEqual(tic1001, [3.01, 7.50, 11.40])
        self.assertEqual(len([r for r in merged if r["tic_id"] == "2002"]), 1)


class TestAuditB7TargetRetentionAndBatchCache(unittest.TestCase):
    def test_select_targets_retains_rv_and_ctoi_hosts_and_excludes_ebs(self):
        with tempfile.TemporaryDirectory() as td:
            known_catalog_tics = {"1001", "1002", "1003"}  # 1001=TOI, 1002=RV/CTOI, 1003=EB
            known_eb_tics = {"1003"}
            toi_ephemerides = {"1001": [{"toi": "TOI-1001.01", "period": 3.0, "t0": 2000.0, "duration": 0.1}]}
            obs = {"target_name": ["1001", "1002", "1003", "1004"]}  # 1004=novel
            with mock.patch.object(ald, "OUTPUT_DIR", td), \
                 mock.patch.object(ald, "HISTORY_FILE", os.path.join(td, "scanned.txt")), \
                 mock.patch.object(ald, "LOG_FILE", os.path.join(td, "run.log")), \
                 mock.patch.object(ald, "EVENTS_LOG_FILE", os.path.join(td, "events.log")), \
                 mock.patch.object(ald, "PRIORITY_TICS", []), \
                 mock.patch.object(ald, "SEARCH_TOI_COMPANIONS", True), \
                 mock.patch.object(ald, "load_known_catalogs_and_toi_ephemerides",
                                   return_value=(known_catalog_tics, known_eb_tics, toi_ephemerides)), \
                 mock.patch.object(ald.Observations, "query_criteria", return_value=obs):
                sec, queue = ald.select_latest_sector_and_targets([108], limit=100)
            self.assertEqual(sec, 108)
            self.assertEqual(queue, ["1001", "1002", "1004"])
            self.assertNotIn("1003", queue)

    def test_stellar_gaia_local_cache_avoids_network_calls_and_prefetch_batches(self):
        with tempfile.TemporaryDirectory() as td:
            cache_path = os.path.join(td, "sector_stellar_gaia_cache.json")
            tic_tbl = Table({
                "ID": [123456, 654321],
                "rad": [1.15, 0.72],
                "e_rad": [0.06, 0.04],
                "mass": [1.08, 0.70],
                "e_mass": [0.07, 0.05],
                "Teff": [5950.0, 4450.0],
                "GAIA": ["990001", "990002"],
            })
            gaia_df = pd.DataFrame({"source_id": [990001, 990002], "ruwe": [1.03, 1.85]})
            with mock.patch.object(ald.Catalogs, "query_criteria", return_value=tic_tbl) as tic_q, \
                 mock.patch.object(ald, "fetch_csv_with_headers", return_value=gaia_df) as gaia_q:
                targets = ald.prefetch_sector_stellar_gaia_cache(["00123456", "654321"], cache_path, chunk_size=500)
            # Batching: exactly 1 TIC call and 1 Gaia call for 2 stars
            self.assertEqual(tic_q.call_count, 1)
            self.assertEqual(gaia_q.call_count, 1)
            self.assertIn("123456", targets)
            self.assertAlmostEqual(targets["654321"]["ruwe"], 1.85)

            # Lookup from cache must make ZERO network calls
            old_cache = ald.STELLAR_GAIA_CACHE_FILE
            try:
                ald.configure_environment(stellar_gaia_cache_file=cache_path)
                with mock.patch.object(ald.Catalogs, "query_criteria", side_effect=AssertionError("network call!")), \
                     mock.patch.object(ald, "fetch_csv_with_headers", side_effect=AssertionError("network call!")):
                    res = ald.get_stellar_and_gaia_params("00123456")
                self.assertTrue(res["has_params"])
                self.assertAlmostEqual(res["r_star"], 1.15)
                self.assertAlmostEqual(res["m_star"], 1.08)
                self.assertAlmostEqual(res["teff"], 5950.0)
                self.assertAlmostEqual(res["ruwe"], 1.03)
                self.assertIsNone(res["tic_query_error"])
                self.assertIsNone(res["gaia_query_error"])
            finally:
                ald.STELLAR_GAIA_CACHE_FILE = old_cache


class TestAuditB8PleiadesAndAntaresSync(unittest.TestCase):
    def test_pleiades_stitches_more_than_four_sectors_and_uses_bitmask_175(self):
        items = []
        for idx, sec in enumerate(range(1, 8)):  # 7 sectors (> old 4-sector cap)
            t_s, f_s = char_vet.synth_sector(11 + idx, 2000.0 + idx * 14.0)
            lc = char_vet.FakeLC(t_s, f_s)
            # Mark half of cadences with bit 2048 (outside bitmask 175 -> must be KEPT)
            # and 2 cadences with bit 1 (inside bitmask 175 -> must be REJECTED)
            lc.quality = np.zeros(t_s.size, dtype=int)
            lc.quality[::2] = 2048
            lc.quality[0] = 1
            lc.quality[-1] = 1
            items.append(char_vet.FakeItem(sec, lc))
        res, written, _ = char_vet.run_vet(char_vet.FakeSearch(items), char_vet.candidate())
        self.assertTrue(written)
        self.assertEqual(res["sectors_stitched"], "1,2,3,4,5,6,7")
        # Keeping bit-2048 cadences across all 7 sectors boosts stitched SNR well above 4-sector/qual==0 (~80-95)
        self.assertGreater(res["stitched_primary_snr"], 120.0)
        self.assertTrue(res["disposition"].startswith("TIER-2 HEURISTIC SCREEN PASS"))

    def test_pleiades_supports_long_duration_0p30d_without_0p25d_cap(self):
        period = 8.0
        t0 = 2002.0
        dur_d = 0.30  # 7.2 hours (> old 0.25 d cap)
        rng = np.random.default_rng(77)
        items = []
        for idx, sec in enumerate((10, 11)):
            t = 2000.0 + idx * 27.0 + np.arange(0.0, 26.0, char_vet.CADENCE_D)
            f = 1.0 + rng.normal(0.0, 250e-6, t.size)
            ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
            f[np.abs(ph) < 0.5 * dur_d] -= 2500e-6
            items.append(char_vet.FakeItem(sec, char_vet.FakeLC(t, f * 1000.0)))
        cand = char_vet.candidate(period_days=period, t0_btjd=t0, duration_hours=7.2,
                                  depth_ppm=2500.0, r_star_sun=1.8, m_star_sun=1.2)
        res, _, _ = char_vet.run_vet(char_vet.FakeSearch(items), cand)
        # Fitted duration must clear the old 0.25 d (6.0 h) ceiling and stay near 7.2 h
        self.assertGreater(res["fitted_duration_hours"], 6.6)
        self.assertLess(res["fitted_duration_hours"], 8.0)

    def test_pleiades_raw_secondary_never_overrides_cp_or_vps(self):
        # Raw scan returns a strong false EB alarm (9.5 sigma at phase 0.50), while Cp returns clean (1.1 sigma)
        with mock.patch.object(pleiades, "scan_full_orbit_secondary_eclipse",
                               return_value=(True, 9.5, 850.0, 0.50, 3.8)), \
             mock.patch.object(pleiades, "cp_secondary_scan",
                               return_value=lambda *a, **k: (False, 1.1, 45.0, 0.22, 3.8)):
            res, _, _ = char_vet.run_vet(char_vet.two_sectors(), char_vet.candidate())
        self.assertFalse(res["sec_cp_is_eb"])
        self.assertFalse(res["sec_penalty_applied"])
        self.assertAlmostEqual(res["vps_score"], 0.2, delta=0.05)
        self.assertTrue(res["disposition"].startswith("TIER-2 HEURISTIC SCREEN PASS"))
        # Raw diagnostics are still persisted for auditability
        self.assertTrue(res["sec_raw_rule_is_eb"])
        self.assertAlmostEqual(res["sec_raw_snr_sigma"], 9.5, places=2)

    def test_antares_stage_3a_dur_ratio_aligned_to_0p35_1p38(self):
        with tempfile.TemporaryDirectory() as td:
            t1_csv = os.path.join(td, "t1.csv")
            t2_csv = os.path.join(td, "t2.csv")
            pd.DataFrame([
                {"tic_id": "101", "period_days": 4.0, "t0_btjd": 100.0, "depth_ppm": 1000.0, "duration_hours": 1.2},
                {"tic_id": "102", "period_days": 4.0, "t0_btjd": 100.0, "depth_ppm": 1000.0, "duration_hours": 0.8},
                {"tic_id": "103", "period_days": 4.0, "t0_btjd": 100.0, "depth_ppm": 1000.0, "duration_hours": 3.4},
            ]).to_csv(t1_csv, index=False)

            def make_row(tic_id, dur_ratio):
                ledger = vps_contract.compute_vps_ledger(
                    b_fit=0.2, sec_center_phi=0.5, sec_snr=0.5, is_sec_eb=False,
                    is_tess_eb=False, is_gaia_nss=False, neb_capable_stars=0,
                    contamination_ratio=0.0, dur_ratio_kepler=dur_ratio, ruwe=1.0,
                    stitched_primary_snr=12.0,
                )
                return {
                    "tic_id": tic_id, "operational_status": "SUCCESS", "fit_status": "CONVERGED",
                    "disposition": "TIER-2 HEURISTIC SCREEN PASS (candidate; no calibrated FP-risk estimate)",
                    "vps_version": "vps_v1", "vps_producer": "pleiades",
                    "vps_score": ledger["final_score"], "fp_risk_percent": ledger["final_score"],
                    "vps_unclipped_total": ledger["unclipped_total"], "vps_ledger_json": json.dumps(ledger),
                    "sec_eclipse_zone": ledger["secondary_metadata"]["zone"],
                    "sec_snr_threshold": ledger["secondary_metadata"]["threshold"],
                    "sec_penalty_applied": ledger["secondary_metadata"]["penalty_applied"],
                    "vps_clean_criterion": ledger["clean_criterion"],
                    "dur_to_kepler_max": dur_ratio, "flux_contam_percent": 0.0,
                    "neb_capable_neighbors": 0, "is_known_tess_eb": False, "is_gaia_nss": False,
                    "gaia_nss_type": "", "gaia_nss_period": np.nan, "refined_period_days": 4.0,
                    "fitted_rp_earth": 2.0, "sectors_stitched": "1,2",
                }

            # 101: dur_ratio=0.40 (in [0.35, 1.38] -> PASS, previously dropped by 0.55)
            # 102: dur_ratio=0.30 (< 0.35 -> REJECT)
            # 103: dur_ratio=1.37 (in [0.35, 1.38] -> PASS, previously dropped by 1.35)
            pd.DataFrame([make_row("101", 0.40), make_row("102", 0.30), make_row("103", 1.37)]).to_csv(t2_csv, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                survivors, rejected = pack.run_stage_3a_filter(t1_csv, t2_csv)
            self.assertEqual(sorted(survivors["tic_id"]), ["101", "103"])
            self.assertEqual(list(rejected["tic_id"]), ["102"])


class TestAuditB9TriceratopsSapDetrending(unittest.TestCase):
    def test_sap_local_detrending_removes_rotation_and_preserves_depth(self):
        rng = np.random.default_rng(42)
        t1 = 2000.0 + np.arange(0.0, 12.5, 2.0 / 1440.0)
        t2 = 2013.8 + np.arange(0.0, 12.5, 2.0 / 1440.0)  # 1.3 d downlink gap
        times = np.concatenate([t1, t2])
        period, t0, dur_days, depth = 4.1, 2001.5, 0.12, 0.0015
        # Strong 2.5% stellar rotation + 0.8% orbital ramp + 200 ppm white noise
        rot = 1.0 + 0.025 * np.sin(2.0 * np.pi * (times - 2000.0) / 3.2)
        ramp = np.where(times < 2013.0, 1.0 + 0.008 * (times - 2000.0) / 12.5,
                        1.0 - 0.008 * (times - 2013.8) / 12.5)
        raw_baseline = 50000.0
        dt = ((times - t0 + 0.5 * period) % period) - 0.5 * period
        in_tr = np.abs(dt) <= 0.5 * dur_days
        transit = np.where(in_tr, 1.0 - depth, 1.0)
        flux = raw_baseline * rot * ramp * transit * (1.0 + rng.normal(0.0, 200e-6, times.size))
        errors = np.full_like(flux, raw_baseline * 200e-6)

        # Compare naive scalar normalization vs new local OOT detrending
        oot = (np.abs(dt) > 0.6 * dur_days) & (np.abs(dt) <= 2.0 * dur_days)
        naive_norm = flux / np.median(flux[oot])
        naive_oot_std = float(np.std(naive_norm[oot]))

        f_det, e_det, base = tric._normalize_sap_sector(times, flux, errors, t0, period, dur_days)
        det_oot_std = float(np.std(f_det[oot]))
        rec_depth = float(1.0 - np.median(f_det[in_tr]))

        self.assertGreater(base, 0.0)
        # Scatter around transits must shrink by > 10x
        self.assertLess(det_oot_std, naive_oot_std / 10.0)
        self.assertLess(det_oot_std, 0.001)
        # Transit depth preserved accurately (within 15% of 1500 ppm)
        self.assertAlmostEqual(rec_depth, depth, delta=0.15 * depth)
        # Scaled error stays ~200 ppm
        self.assertAlmostEqual(float(np.median(e_det)), 200e-6, delta=50e-6)


if __name__ == "__main__":
    unittest.main()
