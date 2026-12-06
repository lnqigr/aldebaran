"""Unit tests for tools/run_pilot_sector.py and cluster PBS scripts (V93-PILOT-01 & Q61 N_inv)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_pilot_sector as pilot


class TestV93PilotRunner(unittest.TestCase):
    def test_sector_108_strictly_refused(self):
        with self.assertRaisesRegex(ValueError, "ACTIVE HOLD"):
            pilot.validate_pilot_sector(108)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "ACTIVE HOLD"):
                pilot.run_pilot(108, output_dir=td, exclusion_path=Path(td) / "excl.json", dry_run_plan=True)

    def test_exclusion_recorded_before_any_network_and_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            excl_p = Path(td) / "pilot_sector_exclusions.json"
            out_p = Path(td) / "out"
            plan = pilot.run_pilot(93, mode="smoke", workers=8, output_dir=out_p,
                                   exclusion_path=excl_p, dry_run_plan=True)
            self.assertEqual(plan["sector"], 93)
            self.assertEqual(plan["max_targets"], 1000)
            self.assertTrue(plan["v93_profile"])
            self.assertTrue(excl_p.is_file())
            data = json.loads(excl_p.read_text(encoding="utf-8"))
            self.assertEqual([e["sector"] for e in data["excluded_sectors"]], [93])
            # Second call is idempotent (no duplicate sector entries)
            pilot.record_pilot_sector_exclusion(93, exclusion_path=excl_p)
            data2 = json.loads(excl_p.read_text(encoding="utf-8"))
            self.assertEqual(len(data2["excluded_sectors"]), 1)

    def test_build_pilot_env_sets_v93_profile_and_cache(self):
        env = pilot.build_pilot_env(93, mode="full", workers=12, stellar_gaia_cache="/tmp/cache.json")
        self.assertEqual(env["ALDEBARAN_V93_PROFILE"], "1")
        self.assertEqual(env["ALDEBARAN_MAX_TARGETS"], "15000")
        self.assertEqual(env["ALDEBARAN_WORKERS"], "12")
        self.assertEqual(env["ALDEBARAN_STELLAR_GAIA_CACHE"], "/tmp/cache.json")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_summarize_pilot_outputs_counts_candidates_reviews_and_hours(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td)
            pd.DataFrame([
                {"tic_id": "1001", "period_days": 3.2},
                {"tic_id": "1001", "period_days": 7.5},  # multi-planet host
                {"tic_id": "1002", "period_days": 4.1},
            ]).to_csv(out_p / "candidates_report.csv", index=False)
            vet_lines = [
                {"tic_id": "1001", "final_status": "CANDIDATE"},
                {"tic_id": "1002", "final_status": "CANDIDATE"},
                {"tic_id": "1003", "final_status": "REVIEW_VETTING_HOLD"},
                {"tic_id": "1004", "final_status": "REVIEW_NEB_SUSPECT"},
                {"tic_id": "1005", "final_status": "REJECT_LOW_SDE"},
                {"tic_id": "1006", "final_status": "ERROR"},
            ]
            (out_p / "experimental_v2_vetting.jsonl").write_text(
                "\n".join(json.dumps(x) for x in vet_lines) + "\n", encoding="utf-8"
            )
            summary = pilot.summarize_pilot_outputs(out_p, sector=93, mode="smoke")
            self.assertEqual(summary["n_hosts_processed"], 6)
            self.assertEqual(summary["n_candidate_rows"], 3)
            self.assertEqual(summary["n_unique_candidate_tics"], 2)
            self.assertEqual(summary["n_review_hosts"], 2)
            self.assertEqual(summary["n_error_hosts"], 1)
            self.assertEqual(summary["review_subclasses"], {"REVIEW_NEB_SUSPECT": 1, "REVIEW_VETTING_HOLD": 1})
            self.assertEqual(summary["estimated_human_review_hours"]["n_cards"], 5)
            self.assertTrue((out_p / "pilot_summary.json").is_file())

    def test_pbs_scripts_are_lf_and_valid_bash_syntax(self):
        for rel in ("cluster/run_v93_pilot01.pbs", "cluster/run_q61_n_inv.pbs"):
            p = REPO_ROOT / rel
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{rel} must use LF line endings")
            if os.name == "posix":
                proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"bash -n failed on {rel}: {proc.stderr}")

    def test_q61_n_inv_cohort_runner_transform_only(self):
        import numpy as np
        from astropy.io import fits
        from m_harness import nulls_n_inv as ninv
        import run_q61_n_inv_cohort as q61_runner

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            out = Path(td) / "out"
            root.mkdir()
            n = 100
            t = 2000.0 + np.arange(n) * (2.0 / 1440.0)
            cad = np.arange(500, 500 + n, dtype=np.int64)
            qual = np.zeros(n, dtype=np.int32)
            pdc = np.full(n, 10000.0, dtype=np.float32) + np.random.default_rng(3).normal(0, 1.5, n).astype(np.float32)
            err = np.full(n, 1.5, dtype=np.float32)
            lc_p = root / "lc.fits"
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([
                fits.Column(name="TIME", format="D", array=t),
                fits.Column(name="CADENCENO", format="J", array=cad),
                fits.Column(name="QUALITY", format="J", array=qual),
                fits.Column(name="PDCSAP_FLUX", format="E", array=pdc),
                fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=err),
            ])]).writeto(lc_p, checksum=True)
            tp_p = root / "tp.fits"
            cube = np.full((n, 3, 3), 1000.0, dtype=np.float32) + np.random.default_rng(4).normal(0, 0.5, (n, 3, 3)).astype(np.float32)
            cube_err = np.full((n, 3, 3), 0.5, dtype=np.float32)
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([
                fits.Column(name="TIME", format="D", array=t),
                fits.Column(name="CADENCENO", format="J", array=cad),
                fits.Column(name="QUALITY", format="J", array=qual),
                fits.Column(name="FLUX", format="9E", dim="(3,3)", array=cube),
                fits.Column(name="FLUX_ERR", format="9E", dim="(3,3)", array=cube_err),
            ])]).writeto(tp_p, checksum=True)
            sha = ninv.sha256_file(lc_p)
            tp_sha = ninv.sha256_file(tp_p)
            man_p = root / "manifest.json"
            man_p.write_text(json.dumps({
                "cohorts": {"M4": [{
                    "tic_id": "777001", "sector": 50,
                    "source_fits": "lc.fits", "source_sha256": sha,
                    "tpf_fits": "tp.fits", "tpf_sha256": tp_sha,
                    "lightcurves": [{"sector": 50, "path": "lc.fits", "sha256": sha}],
                    "stellar": {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "ruwe": 1.0},
                }]}
            }), encoding="utf-8")
            summary = q61_runner.run_q61_n_inv(man_p, root, out, dry_run_transform_only=True)
            self.assertEqual(summary["n_total"], 1)
            self.assertEqual(summary["invariants_failed"], 0)
            self.assertEqual(summary["status_counts"], {"TRANSFORM_OK": 1})
            self.assertTrue((out / "q61_n_inv_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
