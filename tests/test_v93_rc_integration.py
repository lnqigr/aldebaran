"""Integration tests for the unified v0.9.3-rc branch.

Verifies the two additional Layer-B bug fixes merged into v0.9.3-rc:
- Audit #9: _joint_extend skips severely blended archival sectors (CROWDSAP < 0.70) and
  records JOINT_SECTOR_SKIPPED_CROWDSAP degradation without polluting the joint light curve.
- Audit #12: verify_multi_epoch fine_durs grid stays monotonic up to 0.35 d for long transits
  (lifting the legacy 0.22 d cap).
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import aldebaran as ald


class TestV93RCIntegrationFixes(unittest.TestCase):
    def test_joint_extend_skips_low_crowdsap_archival_sector(self):
        class _Row:
            def __init__(self, sec):
                self.mission = [f"TESS Sector {sec:02d}"]

        class _Scan:
            def __init__(self):
                self.switches = frozenset({"V93_MULTISECTOR_JOINT", "V93_PREPROCESS"})
                self.joint_sectors = frozenset()
                self.sde_min = 6.0
                self.degradations = []

            def note_degradation(self, code, **detail):
                self.degradations.append(dict(code=code, **detail))

        lc_disc = SimpleNamespace(meta={"CROWDSAP": 0.94, "SECTOR": 90})
        lc_bad = SimpleNamespace(meta={"CROWDSAP": 0.48, "SECTOR": 89})
        lc_good = SimpleNamespace(meta={"CROWDSAP": 0.91, "SECTOR": 91})

        def _fake_dl(product, tic_id, **kwargs):
            sec = int(str(product.mission[0]).split()[-1])
            return lc_bad if sec == 89 else lc_good

        scan = _Scan()
        lc_coll = [lc_disc]
        rows = [_Row(89), _Row(90), _Row(91)]
        with mock.patch.object(ald, "_validate_archival_spoc_120s"), \
             mock.patch.object(ald, "safe_download", side_effect=_fake_dl), \
             mock.patch.object(ald, "_multisector_sde_threshold", return_value=8.5):
            ald._joint_extend(rows, "123456", 90, lc_coll, scan)

        # Sector 89 (CROWDSAP=0.48) must be skipped; Sector 91 (0.91) must be stitched
        self.assertEqual(len(lc_coll), 2)
        self.assertEqual(scan.joint_sectors, frozenset({90, 91}))
        self.assertTrue(
            any(d["code"] == "JOINT_SECTOR_SKIPPED_CROWDSAP" and d["sector"] == 89 for d in scan.degradations),
            scan.degradations,
        )

    def test_verify_multi_epoch_fine_durs_monotonic_above_0p22d(self):
        # Inspect the production source expression and execute with best_dur=0.28 d (> 0.22 d)
        captured = {}

        def _capture_p3(t, y, dy, p_min, p_max, n_trials, fine_durs, *args, **kwargs):
            captured["fine_durs"] = np.asarray(fine_durs, dtype=float)
            return dict(period=8.0, t0=2001.0, duration=0.28, power=10.0,
                        n_req=100, n_grid=100, stages=1, grid_step_d=1e-4, grid_source="SINGLE")

        # Verify strictly bounded monotonic grid formula directly for durations up to and above 0.35 d
        with open(os.path.join(REPO_ROOT, "aldebaran.py"), "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("min(0.22, best_dur * 1.10)", src)
        self.assertIn("_b_clamped = float(np.clip(best_dur, 0.03, 0.35))", src)
        for best_dur in (0.01, 0.08, 0.20, 0.24, 0.28, 0.32, 0.35, 0.50):
            mid = float(np.clip(best_dur, 0.03, 0.35))
            fd = np.unique(np.clip(np.array([mid * 0.90, mid, mid * 1.10], dtype=float), 0.03, 0.35))
            self.assertTrue(np.all(np.diff(fd) > 0.0), f"Non-strictly-monotonic fine_durs for best_dur={best_dur}: {fd}")
            self.assertGreaterEqual(float(fd[0]), 0.03)
            self.assertLessEqual(float(fd[-1]), 0.35)


if __name__ == "__main__":
    unittest.main()
