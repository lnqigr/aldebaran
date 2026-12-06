"""CODEX-H2 and CODEX-H3 (Codex bug hunt on 3d41a45dbe, codex/v93-bughunt-review 00ffff6a81).

H2: a Tier-2 row of the same TIC whose recorded input ephemeris (or tier1_digest) contradicts the current Tier-1 row
is a stale binding; it must neither be exported by the CTOI packager nor drilled by Antares Stage 3A, and it must not
shadow the current row in the Tier-2 deduplication.
H3: a successful CTOI rerun with zero survivors replaces a previous run's rows with header-only tables.
Every bug test fails on 207098e0b8 and passes after the fix; controls are marked. test_binding_conflict_tolerance and
test_positive_outputs_match_the_declared_schemas test names added by the fix and so cannot run on the base."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

import antares_packager as pack                                   # noqa: E402
import candidate_membership as cm                                  # noqa: E402
import ctoi_packager as ctoi                                        # noqa: E402
from test_same_run_membership_and_review_blocking import PERIOD, T0, valid_t1_row, valid_t2_row, write_tiers  # noqa: E402

PHOT = {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "Tmag": 10.0, "Jmag": 9.0, "Kmag": 8.8}


def current_t2(tic="1", **extra):
    return valid_t2_row(tic, input_period_days=PERIOD, input_t0_btjd=T0, **extra)


def stale_t2(tic="1", **extra):
    """Pleiades pass of an earlier run on another signal of the same TIC (Codex probe: P = 7 d, T0 = 1800)."""
    return valid_t2_row(tic, input_period_days=7.0, input_t0_btjd=1800.0, refined_period_days=7.0,
                        refined_t0_btjd=1800.0, **extra)


def run_ctoi(d, t1_rows, t2_rows=None):
    d = Path(d)
    pd.DataFrame(t1_rows).to_csv(d / "t1.csv", index=False)
    if t2_rows is not None:
        pd.DataFrame(t2_rows).to_csv(d / "t2.csv", index=False)
    phot = {str(r["tic_id"]): PHOT for r in t1_rows}
    out = io.StringIO()
    with mock.patch.multiple(ctoi, RESULTS_DIR=str(d), TIER1_CSV=str(d / "t1.csv"), TIER2_CSV=str(d / "t2.csv"),
                             RANKING_OUT_CSV=str(d / "rank.csv"), EXOFOP_OUT_CSV=str(d / "exofop.csv")), \
         mock.patch.object(ctoi, "batch_query_tic_photometry", return_value=phot) as query, \
         mock.patch.object(ctoi, "extract_camera_ccd_from_cache", return_value=("1", "2")), \
         contextlib.redirect_stdout(out):
        ctoi.run_ctoi_packager()
    return query, out.getvalue()


def read_upload(d):
    return pd.read_csv(Path(d) / "exofop.csv", sep="|", dtype={"TIC ID": str})


class StaleTier2Binding(unittest.TestCase):
    """CODEX-H2."""

    def test_ctoi_does_not_export_a_stale_same_tic_ephemeris(self):
        with tempfile.TemporaryDirectory() as d:
            query, _ = run_ctoi(d, [valid_t1_row("1")], [stale_t2("1")])
            self.assertFalse((Path(d) / "exofop.csv").exists())         # base: one row with Period 7.0
        query.assert_not_called()

    def test_stale_row_does_not_shadow_the_current_one(self):
        # keep="last" in CTOI: on base the stale row listed after the current one wins the deduplication
        with tempfile.TemporaryDirectory() as d:
            run_ctoi(d, [valid_t1_row("1")], [current_t2("1"), stale_t2("1")])
            up = read_upload(d)
        self.assertEqual(list(up["TIC ID"]), ["1"])
        self.assertAlmostEqual(up["Period"].iloc[0], round(PERIOD, 6))

    def test_antares_stage3a_drops_a_stale_same_tic_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            t1, t2 = write_tiers(tmp, [valid_t1_row("1001")], [stale_t2("1001")])
            with contextlib.redirect_stdout(io.StringIO()):
                surv, rej = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
        self.assertEqual((len(surv), len(rej)), (0, 0))                 # base: survivor with period_d 7.0

    def test_antares_stage3a_keeps_the_current_row_ahead_of_a_stale_one(self):
        # keep="first" in Antares: on base the stale row listed first wins the deduplication
        with tempfile.TemporaryDirectory() as tmp:
            t1, t2 = write_tiers(tmp, [valid_t1_row("1001")], [stale_t2("1001"), current_t2("1001")])
            with contextlib.redirect_stdout(io.StringIO()):
                surv, _ = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
        self.assertEqual(list(surv["tic_id"]), ["1001"])
        self.assertAlmostEqual(float(surv["period_d"].iloc[0]), PERIOD)

    def test_tier1_digest_mismatch_is_stale_and_match_is_kept(self):
        t1 = pd.DataFrame([valid_t1_row("1", tier1_digest="AAA"), valid_t1_row("2", tier1_digest="BBB")])
        t2 = pd.DataFrame([current_t2("1", tier1_digest="OLD"), current_t2("2", tier1_digest="BBB")])
        valid, _, matched, dropped = cm.filter_same_run_tier1_and_tier2(t1, t2)
        self.assertEqual(list(matched["tic_id"]), ["2"])                 # base: ["1", "2"]
        self.assertEqual(list(dropped["tic_id"]), ["1"])

    def test_round_trip_noise_and_legacy_rows_are_kept(self):          # control: identical on base
        noisy = valid_t2_row("1", input_period_days=PERIOD * (1 + 1e-12), input_t0_btjd=T0 * (1 - 1e-12))
        legacy = valid_t2_row("2")                                       # no input_* columns
        blank = valid_t2_row("3", input_period_days=float("nan"), input_t0_btjd=float("nan"))
        t1 = pd.DataFrame([valid_t1_row(t) for t in ("1", "2", "3")])
        _, _, matched, dropped = cm.filter_same_run_tier1_and_tier2(t1, pd.DataFrame([noisy, legacy, blank]))
        self.assertEqual(sorted(matched["tic_id"]), ["1", "2", "3"])
        self.assertEqual(len(dropped), 0)

    def test_binding_conflict_tolerance(self):
        t1 = dict(period_days=3.3, t0_btjd=1900.0)
        self.assertIsNone(cm.tier2_binding_conflict(dict(input_period_days="3.3", input_t0_btjd=1900.0 + 1e-7), t1))
        self.assertIn("input_t0_btjd", cm.tier2_binding_conflict(dict(input_period_days=3.3, input_t0_btjd=1900.01), t1))
        self.assertIn("input_period_days", cm.tier2_binding_conflict(dict(input_period_days=3.3001), t1))


class ExplicitTicStaleTier2(unittest.TestCase):
    """Codex review of b5ebf10b41 (P2): an explicit --tic must not drill the raw Tier-1 row past stale Tier-2 rows."""

    @staticmethod
    def drill_with(t1_rows, t2_rows, tic):
        drilled = []

        def fake_drill(candidate, **kwargs):
            drilled.append(str(candidate["tic_id"]))
            return {"status": "ARCHIVAL_REJECT", "reason": "stub", "products_failed": []}

        with tempfile.TemporaryDirectory() as tmp:
            write_tiers(tmp, t1_rows, t2_rows)
            with mock.patch.object(pack, "execute_archival_drill", side_effect=fake_drill),                  mock.patch.object(pack, "run_stage_3c_packaging", return_value=(pd.DataFrame(), pd.DataFrame())),                  contextlib.redirect_stdout(io.StringIO()):
                pack.run_antares_packager(results_dir=tmp, target_tic=tic)
        return drilled

    def test_only_stale_tier2_rows_refuse_the_raw_fallback(self):
        stale = [valid_t2_row("1001", input_period_days=p, input_t0_btjd=T0 - 50.0, refined_period_days=p)
                 for p in (2.0, 7.0)]
        with self.assertRaises(ValueError) as ctx:                    # 12c610ff27 / b5ebf10b41: drilled ["1001"]
            self.drill_with([valid_t1_row("1001")], stale, "1001")
        self.assertIn("stale Tier-2", str(ctx.exception))

    def test_stale_tier1_digest_refuses_the_raw_fallback(self):
        t2 = [current_t2("1001", tier1_digest="OLD")]
        with self.assertRaises(ValueError):
            self.drill_with([valid_t1_row("1001", tier1_digest="NEW")], t2, "1001")

    def test_tic_absent_from_tier2_keeps_the_raw_fallback(self):     # control: identical on base
        self.assertEqual(self.drill_with([valid_t1_row("1001"), valid_t1_row("2002")], [current_t2("1001")], "2002"),
                         ["2002"])


class ZeroSurvivorRerun(unittest.TestCase):
    """CODEX-H3."""

    def test_review_rerun_leaves_header_only_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            run_ctoi(d, [valid_t1_row("1")], [current_t2("1")])
            self.assertEqual(list(read_upload(d)["TIC ID"]), ["1"])      # the first run exports the candidate
            run_ctoi(d, [valid_t1_row("1", status="REVIEW_SECONDARY_NOT_EVALUATED")], [current_t2("1")])
            up, comma = read_upload(d), pd.read_csv(Path(d) / "exofop_comma.csv")
            rank = pd.read_csv(Path(d) / "rank.csv")
        self.assertEqual(len(up), 0)                                      # base: the stale row is still there
        self.assertEqual(len(comma), 0)
        self.assertEqual(len(rank), 0)
        self.assertEqual(list(up.columns), list(ctoi.EXOFOP_COLUMNS))
        self.assertEqual(list(comma.columns), list(ctoi.EXOFOP_COLUMNS))
        self.assertEqual(list(rank.columns), list(ctoi.RANKING_COLUMNS))

    def test_positive_outputs_match_the_declared_schemas(self):         # control: the constants track the writer
        with tempfile.TemporaryDirectory() as d:
            run_ctoi(d, [valid_t1_row("1")], [current_t2("1")])
            self.assertEqual(list(pd.read_csv(Path(d) / "rank.csv").columns), list(ctoi.RANKING_COLUMNS))
            self.assertEqual(list(read_upload(d).columns), list(ctoi.EXOFOP_COLUMNS))

    def test_foreign_schema_and_missing_files_are_left_alone(self):    # control: S3.13 behaviour kept
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "rank.csv").write_text("historical\n42\n")
            run_ctoi(d, [valid_t1_row("1", status="REVIEW")], [current_t2("1")])
            self.assertEqual((Path(d) / "rank.csv").read_text(), "historical\n42\n")
            self.assertFalse((Path(d) / "exofop.csv").exists())

    def test_input_error_path_still_leaves_outputs_untouched(self):     # control: unchanged error path
        with tempfile.TemporaryDirectory() as d:
            run_ctoi(d, [valid_t1_row("1")], [current_t2("1")])
            before = (Path(d) / "exofop.csv").read_bytes()
            with self.assertRaises(ValueError):
                run_ctoi(d, [valid_t1_row("1", depth_ppm=float("nan"))],
                         [current_t2("1", measured_box_depth_ppm=float("nan"), fitted_depth_ppm=float("nan"))])
            self.assertEqual((Path(d) / "exofop.csv").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
