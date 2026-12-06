"""V93-W0-2 (SCI-83; ARGON_DECISIONS 43.1, 55.3, 56.2): same-run Tier-1 membership and REVIEW* blocking."""

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(TESTS_DIR))

import antares_packager as pack
import ctoi_packager as ctoi
import merge_shards as ms
import pleiades
import run_identity as ri
from vps_contract import VPS_PRODUCER_NAME, VPS_SCHEMA_VERSION, compute_vps_ledger

from test_char_antares_archival_drill import PERIOD, T0
from test_packager_centroid_cap_and_ctoi_gate import PASS_DISP, spoc_only, stage3c_candidate, t1_row, t2_row


REVIEW_STATES = (
    "REVIEW",
    "REVIEW_SINGLE_SECTOR_GREY_ZONE",
    "REVIEW_NEB_SUSPECT",
    "REVIEW_ARCHIVAL_NONDETECTION",
    "ARCHIVAL_REVIEW",
)

TIER1_STATUS_COLUMNS = (
    "status",
    "vetting_status",
    "tier1_status",
    "candidate_status",
    "status_code",
    "disposition",
    "archival_confirmation_label",
)


def valid_t1_row(tic="1001", **extra):
    row = t1_row(str(tic))
    row.update(
        {
            "period_days": PERIOD,
            "t0_btjd": T0,
            "duration_hours": 2.4,
            "depth_ppm": 2000.0,
            "r_star_sun": 1.0,
            "m_star_sun": 1.0,
            "teff_k": 5700.0,
            "r_planet_earth": 2.0,
            "sector": 93,
            "sde": 9.0,
        }
    )
    row.update(extra)
    return row


def valid_t2_row(tic="1001", vps_score=0.2, **extra):
    ledger = compute_vps_ledger(
        b_fit=0.0,
        sec_center_phi=0.50,
        sec_snr=0.0,
        is_sec_eb=False,
        is_tess_eb=False,
        is_gaia_nss=False,
        neb_capable_stars=0,
        contamination_ratio=0.0,
        dur_ratio_kepler=1.0,
        ruwe=1.0,
        stitched_primary_snr=10.0,
    )
    row = t2_row(
        str(tic),
        refined_period_days=PERIOD,
        refined_t0_btjd=T0,
        fitted_depth_ppm=2000.0,
        measured_box_depth_ppm=2000.0,
        fitted_duration_hours=2.4,
        fitted_rp_earth=2.0,
        impact_param_b=0.0,
        dur_to_kepler_max=1.0,
        secondary_snr_sigma=0.0,
        sec_eclipse_phase=0.50,
        is_known_tess_eb=False,
        is_gaia_nss=False,
        gaia_nss_type=np.nan,
        flux_contam_percent=0.0,
        neb_capable_neighbors=0,
        sectors_stitched="93,94",
        vps_version=VPS_SCHEMA_VERSION,
        vps_producer=VPS_PRODUCER_NAME,
        vps_score=vps_score,
        fp_risk_percent=vps_score,
        vps_unclipped_total=vps_score,
        vps_ledger_json=json.dumps(ledger),
    )
    row.update(extra)
    return row


def write_tiers(tmp_dir, t1_rows, t2_rows):
    d = Path(tmp_dir)
    t1_path = d / "candidates_report.csv"
    t2_dir = d / "deep_vetting"
    t2_dir.mkdir(parents=True, exist_ok=True)
    t2_path = t2_dir / "scientific_dossier_summary.csv"
    pd.DataFrame(t1_rows).to_csv(t1_path, index=False)
    pd.DataFrame(t2_rows).to_csv(t2_path, index=False)
    return str(t1_path), str(t2_path)


class TestAntaresSameRunAndReviewBlocking(unittest.TestCase):
    def test_stage3a_blocks_stale_tier2_and_keeps_valid_identical(self):
        with tempfile.TemporaryDirectory() as tmp_mix, tempfile.TemporaryDirectory() as tmp_ref:
            t1_mix, t2_mix = write_tiers(
                tmp_mix,
                [valid_t1_row("1001")],
                [valid_t2_row("1001"), valid_t2_row("9999")],
            )
            t1_ref, t2_ref = write_tiers(
                tmp_ref,
                [valid_t1_row("1001")],
                [valid_t2_row("1001")],
            )
            with contextlib.redirect_stdout(io.StringIO()):
                surv_mix, rej_mix = pack.run_stage_3a_filter(tier1_csv=t1_mix, tier2_csv=t2_mix)
                surv_ref, rej_ref = pack.run_stage_3a_filter(tier1_csv=t1_ref, tier2_csv=t2_ref)
        self.assertEqual(list(surv_mix["tic_id"]), ["1001"])
        self.assertEqual(len(rej_mix), 0)
        pd.testing.assert_frame_equal(surv_mix, surv_ref)
        pd.testing.assert_frame_equal(rej_mix, rej_ref)

    def test_stage3a_all_stale_tier2_returns_empty_survivors(self):
        with tempfile.TemporaryDirectory() as tmp:
            t1, t2 = write_tiers(tmp, [valid_t1_row("1001")], [valid_t2_row("9999")])
            with contextlib.redirect_stdout(io.StringIO()):
                surv, rej = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
        self.assertEqual(len(surv), 0)
        self.assertEqual(len(rej), 0)

    def test_run_antares_packager_blocks_stale_tier2_from_drilling(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_tiers(tmp, [valid_t1_row("1001")], [valid_t2_row("1001"), valid_t2_row("9999")])
            drilled = []

            def fake_drill(candidate, **kwargs):
                drilled.append(str(candidate["tic_id"]))
                return {"status": "ARCHIVAL_REJECT", "reason": "stub", "products_failed": []}

            with mock.patch.object(pack, "execute_archival_drill", side_effect=fake_drill), \
                 mock.patch.object(pack, "run_stage_3c_packaging", return_value=(pd.DataFrame(), pd.DataFrame())), \
                 contextlib.redirect_stdout(io.StringIO()):
                pack.run_antares_packager(results_dir=tmp)
        self.assertEqual(drilled, ["1001"])

    def test_explicit_tic_blocks_stage3a_reject(self):
        # Secondary SNR > threshold fails Stage 3A gate even when vps_score is missing/ignored, or high neb_count
        rejected_t2 = valid_t2_row("1001", neb_capable_neighbors=5)
        with tempfile.TemporaryDirectory() as tmp:
            write_tiers(tmp, [valid_t1_row("1001")], [rejected_t2])
            with mock.patch.object(pack, "execute_archival_drill") as drill, \
                 contextlib.redirect_stdout(io.StringIO()):
                pack.run_antares_packager(results_dir=tmp, target_tic="1001")
        drill.assert_not_called()

    def test_explicit_tic_blocks_stale_tier2_not_in_tier1(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_tiers(tmp, [valid_t1_row("1001")], [valid_t2_row("1001"), valid_t2_row("9999")])
            with mock.patch.object(pack, "execute_archival_drill") as drill, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    pack.run_antares_packager(results_dir=tmp, target_tic="9999")
        drill.assert_not_called()

    def test_explicit_tic_blocks_review_raw_tier1_fallback(self):
        for state in REVIEW_STATES:
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp:
                write_tiers(
                    tmp,
                    [valid_t1_row("1001"), valid_t1_row("2002", status=state)],
                    [valid_t2_row("1001")],
                )
                with mock.patch.object(pack, "execute_archival_drill") as drill, \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):
                        pack.run_antares_packager(results_dir=tmp, target_tic="2002")
                drill.assert_not_called()

    def test_explicit_tic_blocks_tier2_review_without_raw_fallback(self):
        cases = (
            ("disposition", "ARCHIVAL_REVIEW"),
            ("disposition", "REVIEW_SINGLE_SECTOR_GREY_ZONE"),
            ("status", "REVIEW_NEB_SUSPECT"),
        )
        for col, state in cases:
            with self.subTest(col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                write_tiers(
                    tmp,
                    [valid_t1_row("1001")],
                    [valid_t2_row("1001", **{col: state})],
                )
                with mock.patch.object(pack, "execute_archival_drill") as drill, \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):
                        pack.run_antares_packager(results_dir=tmp, target_tic="1001")
                drill.assert_not_called()

    def test_duplicate_tic_review_never_shadows_valid_candidate(self):
        orders = (
            [valid_t1_row("1001", status="REVIEW_NEB_SUSPECT"), valid_t1_row("1001", status="CANDIDATE")],
            [valid_t1_row("1001", status="CANDIDATE"), valid_t1_row("1001", status="REVIEW_NEB_SUSPECT")],
        )
        for idx, t1_rows in enumerate(orders):
            with self.subTest(case="t1_dup", order=idx), tempfile.TemporaryDirectory() as tmp:
                t1, t2 = write_tiers(tmp, t1_rows, [valid_t2_row("1001")])
                with contextlib.redirect_stdout(io.StringIO()):
                    surv, rej = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
                self.assertEqual(list(surv["tic_id"]), ["1001"])
                self.assertEqual(len(rej), 0)

        t2_orders = (
            [valid_t2_row("1001", status="REVIEW_NEB_SUSPECT"), valid_t2_row("1001")],
            [valid_t2_row("1001"), valid_t2_row("1001", status="REVIEW_NEB_SUSPECT")],
        )
        for idx, t2_rows in enumerate(t2_orders):
            with self.subTest(case="t2_dup", order=idx), tempfile.TemporaryDirectory() as tmp:
                t1, t2 = write_tiers(tmp, [valid_t1_row("1001")], t2_rows)
                with contextlib.redirect_stdout(io.StringIO()):
                    surv, rej = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
                self.assertEqual(list(surv["tic_id"]), ["1001"])
                self.assertEqual(len(rej), 0)

        with tempfile.TemporaryDirectory() as tmp:
            write_tiers(
                tmp,
                [valid_t1_row("1001", status="CANDIDATE"), valid_t1_row("1001", status="CANDIDATE")],
                [valid_t2_row("9999")],
            )
            drilled = []

            def fake_drill(candidate, **kwargs):
                drilled.append(str(candidate["tic_id"]))
                return {"status": "ARCHIVAL_REJECT", "reason": "stub", "products_failed": []}

            with mock.patch.object(pack, "execute_archival_drill", side_effect=fake_drill), \
                 mock.patch.object(pack, "run_stage_3c_packaging", return_value=(pd.DataFrame(), pd.DataFrame())), \
                 contextlib.redirect_stdout(io.StringIO()):
                pack.run_antares_packager(results_dir=tmp, target_tic="1001")
            self.assertEqual(drilled, ["1001"])

    def test_stage3a_blocks_review_states_in_tier1_and_tier2(self):
        for state in REVIEW_STATES:
            for col in TIER1_STATUS_COLUMNS:
                with self.subTest(source="tier1", col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    t1, t2 = write_tiers(tmp, [valid_t1_row("1001", **{col: state})], [valid_t2_row("1001")])
                    with contextlib.redirect_stdout(io.StringIO()):
                        surv, _ = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
                    self.assertEqual(len(surv), 0)
            for col in ("status", "disposition", "status_code", "archival_confirmation_label"):
                with self.subTest(source="tier2", col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    t1, t2 = write_tiers(tmp, [valid_t1_row("1001")], [valid_t2_row("1001", **{col: state})])
                    with contextlib.redirect_stdout(io.StringIO()):
                        surv, _ = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
                    self.assertEqual(len(surv), 0)

    def test_stage3c_blocks_forged_review_candidate(self):
        for state in REVIEW_STATES:
            for col in ("status", "disposition", "status_code", "archival_confirmation_label"):
                with self.subTest(col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    forged = {
                        "status": "ARCHIVAL_PASS",
                        "candidate": stage3c_candidate("103", **{col: state}),
                        "blend_check": "EVALUATED",
                        "p_ref": PERIOD,
                        "t0_ref": T0,
                        "depth_ppm": 2000.0,
                        "stack_author": "SPOC",
                        "snr_red": 10.0,
                        "snr_white": 10.0,
                        "n_transits": 8,
                    }
                    phot = {"103": {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "Tmag": 10.0, "Jmag": 9.0, "Kmag": 8.8}}
                    with mock.patch.object(pack, "batch_query_tic_photometry", return_value=phot) as phot_mock, \
                         mock.patch.object(pack, "extract_camera_ccd_from_cache", return_value=("1", "2")), \
                         contextlib.redirect_stdout(io.StringIO()):
                        rank, upload = pack.run_stage_3c_packaging([forged], results_dir=tmp)
                    phot_mock.assert_not_called()
                    self.assertEqual((len(rank), len(upload)), (0, 0))


class TestPleiadesReviewBlocking(unittest.TestCase):
    def test_deep_vet_target_blocks_review_rows(self):
        for state in REVIEW_STATES:
            for col in TIER1_STATUS_COLUMNS:
                with self.subTest(col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    row = valid_t1_row("1001", **{col: state})
                    with mock.patch.object(pleiades.lk, "search_lightcurve") as lk_search:
                        with self.assertRaises(ValueError):
                            pleiades.deep_vet_target(row, vet_dir=tmp)
                    lk_search.assert_not_called()

    def test_pleiades_cli_filters_review_rows_and_writes_header_only_when_empty(self):
        tree = ast.parse(Path(pleiades.__file__).read_text(encoding="utf-8-sig"))
        main_block = next(
            n for n in tree.body
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and isinstance(n.test.left, ast.Name)
            and n.test.left.id == "__name__"
        )
        with tempfile.TemporaryDirectory() as tmp:
            in_csv = os.path.join(tmp, "candidates_report.csv")
            vet_dir = os.path.join(tmp, "deep_vetting")
            pd.DataFrame(
                [
                    valid_t1_row("1001", status="REVIEW"),
                    valid_t1_row("1002", status="REVIEW_SINGLE_SECTOR_GREY_ZONE"),
                    valid_t1_row("1003", status_code="REVIEW_NEB_SUSPECT"),
                    valid_t1_row("1004", archival_confirmation_label="REVIEW_ARCHIVAL_NONDETECTION: none"),
                    valid_t1_row("1005", disposition="ARCHIVAL_REVIEW"),
                ]
            ).to_csv(in_csv, index=False)

            called_tics = []

            def fail_if_called(cand_row, vet_dir=None):
                called_tics.append(cand_row.get("tic_id"))
                raise AssertionError(f"Should not vet REVIEW row {cand_row.get('tic_id')}")

            old_argv = sys.argv
            sys.argv = ["pleiades.py", "--input-csv", in_csv, "--output-dir", vet_dir]
            stdout_buf = io.StringIO()
            try:
                with mock.patch("os.fsync", lambda fd: None), \
                     contextlib.redirect_stdout(stdout_buf):
                    exec(
                        compile(ast.Module(body=[main_block], type_ignores=[]), "pleiades.py:main", "exec"),
                        {
                            "__name__": "__main__",
                            "os": os,
                            "sys": sys,
                            "pd": pd,
                            "INPUT_CSV": in_csv,
                            "VET_DIR": vet_dir,
                            "PIPELINE_VERSION": pleiades.PIPELINE_VERSION,
                            "deep_vet_target": fail_if_called,
                        },
                    )
            finally:
                sys.argv = old_argv

            self.assertEqual(called_tics, [])
            summary_path = os.path.join(vet_dir, "scientific_dossier_summary.csv")
            self.assertTrue(os.path.exists(summary_path))
            df_out = pd.read_csv(summary_path)
            self.assertEqual(len(df_out), 0)
            self.assertEqual(list(df_out.columns), list(pleiades.PLEIADES_SUMMARY_COLS))
            id_data = json.loads(Path(os.path.join(vet_dir, "run_identity_pleiades.json")).read_text(encoding="utf-8"))
            self.assertEqual(id_data["status"], "COMPLETE")
            self.assertIn("Filtered out 5", stdout_buf.getvalue())


class TestCtoiPackagerSameRunAndReviewBlocking(unittest.TestCase):
    def test_gate_blocks_review_across_disposition_and_status(self):
        for state in REVIEW_STATES:
            for col in TIER1_STATUS_COLUMNS:
                for t2_present in (True, False):
                    with self.subTest(col=col, state=state, t2_present=t2_present):
                        base = {"disposition": "TIER-1 CANDIDATE" if not t2_present else PASS_DISP}
                        base[col] = state
                        reason = ctoi.ctoi_export_block_reason(base, tier2_present=t2_present)
                        self.assertIsNotNone(reason)

    def test_run_ctoi_packager_tier1_only_never_exports_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t1_rows = [
                valid_t1_row("1", status="CANDIDATE"),
                valid_t1_row("2", status="REVIEW"),
                valid_t1_row("3", status="REVIEW_SINGLE_SECTOR_GREY_ZONE"),
                valid_t1_row("4", status_code="REVIEW_NEB_SUSPECT"),
                valid_t1_row("5", archival_confirmation_label="REVIEW_ARCHIVAL_NONDETECTION: none"),
                valid_t1_row("6", status="ARCHIVAL_REVIEW"),
            ]
            pd.DataFrame(t1_rows).to_csv(d / "t1.csv", index=False)
            phot = {str(r["tic_id"]): {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "Tmag": 10.0, "Jmag": 9.0, "Kmag": 8.8} for r in t1_rows}
            with mock.patch.multiple(
                ctoi,
                RESULTS_DIR=str(d),
                TIER1_CSV=str(d / "t1.csv"),
                TIER2_CSV=str(d / "missing_t2.csv"),
                RANKING_OUT_CSV=str(d / "rank.csv"),
                EXOFOP_OUT_CSV=str(d / "exofop.csv"),
            ), mock.patch.object(ctoi, "batch_query_tic_photometry", return_value=phot) as query, \
                 mock.patch.object(ctoi, "extract_camera_ccd_from_cache", return_value=("1", "2")), \
                 contextlib.redirect_stdout(io.StringIO()):
                ctoi.run_ctoi_packager()
            self.assertEqual(query.call_args.args[0], ["1"])
            rank = pd.read_csv(d / "rank.csv", dtype={"tic_id": str})
            self.assertEqual(list(rank["tic_id"]), ["1"])

    def test_run_ctoi_packager_tier2_blocks_review_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            t1_rows = [valid_t1_row("1"), valid_t1_row("2", status="REVIEW_NEB_SUSPECT")]
            t2_rows = [valid_t2_row("1"), valid_t2_row("2"), valid_t2_row("9999")]
            pd.DataFrame(t1_rows).to_csv(d / "t1.csv", index=False)
            pd.DataFrame(t2_rows).to_csv(d / "t2.csv", index=False)
            phot = {"1": {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "Tmag": 10.0, "Jmag": 9.0, "Kmag": 8.8}}
            with mock.patch.multiple(
                ctoi,
                RESULTS_DIR=str(d),
                TIER1_CSV=str(d / "t1.csv"),
                TIER2_CSV=str(d / "t2.csv"),
                RANKING_OUT_CSV=str(d / "rank.csv"),
                EXOFOP_OUT_CSV=str(d / "exofop.csv"),
            ), mock.patch.object(ctoi, "batch_query_tic_photometry", return_value=phot) as query, \
                 mock.patch.object(ctoi, "extract_camera_ccd_from_cache", return_value=("1", "2")), \
                 contextlib.redirect_stdout(io.StringIO()):
                ctoi.run_ctoi_packager()
            self.assertEqual(query.call_args.args[0], ["1"])
            rank = pd.read_csv(d / "rank.csv", dtype={"tic_id": str})
            self.assertEqual(list(rank["tic_id"]), ["1"])


class TestMergeShardsReviewBlocking(unittest.TestCase):
    def test_loader_blocks_review_rows(self):
        for state in REVIEW_STATES:
            for col in ("status", "disposition", "status_code", "archival_confirmation_label"):
                with self.subTest(col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    cand_path = os.path.join(tmp, "cand_s1.csv")
                    row = {
                        "tic_id": "12345",
                        "period_days": "3.0",
                        "t0_btjd": "2000.0",
                        "duration_hours": "2.0",
                        "depth_ppm": "1000.0",
                        col: state,
                    }
                    pd.DataFrame([row]).to_csv(cand_path, index=False)
                    sha = ms.compute_file_sha256(cand_path)
                    manifest = {
                        "run_id": "r1",
                        "shards": [
                            {
                                "sector": 1,
                                "source_run_id": "r_s1",
                                "candidate_artifact": {
                                    "path": cand_path,
                                    "resolved_path": cand_path,
                                    "sha256": sha,
                                    "status": "COMPLETED",
                                },
                            }
                        ],
                    }
                    with self.assertRaises(ms.ShardReductionError) as cm:
                        ms.load_and_validate_candidate_shards(manifest)
                    self.assertEqual(cm.exception.stage, "candidate_merging")
                    self.assertEqual(cm.exception.exit_code, ms.EXIT_VALIDATION_ERROR)

    def test_orchestrate_downstream_stages_blocks_review_rows(self):
        for state in REVIEW_STATES:
            for col in ("status", "disposition", "status_code", "archival_confirmation_label"):
                with self.subTest(col=col, state=state), tempfile.TemporaryDirectory() as tmp:
                    df_cons = pd.DataFrame([valid_t1_row("12345", **{col: state})])
                    with mock.patch.object(ms.subprocess, "run") as sub_run:
                        with self.assertRaises(ms.ShardReductionError):
                            ms.orchestrate_downstream_stages(
                                df_consolidated=df_cons,
                                output_dir=tmp,
                                run_pleiades=True,
                                run_antares=True,
                                run_triceratops=True,
                            )
                    sub_run.assert_not_called()


class TestRunIdentityAndValidEquivalence(unittest.TestCase):
    def test_discover_local_code_dependencies_includes_candidate_membership(self):
        for entry in (
            ("pleiades.py",),
            ("antares_packager.py",),
            ("ctoi_packager.py",),
            ("merge_shards.py",),
        ):
            with self.subTest(entry=entry):
                deps = ri.discover_local_code_dependencies(REPO_ROOT, entry)
                basenames = {os.path.basename(p) for p in deps}
                self.assertIn("candidate_membership.py", basenames)

    def test_valid_candidate_equivalence_controls(self):
        valid_variants = [
            {},
            {"status": "CANDIDATE"},
            {"status_code": "CANDIDATE"},
            {"disposition": "TIER-1 CANDIDATE"},
            {"tier1_status": "Single-Sector_Only"},
            {"archival_confirmation_label": "NONE"},
            {"archival_confirmation_label": "ARCHIVAL_CONFIRMED_MODE2"},
            {"operational_status": "SUCCESS", "candidate_type": "PLANET", "ephemeris_status": "OK"},
        ]
        with tempfile.TemporaryDirectory() as tmp_ref:
            t1_ref, t2_ref = write_tiers(tmp_ref, [valid_t1_row("1001")], [valid_t2_row("1001")])
            with contextlib.redirect_stdout(io.StringIO()):
                surv_ref, _ = pack.run_stage_3a_filter(tier1_csv=t1_ref, tier2_csv=t2_ref)
        for extra in valid_variants:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                row_t1 = valid_t1_row("1001", **extra)
                t1, t2 = write_tiers(tmp, [row_t1], [valid_t2_row("1001")])
                with contextlib.redirect_stdout(io.StringIO()):
                    surv, rej = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
                self.assertEqual(list(surv["tic_id"]), ["1001"])
                self.assertEqual(len(rej), 0)
                common_cols = [c for c in surv_ref.columns if c in surv.columns]
                pd.testing.assert_frame_equal(surv[common_cols], surv_ref[common_cols])

                # Pleiades deep_vet_target and CTOI gate must also treat valid variants identically
                with mock.patch.object(pleiades.lk, "search_lightcurve", return_value=[]) as lk_search, \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertIsNone(pleiades.deep_vet_target(row_t1, vet_dir=tmp))
                lk_search.assert_called_once()
                self.assertIsNone(ctoi.ctoi_export_block_reason({**extra, "disposition": PASS_DISP}))
                self.assertIsNone(
                    ctoi.ctoi_export_block_reason({**extra, "disposition": "TIER-1 CANDIDATE"}, tier2_present=False)
                )

    def test_mixed_case_status_header_and_mixed_case_prefixes(self):
        # Mixed-case CSV header Status="REVIEW" must be blocked across all modules
        with tempfile.TemporaryDirectory() as tmp:
            t1, t2 = write_tiers(tmp, [valid_t1_row("1001", Status="REVIEW")], [valid_t2_row("1001")])
            with contextlib.redirect_stdout(io.StringIO()):
                surv, _ = pack.run_stage_3a_filter(tier1_csv=t1, tier2_csv=t2)
            self.assertEqual(len(surv), 0)

            with self.assertRaises(ValueError):
                pleiades.deep_vet_target(valid_t1_row("1001", Status="REVIEW"), vet_dir=tmp)

            self.assertIsNotNone(ctoi.ctoi_export_block_reason({"disposition": PASS_DISP, "Status": "REVIEW"}))

            cand_path = os.path.join(tmp, "cand_mixed.csv")
            pd.DataFrame(
                [
                    {
                        "tic_id": "12345",
                        "period_days": "3.0",
                        "t0_btjd": "2000.0",
                        "duration_hours": "2.0",
                        "depth_ppm": "1000.0",
                        "Status": "REVIEW",
                    }
                ]
            ).to_csv(cand_path, index=False)
            sha = ms.compute_file_sha256(cand_path)
            manifest = {
                "run_id": "r_mixed",
                "shards": [
                    {
                        "sector": 1,
                        "source_run_id": "r_s1",
                        "candidate_artifact": {
                            "path": cand_path,
                            "resolved_path": cand_path,
                            "sha256": sha,
                            "status": "COMPLETED",
                        },
                    }
                ],
            }
            with self.assertRaises(ms.ShardReductionError):
                ms.load_and_validate_candidate_shards(manifest)
            with mock.patch.object(ms.subprocess, "run") as sub_run:
                with self.assertRaises(ms.ShardReductionError):
                    ms.orchestrate_downstream_stages(
                        pd.DataFrame([valid_t1_row("12345", Status="REVIEW")]),
                        output_dir=tmp,
                        run_pleiades=True,
                    )
            sub_run.assert_not_called()

        # Mixed-case candidate_disposition_prefixes must match case-insensitively
        import candidate_membership as cm
        self.assertIsNone(
            cm.ctoi_export_block_reason(
                {"disposition": "TIER-2 VETTED CANDIDATE (Low FP Risk)"},
                candidate_disposition_prefixes=("tier-2 vetted candidate",),
            )
        )


if __name__ == "__main__":
    unittest.main()
