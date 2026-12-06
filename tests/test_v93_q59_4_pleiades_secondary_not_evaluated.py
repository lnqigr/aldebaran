"""Carbon item 63.4 (Q59.4, CODEX-H4): Pleiades must not pass Tier 2 when the Cp secondary scan could not test the orbit.

The scan reports why through details["not_evaluated_reason"]; the tests wrap the real scan and set that reason, so
deep_vet_target must pass `details` to see it. Every bug test fails on 12c610ff27 and passes after the fix."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import antares_packager                                     # noqa: E402
import candidate_membership as cm                           # noqa: E402
import ctoi_packager as ctoi                                # noqa: E402
import pleiades                                             # noqa: E402
import test_char_pleiades_deep_vet as vet                   # noqa: E402
import test_pleiades_antares_failure_states as s39          # noqa: E402
from test_pleiades_fit_failed import failing_fit            # noqa: E402

REASON = "TOO_FEW_OUT_OF_TRANSIT_POINTS"


def unevaluated_scan(reason=REASON):
    """The real Cp scan, then the placeholder return it gives when it cannot test the orbit (aldebaran.py:1849-1851)."""
    real = pleiades.cp_secondary_scan()

    def scan(t, f, p, t0, dur, depth, details=None):
        real(t, f, p, t0, dur, depth)
        if details is not None:
            details["not_evaluated_reason"] = reason
        return False, 0.0, 0.0, 0.5, 4.0
    return mock.patch.object(pleiades, "cp_secondary_scan", return_value=scan)


def run(cand=None, catalog=None, fit_fails=False, rendered=False):
    cand = cand or vet.candidate(odd_even_method=pleiades.CP_DISCOVERY_PATH_MARKER)   # discovery decision: not EB
    with unevaluated_scan():
        if fit_fails:
            with failing_fit():
                return vet.run_vet(vet.two_sectors(), cand, catalog)[0]
        if rendered:
            return s39.run_vet_rendered(vet.two_sectors(), cand, catalog)
        return vet.run_vet(vet.two_sectors(), cand, catalog)[0]


class SecondaryNotEvaluated(unittest.TestCase):

    def test_converged_fit_is_review_not_pass(self):
        r = run()
        self.assertEqual(r["disposition"], pleiades.REVIEW_SECONDARY_NOT_EVALUATED)   # base: TIER-2 ... SCREEN PASS
        self.assertEqual(r["operational_status"], "SUCCESS")
        self.assertEqual(r["secondary_not_evaluated_reason"], REASON)
        self.assertIsNone(r["sec_stage_disagreement"])                                   # base: False ("stages agree")

    def test_review_row_is_blocked_downstream(self):
        r = run()
        self.assertIsNotNone(cm.non_candidate_reason(r))
        self.assertIsNotNone(ctoi.ctoi_export_block_reason(r, tier2_present=True))

    def test_console_and_dossier_say_not_evaluated(self):
        _, dossier, console = run(rendered=True)
        shown = f"NOT_EVALUATED ({REASON})"
        self.assertIn(f"Cp EB decision: {shown}", console)
        self.assertIn(f"Cp EB Decision:  {shown}", dossier)

    def test_failed_fit_stays_incomplete_not_review(self):
        r = run(fit_fails=True)
        self.assertEqual(r["disposition"], pleiades.INCOMPLETE_FIT_FAILED)
        self.assertEqual(r["fit_status"], "FAILED")
        self.assertEqual(r["secondary_not_evaluated_reason"], REASON)
        self.assertEqual(antares_packager.fit_failed_stage_3a_status(r["disposition"]), "INCOMPLETE_FIT_FAILED")

    def test_flags_keep_priority_over_review(self):
        self.assertTrue(run(catalog=vet.Catalog(tess_eb=True))["disposition"].startswith("CATALOG MATCH: TESS EB"))
        narrow = vet.candidate(r_star_sun=6.0, m_star_sun=1.2, odd_even_method=pleiades.CP_DISCOVERY_PATH_MARKER)
        self.assertEqual(run(cand=narrow)["disposition"], "SUSPECT / UNPHYSICALLY NARROW TRANSIT")
        self.assertEqual(run(catalog=vet.Catalog(neighbours=[(11.2, 6.0)]))["disposition"],
                         "SUSPECT / GRAZING OR CONTAMINATED")

    def test_catalog_failure_stays_error_and_keeps_the_reason(self):
        r = run(catalog=s39.FailingCatalog("vizier"))
        self.assertEqual(r["operational_status"], "ERROR")
        self.assertIsNone(r["disposition"])
        self.assertEqual(r["secondary_not_evaluated_reason"], REASON)

    def test_evaluated_scan_is_unchanged(self):                                       # control: identical on base
        r = vet.run_vet(vet.two_sectors(), vet.candidate(odd_even_method=pleiades.CP_DISCOVERY_PATH_MARKER))[0]
        self.assertTrue(r["disposition"].startswith("TIER-2 HEURISTIC SCREEN PASS"))
        self.assertFalse(r["sec_stage_disagreement"])
        self.assertEqual(r.get("secondary_not_evaluated_reason", ""), "")

    def test_schema_and_cli_failure_row(self):
        self.assertIn("secondary_not_evaluated_reason", pleiades.PLEIADES_SUMMARY_COLS)
        self.assertEqual(list(run()), list(pleiades.PLEIADES_SUMMARY_COLS))
        rec = pleiades.cli_failure_record(vet.candidate(), "1", "ERROR", "boom")
        self.assertEqual(rec["secondary_not_evaluated_reason"], "")


if __name__ == "__main__":
    unittest.main()
