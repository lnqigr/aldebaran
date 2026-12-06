"""The offline harness must hand the detector production-normalized stellar records (P5 root cause)."""
import math
import types
import unittest

import aldebaran
from m_harness import routing

RECORDS = [
    dict(r_star=1.2, teff=5800.0, m_star=None, e_m_star=None, e_r_star=None, ruwe=1.0, has_params=True),
    dict(r_star=0.9, teff=5200.0, m_star=0.9, e_m_star=0.05, ruwe=1.1),            # e_r_star missing (M2_HARD_FRESH)
    dict(r_star=1.0, teff=6000.0, m_star=-1, e_m_star=0, e_r_star=float("nan")),   # non-positive and NaN values
    dict(r_star=None, teff=5000.0, m_star=1.0, ruwe=None, tic_query_error="timeout"),
    dict(rad=1.1, Teff=5900, mass=1.05, e_rad=0.04, e_mass=0.06, ruwe=0.98),         # alias keys
    {},
]


def same(a, b):
    return (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)) or a == b


class HarnessStellarNormalizationTests(unittest.TestCase):
    def test_transcription_equals_production(self):
        for raw in RECORDS:
            got, ref = routing.normalize_stellar(raw), aldebaran._normalize_stellar_gaia_entry(raw)
            self.assertEqual(set(got), set(ref))
            for key in ref:
                self.assertTrue(same(got[key], ref[key]), (raw, key, got[key], ref[key]))

    def test_router_returns_normalized_record_without_none(self):
        fake = types.SimpleNamespace(case=dict(tic_id="0123", stellar=RECORDS[0]), queries=[])
        out = routing.OfflineRouter.stellar(fake, "123")
        self.assertAlmostEqual(out["m_star"], 1.2 ** 1.1)
        self.assertAlmostEqual(out["e_r_star"], 0.12)
        self.assertAlmostEqual(out["e_m_star"], 0.12 * 1.2 ** 1.1)
        self.assertNotIn(None, [out[k] for k in ("r_star", "e_r_star", "m_star", "e_m_star", "teff", "ruwe")])
        missing = types.SimpleNamespace(case=dict(tic_id="7", stellar=RECORDS[1]), queries=[])
        self.assertAlmostEqual(routing.OfflineRouter.stellar(missing, "7")["e_r_star"], 0.09)


if __name__ == "__main__":
    unittest.main()
