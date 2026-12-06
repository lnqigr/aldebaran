import tempfile
import unittest
from pathlib import Path
import numpy as np

from m_harness import fixtures
import tools.generate_dossier as gd


class DossierTransitMaskTest(unittest.TestCase):
    def test_long_transit_depth_preserved_with_ephemeris_mask(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            rng = np.random.default_rng(20261127)
            t, cad = fixtures.sector_times(41, n_segments=2)
            period, duration, depth = 3.6, 0.34, 0.0020
            t0 = float(t[0]) + 1.1
            phase_dist = np.abs(((t - t0 + 0.5 * period) % period) - 0.5 * period)
            in_tr = phase_dist <= 0.5 * duration
            drift = 0.003 * np.sin(2.0 * np.pi * (t - t[0]) / 2.4)
            flux = 1.0 + drift + rng.normal(0.0, 0.0012, size=t.size) - depth * in_tr.astype(float)
            p = fixtures.write_lightcurve(
                tdp / "long_lc.fits", 123456, 41, t, flux, np.full_like(t, 1.2e-3), cadenceno=cad
            )
            unmasked = gd.lc_from_fits([str(p)], expected_tic="123456")
            masked = gd.lc_from_fits([str(p)], expected_tic="123456", period=period, t0=t0, duration=duration)

            def meas_depth(lc):
                pd_m = np.abs(((lc["t"] - t0 + 0.5 * period) % period) - 0.5 * period)
                in_m = pd_m <= 0.35 * duration
                oot_m = pd_m >= 0.85 * duration
                return float(np.median(lc["f"][oot_m]) - np.median(lc["f"][in_m]))

            d_unmasked = meas_depth(unmasked)
            d_masked = meas_depth(masked)
            self.assertGreater(d_masked / depth, 0.90)
            self.assertGreater(d_masked, d_unmasked)


if __name__ == "__main__":
    unittest.main()
