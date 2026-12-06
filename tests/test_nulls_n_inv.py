"""Unit tests for m_harness/nulls_n_inv.py (Symmetric Flare-Clipped Flux Inversion, Q61)."""
import os
import sys
import unittest

import numpy as np
from astropy.timeseries import BoxLeastSquares

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from m_harness import nulls_n_inv as ninv


class TestNullsNInv(unittest.TestCase):
    def test_exact_cdpp_acf_psd_on_rotator_without_flares(self):
        rng = np.random.default_rng(123)
        t = np.arange(0.0, 27.0, 2.0 / 1440.0)
        # Fast spotted rotator (P_rot = 1.4 d, 1.8% amplitude) + AR(1) red noise
        eps = rng.normal(0.0, 250e-6, t.size)
        ar = np.empty_like(eps)
        ar[0] = eps[0]
        for i in range(1, t.size):
            ar[i] = 0.90 * ar[i - 1] + eps[i]
        f = 10000.0 * (1.0 + 0.018 * np.sin(2.0 * np.pi * t / 1.4) + ar)
        f_inv, flare_mask, diag = ninv.invert_flux_array(t, f)

        self.assertEqual(int(np.sum(flare_mask)), 0)
        self.assertTrue(np.all(np.isfinite(f_inv)) and np.all(f_inv > 0))
        # Exact ACF preservation across lags 1, 6, 18
        x = f - np.mean(f)
        y = f_inv - np.mean(f_inv)
        for lag in (1, 6, 18):
            acf_x = float(np.dot(x[:-lag], x[lag:]) / np.dot(x, x))
            acf_y = float(np.dot(y[:-lag], y[lag:]) / np.dot(y, y))
            self.assertAlmostEqual(acf_x, acf_y, places=12)
        # Exact PSD preservation at every frequency
        psd_x = np.abs(np.fft.rfft(x)) ** 2
        psd_y = np.abs(np.fft.rfft(y)) ** 2
        np.testing.assert_allclose(psd_x, psd_y, rtol=1e-12, atol=1e-12)

    def test_flare_clipping_prevents_fake_downward_dips(self):
        rng = np.random.default_rng(7)
        t = np.arange(0.0, 27.0, 2.0 / 1440.0)
        f = 10000.0 * (1.0 + rng.normal(0.0, 200e-6, t.size))
        # Inject 6 periodic +3% stellar flares (which without clipping would invert into -3% fake transits!)
        for k in range(6):
            idx = np.abs(t - (2.0 + k * 4.0)) < 0.015
            f[idx] += 300.0  # +30,000 ppm (+150 sigma) flare
        f_inv, flare_mask, diag = ninv.invert_flux_array(t, f)
        self.assertGreater(diag["n_flares_clipped"], 0)
        # Inverted flux must NOT contain any deep downward spike below 0.995 * median
        med = np.median(f_inv)
        self.assertGreater(float(np.min(f_inv) / med), 0.997)

    def test_100_percent_transit_destruction_on_bls(self):
        rng = np.random.default_rng(99)
        t = np.arange(0.0, 27.0, 2.0 / 1440.0)
        period, t0, dur, depth = 3.45, 1.2, 0.11, 0.0020
        f = 10000.0 * (1.0 + rng.normal(0.0, 250e-6, t.size))
        ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
        f[np.abs(ph) < 0.5 * dur] -= 10000.0 * depth

        periods = np.linspace(1.5, 8.0, 1500)
        bls_pre = BoxLeastSquares(t, f / np.median(f)).power(periods, [dur])
        best_p_pre = float(bls_pre.period[int(np.argmax(bls_pre.power))])
        self.assertAlmostEqual(best_p_pre, period, delta=0.05)

        f_inv, _, _ = ninv.invert_flux_array(t, f)
        bls_post = BoxLeastSquares(t, f_inv / np.median(f_inv)).power(periods, [dur])
        # Power at the injected transit period must collapse completely
        near_p = np.abs(periods - period) < 0.05
        self.assertLess(float(np.max(bls_post.power[near_p])), 0.02 * float(np.max(bls_pre.power)))

    def test_transform_case_and_cohort_run_arm_n_inv(self):
        import tempfile
        from pathlib import Path
        from astropy.io import fits
        from m_harness import cohort_run

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            scratch = Path(td) / "scratch"
            root.mkdir()
            scratch.mkdir()

            n = 120
            t = 2000.0 + np.arange(n) * (2.0 / 1440.0)
            cad = np.arange(1000, 1000 + n, dtype=np.int64)
            qual = np.zeros(n, dtype=np.int32)
            rng = np.random.default_rng(11)
            pdc = 10000.0 + rng.normal(0.0, 2.0, n)
            err = np.full(n, 2.0, dtype=np.float32)

            tp_p = root / "tp_s50.fits"
            cube = np.full((n, 3, 3), 1000.0, dtype=np.float32) + rng.normal(0.0, 0.5, (n, 3, 3)).astype(np.float32)
            cube_err = np.full((n, 3, 3), 0.5, dtype=np.float32)
            sap_from_tpf = np.nansum(cube, axis=(1, 2)).astype(np.float32)

            lc_p = root / "lc_s50.fits"
            cols = [
                fits.Column(name="TIME", format="D", array=t),
                fits.Column(name="CADENCENO", format="J", array=cad),
                fits.Column(name="QUALITY", format="J", array=qual),
                fits.Column(name="PDCSAP_FLUX", format="E", array=pdc.astype(np.float32)),
                fits.Column(name="PDCSAP_FLUX_ERR", format="E", array=err),
                fits.Column(name="SAP_FLUX", format="E", array=sap_from_tpf),
                fits.Column(name="SAP_FLUX_ERR", format="E", array=err),
            ]
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(lc_p, checksum=True)

            tcols = [
                fits.Column(name="TIME", format="D", array=t),
                fits.Column(name="CADENCENO", format="J", array=cad),
                fits.Column(name="QUALITY", format="J", array=qual),
                fits.Column(name="FLUX", format="9E", dim="(3,3)", array=cube),
                fits.Column(name="FLUX_ERR", format="9E", dim="(3,3)", array=cube_err),
            ]
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(tcols)]).writeto(tp_p, checksum=True)

            lc_sha = ninv.sha256_file(lc_p)
            tp_sha = ninv.sha256_file(tp_p)
            host = {
                "tic_id": "999001",
                "sector": 50,
                "source_fits": "lc_s50.fits",
                "source_sha256": lc_sha,
                "tpf_fits": "tp_s50.fits",
                "tpf_sha256": tp_sha,
                "lightcurves": [{"sector": 50, "path": "lc_s50.fits", "sha256": lc_sha}],
                "stellar": {"r_star": 1.0, "m_star": 1.0, "teff": 5700.0, "ruwe": 1.0},
            }
            row = {"host": host, "case_id": "ninv_999001", "arm": "N_inv"}
            job, prep = cohort_run.prepare_case(row, root, scratch, sys.executable, Path(REPO_ROOT), v93=True)
            self.assertTrue(prep["transform"]["ok"])
            self.assertEqual(job["arm"], "N_inv")
            self.assertNotEqual(job["case"]["source_sha256"], lc_sha)
            self.assertNotEqual(job["case"]["tpf_sha256"], tp_sha)
            self.assertTrue(all(inv["passed"] for inv in prep["transform"]["invariants"]))


if __name__ == "__main__":
    unittest.main()
