"""Offline unit and production-path tests for V93-P2 Runs 8-10 (V93_ENGINE_TLS_MAD, threading, single-sector SDE threshold)."""
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import aldebaran as ald
from aldebaran_core import search as v93_search


def _spawn_apply_and_read(cfg):
    ald.apply_run_config(cfg)
    return {
        "V93_SINGLE_SDE_THRESHOLD": ald.V93_SINGLE_SDE_THRESHOLD,
        "V93_MULTISECTOR_SDE_THRESHOLD": ald.V93_MULTISECTOR_SDE_THRESHOLD,
        "RC2_SWITCHES": sorted(ald.RC2_SWITCHES),
    }


class _FakeTLSConstants:
    R_STAR_MIN = 0.13
    R_STAR_MAX = 3.5
    M_STAR_MIN = 0.1
    M_STAR_MAX = 1.0


def _make_fake_tls_module(calls, global_result, local_fn):
    mod = ModuleType("transitleastsquares")
    mod.tls_constants = _FakeTLSConstants

    class _FakeTLS:
        def __init__(self, t, f, dy):
            self.t = t
            self.f = f
            self.dy = dy

        def power(self, **kwargs):
            calls.append(dict(kwargs))
            pmin = float(kwargs["period_min"])
            pmax = float(kwargs["period_max"])
            if pmax - pmin > 1.0:
                return global_result
            return local_fn(pmin, pmax, kwargs)

    mod.transitleastsquares = _FakeTLS
    return mod


class MadSdeFromSRTests(unittest.TestCase):
    def test_white_and_red_noise_standardization_median_zero_mad_one(self):
        rng = np.random.default_rng(20261123)
        periods = np.exp(np.linspace(np.log(0.8), np.log(13.0), 4000))
        # Red-noise baseline slope in ln P + Gaussian fluctuations + one clear peak
        trend = 0.20 + 0.08 * np.log(periods)
        sr = trend + rng.normal(0.0, 0.005, size=len(periods))
        peak_idx = 1800
        sr[peak_idx] += 0.06  # ~12 sigma above local baseline

        sde, white = v93_search.mad_sde_from_sr(sr, periods, half_width_lnp=0.25)
        self.assertEqual(len(sde), len(periods))
        self.assertAlmostEqual(float(np.median(sde)), 0.0, places=2)
        mad = 1.4826 * float(np.median(np.abs(sde - np.median(sde))))
        self.assertAlmostEqual(mad, 1.0, places=2)
        self.assertEqual(int(np.argmax(sde)), peak_idx)
        self.assertGreater(float(sde[peak_idx]), 9.0)

        # Invariant to positive affine rescaling (as TLS power_raw is an affine rescaling of SR)
        sde_scaled, _ = v93_search.mad_sde_from_sr(5.0 * sr - 1.23, periods, half_width_lnp=0.25)
        np.testing.assert_allclose(sde, sde_scaled, rtol=1e-6, atol=1e-6)

    def test_handles_scalar_flat_and_nan_sr(self):
        periods = np.exp(np.linspace(np.log(1.0), np.log(10.0), 500))
        sde_scalar, _ = v93_search.mad_sde_from_sr(0.0, periods)
        self.assertTrue(np.all(sde_scalar == 0.0))
        self.assertEqual(len(sde_scalar), len(periods))

        sde_flat, _ = v93_search.mad_sde_from_sr(np.ones_like(periods), periods)
        self.assertTrue(np.all(sde_flat == 0.0))

        sr_nan = np.ones_like(periods) * 0.5 + np.linspace(0.0, 0.01, len(periods))
        sr_nan[10:20] = np.nan
        sde_nan, _ = v93_search.mad_sde_from_sr(sr_nan, periods)
        self.assertTrue(np.all(np.isfinite(sde_nan)))


class TlsMadSearchTests(unittest.TestCase):
    def test_native_top3_ephemerides_and_global_sde_preserved(self):
        rng = np.random.default_rng(42)
        t = np.arange(0.0, 27.0, 2.0 / 1440.0)
        f = 1.0 + rng.normal(0.0, 2e-4, size=len(t))
        dy = np.full_like(f, 2e-4)

        periods = np.exp(np.linspace(np.log(0.8), np.log(13.0), 2000))
        sr = 0.5 + rng.normal(0.0, 0.002, size=len(periods))
        idx1, idx2, idx3 = 300, 950, 1750
        sr[idx1] += 0.030  # rank 1 (~15 sigma)
        sr[idx2] += 0.022  # rank 2 (~11 sigma)
        sr[idx3] += 0.018  # rank 3 (~9 sigma)
        p1, p2, p3 = float(periods[idx1]), float(periods[idx2]), float(periods[idx3])

        global_res = SimpleNamespace(
            periods=periods,
            SR=sr,
            power=np.full_like(periods, 999.0),  # stock std power must NOT be used
            period=p1,
            duration=0.123,
            T0=1.456,
            depth=0.9985,  # bottom-of-transit flux -> depth_frac = 0.0015 (1500 ppm)
        )

        def local_fn(pmin, pmax, kwargs):
            mid = 0.5 * (pmin + pmax)
            if abs(mid - p2) / p2 < 0.02:
                return SimpleNamespace(
                    periods=np.array([p2]),
                    SR=np.array([0.9]),
                    power=np.array([2.5]),  # low narrow-window power MUST NOT overwrite global mad_sde!
                    period=p2 * 1.0002,
                    duration=0.145,
                    T0=2.345,
                    depth=0.9990,  # 1000 ppm
                )
            raise RuntimeError("synthetic local TLS failure on rank 3")

        calls = []
        fake_mod = _make_fake_tls_module(calls, global_res, local_fn)
        with patch.dict(sys.modules, {"transitleastsquares": fake_mod}):
            res, mad_sde = v93_search.tls_mad_search(
                t, f, dy, 0.8, 13.0, 1.0, 1.0, max_peaks=3, threads=1,
            )

        # Global MAD-SDE must be computed from r.SR, not stock r.power (999.0), and not overwritten by local power (2.5)
        expected_sde, _ = v93_search.mad_sde_from_sr(sr, periods, half_width_lnp=0.25)
        np.testing.assert_allclose(mad_sde, expected_sde, rtol=1e-12, atol=1e-12)
        self.assertGreater(float(mad_sde[idx2]), 7.0)
        self.assertAlmostEqual(float(res.power[idx2]), float(expected_sde[idx2]), places=10)

        # Rank 1: native global TLS ephemeris, depth_frac = 1.0 - r.depth
        self.assertEqual(res.peak_ephemeris_source[idx1], "tls_global")
        self.assertAlmostEqual(float(res.duration[idx1]), 0.123, places=6)
        self.assertAlmostEqual(float(res.transit_time[idx1]), 1.456, places=6)
        self.assertAlmostEqual(float(res.depth[idx1]), 0.0015, places=6)

        # Rank 2: native local TLS ephemeris, depth_frac = 1.0 - r_loc.depth
        self.assertEqual(res.peak_ephemeris_source[idx2], "tls_local")
        self.assertAlmostEqual(float(res.duration[idx2]), 0.145, places=6)
        self.assertAlmostEqual(float(res.transit_time[idx2]), 2.345, places=6)
        self.assertAlmostEqual(float(res.depth[idx2]), 0.0010, places=6)

        # Rank 3: explicit non-silent box fallback telemetry when local TLS raises
        self.assertEqual(res.peak_ephemeris_source[idx3], "box_fallback:RuntimeError")
        self.assertGreater(float(res.duration[idx3]), 0.0)

        # Thread count propagated to every TLS call
        self.assertGreaterEqual(len(calls), 2)
        self.assertTrue(all(c["use_threads"] == 1 for c in calls))

    def test_real_tls_230_mad_sde_and_native_ephemeris(self):
        rng = np.random.default_rng(20261123)
        t = np.arange(0.0, 27.0, 2.0 / 1440.0)
        f = 1.0 + rng.normal(0.0, 3e-4, size=len(t))
        dy = np.full_like(f, 3e-4)
        p_true, t0_true, dur_true, dep_true = 3.45, 1.25, 0.12, 1.5e-3
        ph = ((t - t0_true + 0.5 * p_true) % p_true) - 0.5 * p_true
        f[np.abs(ph) <= 0.5 * dur_true] -= dep_true

        res, mad_sde = v93_search.tls_mad_search(t, f, dy, 1.5, 8.0, 1.0, 1.0, max_peaks=3, threads=1)
        self.assertAlmostEqual(float(np.median(mad_sde)), 0.0, places=1)
        mad = 1.4826 * float(np.median(np.abs(mad_sde - np.median(mad_sde))))
        self.assertAlmostEqual(mad, 1.0, places=1)
        best_idx = int(np.argmax(mad_sde))
        self.assertLess(abs(float(res.period[best_idx]) - p_true) / p_true, 0.01)
        self.assertGreater(float(mad_sde[best_idx]), 10.0)
        self.assertEqual(res.peak_ephemeris_source[best_idx], "tls_global")
        self.assertAlmostEqual(float(res.depth[best_idx]), dep_true, delta=5e-4)
        self.assertGreater(float(res.duration[best_idx]), 0.05)


class AldebaranWiringAndThresholdsTests(unittest.TestCase):
    def test_switch_defaults_and_mutual_exclusion(self):
        self.assertIn("V93_ENGINE_TLS_MAD", ald.V93_SWITCH_NAMES)
        self.assertNotIn("V93_ENGINE_TLS_MAD", ald.RC2_SWITCHES)
        self.assertEqual(ald.RC2_SWITCHES, frozenset({"A2", "ARCHIVAL_COVERAGE", "V_SHAPE_FLAG", "DEPTH_UPPER"}))
        self.assertIsNone(ald.V93_SINGLE_SDE_THRESHOLD)

        saved = ald.RC2_SWITCHES
        try:
            ald.RC2_SWITCHES = frozenset({"V93_ENGINE_BLS", "V93_ENGINE_TLS_MAD"})
            with self.assertRaises(ValueError):
                ald.rc2_switches()
            ald.RC2_SWITCHES = frozenset({"V93_ENGINE_TLS", "V93_ENGINE_TLS_MAD"})
            with self.assertRaises(ValueError):
                ald.rc2_switches()
            ald.RC2_SWITCHES = frozenset({"V93_ENGINE_TLS_MAD"})
            self.assertIn("V93_ENGINE_TLS_MAD", ald.rc2_switches())
        finally:
            ald.RC2_SWITCHES = saved

    def test_tls_threads_guard_prevents_oversubscription(self):
        with patch.dict(os.environ, {"PBS_NCPUS": "4", "OMP_NUM_THREADS": "1"}, clear=False):
            os.environ.pop("ALDEBARAN_TLS_THREADS", None)
            self.assertEqual(ald._v93_tls_threads(), 1)
        with patch.dict(os.environ, {"PBS_NCPUS": "4", "OMP_NUM_THREADS": "1", "ALDEBARAN_TLS_THREADS": "2"}, clear=False):
            self.assertEqual(ald._v93_tls_threads(), 2)
        with patch.dict(os.environ, {"PBS_NCPUS": "4", "OMP_NUM_THREADS": "4", "ALDEBARAN_TLS_THREADS": "1"}, clear=False):
            self.assertEqual(ald._v93_tls_threads(), 1)
        with patch.dict(os.environ, {"PBS_NCPUS": "3", "OMP_NUM_THREADS": "4"}, clear=False):
            os.environ.pop("ALDEBARAN_TLS_THREADS", None)
            self.assertEqual(ald._v93_tls_threads(), 3)

    def test_v93_power_dispatches_tls_mad_with_thread_guard(self):
        scan = SimpleNamespace(
            switches=frozenset({"V93_ENGINE_TLS_MAD", "V93_SEARCH_GRID"}),
            t_bls=np.linspace(0.0, 20.0, 200),
            flat_f_bls=np.ones(200),
            flat_ferr_bls=np.full(200, 1e-3),
            star_info_cache={"has_params": True, "r_star": 1.0, "m_star": 1.0},
        )
        fake_res = SimpleNamespace(period=np.array([2.0]), power=np.array([9.0]),
                                   duration=np.array([0.1]), transit_time=np.array([0.5]), depth=np.array([1e-3]))
        seen = {}

        def fake_tls_mad(*args, **kwargs):
            seen.update(kwargs)
            return fake_res, np.array([9.0])

        with patch.dict(os.environ, {"PBS_NCPUS": "4", "OMP_NUM_THREADS": "1"}, clear=False):
            os.environ.pop("ALDEBARAN_TLS_THREADS", None)
            with patch.object(v93_search, "tls_mad_search", side_effect=fake_tls_mad):
                res, sde = ald._v93_power(scan, np.array([2.0]), np.array([0.1]), 0.8, 10.0)
        self.assertIs(res, fake_res)
        self.assertEqual(seen["threads"], 1)
        self.assertEqual(seen["max_peaks"], ald.MAX_PEAKS_PER_STAR)
        self.assertEqual(float(sde[0]), 9.0)

    def test_single_sde_threshold_default_override_and_spawn_forwarding(self):
        saved_single = ald.V93_SINGLE_SDE_THRESHOLD
        saved_multi = ald.V93_MULTISECTOR_SDE_THRESHOLD
        saved_sw = ald.RC2_SWITCHES
        try:
            ald.V93_SINGLE_SDE_THRESHOLD = None
            os.environ.pop("V93_SINGLE_SDE_THRESHOLD", None)
            host_default = ald._HostScan("999001", "test", None, None, ald.RC2_SWITCHES)
            self.assertEqual(host_default.sde_min, 6.0)

            ald.V93_SINGLE_SDE_THRESHOLD = 7.5
            ald.V93_MULTISECTOR_SDE_THRESHOLD = 9.0
            host_override = ald._HostScan("999002", "test", None, None, ald.RC2_SWITCHES)
            self.assertEqual(host_override.sde_min, 7.5)

            cfg = ald.run_config()
            self.assertEqual(cfg["V93_SINGLE_SDE_THRESHOLD"], 7.5)
            self.assertEqual(cfg["V93_MULTISECTOR_SDE_THRESHOLD"], 9.0)

            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(1) as pool:
                child = pool.apply(_spawn_apply_and_read, (cfg,))
            self.assertEqual(child["V93_SINGLE_SDE_THRESHOLD"], 7.5)
            self.assertEqual(child["V93_MULTISECTOR_SDE_THRESHOLD"], 9.0)

            with tempfile.TemporaryDirectory(prefix="runs8-bound-") as td:
                ald.init_aldebaran_bound_run(td, "test_run_single_thr", active_sector=1, targets=["999001"])
                import run_identity as _ri
                ald.V93_SINGLE_SDE_THRESHOLD = 8.0
                with self.assertRaisesRegex(_ri.RunIdentityError, "STALE_CONFIG_SHA256"):
                    ald.init_aldebaran_bound_run(td, "test_run_single_thr", active_sector=1, targets=["999001"])
        finally:
            ald.V93_SINGLE_SDE_THRESHOLD = saved_single
            ald.V93_MULTISECTOR_SDE_THRESHOLD = saved_multi
            ald.RC2_SWITCHES = saved_sw


if __name__ == "__main__":
    unittest.main()
