"""V93-P0-DELTA: deep transits survive the Tier 2 (pleiades) and LOYO clipping, and M1 injections can be serialized
once and read back SHA256-bound (Item 46). Offline: synthetic light curves, mocked archive calls, fixture hosts."""
import contextlib
import copy
import io
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
os.environ.setdefault('ALDEBARAN_OFFLINE', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
import loyo_validator  # noqa: E402
import pleiades  # noqa: E402
import run_identity as ri  # noqa: E402
from ephemeris_contract import fold_phase_centered  # noqa: E402
from m_harness import cohort_run as cr, sharded_run as sr  # noqa: E402
import test_char_pleiades_deep_vet as char  # noqa: E402
from test_m_harness_cohort_run import make_fixture  # noqa: E402

CAD = 2.0 / 1440.0


def light_curve(seed, start, span, period, t0, dur_d, depth, sigma, trend=0.0):
    """Box transit of the given depth on white noise sigma (optional slow sinusoidal trend)."""
    rng = np.random.default_rng(seed)
    t = start + np.arange(0.0, span, CAD)
    f = 1.0 + rng.normal(0.0, sigma, t.size) + trend * np.sin(2 * np.pi * t / 5.0)
    in_tr = np.abs(fold_phase_centered(t, t0, period, in_days=True)) <= 0.5 * dur_d
    f[in_tr] -= depth
    return t, f, in_tr


def outliers(t, period, t0, dur_d, sigma, rng_seed):
    """Indices of 6 isolated out-of-transit cadences: 3 flares (+10 sigma) and 3 single glitches (-20 sigma)."""
    far = np.flatnonzero(np.abs(fold_phase_centered(t, t0, period, in_days=True)) > 3.0 * dur_d)
    pick = np.random.default_rng(rng_seed).choice(far, 6, replace=False)
    return pick[:3], pick[3:]


def old_pleiades_clip(t, f):
    """The frozen v9.2 pleiades.py clip (claude/v93-w0-1, lines 617-621), kept here only as the equivalence reference."""
    med_raw = float(np.nanmedian(f))
    mad_raw = float(1.4826 * np.nanmedian(np.abs(f - med_raw)) + 1e-12)
    clean_clip = (f < (med_raw + 4.0 * mad_raw)) & (f > (med_raw - 8.0 * mad_raw))
    return clean_clip


# ------------------------------------------------------------------------------------------------ (1) pleiades
class PleiadesDeepTransitTests(unittest.TestCase):
    P, T0, DUR, SIGMA = 3.1, 2001.05, 0.12, 1000e-6

    def deep_case(self, depth=0.02):
        t, f, in_tr = light_curve(5, 2000.0, 27.0, self.P, self.T0, self.DUR, depth, self.SIGMA)
        flares, glitches = outliers(t, self.P, self.T0, self.DUR, self.SIGMA, 9)
        f[flares] += 10 * self.SIGMA
        f[glitches] -= 20 * self.SIGMA
        return t, f, in_tr, flares, glitches

    def test_deep_transit_kept_flares_and_glitches_removed(self):
        t, f, in_tr, flares, glitches = self.deep_case(0.02)   # 20,000 ppm = 20 sigma > 12 MAD
        self.assertLess(-0.02, -12 * self.SIGMA)
        self.assertFalse(old_pleiades_clip(t, f)[in_tr].any(), 'reference: the old clip removes every in-transit cadence')
        t2, f2 = pleiades._clip_flux_preserving_transits(t, f, self.T0, self.P, self.DUR)
        kept = np.isin(t, t2)
        self.assertTrue(kept[in_tr].all(), 'every in-transit cadence must survive')
        self.assertFalse(kept[flares].any(), 'flares must be clipped')
        self.assertFalse(kept[glitches].any(), 'out-of-transit -20 sigma glitches must be clipped')
        self.assertEqual(int((~kept).sum()), 6)
        depth = 1.0 - np.median(f2[np.isin(t2, t[in_tr])])
        self.assertAlmostEqual(depth, 0.02, delta=3 * self.SIGMA / np.sqrt(in_tr.sum()) + 1e-4)

    def test_kept_set_differs_from_old_only_at_deep_in_window_cadences(self):
        """Any input: new keep = old keep plus in-window cadences below -8 MAD (and nothing else)."""
        for depth in (0.0005, 0.002, 0.0072, 0.02):
            with self.subTest(depth=depth):
                t, f, _, _, _ = self.deep_case(depth)
                old = old_pleiades_clip(t, f)
                kept = np.isin(t, pleiades._clip_flux_preserving_transits(t, f, self.T0, self.P, self.DUR)[0])
                med = np.median(f)
                mad = 1.4826 * np.median(np.abs(f - med)) + 1e-12
                window = np.abs(fold_phase_centered(t, self.T0, self.P, in_days=True)) <= 0.65 * self.DUR
                self.assertTrue((kept | ~old).all())
                np.testing.assert_array_equal(kept & ~old, window & (f <= med - 8 * mad) & (f < med + 4 * mad))

    def test_shallow_transit_identical_to_old_clip(self):
        """Below 8 MAD with no in-transit cadence beyond -8 MAD: exactly the old cadence set."""
        t, f, in_tr, _, _ = self.deep_case(0.004)   # 4 sigma
        med = np.median(f)
        mad = 1.4826 * np.median(np.abs(f - med)) + 1e-12
        self.assertFalse((f[in_tr] <= med - 8 * mad).any())
        t2, f2 = pleiades._clip_flux_preserving_transits(t, f, self.T0, self.P, self.DUR)
        old = old_pleiades_clip(t, f)
        np.testing.assert_array_equal(t2, t[old])
        np.testing.assert_array_equal(f2, f[old])

    def test_deep_transit_through_deep_vet_target(self):
        """Production path (mocked archive, as the characterization tests), 5,000 to 20,000 ppm on 300 ppm noise.
        The old clip erased these transits (fitted depth about 120 ppm, SUSPECT). The fitted limb-darkened depth of
        a box transit stays 7 to 12 percent low (2000 ppm fixture: 0.93); that model bias is outside this task."""
        for depth in (5000.0, 10000.0, 20000.0):
            with self.subTest(depth_ppm=depth):
                result, written, _ = char.run_vet(char.two_sectors(depth=depth * 1e-6), char.candidate(depth_ppm=depth))
                self.assertEqual(result['operational_status'], 'SUCCESS')
                self.assertEqual(result['fit_status'], 'CONVERGED')
                self.assertTrue(result['disposition'].startswith('TIER-2 HEURISTIC SCREEN PASS'), result['disposition'])
                self.assertGreater(result['fitted_depth_ppm'], 0.85 * depth)
                self.assertLess(result['fitted_depth_ppm'], 1.05 * depth)
                self.assertAlmostEqual(result['refined_period_days'], char.PERIOD, delta=1e-3)
                self.assertAlmostEqual(result['refined_t0_btjd'], 2001.2985, delta=0.01)
                self.assertTrue(written)


# ------------------------------------------------------------------------------------------------ (2) LOYO
def fake_search(sectors):
    items = []
    for sec, (yr, start) in sectors.items():
        t, f, _ = light_curve(100 + sec, start, 27.0, LoyoDeepTransitTests.P, LoyoDeepTransitTests.T0,
                              LoyoDeepTransitTests.DUR_H / 24, LoyoDeepTransitTests.DEPTH, LoyoDeepTransitTests.SIGMA,
                              trend=LoyoDeepTransitTests.TREND)
        flares, glitches = outliers(t, LoyoDeepTransitTests.P, LoyoDeepTransitTests.T0, LoyoDeepTransitTests.DUR_H / 24,
                                    LoyoDeepTransitTests.SIGMA, sec)
        f[flares] += 10 * LoyoDeepTransitTests.SIGMA
        f[glitches] -= 20 * LoyoDeepTransitTests.SIGMA
        lc = types.SimpleNamespace(time=types.SimpleNamespace(btjd=t), flux=types.SimpleNamespace(value=f * 1000.0),
                                   flux_err=types.SimpleNamespace(value=np.full(t.size, LoyoDeepTransitTests.SIGMA * 1000.0)))
        items.append(types.SimpleNamespace(mission=[f'TESS Sector {sec}'], year=[yr], author=['SPOC'], exptime=[120],
                                           download=(lambda lc=lc: lc)))
    return items


class LoyoDeepTransitTests(unittest.TestCase):
    P, T0, DUR_H, DEPTH, SIGMA = 2.5, 1326.0, 2.4, 0.015, 1000e-6   # 15,000 ppm = 15 sigma
    TREND = 5e-4   # slow variability for the Savitzky-Golay step; the 5 sigma clip runs before detrending

    def sector(self, seed=1, start=1325.0):
        t, f, in_tr = light_curve(seed, start, 27.0, self.P, self.T0, self.DUR_H / 24, self.DEPTH, self.SIGMA, trend=self.TREND)
        flares, glitches = outliers(t, self.P, self.T0, self.DUR_H / 24, self.SIGMA, seed)
        f[flares] += 10 * self.SIGMA
        f[glitches] -= 20 * self.SIGMA
        return t, f * 1000.0, np.full(t.size, self.SIGMA * 1000.0), in_tr, flares, glitches

    def check_clean(self, with_ephemeris, seed=1, start=1325.0):
        t, f, e, in_tr, flares, glitches = self.sector(seed=seed, start=start)
        kw = dict(p_nom=self.P, t0_nom=self.T0, dur_hours=self.DUR_H) if with_ephemeris else {}
        tc, fc, ec = loyo_validator.robust_tukey_clean(t, f, e, window_days=0.5, **kw)
        kept = np.isin(t, tc)
        self.assertTrue(kept[in_tr].all(), 'every in-transit cadence must survive the clip')
        self.assertFalse(kept[flares].any(), 'flares must be clipped')
        self.assertEqual(not kept[glitches].any(), with_ephemeris,
                         'single -20 sigma glitches are clipped only outside a known transit window')
        return tc, fc

    # Depth and phase are read with evaluate_holdout_sector (median in/out of transit, box timing search). The
    # unchanged fit_ephemeris is not used as evidence: its Nelder-Mead stops near its start on this fixture
    # (reported as a separate finding in agent_exchange/v93_p0_delta/REPORT.md).
    def holdout(self, tc, fc):
        m = loyo_validator.evaluate_holdout_sector(tc, fc, np.ones_like(fc), self.T0, self.P, self.DUR_H, self.DEPTH)
        self.assertEqual(m['status'], 'SUCCESS')
        self.assertLessEqual(abs(m['time_offset_min']), 2.0, 'phase within one 2-min cadence')
        return m

    def test_without_ephemeris_keeps_transit_backward_compatible_signature(self):
        tc, fc = self.check_clean(False)
        m = self.holdout(tc, fc)
        # Without an ephemeris the Savitzky-Golay trend still absorbs part of the transit (about 26 percent here),
        # as before; the cadences themselves are no longer erased.
        self.assertGreater(m['depth_ratio'], 0.5)

    def test_with_ephemeris_recovers_depth_and_phase(self):
        for seed, start in ((1, 1325.0), (2, 2061.0)):
            with self.subTest(seed=seed):
                tc, fc = self.check_clean(True, seed=seed, start=start)
                self.assertAlmostEqual(self.holdout(tc, fc)['depth_ratio'], 1.0, delta=0.03)

    def test_transit_offset_from_nominal_ephemeris_is_still_protected(self):
        """A holdout transit up to one duration away from the trained ephemeris (the timing search range of
        evaluate_holdout_sector) keeps every cadence, so its offset can be measured."""
        t, f, e, in_tr, _, _ = self.sector()
        for shift_h in (-self.DUR_H, -0.6 * self.DUR_H, 0.6 * self.DUR_H, self.DUR_H):
            with self.subTest(shift_hours=shift_h):
                tc, fc, _ = loyo_validator.robust_tukey_clean(t, f, e, 0.5, self.P, self.T0 + shift_h / 24, self.DUR_H)
                self.assertTrue(np.isin(t[in_tr], tc).all())

    def test_run_loyo_tic_passes_ephemeris_and_folds_recover_depth(self):
        sectors = {1: (2018, 1325.0), 28: (2020, 2061.0), 104: (2026, 3600.0), 105: (2026, 3628.0)}
        metrics, calls = [], []
        real_eval, real_clean = loyo_validator.evaluate_holdout_sector, loyo_validator.robust_tukey_clean

        def clean(*a, **k):
            calls.append(k)
            return real_clean(*a, **k)

        with mock.patch.object(loyo_validator.lk, 'search_lightcurve', return_value=fake_search(sectors)), \
                mock.patch.object(loyo_validator, 'robust_tukey_clean', side_effect=clean), \
                mock.patch.object(loyo_validator, 'evaluate_holdout_sector',
                                  side_effect=lambda *a, **k: metrics.append(real_eval(*a, **k)) or metrics[-1]), \
                mock.patch.object(loyo_validator.plt, 'savefig'), \
                mock.patch.object(loyo_validator.pd.DataFrame, 'to_csv'), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(loyo_validator.run_loyo_tic(1, self.P, self.T0, self.DUR_H, self.DEPTH * 1e6))
        self.assertEqual(calls, [dict(window_days=0.5, p_nom=self.P, t0_nom=self.T0, dur_hours=self.DUR_H)] * 4)
        self.assertEqual(len(metrics), 3)
        for m in metrics:
            self.assertEqual(m['status'], 'SUCCESS')
            self.assertAlmostEqual(m['depth_ratio'], 1.0, delta=0.05)
            self.assertLessEqual(abs(m['time_offset_min']), 3.0)


# ------------------------------------------------------------------------------------------------ (3) serialized M1
class SerializedM1Tests(unittest.TestCase):
    """One fixture: live serial run, a materialized bundle, then serial and 3-shard runs from the bundle with an
    injection interpreter that does not exist (any prepare-injection call would fail the M1 cases)."""

    @classmethod
    def setUpClass(cls):
        from m_harness import serialized_m1 as sm1
        cls.sm1 = sm1
        cls.tmp = Path(tempfile.mkdtemp(prefix='p0-delta-m1-'))
        cls.ald, args = make_fixture(cls.tmp)
        cls.args = args
        cls.live = cr.run(cls.ald, **dict(args, out=cls.tmp / 'live', scratch_root=cls.tmp / 'scratch_live'))
        cls.bundle = cls.tmp / 'bundle'
        cls.bundle_json = sm1.materialize_m1_bundle(manifest_path=args['manifest_path'], draws_dir=args['draws_dir'],
                                                    root=args['root'], config_path=args['config_path'],
                                                    bundle_dir=cls.bundle)
        cls.bad_config = cls.tmp / 'config_no_injection_python.json'
        cr.save(cls.bad_config, dict(cr.read(args['config_path']), injection_python=str(cls.tmp / 'no_such_python')))
        cls.bundled_args = dict(args, config_path=cls.bad_config, serialized_m1_dir=cls.bundle)
        cls.injection_calls = []
        real_run = cr.subprocess.run

        def record(cmd, *a, **k):
            cls.injection_calls.append(list(map(str, cmd)))
            return real_run(cmd, *a, **k)

        with mock.patch.object(cr.subprocess, 'run', side_effect=record):
            cls.serial = cr.run(cls.ald, **dict(cls.bundled_args, out=cls.tmp / 'bundled', scratch_root=cls.tmp / 'scratch_b'))
        cls.sharded = sr.run_sharded(cls.ald, n_shards=3, **dict(cls.bundled_args, out=cls.tmp / 'sharded',
                                                                 scratch_root=cls.tmp / 'scratch_s'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def m1_ids(self):
        return [r['case_id'] for r in self.live['ledger'] if r['arm'] == 'M1' and r['attempts']]

    def detector_records(self, out):
        """Detector records without runtime_s and with the input root cut from paths (live scratch vs bundle)."""
        records = {}
        for cid in self.m1_ids():
            record = dict(cr.read(Path(out) / 'attempts' / cid / '0001' / 'result.json')['item']['record'])
            record.pop('runtime_s')
            # routing.run_case lists these by sorted mast_*.json file name, which follows the input path; the
            # consumed list (read order) is compared unsorted.
            record['routing'] = dict(record['routing'], production_sha256_records=sorted(
                record['routing']['production_sha256_records'], key=lambda m: (m['sha256'], m['size_bytes'])))
            text = re.sub(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?\+00:00', '<time>', json.dumps(record, sort_keys=True))
            records[cid] = re.sub(r'"[^"]*?[\\/]+(m1_\d+_b\d+_s\d+[\\/]+)', r'"<root>/\1', text)
        return records

    def test_bundle_has_every_m1_case_with_bound_metadata(self):
        self.assertGreater(len(self.m1_ids()), 0)
        self.assertEqual(sorted(self.bundle_json['cases']), sorted(self.m1_ids()))
        config = cr.read(self.args['config_path'])
        self.assertEqual(self.bundle_json['manifest_sha256'], config['manifest_sha256'])
        for cid, entry in self.bundle_json['cases'].items():
            for key in ('tic_id', 'sector', 'draw_seed', 'snr_bin_index', 'slot', 'draw_sha256', 'draw_file_sha256', 'originals'):
                self.assertIn(key, entry)
            self.assertIs(entry['prepared']['fidelity']['passed'], True)
            self.assertIs(entry['prepared']['model_check']['passed'], True)
            self.assertEqual(entry['prepared']['case']['known_transits'], [])
        self.assertEqual(sorted(p.name for p in self.bundle.iterdir()), sorted(self.m1_ids() + ['m1_bundle.json']))
        self.assertFalse(list(self.bundle.rglob('*.partial')))
        report = self.sm1.verify_m1_bundle(manifest_path=self.args['manifest_path'], draws_dir=self.args['draws_dir'],
                                           config_path=self.args['config_path'], bundle_dir=self.bundle)
        self.assertEqual(report['n_cases'], len(self.m1_ids()))

    def test_bundled_runs_equal_live_run_without_injection_interpreter(self):
        self.assertFalse([c for c in self.injection_calls if 'prepare-injection' in c])
        for result in (self.serial, self.sharded):
            self.assertEqual(result['tables'], self.live['tables'])
            self.assertEqual(result['ledger'], self.live['ledger'])
            self.assertEqual(result['noise_gate'], self.live['noise_gate'])
        self.assertTrue(all(r['status'] not in ('ERROR', 'SKIP_NO_DATA') for r in self.serial['ledger'] if r['arm'] == 'M1'))
        self.assertEqual(self.detector_records(self.tmp / 'bundled'), self.detector_records(self.tmp / 'live'))
        for cid in self.m1_ids():
            live = cr.read(self.tmp / 'live' / 'attempts' / cid / '0001' / 'prepared.json')
            bundled = cr.read(self.tmp / 'bundled' / 'attempts' / cid / '0001' / 'prepared.json')
            self.assertEqual(bundled['case'], live['case'])
            self.assertEqual(bundled['preparation'], live['preparation'])
        self.assertEqual(cr.read(self.tmp / 'sharded' / 'tables.json')['tables'], cr.read(self.tmp / 'live' / 'tables.json')['tables'])

    def test_live_bytes_equal_serialized_bytes(self):
        """Fresh live injection of every case reproduces the serialized FITS SHA256 on this CPU."""
        config = cr.read(self.args['config_path'])
        manifest, _, draws, _, _ = cr.load_inputs(self.args['manifest_path'], self.args['draws_dir'], config)
        for row in self.sm1._m1_rows(manifest, draws):
            with tempfile.TemporaryDirectory(dir=self.tmp) as scratch:
                job, prepared = cr.prepare_case(row, self.args['root'], Path(scratch), config['injection_python'], self.args['repo'])
            self.assertEqual(prepared['case'], self.bundle_json['cases'][row['case_id']]['prepared']['case'])

    def test_default_none_keeps_previous_config_and_inputs(self):
        common = {k: v for k, v in self.args.items()}
        out = self.check_inputs(common)
        self.assertEqual(out[0], cr.read(self.args['config_path']))
        self.assertNotIn('serialized_m1', out[0])
        self.assertFalse([p for p in out[5] if p.endswith('m1_bundle.json')])
        bound = self.check_inputs(dict(common, serialized_m1_dir=self.bundle))
        self.assertEqual(bound[0]['serialized_m1']['bundle_sha256'], ri.sha256_file(self.bundle / 'm1_bundle.json'))
        self.assertEqual(bound[5][-1], str(self.bundle.resolve() / 'm1_bundle.json'))

    def check_inputs(self, args):
        return cr.check_run_inputs(**dict(args, out=self.tmp / 'inputs_only', scratch_root=self.tmp / 'scratch_inputs'))

    # Negative controls: each on a disposable copy of the bundle, all fail closed with ControlFailure.
    @contextlib.contextmanager
    def bundle_copy(self):
        dst = Path(tempfile.mkdtemp(prefix='bundle-copy-', dir=self.tmp))
        shutil.rmtree(dst)
        shutil.copytree(self.bundle, dst)
        try:
            yield dst
        finally:
            shutil.rmtree(dst, ignore_errors=True)

    def edit_json(self, bundle, change):
        data = cr.read(bundle / 'm1_bundle.json')
        change(data, next(iter(data['cases'].values())))
        cr.save(bundle / 'm1_bundle.json', data)

    def verify(self, bundle):
        return self.sm1.verify_m1_bundle(manifest_path=self.args['manifest_path'], draws_dir=self.args['draws_dir'],
                                         config_path=self.args['config_path'], bundle_dir=bundle)

    def assert_refused(self, bundle, message):
        with self.assertRaises(cr.ControlFailure) as ctx:
            self.verify(bundle)
        self.assertIn(message, str(ctx.exception))

    def flip_byte(self, path):
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 0x01
        path.write_bytes(bytes(data))

    def test_corrupted_lightcurve_or_tpf_byte_is_refused(self):
        case = next(iter(self.bundle_json['cases'].values()))['prepared']['case']
        for label, rel in (('lc', case['lightcurves'][0]['path']), ('tpf', case['tpf_fits'])):
            with self.subTest(file=label), self.bundle_copy() as b:
                self.flip_byte(b / rel)
                self.assert_refused(b, 'INPUT_HASH_MISMATCH')

    def test_corrupted_byte_refused_inside_the_driver(self):
        with self.bundle_copy() as b:
            case = next(iter(self.bundle_json['cases'].values()))['prepared']['case']
            self.flip_byte(b / case['source_fits'])
            with self.assertRaisesRegex(cr.ControlFailure, 'INPUT_HASH_MISMATCH'):
                cr.run(self.ald, **dict(self.bundled_args, serialized_m1_dir=b, out=self.tmp / 'corrupt_run',
                                        scratch_root=self.tmp / 'scratch_corrupt'))

    def test_metadata_tampering_is_refused(self):
        cases = [
            ('manifest_sha256', lambda d, e: d.update(manifest_sha256='0' * 64), 'SERIALIZED_M1_MANIFEST_MISMATCH'),
            ('injection_design', lambda d, e: d['injection_design'].update(seed_base=12345), 'SERIALIZED_M1_MANIFEST_MISMATCH'),
            ('originals', lambda d, e: e['originals'].__setitem__(0, 'f' * 64), 'SERIALIZED_M1_ENTRY_MISMATCH'),
            ('draw_seed', lambda d, e: e.update(draw_seed=e['draw_seed'] + 1), 'SERIALIZED_M1_ENTRY_MISMATCH'),
            ('draw_sha256', lambda d, e: e.update(draw_sha256='0' * 64), 'SERIALIZED_M1_ENTRY_MISMATCH'),
            ('tic_id', lambda d, e: e.update(tic_id='1'), 'SERIALIZED_M1_ENTRY_MISMATCH'),
            ('truth_leak', lambda d, e: e['prepared']['case'].update(truth=dict(period=1.0)), 'DETECTOR_TRUTH_LEAK'),
            ('fidelity_false', lambda d, e: e['prepared']['fidelity'].update(passed=False), 'FIDELITY_OR_MODEL_NOT_PASSED'),
            ('fidelity_string', lambda d, e: e['prepared']['fidelity'].update(passed='true'), 'FIDELITY_OR_MODEL_NOT_PASSED'),
            ('model_false', lambda d, e: e['prepared']['model_check'].update(passed=False), 'FIDELITY_OR_MODEL_NOT_PASSED'),
            ('missing_case', lambda d, e: d['cases'].pop(e['case_id']), 'SERIALIZED_M1_CASE_MISSING'),
        ]
        for label, change, message in cases:
            with self.subTest(change=label), self.bundle_copy() as b:
                self.edit_json(b, change)
                self.assert_refused(b, message)
                with self.assertRaisesRegex(cr.ControlFailure, message):   # refused at run start, before any case
                    self.check_inputs(dict(self.args, serialized_m1_dir=b))

    def test_bundle_changed_after_binding_is_refused(self):
        with self.bundle_copy() as b:
            config = cr.read(self.args['config_path'])
            manifest, _, draws, _, _ = cr.load_inputs(self.args['manifest_path'], self.args['draws_dir'], config)
            rows = self.sm1._m1_rows(manifest, draws)
            binding = self.sm1.bind(b, config, rows)
            self.sm1.load_case(binding, rows[0])
            self.edit_json(b, lambda d, e: d.update(note='changed after binding'))
            with self.assertRaisesRegex(cr.ControlFailure, 'SERIALIZED_M1_BUNDLE_CHANGED'):
                self.sm1.load_case(binding, rows[0])

    def test_missing_bundle_and_resume_without_rewrite(self):
        with self.assertRaisesRegex(cr.ControlFailure, 'SERIALIZED_M1_BUNDLE_MISSING'):
            self.check_inputs(dict(self.args, serialized_m1_dir=self.tmp / 'no_bundle_here'))
        before = ri.sha256_file(self.bundle / 'm1_bundle.json')
        with mock.patch.object(cr, 'prepare_case', side_effect=AssertionError('materialized case regenerated')):
            again = self.sm1.materialize_m1_bundle(manifest_path=self.args['manifest_path'], draws_dir=self.args['draws_dir'],
                                                   root=self.args['root'], config_path=self.args['config_path'],
                                                   bundle_dir=self.bundle)
        self.assertEqual(again, self.bundle_json)
        self.assertEqual(ri.sha256_file(self.bundle / 'm1_bundle.json'), before)


if __name__ == '__main__':
    unittest.main()
