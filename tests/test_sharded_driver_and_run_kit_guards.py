"""V93-W0-1: OPS-38 sharded driver equivalence, OPS-39 run kit guards, 120 s SPOC archival guard, Item 46 flux
perturbation stability. Engineering path: every control runs the production code on synthetic fixtures."""
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
os.environ.setdefault('ALDEBARAN_OFFLINE', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
import run_identity as ri  # noqa: E402
from m_harness import cohort_run as cr, fixtures, injection, prodpath, routing, run_kit, sharded_run as sr  # noqa: E402
from test_m_harness_cohort_run import make_fixture  # noqa: E402
from test_m_harness_injection_routing import fixed_truth  # noqa: E402


# --------------------------------------------------------------------------------------------- (1) OPS-38
class ShardedDriverTests(unittest.TestCase):
    """One fixture: the serial driver and the 3-shard driver on the same inputs, then fail-closed merge controls."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='w0-1-sharded-'))
        cls.ald, args = make_fixture(cls.tmp)
        cls.serial_args = dict(args, out=cls.tmp / 'serial', scratch_root=cls.tmp / 'scratch_serial')
        cls.args = dict(args, out=cls.tmp / 'sharded', scratch_root=cls.tmp / 'scratch_sharded')
        cls.serial = cr.run(cls.ald, **cls.serial_args)
        cls.sharded = sr.run_sharded(cls.ald, n_shards=3, **cls.args)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def merge(self):
        return sr.merge(self.ald, n_shards=3, **self.args)

    def test_partition_is_deterministic_round_robin(self):
        self.assertEqual(sr.partition_plan(list(range(7)), 3), [[0, 3, 6], [1, 4], [2, 5]])
        self.assertEqual(sr.partition_plan(list(range(2)), 3), [[0], [1], []])
        with self.assertRaises(ValueError):
            sr.partition_plan([1], 0)

    def test_sharded_tables_and_ledger_equal_serial(self):
        self.assertEqual(len(self.serial['ledger']), 13)
        self.assertEqual(self.sharded['tables'], self.serial['tables'])
        self.assertEqual(self.sharded['ledger'], self.serial['ledger'])
        self.assertEqual(self.sharded['noise_gate'], self.serial['noise_gate'])
        saved = cr.read(self.args['out'] / 'tables.json')
        self.assertEqual(saved['tables'], cr.read(self.serial_args['out'] / 'tables.json')['tables'])
        self.assertEqual(cr.read(self.args['out'] / 'run_identity.json')['status'], 'COMPLETE')
        plan = cr.read(self.args['out'] / 'shard_plan.json')
        self.assertEqual(plan['n_shards'], 3)
        self.assertEqual(sorted(c for s in plan['shards'] for c in s), sorted(r['case_id'] for r in self.serial['ledger']))
        for k in range(3):
            self.assertEqual(cr.read(sr.shard_dir(self.args['out'], k) / 'run_identity.json')['status'], 'COMPLETE')
            self.assertTrue((self.args['scratch_root'] / f'shard_{k:03d}').is_dir())

    def test_merge_is_repeatable(self):
        self.assertEqual(self.merge()['tables'], self.serial['tables'])

    @contextlib.contextmanager
    def restored(self, *paths):
        saved = {p: p.read_bytes() for p in paths}
        try:
            yield
        finally:
            for p, data in saved.items():
                p.write_bytes(data)

    def test_missing_and_extra_shard_fail_closed(self):
        out = self.args['out']
        moved = self.tmp / 'moved_shard_001'
        shutil.move(str(sr.shard_dir(out, 1)), str(moved))
        try:
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_SET_MISMATCH'):
                self.merge()
        finally:
            shutil.move(str(moved), str(sr.shard_dir(out, 1)))
        sr.shard_dir(out, 3).mkdir()
        try:
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_SET_MISMATCH'):
                self.merge()
        finally:
            sr.shard_dir(out, 3).rmdir()
        self.assertEqual(self.merge()['tables'], self.serial['tables'])

    def test_replaced_detector_record_fails_closed(self):
        result = cr.read(sr.shard_dir(self.args['out'], 0) / 'shard_result.json')
        path = Path(next(e['detector_record_path'] for e in result['items'].values() if e['detector_record_path']))
        with self.restored(path):
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_FILE_CHANGED'):
                self.merge()
        self.assertEqual(self.merge()['tables'], self.serial['tables'])

    def test_duplicate_case_and_incomplete_shard_fail_closed(self):
        dest = sr.shard_dir(self.args['out'], 2)
        result_path, record_path = dest / 'shard_result.json', dest / 'run_identity.json'
        with self.restored(result_path, record_path):
            result, record = cr.read(result_path), cr.read(record_path)
            result['ledger'].append(result['ledger'][0])
            ri.atomic_write_json(result_path, result)
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_RESULT_CHANGED'):
                self.merge()
            # A consistent but wrong shard (hash recorded again) still fails the case bijection.
            ri.atomic_write_json(record_path, dict(record, shard_result_sha256=ri.sha256_file(result_path)))
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_CASES_MISMATCH'):
                self.merge()
            ri.atomic_write_json(record_path, dict(record, status='IN_PROGRESS'))
            with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_INCOMPLETE'):
                self.merge()
        self.assertEqual(self.merge()['tables'], self.serial['tables'])

    def test_changed_noise_gate_is_refused_by_worker_and_merge(self):
        path = self.args['out'] / 'noise_gate.json'
        with self.restored(path):
            path.write_bytes(path.read_bytes() + b'\n')
            with patch.object(cr, 'case_result', side_effect=AssertionError('case run after a changed gate')):
                with self.assertRaisesRegex(cr.ControlFailure, 'NOISE_GATE_CHANGED'):
                    sr.worker(self.ald, shard_index=0, n_shards=3, **self.args)
            with self.assertRaisesRegex(cr.ControlFailure, 'NOISE_GATE_CHANGED'):
                self.merge()

    def test_scratch_overlap_is_refused(self):
        with patch.object(cr, 'noise_pregate', side_effect=AssertionError('prepare passed its scratch check')):
            with self.assertRaisesRegex(cr.ControlFailure, 'SCRATCH_MUST_BE_SEPARATE'):
                sr.prepare(self.ald, n_shards=3, **dict(self.args, scratch_root=self.args['out'] / 'scratch'))
        root = self.tmp / 'overlap'
        with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_SCRATCH_OVERLAP'):
            sr.shard_scratch(root, 0, 2, (root / 'shard_000' / 'out',))
        with self.assertRaisesRegex(cr.ControlFailure, 'SHARD_SCRATCH_OVERLAP'):
            sr.shard_scratch(root, 1, 2, (root,))
        self.assertEqual(sr.shard_scratch(root, 1, 2, (self.tmp / 'elsewhere',)), root / 'shard_001')


# --------------------------------------------------------------------------------------------- (2) OPS-39
class RunKitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='w0-1-kit-'))
        self.manifest = self.tmp / 'run_manifest.json'
        self.frozen = self.tmp / 'frozen_manifest.json'
        self.prereg = self.tmp / 'PREREGISTRATION.md'
        self.core = self.tmp / 'core.json'
        ri.atomic_write_json(self.frozen, dict(cohorts=dict(M1=['1']), scoring_sidecars={'a.json': 'x'}))
        ri.atomic_write_json(self.manifest, dict(cohorts=dict(M1=['1']), scoring_sidecars=dict(M2=dict(path='a')),
                                                 diagnostic_strata={}, run_binding=dict(task='fixture')))
        self.prereg.write_text('fixture preregistration\n', encoding='utf-8')
        ri.atomic_write_json(self.core, dict(passed=True, cohorts={}))
        self.ois = self.tmp / 'ois'
        self.ois.mkdir()
        for name in run_kit.OIS_LISTS:
            (self.ois / name).write_text('id\n1\n', encoding='utf-8')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def preflight(self, *extra, out='preflight.json'):
        argv = ['preflight', '--core', str(self.core), '--manifest', str(self.manifest), '--prereg', str(self.prereg),
                '--frozen-manifest', str(self.frozen), '--ois-dir', str(self.ois), '--out', str(self.tmp / out), *extra]
        return run_kit.main(argv), cr.read(self.tmp / out)

    def test_p2_1_failed_preflight_is_written_and_exits_1(self):
        code, result = self.preflight()
        self.assertEqual((code, result['passed']), (0, True))
        ri.atomic_write_json(self.core, dict(passed=False))
        code, result = self.preflight(out='failed.json')
        self.assertEqual((code, result['passed'], result['core_passed']), (1, False, False))
        proc = subprocess.run([sys.executable, '-B', '-m', 'm_harness.run_kit', 'preflight', '--core', str(self.core),
                               '--manifest', str(self.manifest), '--prereg', str(self.prereg),
                               '--out', str(self.tmp / 'cli.json')], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertFalse(cr.read(self.tmp / 'cli.json')['passed'])

    def test_p2_2_preflight_binds_manifest_and_frozen_keys(self):
        _, result = self.preflight()
        self.assertEqual(result['run_manifest_sha256'], ri.sha256_file(self.manifest))
        self.assertEqual(result['preregistration_sha256'], ri.sha256_file(self.prereg))
        ri.atomic_write_json(self.manifest, dict(cohorts=dict(M1=['1', '2']), scoring_sidecars={}))
        code, result = self.preflight(out='changed.json')
        self.assertEqual(code, 1)
        self.assertEqual(result['extra']['run_manifest']['changed_non_binding_keys'], ['cohorts'])

    def bind(self, out='run_config.json', preflight='preflight.json'):
        return run_kit.bind_config(self.tmp / preflight, self.manifest, self.prereg, dict(run_id='fixture'),
                                   self.tmp / out)

    def test_p1_3_bind_config_requires_every_pass_flag(self):
        self.preflight()
        cfg = self.bind()
        self.assertEqual(cfg['manifest_sha256'], ri.sha256_file(self.manifest))
        self.assertEqual(cfg['preflight_sha256'], ri.sha256_file(self.tmp / 'preflight.json'))
        good = cr.read(self.tmp / 'preflight.json')
        bad = [dict(good, passed=False), dict(good, passed='true'), dict(good, core_passed=False),
               dict(good, extra=dict(good['extra'], passed=False)), {k: v for k, v in good.items() if k != 'extra'}]
        for i, pre in enumerate(bad):
            with self.subTest(i=i):
                ri.atomic_write_json(self.tmp / 'bad.json', pre)
                with self.assertRaisesRegex(run_kit.RunKitError, 'PREFLIGHT_NOT_PASSED'):
                    self.bind(out=f'bad_{i}.json', preflight='bad.json')
                self.assertFalse((self.tmp / f'bad_{i}.json').exists())

    def test_p2_2_bind_config_refuses_manifest_or_prereg_changed_after_preflight(self):
        self.preflight()
        with self.assertRaises(FileExistsError):
            self.bind(), self.bind()
        for path, message in ((self.manifest, 'RUN_MANIFEST_CHANGED'), (self.prereg, 'PREREGISTRATION_CHANGED')):
            with self.subTest(message=message):
                original = path.read_bytes()
                path.write_bytes(original + b'\n')
                with self.assertRaisesRegex(run_kit.RunKitError, message):
                    self.bind(out=message + '.json')
                path.write_bytes(original)

    def test_p3_1_missing_ois_list_is_reported_not_raised(self):
        (self.ois / 'kois.csv').unlink()
        (self.ois / 'tois.csv').write_bytes(b'')
        code, result = self.preflight()
        lists = result['extra']['ois_lists']['lists']
        self.assertEqual(code, 1)
        self.assertEqual(lists['kois.csv'], dict(present=False, bytes=0))
        self.assertEqual(lists['tois.csv'], dict(present=True, bytes=0))
        self.assertFalse(result['passed'])

    def test_p3_1_source_tree_requires_non_py_files(self):
        src = self.tmp / 'src'
        for rel in ('aldebaran.py', 'freeze/run_config.json', 'README.md', 'tests/test_x.py'):
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_bytes(rel.encode() + b'\n')
        ref = {p.relative_to(src).as_posix(): run_kit.hashlib.sha256(p.read_bytes()).hexdigest()
               for p in src.rglob('*') if p.is_file()}
        self.assertTrue(run_kit.check_source_tree(src, ref)['passed'])
        (src / 'README.md').unlink()
        (src / 'tests/test_x.py').unlink()
        self.assertTrue(run_kit.check_source_tree(src, ref)['passed'])   # optional documents and tests
        (src / 'freeze/run_config.json').unlink()
        check = run_kit.check_source_tree(src, ref)
        self.assertEqual((check['passed'], check['absent_required']), (False, ['freeze/run_config.json']))
        ref.pop('freeze/run_config.json')
        self.assertFalse(run_kit.check_source_tree(src, ref)['passed'])   # required even when the reference lacks it
        self.assertFalse(run_kit.check_source_tree(src, ref, required=('aldebaran.py', 'cluster/job.pbs'))['passed'])
        ref_path = self.tmp / 'ref.json'
        ri.atomic_write_json(ref_path, dict(files=ref))
        code, result = self.preflight('--source', str(src), '--source-reference', str(ref_path))
        self.assertEqual((code, result['extra']['source_tree']['absent_required']), (1, ['freeze/run_config.json']))


# --------------------------------------------------------------------------------------------- (4) 120 s SPOC
ald = prodpath.load_production()


def product(**kw):
    return SimpleNamespace(mission=['TESS Sector 80'], obsid='s0080_fixture', **kw)


BAD_PRODUCTS = [('ARCHIVAL_NON_120S_EXPTIME', dict(author='SPOC', exptime=e)) for e in (20, 200, 600, 1800)] + \
               [('ARCHIVAL_NON_SPOC_PRODUCT', dict(author=a, exptime=120)) for a in ('QLP', 'TESS-SPOC', 'TGLC')]
BAD_LCS = [('ARCHIVAL_NON_120S_EXPTIME', dict(TIMEDEL=s / 86400.0)) for s in (20, 600, 1800)] + \
          [('ARCHIVAL_NON_SPOC_PRODUCT', dict(AUTHOR='TESS-SPOC'))]


class ArchivalSpoc120Tests(unittest.TestCase):
    def test_valid_120s_spoc_values_pass(self):
        import astropy.units as u
        for p in (product(author='SPOC', exptime=120), product(author=['spoc'], exptime=np.array([120.0])),
                  product(author=np.array(['SPOC']), exptime=[120] * u.s), product(author='SPOC', exptime=2 * u.min),
                  product(author='SPOC', t_exptime=124.9), product(), MagicMock()):
            for lc in (None, object(), MagicMock(), SimpleNamespace(meta=dict(AUTHOR='SPOC', TIMEDEL=2 / 1440))):
                ald._validate_archival_spoc_120s(p, lc)

    def prepare(self, row, lc):
        arrays = np.arange(1000.0, 1010.0, 0.01)
        self.download = MagicMock(return_value=lc)
        with patch.object(ald, 'safe_download', self.download), \
             patch.object(ald, 'extract_and_stitch_arrays', return_value=(arrays, np.ones_like(arrays),
                                                                         np.full_like(arrays, 1e-4), None, None, .95)), \
             patch.object(ald, 'clip_upper_outliers', side_effect=lambda t, f, e: (t, f, e)), \
             patch.object(ald, 'piecewise_savgol_detrend', side_effect=lambda t, f, **kw: np.ones_like(f)):
            return ald._prepare_archival_product(row, '12345678', [])

    def test_prepare_refuses_non_120s_or_non_spoc_product(self):
        self.assertEqual(len(self.prepare(product(author='SPOC', exptime=120), MagicMock())), 4)
        cases = [(m, product(**kw), MagicMock()) for m, kw in BAD_PRODUCTS] + \
                [(m, product(author='SPOC', exptime=120), SimpleNamespace(meta=meta)) for m, meta in BAD_LCS]
        for message, row, lc in cases:
            with self.subTest(message=message, row=row, lc=lc):
                with self.assertRaises(ald._ArchivalProductError) as err:
                    self.prepare(row, lc)
                self.assertEqual(err.exception.stage, 'PRODUCT_CONTRACT')
                self.assertIn(message, str(err.exception.__cause__))
                # A product whose search row is already wrong is refused before any download.
                self.assertEqual(self.download.call_count, 0 if isinstance(lc, MagicMock) else 1)

    def coverage(self, row, sde=8.0, prepared=None):
        """The test_rc2_dev ARCHIVAL_COVERAGE fixture: archival sector without in-transit phase coverage."""
        t = np.linspace(1000., 1027., 2000)
        prior = np.linspace(970., 997., 2000)
        prior = prior[np.abs((prior - 1001. + 1.5) % 3. - 1.5) > .06]
        flux = np.where(np.abs((t - 1001. + 1.5) % 3. - 1.5) < .045, 1. - .001, 1.)
        patches = dict(safe_download=lambda *a, **kw: object(),
                       extract_and_stitch_arrays=lambda *a, **kw: (prior, np.ones(prior.size), np.full(prior.size, .0001),
                                                                   np.zeros(prior.size), np.zeros(prior.size), .95),
                       clip_upper_outliers=lambda t, f, e: (t, f, e),
                       piecewise_savgol_detrend=lambda t, f, **kw: np.ones_like(f),
                       vr_refine_p3=lambda *a, **kw: dict(period=3., t0=1001., n_req=1, n_grid=60, stages=1,
                                                         grid_step_d=.0002, grid_source='SINGLE'))
        if prepared is not None:
            patches['_prepare_archival_product'] = lambda *a: prepared(prior)
        with contextlib.ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(patch.object(ald, name, value))
            stack.enter_context(patch.object(ald.lk, 'search_lightcurve', return_value=[row]))
            stack.enter_context(patch.object(ald, 'RC2_SWITCHES', {'ARCHIVAL_COVERAGE'}))
            return ald.verify_multi_epoch('12345678', 106, t, flux, np.full(t.size, .0001), 3., 1001., .1, 1000., sde)

    def test_archival_coverage_single_sector_only_for_120s_spoc(self):
        self.assertEqual(self.coverage(product(author='SPOC', exptime=120))[:2], (True, 'Single-Sector_Only'))
        for message, kw in BAD_PRODUCTS:
            with self.subTest(message=message, kw=kw):
                result = self.coverage(product(**kw))
                self.assertIsNone(result[0])
                self.assertNotEqual(result[1], 'Single-Sector_Only')
                self.assertEqual(result[2]['archival_products_failed'][0]['stage'], 'PRODUCT_CONTRACT')

    def test_archival_coverage_defense_in_depth_behind_product_stage(self):
        prepared = lambda prior: (prior, np.ones(prior.size), np.full(prior.size, .0001), np.ones(prior.size))
        self.assertEqual(self.coverage(product(author='SPOC', exptime=120), prepared=prepared)[:2],
                         (True, 'Single-Sector_Only'))
        for message, kw in BAD_PRODUCTS:
            with self.subTest(message=message, kw=kw):
                ok, status, diag = self.coverage(product(**kw), prepared=prepared)
                self.assertIsNone(ok)
                self.assertNotEqual(status, 'Single-Sector_Only')
                self.assertIn('PRODUCT_CONTRACT', status)
                self.assertIn(message, status)

    def test_boundary_inventory_still_passes(self):
        self.assertTrue(routing.boundary_inventory(REPO)['passed'])


# --------------------------------------------------------------------------------------------- (5) Item 46
EPS = 1e-12


def flux_copy(case, src_root, dst_root, case_id, factor):
    """Copy of every light curve with PDCSAP_FLUX times factor(time, sector), stored as float64; TPF unchanged."""
    from astropy.io import fits
    src_root, dst_root = Path(src_root), Path(dst_root)
    new = dict(case, case_id=case_id, lightcurves=[])
    for r in case['lightcurves']:
        src, dst = src_root / r['path'], dst_root / case_id / Path(r['path']).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with fits.open(src, memmap=False) as h:
            t, f, e = (np.asarray(h[1].data[c], float) for c in ('TIME', 'PDCSAP_FLUX', 'PDCSAP_FLUX_ERR'))
        injection._write_with_float64(src, dst, {'PDCSAP_FLUX': f * factor(t, int(r['sector'])), 'PDCSAP_FLUX_ERR': e})
        new['lightcurves'].append(dict(r, path=dst.relative_to(dst_root).as_posix(), sha256=ri.sha256_file(dst)))
    tpf = dst_root / case_id / Path(case['tpf_fits']).name
    shutil.copyfile(src_root / case['tpf_fits'], tpf)
    disc = next(x for x in new['lightcurves'] if int(x['sector']) == int(case['sector']))
    return dict(new, source_fits=disc['path'], source_sha256=disc['sha256'], tpf_fits=tpf.relative_to(dst_root).as_posix())


def unit(t, sector):
    return np.ones(t.size)


def tiny(t, sector):
    return 1.0 + np.random.default_rng(1000 + sector).uniform(-EPS, EPS, t.size)


class FluxPerturbationStabilityTests(unittest.TestCase):
    """Item 46: f and f * (1 + eps), |eps| <= 1e-12 per cadence, through analyze_single_target and the router."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='w0-1-item46-'))
        hosts, inj, copies = cls.tmp / 'hosts', cls.tmp / 'inj', cls.tmp / 'copies'
        host = fixtures.synthetic_host(hosts, 900461, 40, archival_sectors=(12, 13), seed=11, sigma=1.5e-3)
        cls.truth = fixed_truth(injection.host_context(ald, host, hosts), host['ld'])
        signal, _ = injection.write_injection(host, hosts, 'signal', cls.truth, inj, fixtures.sha256_file)
        null = dict(signal, case_id='null', source_fits=host['source_fits'], source_sha256=host['source_sha256'],
                    tpf_fits=host['tpf_fits'], tpf_sha256=host['tpf_sha256'], lightcurves=[dict(r) for r in host['lightcurves']])
        erase = lambda t, sector: 1.0 / injection.model_flux(t, cls.truth)
        runs = dict(signal=(signal, inj, unit), signal_eps=(signal, inj, tiny), signal_erased=(signal, inj, erase),
                    null=(null, hosts, unit), null_eps=(null, hosts, tiny))
        cls.cases, cls.records = {}, {}
        for name, (case, root, factor) in runs.items():
            cls.cases[name] = flux_copy(case, root, copies, name, factor)
            cls.records[name] = routing.run_case(ald, cls.cases[name], copies, cls.tmp / 'out' / name, 'item46')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def stored_flux(self, name):
        from astropy.io import fits
        with fits.open(self.tmp / 'copies' / self.cases[name]['source_fits'], memmap=False) as h:
            return np.asarray(h[1].data['PDCSAP_FLUX'], float)

    def test_perturbation_reaches_the_files_and_stays_bounded(self):
        for base in ('signal', 'null'):
            a, b = self.stored_flux(base), self.stored_flux(base + '_eps')
            ok = np.isfinite(a) & (a != 0)
            rel = np.abs(b[ok] / a[ok] - 1.0)
            self.assertGreater(int(np.sum(b[ok] != a[ok])), ok.sum() // 2)
            self.assertLessEqual(float(rel.max()), 2 * EPS)

    def test_candidate_is_stable(self):
        a, b = self.records['signal'], self.records['signal_eps']
        self.assertEqual(a['status'], 'CANDIDATE', a['message'])
        self.assertEqual(b['status'], a['status'], b['message'])
        ca, cb = a['candidate'], b['candidate']
        self.assertLess(abs(cb['period_days'] / ca['period_days'] - 1), 1e-4)
        self.assertLess(abs(cb['t0_btjd'] - ca['t0_btjd']), 1e-4 * ca['period_days'])
        self.assertLess(abs(cb['depth_ppm'] / ca['depth_ppm'] - 1), 1e-3)
        self.assertLess(abs(cb['sde'] - ca['sde']), 1e-3)

    def test_non_candidate_is_stable(self):
        a, b = self.records['null'], self.records['null_eps']
        self.assertNotEqual(a['status'], 'CANDIDATE')
        self.assertEqual(b['status'], a['status'], b['message'])
        pa, pb = a['search']['top_peaks'], b['search']['top_peaks']
        self.assertEqual(len(pa), len(pb))
        for x, y in zip(pa, pb):
            self.assertLess(abs(y['period_days'] / x['period_days'] - 1), 1e-4)
            self.assertLess(abs(y['sde'] - x['sde']), 1e-3)

    def test_negative_control_erasing_the_transit_changes_status(self):
        self.assertEqual(self.records['signal']['status'], 'CANDIDATE')
        self.assertNotEqual(self.records['signal_erased']['status'], 'CANDIDATE')


if __name__ == '__main__':
    unittest.main()
