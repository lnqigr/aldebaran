"""Item 46: SHA256-bound serialized M1 injections, materialized once and read back by every node.

materialize  runs the existing live path (cohort_run.prepare_case -> prepare-injection in the injection interpreter,
             with fidelity and model_check) once per M1 case and keeps its injected LC and TPF copies under
             bundle/<case_id>/ plus one bundle/m1_bundle.json entry per case. Each case directory is written in a
             temporary staging directory and moved in by one rename; m1_bundle.json is replaced atomically after
             every case, so an interrupted run resumes without half-written files.
verify       every check of a run (bind) plus the SHA256 of every serialized file (load_case for every case).
A run with ``--serialized-m1-dir`` (cohort_run, sharded_run) reads M1 cases from the bundle and never starts the
injection interpreter for them. Every mismatch is a ControlFailure (fail closed).

Run with ``python -B -m m_harness.serialized_m1 {materialize,verify} --help``.
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import run_identity as ri
from . import cohort_run as cr, routing

BUNDLE_FILE = 'm1_bundle.json'
SCHEMA = 'aldebaran_serialized_m1_v1'


def _originals(h):
    return [r['sha256'] for r in h['lightcurves']] + ([h['tpf_sha256']] if h['tpf_fits'] else [])


def _m1_rows(manifest, draws):
    return [r for r in cr.plan_cases(manifest, draws) if r['arm'] == 'M1' and r['draw']['truth'] is not None]


def _expected_entry(row, config):
    h, d = row['host'], row['draw']
    return dict(case_id=row['case_id'], tic_id=h['tic_id'], sector=h['sector'], draw_seed=d['seed'],
                snr_bin_index=d['snr_bin_index'], slot=d['slot'], draw_sha256=ri.sha256_obj(d),
                draw_file_sha256=config['draw_files_sha256'][h['tic_id'] + '.json'], originals=_originals(h))


def _check_header(bundle, config):
    if (bundle.get('schema') != SCHEMA or bundle.get('manifest_sha256') != config['manifest_sha256']
            or bundle.get('injection_design') != config['injection_design']):
        raise cr.ControlFailure('SERIALIZED_M1_MANIFEST_MISMATCH')


def _checked_entry(bundle, row, config):
    """The bundle entry of row, after every metadata check (no file hashing)."""
    cid = row['case_id']
    entry = bundle['cases'].get(cid)
    if entry is None:
        raise cr.ControlFailure('SERIALIZED_M1_CASE_MISSING: ' + cid)
    bad = sorted(k for k, v in _expected_entry(row, config).items() if entry.get(k) != v)
    if bad:
        raise cr.ControlFailure(f'SERIALIZED_M1_ENTRY_MISMATCH: {cid} {bad}')
    prepared = entry.get('prepared') or {}
    if (prepared.get('status') != 'OK' or (prepared.get('fidelity') or {}).get('passed') is not True
            or (prepared.get('model_check') or {}).get('passed') is not True):
        raise cr.ControlFailure('SERIALIZED_M1_FIDELITY_OR_MODEL_NOT_PASSED: ' + cid)
    case = prepared.get('case') or {}
    if set(case) - routing.CASE_KEYS:
        raise cr.ControlFailure(f'SERIALIZED_M1_DETECTOR_TRUTH_LEAK: {cid} {sorted(set(case) - routing.CASE_KEYS)}')
    if (case.get('case_id'), case.get('tic_id'), case.get('sector')) != (cid, row['host']['tic_id'], row['host']['sector']):
        raise cr.ControlFailure('SERIALIZED_M1_ENTRY_MISMATCH: ' + cid + ' case')
    return entry


def bind(bundle_dir, config, plan):
    """Run-start check (cohort_run.check_run_inputs): every M1 case with a draw is in the bundle and agrees with
    the frozen manifest, design, draw and original-file hashes. Returns the binding stored in the run config."""
    path = Path(bundle_dir).resolve() / BUNDLE_FILE
    if not path.is_file():
        raise cr.ControlFailure('SERIALIZED_M1_BUNDLE_MISSING: ' + str(path))
    bundle = cr.read(path)
    _check_header(bundle, config)
    for row in plan:
        if row['arm'] == 'M1' and row['draw']['truth'] is not None:
            _checked_entry(bundle, row, config)
    return dict(dir=str(path.parent), bundle_sha256=ri.sha256_file(path), manifest_sha256=config['manifest_sha256'],
                injection_design=config['injection_design'], draw_files_sha256=config['draw_files_sha256'])


def load_case(binding, row):
    """(job, prepared) for one M1 row, in the shape of the live cohort_run.prepare_case; the detector reads the
    serialized files in place after routing.check_case has verified every SHA256."""
    path = Path(binding['dir']) / BUNDLE_FILE
    if not path.is_file() or ri.sha256_file(path) != binding['bundle_sha256']:
        raise cr.ControlFailure('SERIALIZED_M1_BUNDLE_CHANGED')
    entry = _checked_entry(cr.read(path), row, binding)
    case = entry['prepared']['case']
    try:
        routing.check_case(case, binding['dir'])
    except routing.RoutingError as exc:
        raise cr.ControlFailure(f'SERIALIZED_M1_{exc}') from exc
    return dict(case=case, root=binding['dir'], arm='M1', originals=entry['originals']), entry['prepared']


def materialize_m1_bundle(*, manifest_path, draws_dir, root, config_path, bundle_dir, case_ids=None, repo=None):
    config = cr.read(config_path)
    manifest, _, draws, _, _ = cr.load_inputs(manifest_path, draws_dir, config)
    rows = [r for r in _m1_rows(manifest, draws) if case_ids is None or r['case_id'] in case_ids]
    if case_ids is not None and {r['case_id'] for r in rows} != set(case_ids):
        raise cr.ControlFailure('SERIALIZED_M1_UNKNOWN_CASE: ' + str(sorted(set(case_ids) - {r['case_id'] for r in rows})))
    bundle_dir, root = Path(bundle_dir).resolve(), Path(root).resolve()
    repo = Path(repo or Path(__file__).resolve().parents[1])
    if bundle_dir.is_relative_to(root) or root.is_relative_to(bundle_dir):
        raise cr.ControlFailure('SERIALIZED_M1_BUNDLE_MUST_BE_SEPARATE')
    bundle_dir.mkdir(parents=True, exist_ok=True)
    path = bundle_dir / BUNDLE_FILE
    bundle = cr.read(path) if path.exists() else dict(
        schema=SCHEMA, manifest_sha256=config['manifest_sha256'], injection_design=config['injection_design'],
        draw_files_sha256=config['draw_files_sha256'], cases={})
    _check_header(bundle, config)
    for row in rows:
        cid = row['case_id']
        if cid in bundle['cases']:
            continue   # resume: existing entries are checked by verify
        if (bundle_dir / cid).exists():
            raise cr.ControlFailure('SERIALIZED_M1_ORPHAN_CASE_DIR: ' + str(bundle_dir / cid))
        with tempfile.TemporaryDirectory(prefix='.staging-', dir=bundle_dir) as tmp:
            job, prepared = cr.prepare_case(row, root, Path(tmp), config['injection_python'], repo)
            os.replace(Path(tmp) / cid, bundle_dir / cid)
        bundle['cases'][cid] = dict(_expected_entry(row, config), originals=job['originals'], prepared=prepared)
        ri.atomic_write_json(path, bundle)
    return bundle


def verify_m1_bundle(*, manifest_path, draws_dir, config_path, bundle_dir):
    config = cr.read(config_path)
    manifest, _, draws, _, _ = cr.load_inputs(manifest_path, draws_dir, config)
    rows = _m1_rows(manifest, draws)
    binding = bind(bundle_dir, config, rows)
    for row in rows:
        load_case(binding, row)
    return dict(passed=True, n_cases=len(rows), bundle_sha256=binding['bundle_sha256'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('materialize', 'verify'):
        sub = commands.add_parser(name)
        for arg in ('manifest', 'draws', 'config', 'bundle'):
            sub.add_argument('--' + arg, required=True)
        if name == 'materialize':
            sub.add_argument('--root', required=True)
            sub.add_argument('--case-id', action='append')
    a = parser.parse_args(argv)
    paths = dict(manifest_path=a.manifest, draws_dir=a.draws, config_path=a.config, bundle_dir=a.bundle)
    if a.command == 'materialize':
        bundle = materialize_m1_bundle(root=a.root, case_ids=a.case_id, **paths)
        print(json.dumps(dict(n_cases=len(bundle['cases'])), indent=1))
    else:
        print(json.dumps(verify_m1_bundle(**paths), indent=1))


if __name__ == '__main__':
    main()
