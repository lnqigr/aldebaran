"""OPS-38 sharded M1--M5 driver over m_harness.cohort_run. No sampling, rule, record or table changes.

prepare  the cohort_run input checks, the M4 noise-only pre-gate once (out/noise_gate.json) and a bound shard plan
         (out/shard_plan.json: round-robin case lists over cohort_run.plan_cases).
worker   one process per shard: its own BoundRun (out/shard_XXX/run_identity.json), output out/shard_XXX, scratch
         scratch_root/shard_XXX, the cohort_run case loop over its share, a bound out/shard_XXX/shard_result.json.
merge    every shard 0..N-1 COMPLETE and bound, every case exactly once, items and ledger in plan order,
         cohort_run.build_tables, out/tables.json, root run COMPLETE.

Run with ``python -B -m m_harness.sharded_run run --n-shards N ...`` (same paths as ``cohort_run run``).
"""
import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

import run_identity as ri
from . import cohort_run as cr, prodpath, runner

RUNNER = 'm_harness.sharded_run'
PLAN_KEYS = ('n_shards', 'noise_gate_sha256', 'shards')
ControlFailure = cr.ControlFailure


def partition_plan(plan, n_shards):
    """Deterministic round-robin: plan row i goes to shard i mod n_shards."""
    if int(n_shards) < 1:
        raise ValueError('n_shards must be at least 1')
    return [plan[k::n_shards] for k in range(n_shards)]


def shard_dir(out, k):
    return Path(out) / f'shard_{k:03d}'


def shard_scratch(scratch_root, k, n_shards, protected):
    """Scratch of shard k; it must not overlap a protected path (root, out, repo) or another shard's scratch."""
    dirs = [Path(scratch_root) / f'shard_{i:03d}' for i in range(n_shards)]
    mine = dirs[k].resolve()
    for other in [*protected, *(d for i, d in enumerate(dirs) if i != k)]:
        other = Path(other).resolve()
        if mine.is_relative_to(other) or other.is_relative_to(mine):
            raise ControlFailure(f'SHARD_SCRATCH_OVERLAP: {mine} and {other}')
    return dirs[k]


def _context(*, manifest_path, draws_dir, root, scratch_root, out, config_path, prereg, preflight_path, repo=None,
             serialized_m1_dir=None):
    paths = dict(manifest_path=Path(manifest_path), draws_dir=Path(draws_dir), root=Path(root),
                 scratch_root=Path(scratch_root), out=Path(out), config_path=Path(config_path), prereg=Path(prereg),
                 preflight_path=Path(preflight_path), repo=Path(repo or Path(__file__).resolve().parents[1]),
                 serialized_m1_dir=None if serialized_m1_dir is None else Path(serialized_m1_dir))
    keys = ('config', 'manifest', 'catalogs', 'draws', 'design', 'inputs', 'plan')
    return dict(paths, **dict(zip(keys, cr.check_run_inputs(**paths))))


def _root_spec(ctx, n_shards):
    return dict(record_path=ctx['out'] / 'run_identity.json', run_id=ctx['config']['run_id'], runner=RUNNER,
                code_files=runner.harness_code_files(ctx['repo']), repo_dir=ctx['repo'],
                config=dict(ctx['config'], root=str(ctx['root'].resolve()),
                            scratch_root=str(ctx['scratch_root'].resolve()), n_shards=n_shards),
                preregistration_path=ctx['prereg'], input_spec=ctx['plan'],
                input_paths=ctx['inputs'] + [str(ctx['preflight_path']), str(ctx['config_path'])])


def _shard_spec(ctx, k, n_shards, rows, scratch):
    """Same run_id as the serial run, so every detector call sees the same run and attempt IDs."""
    spec = _root_spec(ctx, n_shards)
    spec.update(record_path=shard_dir(ctx['out'], k) / 'run_identity.json', input_spec=rows,
                config=dict(spec['config'], shard_index=k, scratch_root=str(scratch.resolve())),
                input_paths=spec['input_paths'] + [str(ctx['out'] / 'noise_gate.json'),
                                                   str(ctx['out'] / 'shard_plan.json')])
    return spec


def _identity(spec):
    """The identity BoundRun.open_or_resume would bind for spec, computed without writing any record."""
    return dict(code_sha256=ri.compute_code_sha256(spec['code_files'], base_dir=Path(spec['repo_dir']).resolve()),
                config_sha256=ri.compute_config_sha256(spec['config'], preregistration_path=spec['preregistration_path']),
                input_sha256=ri.compute_input_sha256(input_paths=spec['input_paths'], input_spec=spec['input_spec']))


def _verified(path, identity, keys, label):
    try:
        return ri.load_verified_json(path, expected_identity=identity, required_keys=keys)
    except ri.RunIdentityError as exc:
        raise ControlFailure(f'{label}: {exc}') from exc


def _check_plan(ctx, n_shards, shard_plan):
    expected = partition_plan(ctx['plan'], n_shards)
    if shard_plan['n_shards'] != n_shards or shard_plan['shards'] != [[r['case_id'] for r in rows] for rows in expected]:
        raise ControlFailure('SHARD_PLAN_MISMATCH')
    if ri.sha256_file(ctx['out'] / 'noise_gate.json') != shard_plan['noise_gate_sha256']:
        raise ControlFailure('NOISE_GATE_CHANGED')
    return expected


def prepare(ald, *, n_shards, **paths):
    ctx = _context(**paths)
    bound = ri.BoundRun.open_or_resume(**_root_spec(ctx, n_shards))
    try:
        cr.noise_pregate(ald, ctx['manifest'], ctx['root'], ctx['scratch_root'], bound, ctx['out'], **cr._v93_kw(cr.v93_of(ctx['config'])))
    except (KeyboardInterrupt, SystemExit):
        bound.record_interruption('sharded prepare interrupted', completed_count=0)
        raise
    shard_plan = dict(n_shards=n_shards, noise_gate_sha256=ri.sha256_file(ctx['out'] / 'noise_gate.json'),
                      shards=[[r['case_id'] for r in rows] for rows in partition_plan(ctx['plan'], n_shards)])
    path = ctx['out'] / 'shard_plan.json'
    if path.exists():
        saved = _verified(path, bound.identity, PLAN_KEYS, 'SHARD_PLAN_UNBOUND')
        if {k: saved[k] for k in PLAN_KEYS} != shard_plan:
            raise ControlFailure('SHARD_PLAN_CHANGED')
    else:
        bound.save_item_record(path, shard_plan)
    return shard_plan


def worker(ald, *, shard_index, n_shards, on_case=None, **paths):
    ctx = _context(**paths)
    k, out = int(shard_index), ctx['out']
    if not 0 <= k < n_shards:
        raise ControlFailure('SHARD_INDEX_OUT_OF_RANGE')
    root_identity = _identity(_root_spec(ctx, n_shards))
    shard_plan = _verified(out / 'shard_plan.json', root_identity, PLAN_KEYS, 'SHARD_PLAN_UNBOUND')
    rows = _check_plan(ctx, n_shards, shard_plan)[k]
    gate = _verified(out / 'noise_gate.json', root_identity, ('gate', 'rows'), 'NOISE_GATE_UNBOUND')
    scratch = shard_scratch(ctx['scratch_root'], k, n_shards, (ctx['root'], out, ctx['repo']))
    scratch.mkdir(parents=True, exist_ok=True)
    bound = ri.BoundRun.open_or_resume(**_shard_spec(ctx, k, n_shards, rows, scratch))
    dest, items, ledger = shard_dir(out, k), {}, []
    try:
        cr.run_rows(ald, rows, gate, ctx['root'], scratch, ctx['repo'], dest, bound, ctx['config'], ctx['prereg'],
                    items, ledger, on_case)
        entries = {}
        for cid, item in items.items():
            last = sorted((dest / 'attempts' / cid).iterdir())[-1] / 'result.json'
            payload = bound.load_verified_item_record(last, required_keys=('item', 'attempt_id'))
            entries[cid] = dict(item=item, detector_record_path=payload['detector_record_path'],
                                detector_record_sha256=payload['detector_record_sha256'],
                                times_path=item.get('times_path'), times_sha256=item.get('times_sha256'))
        result = dict(shard_index=k, n_shards=n_shards, status='COMPLETE', ledger=ledger, items=entries)
        bound.save_item_record(dest / 'shard_result.json', result)
        bound.record_completion(extra=dict(n_planned=len(rows), n_final=len(ledger),
                                           shard_result_sha256=ri.sha256_file(dest / 'shard_result.json')))
        return result
    except (KeyboardInterrupt, SystemExit):
        bound.record_interruption('shard worker interrupted', completed_count=len(ledger))
        raise


def merge(ald, *, n_shards, **paths):
    ctx = _context(**paths)
    out, plan = ctx['out'], ctx['plan']
    bound = ri.BoundRun.open_or_resume(**_root_spec(ctx, n_shards))
    shard_plan = _verified(out / 'shard_plan.json', bound.identity, PLAN_KEYS, 'SHARD_PLAN_UNBOUND')
    expected = _check_plan(ctx, n_shards, shard_plan)
    gate = _verified(out / 'noise_gate.json', bound.identity, ('gate', 'rows'), 'NOISE_GATE_UNBOUND')
    present = sorted(p.name for p in out.glob('shard_*') if p.is_dir())
    if present != [shard_dir(out, k).name for k in range(n_shards)]:
        raise ControlFailure(f'SHARD_SET_MISMATCH: {present}')
    items, ledger = {}, []
    for k, rows in enumerate(expected):
        dest = shard_dir(out, k)
        scratch = shard_scratch(ctx['scratch_root'], k, n_shards, (ctx['root'], out, ctx['repo']))
        identity = _identity(_shard_spec(ctx, k, n_shards, rows, scratch))
        record = _verified(dest / 'run_identity.json', identity, ('status',), f'SHARD_UNBOUND: shard {k}')
        result_path = dest / 'shard_result.json'
        if record['status'] != 'COMPLETE' or not result_path.is_file():
            raise ControlFailure(f'SHARD_INCOMPLETE: shard {k}')
        if ri.sha256_file(result_path) != record.get('shard_result_sha256'):
            raise ControlFailure(f'SHARD_RESULT_CHANGED: shard {k}')
        result = _verified(result_path, identity, ('status', 'shard_index', 'ledger', 'items'), f'SHARD_UNBOUND: shard {k}')
        if result['status'] != 'COMPLETE' or result['shard_index'] != k:
            raise ControlFailure(f'SHARD_INCOMPLETE: shard {k}')
        if [r['case_id'] for r in result['ledger']] != [r['case_id'] for r in rows]:
            raise ControlFailure(f'SHARD_CASES_MISMATCH: shard {k}')
        if set(result['items']) != {r['case_id'] for r in result['ledger'] if r['attempts']}:
            raise ControlFailure(f'SHARD_ITEMS_MISMATCH: shard {k}')
        for cid, entry in result['items'].items():
            for path_key, sha_key in (('detector_record_path', 'detector_record_sha256'), ('times_path', 'times_sha256')):
                path = entry[path_key]
                if path and (not Path(path).is_file() or ri.sha256_file(path) != entry[sha_key]):
                    raise ControlFailure(f'SHARD_FILE_CHANGED: {cid} {path_key}')
            items[cid] = entry['item']
        ledger.extend(result['ledger'])
    by_id = {r['case_id']: r for r in ledger}
    if Counter(r['case_id'] for r in ledger) != Counter(r['case_id'] for r in plan) or len(by_id) != len(plan):
        raise ControlFailure('SHARD_CASE_BIJECTION_FAILED')
    ledger = [by_id[r['case_id']] for r in plan]
    tables = cr.build_tables(ald, ctx['manifest'], ctx['catalogs'], ctx['draws'], ctx['design'], plan, items, gate)
    bound.save_item_record(out / 'tables.json', dict(tables=tables, ledger=ledger, noise_gate=gate['gate']))
    bound.record_completion(extra=dict(n_planned=len(plan), n_final=len(ledger), n_shards=n_shards))
    return dict(tables=tables, ledger=ledger, noise_gate=gate['gate'])


def _cli_paths(paths):
    flags = dict(manifest_path='--manifest', draws_dir='--draws', root='--root', scratch_root='--scratch', out='--out',
                 config_path='--config', prereg='--prereg', preflight_path='--preflight', repo='--repo',
                 serialized_m1_dir='--serialized-m1-dir')
    return [x for key, flag in flags.items() if paths.get(key) is not None for x in (flag, str(paths[key]))]


def run_sharded(ald, *, n_shards, python=None, **paths):
    """prepare, then one worker process per shard in parallel, then merge."""
    prepare(ald, n_shards=n_shards, **paths)
    repo = Path(paths.get('repo') or Path(__file__).resolve().parents[1])
    procs = []
    for k in range(n_shards):
        dest = shard_dir(paths['out'], k)
        dest.mkdir(parents=True, exist_ok=True)
        with open(dest / 'worker.log', 'ab') as log:
            procs.append(subprocess.Popen([python or sys.executable, '-B', '-m', RUNNER, 'worker', '--shard-index', str(k),
                                           '--n-shards', str(n_shards), *_cli_paths(paths)],
                                          cwd=repo, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise ControlFailure(f'SHARD_WORKER_FAILED: exit codes {codes}; see {Path(paths["out"])}/shard_*/worker.log')
    return merge(ald, n_shards=n_shards, **paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'worker', 'merge', 'run'):
        sub = commands.add_parser(name)
        for arg in ('manifest', 'draws', 'root', 'scratch', 'out', 'config', 'prereg', 'preflight'):
            sub.add_argument('--' + arg, required=True)
        sub.add_argument('--repo')
        sub.add_argument('--serialized-m1-dir')
        sub.add_argument('--n-shards', type=int, required=True)
        if name == 'worker':
            sub.add_argument('--shard-index', type=int, required=True)
    a = parser.parse_args(argv)
    paths = dict(manifest_path=a.manifest, draws_dir=a.draws, root=a.root, scratch_root=a.scratch, out=a.out,
                 config_path=a.config, prereg=a.prereg, preflight_path=a.preflight, repo=a.repo,
                 serialized_m1_dir=a.serialized_m1_dir)
    ald = prodpath.load_production()
    if a.command == 'worker':
        worker(ald, shard_index=a.shard_index, n_shards=a.n_shards, **paths)
    else:
        dict(prepare=prepare, merge=merge, run=run_sharded)[a.command](ald, n_shards=a.n_shards, **paths)


if __name__ == '__main__':
    main()
