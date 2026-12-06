"""OPS-39 reusable run kit: preflight result file and run configuration binding, with the NEON-TRIAL-01 findings closed.

The historical agent_exchange/m_run_rc2_01/kit/ stays as it was; this module is its tested, path-free successor.

  preflight    merge the core result of m_harness.preflight.run with the kit checks (run manifest binding, OIS lists,
               source tree, optional task checks) into one atomically written preflight.json. Exit 0 only on PASS.
  bind-config  write run_config.json only from a preflight.json that passed in full and was computed on the exact
               run manifest and preregistration on disk.

Findings closed (agent_exchange/neon_trial_01/result/TRIAL_RESULT.md): P2-1 failing preflight exits 1; P2-2 and P1-3
preflight.json binds run_manifest_sha256 and bind-config requires passed, core_passed and extra.passed all True plus
both hashes; P3-1 a missing OIS list is recorded (present False, bytes 0) instead of raising, and a missing required
non-.py source file fails the source tree check.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import run_identity as ri

OIS_LISTS = ('tois.csv', 'ctois.csv', 'kois.csv', 'epic_ois.csv')
MANIFEST_BINDING_KEYS = ('scoring_sidecars', 'diagnostic_strata', 'run_binding')
SOURCE_OPTIONAL_PREFIXES = ('agent_exchange/', 'cluster/', 'tests/')
SOURCE_REQUIRED = ('freeze/run_config.json',)


class RunKitError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_ois_lists(directory, names=OIS_LISTS):
    """Every list present and non-empty. A missing file is recorded, never raised (P3-1)."""
    lists = {}
    for name in names:
        p = Path(directory) / name
        lists[name] = dict(present=p.is_file(), bytes=p.stat().st_size if p.is_file() else 0)
    return dict(directory=str(directory), lists=lists,
                passed=all(v['present'] and v['bytes'] > 0 for v in lists.values()))


def check_source_tree(source, reference, required=SOURCE_REQUIRED, optional_prefixes=SOURCE_OPTIONAL_PREFIXES):
    """Live tree against a reference {relative path: SHA256 of LF-normalized bytes}. Every .py file outside the
    optional prefixes and every required path must be present, whatever its extension (P3-1)."""
    source = Path(source)
    live = {}
    for p in sorted(source.rglob('*')):
        rel = p.relative_to(source).as_posix()
        if p.is_file() and '__pycache__' not in rel:
            live[rel] = hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    mismatched = sorted(k for k in live if k in reference and live[k] != reference[k])
    extra = sorted(set(live) - set(reference))
    absent = sorted(set(reference) - set(live))
    absent_code = [a for a in absent if a.endswith('.py') and not a.startswith(optional_prefixes)]
    absent_required = sorted(r for r in required if r not in live)
    return dict(n_live=len(live), n_reference=len(reference), mismatched=mismatched, extra=extra, absent=absent,
                absent_code=absent_code, absent_required=absent_required,
                passed=not mismatched and not extra and not absent_code and not absent_required)


def check_manifest(manifest_path, frozen_manifest=None, binding_keys=MANIFEST_BINDING_KEYS):
    """The run manifest by SHA256 (P2-2); with a frozen manifest, every non-binding key must be equal."""
    out = dict(path=str(manifest_path), run_manifest_sha256=ri.sha256_file(manifest_path), passed=True)
    if frozen_manifest is not None:
        run, frozen = read(manifest_path), read(frozen_manifest)
        changed = sorted(k for k in set(run) | set(frozen) if k not in binding_keys and run.get(k, KeyError) != frozen.get(k, KeyError))
        out.update(frozen_manifest=str(frozen_manifest), frozen_manifest_sha256=ri.sha256_file(frozen_manifest),
                   changed_non_binding_keys=changed, passed=not changed)
    return out


def build_preflight(core, *, manifest_path, prereg_path, frozen_manifest=None, ois_dir=None, source=None,
                    source_reference=None, required=SOURCE_REQUIRED, task_checks=None):
    """The preflight result: passed is True only if the core and every kit and task check is literally True."""
    checks = dict(run_manifest=check_manifest(manifest_path, frozen_manifest))
    if ois_dir is not None:
        checks['ois_lists'] = check_ois_lists(ois_dir)
    if source is not None:
        checks['source_tree'] = check_source_tree(source, source_reference or {}, required)
    checks.update(task_checks or {})
    extra = dict(checks, passed=all(isinstance(c, dict) and c.get('passed') is True for c in checks.values()))
    core_passed = isinstance(core, dict) and core.get('passed') is True
    return dict(core, core_passed=core_passed, extra=extra,
                run_manifest_sha256=checks['run_manifest']['run_manifest_sha256'],
                preregistration=str(prereg_path), preregistration_sha256=ri.sha256_file(prereg_path),
                passed=bool(core_passed and extra['passed']))


def write_preflight(out, result):
    """Atomic write; returns the process exit code: 0 only on PASS (P2-1)."""
    ri.atomic_write_json(out, result)
    return 0 if result.get('passed') is True else 1


def bind_config(preflight_path, manifest_path, prereg_path, template, out, **fields):
    """run_config.json from a fully passed preflight computed on the files on disk (P1-3, P2-2). Never overwrites."""
    p = read(preflight_path)
    if not (p.get('passed') is True and p.get('core_passed') is True and (p.get('extra') or {}).get('passed') is True):
        raise RunKitError('PREFLIGHT_NOT_PASSED')
    if p.get('run_manifest_sha256') != ri.sha256_file(manifest_path):
        raise RunKitError('RUN_MANIFEST_CHANGED_SINCE_PREFLIGHT')
    if p.get('preregistration_sha256') != ri.sha256_file(prereg_path):
        raise RunKitError('PREREGISTRATION_CHANGED_SINCE_PREFLIGHT')
    config = dict(template, **fields, manifest_sha256=p['run_manifest_sha256'],
                  preflight_sha256=ri.sha256_file(preflight_path), preregistration_sha256=p['preregistration_sha256'])
    with Path(out).open('x', encoding='utf-8') as f:
        json.dump(config, f, indent=1, sort_keys=True, allow_nan=False)
        f.write('\n')
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    pre = commands.add_parser('preflight')
    pre.add_argument('--core', required=True, help='result file of m_harness.preflight.run')
    pre.add_argument('--manifest', required=True)
    pre.add_argument('--prereg', required=True)
    pre.add_argument('--out', required=True)
    pre.add_argument('--frozen-manifest')
    pre.add_argument('--ois-dir')
    pre.add_argument('--source')
    pre.add_argument('--source-reference', help='JSON {"files": {path: LF SHA256}}')
    pre.add_argument('--required', nargs='*', default=list(SOURCE_REQUIRED))
    pre.add_argument('--task-checks', help='JSON {name: {..., "passed": bool}}')
    bind = commands.add_parser('bind-config')
    for name in ('preflight', 'manifest', 'prereg', 'template', 'out'):
        bind.add_argument('--' + name, required=True)
    bind.add_argument('--fields', help='JSON object of extra config fields')
    a = parser.parse_args(argv)
    if a.command == 'preflight':
        result = build_preflight(read(a.core), manifest_path=a.manifest, prereg_path=a.prereg,
                                 frozen_manifest=a.frozen_manifest, ois_dir=a.ois_dir, source=a.source,
                                 source_reference=read(a.source_reference)['files'] if a.source_reference else None,
                                 required=tuple(a.required), task_checks=read(a.task_checks) if a.task_checks else None)
        code = write_preflight(a.out, result)
        print('PREFLIGHT', 'PASS' if code == 0 else 'FAIL', ri.sha256_file(a.out), flush=True)
        return code
    bind_config(a.preflight, a.manifest, a.prereg, read(a.template), a.out, **(read(a.fields) if a.fields else {}))
    print('RUN_CONFIG', ri.sha256_file(a.out), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
