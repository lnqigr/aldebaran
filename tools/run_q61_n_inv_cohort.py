"""MetaCentrum / offline runner for Q61 Flux Inversion (N_inv, delta_I -> -delta_I) validation.

Executes N_inv (`m_harness.nulls_n_inv.transform_case`) + operative canonical `v0.9.3` noise
pre-gate + full Tier-1 v0.9.3 Cell A evaluation through `m_harness.routing.run_case`.

Strict certification contract (R2-01..R2-08, R3-01..R3-12):
  - Canonicalizes TIC IDs and rejects duplicate physical hosts (e.g. '123' vs '0123') before limiting.
  - Refuses empty manifests, non-positive limits, Sector 108 (manifest or FITS header), and any
    pilot-excluded sector; requires a bound exclusion ledger (or explicit empty snapshot) and complete
    FITS header identity (TICID + SECTOR) for certification.
  - Enforces the exact locked 18-switch Cell A configuration AFTER applying any `--config` file:
    `V93_CELL_A_SWITCHES`, `V93_MULTISECTOR_SDE_THRESHOLD == 8.5`, `v93_single_sde_threshold is None`
    (locked Cell A null -> 6.0 starting gate), `RC2_RECORD_ALL_GATES is True`, AND structural +
    host-coverage verification of the SHA-bound Gaia soft-flag cache.
  - Runs the operative noise pre-gate (`m_harness.fidelity.fidelity_gate(..., m4=True, v93=True)`)
    BEFORE invoking the detector; a failing pre-gate stops detector execution and withholds UB95.
  - Withholds `candidate_ub95` (`None`, `certification_valid=False`) on dry-run, `--limit` subsets,
    unbound/invalid Gaia cache, missing FITS header identity, unbound exclusion ledger, failed noise
    pre-gate, routing failure, or ANY ineligible/incomplete terminal status.
  - Retains full per-case evidence (`transform`, `routing_check`, `fidelity_row`, candidate/peak
    counts) under `<out>/evidence/<case_id>.json` and binds an optional N2 reference artifact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aldebaran_core import pixel_gaia
from m_harness import cohort_run, fidelity, nulls_n_inv as ninv, routing

DEFAULT_EXCLUSION_FILE = REPO_ROOT / "pilot_sector_exclusions.json"
_ELIGIBLE_EXACT_STATUSES = frozenset({"CANDIDATE", "EMPTY_LOW_SDE", "NO_SIGNAL", "NO_CANDIDATE"})
_ELIGIBLE_PREFIXES = ("REJECT_", "REVIEW")


def _canon_tic(value: Any) -> str:
    raw = str(value).strip()
    stripped = raw.lstrip("0")
    return stripped if stripped else ("0" if raw else "")


def is_eligible_terminal_status(status: str) -> bool:
    """True only for complete detector evaluations (never INCOMPLETE*, SKIP*, ERROR, CONTROL_FAILED, NOT_RUN*)."""
    s = str(status or "").strip().upper()
    if s in _ELIGIBLE_EXACT_STATUSES:
        return True
    return any(s.startswith(p) for p in _ELIGIBLE_PREFIXES)


def clopper_pearson_ub95(k: int, n: int) -> float:
    if n <= 0:
        return float("nan")
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(0.95, k + 1, n - k))


def load_manifest_hosts(manifest_path: str | Path, cohort_key: str = "M4") -> list[dict[str, Any]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "cohorts" in payload and cohort_key in payload["cohorts"]:
        return list(payload["cohorts"][cohort_key])
    if isinstance(payload, dict) and "hosts" in payload:
        return list(payload["hosts"])
    if isinstance(payload, list):
        return list(payload)
    raise ValueError(f"Unrecognized manifest structure in {manifest_path}")


def _canonicalize_and_dedup_check_hosts(hosts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce unique physical TIC IDs across canonical spellings (R3-02)."""
    seen: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for h in hosts:
        raw_tic = str(h.get("tic_id", "")).strip()
        ctid = _canon_tic(raw_tic)
        if not ctid:
            raise ValueError("EMPTY_TIC_ID_IN_MANIFEST")
        if ctid in seen:
            raise ValueError(
                f"DUPLICATE_PHYSICAL_HOST_IN_MANIFEST: TIC {raw_tic!r} collides with {seen[ctid]!r} "
                f"(canonical {ctid!r})"
            )
        seen[ctid] = raw_tic
        h_copy = dict(h)
        h_copy["tic_id"] = ctid
        out.append(h_copy)
    return out


def _load_excluded_sectors(
    exclusion_file: str | Path | None,
    *,
    allow_empty_snapshot: bool = False,
) -> tuple[frozenset[int], bool, str | None, str | None]:
    """Load and strictly validate pilot_sector_exclusions_v1 ledger (R4-01).

    Returns (excluded_sectors, is_bound, source_label, ledger_sha256).
    Raises FileNotFoundError if missing, or ValueError if schema-invalid (e.g., '{}').
    """
    from aldebaran_core.pilot_exclusions import parse_pilot_exclusion_ledger

    if exclusion_file:
        parsed = parse_pilot_exclusion_ledger(exclusion_file)
        return parsed["sectors"], True, parsed["path"], parsed["sha256"]
    if DEFAULT_EXCLUSION_FILE.is_file():
        parsed = parse_pilot_exclusion_ledger(DEFAULT_EXCLUSION_FILE)
        return parsed["sectors"], True, parsed["path"], parsed["sha256"]
    if allow_empty_snapshot:
        return frozenset(), True, "EXPLICIT_EMPTY_SNAPSHOT", None
    return frozenset(), False, None, None


def _validate_hosts_sectors_and_headers(
    hosts: list[dict[str, Any]],
    root_p: Path,
    excluded_sectors: frozenset[int] = frozenset(),
) -> bool:
    """Validate Sector 108 / pilot-exclusion guards and FITS headers; returns True iff all FITS carry TICID+SECTOR."""
    forbidden = frozenset({108}) | excluded_sectors
    all_headers_complete = True
    for h in hosts:
        tic = _canon_tic(h.get("tic_id", ""))
        disc_sec = int(h.get("sector", -1))
        if disc_sec in forbidden:
            tag = "PROTECTED_SECTOR_108_FORBIDDEN" if disc_sec == 108 else f"PILOT_EXCLUDED_SECTOR_{disc_sec}_FORBIDDEN"
            raise ValueError(f"{tag}: host TIC {tic} discovery sector is {disc_sec}")
        for lc in h.get("lightcurves") or ():
            lc_sec = int(lc.get("sector", -1))
            if lc_sec in forbidden:
                tag = "PROTECTED_SECTOR_108_FORBIDDEN" if lc_sec == 108 else f"PILOT_EXCLUDED_SECTOR_{lc_sec}_FORBIDDEN"
                raise ValueError(f"{tag}: host TIC {tic} includes sector {lc_sec} LC")
            lc_p = root_p / lc["path"]
            if lc_p.is_file():
                ident = ninv.inspect_fits_identity(
                    lc_p, expected_tic=tic, expected_sector=lc_sec, protected_sectors=forbidden
                )
                if not ident["ok"]:
                    raise ValueError(f"FITS_IDENTITY_FAILED ({lc['path']}): {ident['reason']}")
                if not ident.get("identity_present"):
                    all_headers_complete = False
        if h.get("tpf_fits"):
            tp_p = root_p / h["tpf_fits"]
            if tp_p.is_file():
                t_ident = ninv.inspect_fits_identity(
                    tp_p, expected_tic=tic, expected_sector=disc_sec, protected_sectors=forbidden
                )
                if not t_ident["ok"]:
                    raise ValueError(f"FITS_IDENTITY_FAILED ({h['tpf_fits']}): {t_ident['reason']}")
                if not t_ident.get("identity_present"):
                    all_headers_complete = False
    return all_headers_complete


def _verify_effective_cell_a(ald, required_tics: list[str] | None = None) -> dict[str, Any]:
    """Verify exact locked 18-switch Cell A config, single-sector null override, and usable Gaia cache (R2-01, R3-01)."""
    sw = ald.rc2_switches()
    if sw != ald.V93_CELL_A_SWITCHES:
        raise ValueError(
            f"Q61_INVALID_CELL_A_CONFIG: expected locked 18-switch Cell A profile, "
            f"missing={sorted(ald.V93_CELL_A_SWITCHES - sw)}, extra={sorted(sw - ald.V93_CELL_A_SWITCHES)}"
        )
    if ald.V93_MULTISECTOR_SDE_THRESHOLD != float(ald.V93_CELL_A_MULTISECTOR_SDE):
        raise ValueError(
            f"Q61_INVALID_CELL_A_CONFIG: V93_MULTISECTOR_SDE_THRESHOLD={ald.V93_MULTISECTOR_SDE_THRESHOLD!r} "
            f"!= {ald.V93_CELL_A_MULTISECTOR_SDE}"
        )
    eff_single = ald._single_sde_threshold()
    if eff_single is not None:
        raise ValueError(
            f"Q61_INVALID_CELL_A_CONFIG: effective v93_single_sde_threshold={eff_single!r} != None "
            f"(locked Cell A config_cell_a.json sets v93_single_sde_threshold to null)"
        )
    if not bool(ald.RC2_RECORD_ALL_GATES):
        raise ValueError("Q61_INVALID_CELL_A_CONFIG: RC2_RECORD_ALL_GATES must be True")

    if required_tics is not None and len(required_tics) == 0:
        raise ValueError("Q61_EMPTY_COHORT: required_tics must be non-empty for cohort verification")
    g_path = getattr(ald, "V93_GAIA_CACHE_PATH", None)
    g_sha = getattr(ald, "V93_GAIA_CACHE_SHA256", None)
    gaia_bound = False
    gaia_reason = "UNSET"
    if g_path and g_sha:
        gp = Path(str(g_path))
        if not gp.is_file():
            gaia_reason = "FILE_MISSING"
        else:
            actual_sha = ninv.sha256_file(gp)
            if actual_sha != str(g_sha):
                gaia_reason = "SHA256_MISMATCH"
            else:
                try:
                    cache_obj = json.loads(gp.read_text(encoding="utf-8"))
                    hosts_map = cache_obj.get("hosts") if isinstance(cache_obj, dict) else None
                    if not isinstance(hosts_map, dict) or len(hosts_map) == 0:
                        gaia_reason = "INVALID_CACHE_STRUCTURE_EMPTY_HOSTS"
                    else:
                        check_tics = list(required_tics) if required_tics is not None else sorted(str(k) for k in hosts_map)
                        missing_or_bad = []
                        for tid in check_tics:
                            res = pixel_gaia.read_gaia_cache(str(gp), str(g_sha), str(tid))
                            entry = hosts_map.get(str(tid))
                            # CD-V93-05 §3.2(2): fail gaia_cache_bound on unqueried/missing TICs or failed ingestion,
                            # never on multi-mirror-verified astronomical DR3 absence/null astrometry.
                            verified_dr3_absent = (
                                isinstance(entry, dict)
                                and entry.get("gaia_target_status") == "GENUINE_DR3_ABSENT_OR_NULL_ASTROMETRY"
                                and entry.get("neighbours_42arcsec_complete") is True
                                and isinstance(entry.get("mirrors_verified"), list)
                                and len({str(m).strip().lower() for m in entry.get("mirrors_verified") if str(m).strip()}) >= 2
                            )
                            if res.get("status") not in ("ASSESSED", "PARTIAL") and not verified_dr3_absent:
                                missing_or_bad.append(f"{tid}:{res.get('reason') or res.get('status')}")
                        if missing_or_bad:
                            gaia_reason = "GAIA_HOST_COVERAGE_FAILED:" + ",".join(missing_or_bad[:5])
                        else:
                            gaia_bound = True
                            gaia_reason = "VERIFIED" if required_tics is not None else "VERIFIED_CACHE_ALL_HOSTS_UNSCOPED"
                except Exception as exc:
                    gaia_reason = f"UNREADABLE_GAIA_CACHE:{type(exc).__name__}"
    return {
        "rc2_switches": sorted(sw),
        "v93_multisector_sde_threshold": float(ald.V93_MULTISECTOR_SDE_THRESHOLD),
        "v93_single_sde_threshold": eff_single,
        "rc2_record_all_gates": bool(ald.RC2_RECORD_ALL_GATES),
        "v93_gaia_cache_path": g_path,
        "v93_gaia_cache_sha256": g_sha,
        "gaia_cache_bound": gaia_bound,
        "gaia_cache_status": gaia_reason,
    }


def _bind_n2_reference(n2_reference_path: str | Path | None) -> dict[str, Any]:
    if not n2_reference_path:
        return {"bound": False, "status": "EXTERNAL_REUSE_UNBOUND", "path": None, "sha256": None}
    p = Path(n2_reference_path)
    if not p.is_file():
        raise FileNotFoundError(f"N2 reference artifact not found: {p}")
    return {"bound": True, "status": "BOUND", "path": str(p.resolve()), "sha256": ninv.sha256_file(p)}


def run_q61_n_inv(
    manifest_path: str | Path,
    root: str | Path,
    out_dir: str | Path,
    *,
    cohort_key: str = "M4",
    scratch_root: str | Path | None = None,
    limit: int | None = None,
    dry_run_transform_only: bool = False,
    config_path: str | Path | None = None,
    run_id: str | None = None,
    exclusion_file: str | Path | None = None,
    allow_empty_exclusion_snapshot: bool = False,
    n2_reference_path: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if limit is not None and int(limit) <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    raw_hosts = load_manifest_hosts(manifest_path, cohort_key=cohort_key)
    all_hosts = _canonicalize_and_dedup_check_hosts(raw_hosts)
    n_manifest_total = len(all_hosts)
    if n_manifest_total == 0:
        raise ValueError(f"Empty Q61 cohort manifest ({manifest_path}, cohort_key={cohort_key}): 0 hosts selected")

    is_subset_limit = (limit is not None and int(limit) < n_manifest_total)
    hosts = all_hosts[: int(limit)] if limit is not None else list(all_hosts)
    root_p = Path(root)
    excluded_sectors, excl_bound, excl_source, excl_sha256 = _load_excluded_sectors(
        exclusion_file, allow_empty_snapshot=allow_empty_exclusion_snapshot
    )
    all_headers_complete = _validate_hosts_sectors_and_headers(hosts, root_p, excluded_sectors=excluded_sectors)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    evidence_dir = out_p / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    scratch_p = Path(scratch_root) if scratch_root else Path(tempfile.gettempdir())
    scratch_p.mkdir(parents=True, exist_ok=True)
    effective_run_id = run_id or f"q61_ninv_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{os.getpid()}"
    manifest_sha = ninv.sha256_file(manifest_path)
    n2_ref = _bind_n2_reference(n2_reference_path)

    ald = None
    lk_mod = None
    applied_profile: dict[str, Any] | None = None
    req_tics = [str(h["tic_id"]) for h in hosts]
    if not dry_run_transform_only:
        os.environ["ALDEBARAN_OFFLINE"] = "1"
        os.environ["ALDEBARAN_V93_PROFILE"] = "1"
        import aldebaran as _ald
        import lightkurve as _lk
        ald = _ald
        lk_mod = _lk
        if config_path is not None:
            cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
            cohort_run.configure_detector(ald, cfg)
            ald.PROTECTED_SECTORS = frozenset(ald.PROTECTED_SECTORS) | frozenset({108}) | excluded_sectors
            applied_profile = _verify_effective_cell_a(ald, required_tics=req_tics)
            applied_profile["source"] = str(config_path)
            applied_profile["config_sha256"] = ninv.sha256_file(config_path)
        else:
            ald.apply_v93_cell_a_profile(
                gaia_cache_path=os.environ.get("ALDEBARAN_V93_GAIA_CACHE") or None,
                gaia_cache_sha256=os.environ.get("ALDEBARAN_V93_GAIA_CACHE_SHA256") or None,
            )
            ald.PROTECTED_SECTORS = frozenset(ald.PROTECTED_SECTORS) | excluded_sectors
            applied_profile = _verify_effective_cell_a(ald, required_tics=req_tics)
            applied_profile["source"] = "apply_v93_cell_a_profile"
        ald.configure_environment(output_dir=str(out_p / "tier1_logs"), run_id=effective_run_id)

    # Pass 1 (Operative Noise Pre-Gate BEFORE detector execution, R2-01):
    fidelity_rows: list[dict[str, Any]] = []
    fidelity_by_tic: dict[str, dict[str, Any]] = {}
    pregate_failures: dict[str, str] = {}
    pregate_transforms: dict[str, dict[str, Any]] = {}
    noise_gate: dict[str, Any] | None = None

    if not dry_run_transform_only:
        for h in hosts:
            tid = str(h["tic_id"])
            cid = f"ninv_{tid}"
            row = {"host": h, "case_id": cid, "arm": "N_inv"}
            with tempfile.TemporaryDirectory(prefix="q61-pregate-", dir=scratch_p) as tmp:
                tmp_p = Path(tmp)
                try:
                    job, prep = cohort_run.prepare_case(row, root_p, tmp_p, sys.executable, REPO_ROOT, v93=True)
                    pregate_transforms[cid] = prep["transform"]
                    if not prep["transform"].get("ok"):
                        pregate_failures[cid] = str(prep["transform"].get("reason", "N_INV_FAILED"))
                        continue
                    tu, xu = fidelity.production_arrays(ald, lk_mod.read(str(root_p / h["source_fits"])), v93=True)
                    tn, xn = fidelity.production_arrays(ald, lk_mod.read(str(tmp_p / job["case"]["source_fits"])), v93=True)
                    frow = dict(fidelity.star_row(tid, tu, xu, tn, xn, v93=True), sector=int(h["sector"]))
                    fidelity_rows.append(frow)
                    fidelity_by_tic[tid] = frow
                except Exception as exc:
                    pregate_failures[cid] = f"{type(exc).__name__}: {exc}"
        noise_gate = fidelity.fidelity_gate(fidelity_rows, req_tics, m4=True, v93=True)

    noise_gate_blocked = bool(
        (not dry_run_transform_only)
        and (noise_gate is None or noise_gate.get("blocks_m4") or noise_gate.get("status") != "PASS")
    )

    results: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    invariants_failed = 0
    routing_failed = 0

    for h in hosts:
        tid = str(h["tic_id"])
        cid = f"ninv_{tid}"
        row = {"host": h, "case_id": cid, "arm": "N_inv"}
        originals = [r["sha256"] for r in h.get("lightcurves", ())] + (
            [h["tpf_sha256"]] if h.get("tpf_fits") and h.get("tpf_sha256") else []
        )
        case_out_dir = out_p / "cases" / cid
        routing_check: dict[str, Any] | None = None
        transform_info: dict[str, Any] | None = pregate_transforms.get(cid)
        cand_obj = None
        n_peaks = 0
        n_journal_ranks = 0

        if noise_gate_blocked:
            status = "NOT_RUN_NOISE_GATE_FAILED"
            msg = pregate_failures.get(cid) or "Operative M4 noise pre-gate failed; detector execution skipped"
        else:
            with tempfile.TemporaryDirectory(prefix="q61-ninv-", dir=scratch_p) as tmp:
                tmp_p = Path(tmp)
                try:
                    job, prep = cohort_run.prepare_case(row, root_p, tmp_p, sys.executable, REPO_ROOT, v93=True)
                    transform_info = prep["transform"]
                    tr_ok = bool(transform_info.get("ok"))
                    if not tr_ok:
                        invariants_failed += 1
                        status = "CONTROL_FAILED"
                        msg = str(transform_info.get("reason", "N_INV_FAILED"))
                    elif dry_run_transform_only:
                        status = "TRANSFORM_OK"
                        msg = "N_inv transform and FITS invariants passed (detector not executed)"
                    else:
                        rec = routing.run_case(ald, job["case"], tmp_p, case_out_dir, run_id=effective_run_id)
                        routing_check = routing.verify_routing(rec, job["case"], originals=originals or None)
                        n_peaks = len(rec.get("peaks") or ())
                        n_journal_ranks = len(rec.get("journal") or ())
                        if not routing_check["passed"]:
                            routing_failed += 1
                            status = "CONTROL_FAILED"
                            msg = "ROUTING_VERIFICATION_FAILED: " + "; ".join(routing_check["problems"])
                        else:
                            status = str(rec.get("status", "UNKNOWN"))
                            msg = str(rec.get("message", ""))
                            cand_obj = rec.get("candidate")
                except Exception as exc:
                    invariants_failed += 1
                    status = "CONTROL_FAILED" if isinstance(exc, cohort_run.ControlFailure) else "ERROR"
                    msg = f"{type(exc).__name__}: {exc}"

        eligible = is_eligible_terminal_status(status)
        status_counts[status] += 1
        ev_path = evidence_dir / f"{cid}.json"
        case_evidence = {
            "case_id": cid,
            "tic_id": tid,
            "sector": int(h["sector"]),
            "run_id": effective_run_id,
            "status": status,
            "eligible_terminal_status": eligible,
            "message": msg,
            "transform": transform_info,
            "routing_check": routing_check,
            "fidelity_row": fidelity_by_tic.get(tid),
            "n_peaks": n_peaks,
            "n_journal_ranks": n_journal_ranks,
            "candidate": cand_obj,
        }
        ev_path.write_text(json.dumps(case_evidence, indent=2, default=str) + "\n", encoding="utf-8")

        results.append({
            "case_id": cid,
            "tic_id": tid,
            "sector": int(h["sector"]),
            "status": status,
            "eligible_terminal_status": eligible,
            "message": msg,
            "routing_passed": None if routing_check is None else bool(routing_check["passed"]),
            "n_peaks": n_peaks,
            "n_journal_ranks": n_journal_ranks,
            "has_candidate": bool(cand_obj is not None),
            "evidence_path": str(ev_path),
        })

    n_total = len(results)
    n_eligible = sum(1 for r in results if r["eligible_terminal_status"])
    n_ineligible = n_total - n_eligible
    n_cand = status_counts.get("CANDIDATE", 0)
    n_rev = sum(v for k, v in status_counts.items() if k.startswith("REVIEW"))
    n_err = status_counts.get("ERROR", 0) + status_counts.get("CONTROL_FAILED", 0)
    gaia_bound = bool(applied_profile and applied_profile.get("gaia_cache_bound"))

    certification_blockers: list[str] = []
    if dry_run_transform_only:
        certification_blockers.append("DRY_RUN_TRANSFORM_ONLY")
    if is_subset_limit:
        certification_blockers.append(f"SUBSET_LIMIT:{n_total}/{n_manifest_total}")
    if not dry_run_transform_only and not gaia_bound:
        certification_blockers.append(
            f"GAIA_CACHE_NOT_BOUND:{(applied_profile or {}).get('gaia_cache_status', 'UNSET')}"
        )
    if not dry_run_transform_only and not all_headers_complete:
        certification_blockers.append("MISSING_FITS_HEADER_IDENTITY")
    if not dry_run_transform_only and not excl_bound:
        certification_blockers.append("PILOT_EXCLUSION_LEDGER_UNBOUND")
    if noise_gate_blocked:
        certification_blockers.append("NOISE_PREGATE_FAILED")
    if n_total == 0:
        certification_blockers.append("EMPTY_COHORT")
    if n_err > 0:
        certification_blockers.append(f"ERRORS_OR_CONTROL_FAILURES:{n_err}")
    if routing_failed > 0:
        certification_blockers.append(f"ROUTING_FAILURES:{routing_failed}")
    if not dry_run_transform_only and n_ineligible > 0:
        certification_blockers.append(f"INELIGIBLE_OR_INCOMPLETE_STATUSES:{n_ineligible}")

    certification_valid = (len(certification_blockers) == 0)

    summary = {
        "schema": "q61_n_inv_cohort_summary_v5",
        "version": ninv.N_INV_VERSION,
        "n_inv_module_sha256": ninv.N_INV_MODULE_SHA256,
        "bound_level": "host_level",
        "run_id": effective_run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "n_manifest_total": n_manifest_total,
        "is_subset_limit": is_subset_limit,
        "cohort_key": cohort_key,
        "exclusion_ledger_bound": excl_bound,
        "exclusion_ledger_source": excl_source,
        "exclusion_ledger_sha256": excl_sha256,
        "excluded_pilot_sectors": sorted(excluded_sectors),
        "fits_header_identity_complete": all_headers_complete,
        "n2_reference": n2_ref,
        "dry_run_transform_only": bool(dry_run_transform_only),
        "detector_profile": applied_profile,
        "n_total": n_total,
        "n_eligible_evaluated": n_eligible,
        "n_ineligible_or_incomplete": n_ineligible,
        "n_candidate": n_cand,
        "n_review": n_rev,
        "n_error_or_control_failed": n_err,
        "invariants_failed": invariants_failed,
        "routing_failed": routing_failed,
        "noise_gate_blocked": noise_gate_blocked,
        "certification_valid": certification_valid,
        "certification_blockers": certification_blockers,
        "candidate_ub95": round(clopper_pearson_ub95(n_cand, n_eligible), 6) if certification_valid else None,
        "status_counts": dict(sorted(status_counts.items())),
        "noise_fidelity_gate": noise_gate,
        "noise_fidelity_rows": fidelity_rows,
        "rows": results,
    }
    (out_p / "q61_n_inv_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Q61 N_inv (delta_I -> -delta_I) validation on a cohort manifest.")
    parser.add_argument("--manifest", required=True, help="Path to cohort manifest JSON.")
    parser.add_argument("--root", required=True, help="Root directory containing manifest FITS files.")
    parser.add_argument("--out", required=True, help="Output directory for q61_n_inv_summary.json.")
    parser.add_argument("--cohort-key", default="M4", help="Cohort key inside manifest['cohorts'] (default M4).")
    parser.add_argument("--scratch", default=None, help="Node-local scratch directory.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of hosts (withholds certification).")
    parser.add_argument("--config", default=None, help="Optional Cell A JSON config passed to cohort_run.configure_detector.")
    parser.add_argument("--exclusion-file", default=None, help="Path to pilot_sector_exclusions.json.")
    parser.add_argument("--allow-empty-exclusion-snapshot", action="store_true", help="Explicitly bind an empty pilot-exclusion snapshot when no pilot has run.")
    parser.add_argument("--n2-reference", default=None, help="Optional path to bound N2 reference summary JSON.")
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier.")
    parser.add_argument("--dry-run-transform-only", action="store_true", help="Verify N_inv transforms & FITS invariants without running Tier-1.")
    args = parser.parse_args(argv)
    try:
        summary = run_q61_n_inv(
            args.manifest,
            args.root,
            args.out,
            cohort_key=args.cohort_key,
            scratch_root=args.scratch,
            limit=args.limit,
            dry_run_transform_only=args.dry_run_transform_only,
            config_path=args.config,
            run_id=args.run_id,
            exclusion_file=args.exclusion_file,
            allow_empty_exclusion_snapshot=args.allow_empty_exclusion_snapshot,
            n2_reference_path=args.n2_reference,
        )
    except Exception as exc:
        print(f"[ERROR] Q61 N_inv run aborted: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "noise_fidelity_rows")}, indent=2))
    ok = (
        summary["n_total"] > 0
        and summary["n_error_or_control_failed"] == 0
        and summary["routing_failed"] == 0
        and not summary["noise_gate_blocked"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
