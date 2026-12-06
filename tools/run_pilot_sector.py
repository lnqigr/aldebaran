"""V93-PILOT-01 uncalibrated live-sky pilot runner (Rule R7).

Enforces:
  1. Strict refusal of protected confirmatory Sector 108 (ACTIVE HOLD, S108-HOLD-01).
  2. Race-free, file-locked durable recording of the chosen pilot sector in
     `pilot_sector_exclusions.json` BEFORE any MAST/Gaia network call, refusing unpinned
     `git_head='unknown'` and binding staged code SHA-256 (R2-08).
  3. Exact parent-to-child target queue binding (`target_queue_<run_id>.json` +
     `ALDEBARAN_TARGET_LIST_FILE`), cache hash verification (including `--skip-prefetch`),
     mode budget enforcement (`smoke <= 1000`), unique per-attempt `run_id`, strict child
     completion verification (`status == COMPLETE`, fresh mtime, `active_sector == sector`),
     and candidate-to-final-host reconciliation (R2-07).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROTECTED_SECTORS = frozenset({108})
DEFAULT_SMOKE_LIMIT = 1000
DEFAULT_FULL_LIMIT = 15000
DEFAULT_EXCLUSION_FILE = REPO_ROOT / "pilot_sector_exclusions.json"
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _new_run_id(sector: int, mode: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"v93_pilot01_s{int(sector)}_{mode}_{ts}_{os.getpid()}_{uuid.uuid4().hex[:8]}"


def _staged_code_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Hash all staged runtime Python modules (root *.py + aldebaran_core/ + tools/ + m_harness/, R3-09)."""
    h = hashlib.sha256()
    paths: list[Path] = []
    for p in sorted(repo_root.glob("*.py")):
        if p.is_file():
            paths.append(p)
    for sub in ("aldebaran_core", "tools", "m_harness"):
        sub_dir = repo_root / sub
        if sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*.py")):
                if p.is_file() and "__pycache__" not in p.parts:
                    paths.append(p)
    for p in paths:
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _resolve_git_head_from_files(repo_root: Path) -> str | None:
    """Resolve 40-hex HEAD directly from .git (including Windows worktree gitdir pointers under WSL)."""
    dotgit = repo_root / ".git"
    if dotgit.is_file():
        txt = dotgit.read_text(encoding="utf-8", errors="replace").strip()
        if txt.lower().startswith("gitdir:"):
            raw_dir = txt.split(":", 1)[1].strip()
            if os.name == "posix" and len(raw_dir) >= 3 and raw_dir[1] == ":" and raw_dir[2] in ("/", "\\"):
                drive = raw_dir[0].lower()
                raw_dir = f"/mnt/{drive}/" + raw_dir[3:].replace("\\", "/")
            gitdir = Path(raw_dir)
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
        else:
            return None
    elif dotgit.is_dir():
        gitdir = dotgit
    else:
        return None
    head_file = gitdir / "HEAD"
    if not head_file.is_file():
        return None
    head_txt = head_file.read_text(encoding="utf-8", errors="replace").strip()
    if not head_txt.startswith("ref:"):
        return head_txt if len(head_txt) >= 7 else None
    ref_rel = head_txt.split(":", 1)[1].strip()
    common_dir = gitdir
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        cd_raw = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        common_dir = (gitdir / cd_raw).resolve()
    for base in (gitdir, common_dir):
        ref_file = base / ref_rel
        if ref_file.is_file():
            sha = ref_file.read_text(encoding="utf-8", errors="replace").strip()
            if sha:
                return sha
        packed = base / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                if line and not line.startswith("#") and not line.startswith("^"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_rel:
                        return parts[0]
    return None


def _git_head(repo_root: Path = REPO_ROOT) -> str:
    env_head = os.environ.get("PILOT_GIT_HEAD", "").strip()
    if env_head:
        if not _GIT_SHA_RE.fullmatch(env_head):
            raise ValueError(f"PILOT_GIT_HEAD_REQUIRED: invalid 40-hex git SHA {env_head!r}")
        return env_head.lower()
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if _GIT_SHA_RE.fullmatch(out):
            return out.lower()
    except Exception:
        pass
    file_sha = _resolve_git_head_from_files(repo_root)
    if file_sha and _GIT_SHA_RE.fullmatch(file_sha):
        return file_sha.lower()
    raise ValueError("PILOT_GIT_HEAD_REQUIRED: unable to resolve valid 40-hex git HEAD from git CLI or .git metadata")


def validate_pilot_sector(sector: int) -> int:
    """Reject protected confirmatory sectors (Sector 108 ACTIVE HOLD) and invalid sector numbers."""
    sec = int(sector)
    if sec < 1:
        raise ValueError(f"Invalid TESS sector number: {sec}")
    if sec in PROTECTED_SECTORS:
        raise ValueError(
            f"Sector {sec} is on ACTIVE HOLD (S108-HOLD-01) until P6 release; "
            f"V93-PILOT-01 must use an already-public non-108 sector."
        )
    return sec


def _validate_positive_limit(limit: int | None, mode: str) -> int:
    if limit is None:
        return DEFAULT_SMOKE_LIMIT if mode == "smoke" else DEFAULT_FULL_LIMIT
    val = int(limit)
    if val <= 0:
        raise ValueError(f"Pilot target limit must be a positive integer, got {val}")
    if mode == "smoke" and val > DEFAULT_SMOKE_LIMIT:
        raise ValueError(
            f"Smoke mode target limit ({val}) exceeds R7 smoke cap ({DEFAULT_SMOKE_LIMIT}); "
            f"use --mode full for larger scans."
        )
    return val


def _acquire_lock(fh):
    try:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return "fcntl"
    except ImportError:
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        return "msvcrt"


def _release_lock(fh, backend: str) -> None:
    try:
        if backend == "fcntl":
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        else:
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    except Exception:
        pass


def record_pilot_sector_exclusion(
    sector: int,
    *,
    exclusion_path: str | Path = DEFAULT_EXCLUSION_FILE,
    pilot_id: str = "V93-PILOT-01",
    note: str = "Uncalibrated live-sky pilot sector; permanently excluded from confirmatory P6 claims (Rule R7).",
) -> dict[str, Any]:
    """Durably and atomically record `sector` in the shared exclusion ledger under an exclusive file lock."""
    sec = validate_pilot_sector(sector)
    head_sha = _git_head()
    code_sha = _staged_code_sha256()
    path = Path(exclusion_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")

    with open(lock_path, "a+b") as lock_fh:
        backend = _acquire_lock(lock_fh)
        try:
            from aldebaran_core.pilot_exclusions import parse_pilot_exclusion_ledger, validate_pilot_exclusion_payload
            if path.is_file() and path.stat().st_size > 0:
                parsed = parse_pilot_exclusion_ledger(path)
                data = {"schema": parsed["schema"], "excluded_sectors": list(parsed["entries"])}
            else:
                data = {"schema": "pilot_sector_exclusions_v1", "excluded_sectors": []}

            entries = list(data.get("excluded_sectors") or [])
            if not any(int(e.get("sector", -1)) == sec for e in entries):
                entry = {
                    "sector": sec,
                    "pilot_id": pilot_id,
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                    "git_head": head_sha,
                    "staged_code_sha256": code_sha,
                    "note": note,
                }
                entries.append(entry)
                data["excluded_sectors"] = sorted(entries, key=lambda x: int(x["sector"]))
                # R5-01: validate the complete payload including the newly proposed entry before publication
                validate_pilot_exclusion_payload(data, source=str(path))
                tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, path)
            return data
        finally:
            _release_lock(lock_fh, backend)


# R8-03 / R9-03: Exact closed host-terminal status vocabulary bound 1-to-1 to aldebaran.py
# host-level write paths (make_res, HostRun.end_host, HostRun.reject -> first_reject_code,
# HostRun.close, and REVIEW_CAP_STATUS), excluding internal TPF diagnostic labels
# (EMPTY_APERTURE, EMPTY_SPOC_APERTURE) and peak-only vetting_holds strings that HostRun.close()
# collapses into REVIEW_VETTING_HOLD / INCOMPLETE_VETTING_DOWNSTREAM.
PRODUCER_HOST_TERMINAL_STATUSES = frozenset({
    "CANDIDATE",
    "EMPTY_LOW_SDE",
    "ERROR",
    "INCOMPLETE_ARCHIVAL_UNAVAILABLE",
    "INCOMPLETE_ODD_EVEN_DOWNSTREAM",
    "INCOMPLETE_TPF_UNAVAILABLE",
    "INCOMPLETE_VETTING_DOWNSTREAM",
    "REJECT_ARCHIVAL",
    "REJECT_BASELINE",
    "REJECT_CENTROID",
    "REJECT_CROWDSAP",
    "REJECT_DEPTH",
    "REJECT_DUTY_CYCLE",
    "REJECT_EVOLVED_STAR",
    "REJECT_FEW_TRANSITS",
    "REJECT_INCONSISTENT_TRANSITS",
    "REJECT_KEPLER_DURATION_LONG",
    "REJECT_KEPLER_DURATION_SHORT",
    "REJECT_KNOWN_PLANET_HARMONIC",
    "REJECT_MORPHOLOGY",
    "REJECT_NO_STELLAR_PARAMS",
    "REJECT_ODD_EVEN",
    "REJECT_POINTS",
    "REJECT_RADIUS",
    "REJECT_RUWE",
    "REJECT_SECONDARY_ECLIPSE",
    "REJECT_SINGLE_EVENT_DOMINANCE",
    "REJECT_SWEET_ELLIPSOIDAL",
    "REJECT_TOI_MASK_TOO_LARGE",
    "REJECT_TPF_PIXEL",
    "REJECT_V_SHAPE",
    "REVIEW_ALIAS_OF_REJECTED_PEAK",
    "REVIEW_ARCHIVAL_SECONDARY_NOT_EVALUATED",
    "REVIEW_CENTROID_NOT_EVALUATED",
    "REVIEW_ODD_EVEN_INCONCLUSIVE",
    "REVIEW_SECONDARY_NOT_EVALUATED",
    "REVIEW_SINGLE_SECTOR_GREY_ZONE",
    "REVIEW_VETTING_HOLD",
    "SKIP_NO_DATA",
})

# Explicitly supported legacy/fixture host statuses used in pilot/dossier tests.
LEGACY_TERMINAL_STATUSES = frozenset({
    "NO_DETECTION",
    "REJECT_LOW_SDE",
    "REVIEW_NEB_SUSPECT",
})

VALID_TERMINAL_STATUSES = PRODUCER_HOST_TERMINAL_STATUSES | LEGACY_TERMINAL_STATUSES


def _canon_tic(val: Any) -> str:
    s = str(val or "").strip()
    if not s:
        return ""
    stripped = s.lstrip("0")
    return stripped if stripped else ("0" if s else "")


def _is_valid_terminal_status(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    return val.strip() in VALID_TERMINAL_STATUSES


def summarize_pilot_outputs(
    output_dir: str | Path,
    *,
    sector: int,
    mode: str,
    run_id: str | None = None,
    pilot_status: str = "COMPLETE",
    minutes_per_target_low: float = 5.0,
    minutes_per_target_high: float = 10.0,
    expected_targets: list[str] | None = None,
) -> dict[str, Any]:
    """Summarize Tier-1 pilot artifacts strictly scoped to `run_id`, reconciling candidates against final host states (R2-07/R5-04/R6-04/R7-03)."""
    out_p = Path(output_dir)
    cand_csv = out_p / "candidates_report.csv"
    vet_jsonl = out_p / "experimental_v2_vetting.jsonl"

    # Keep only the final attempt per canonical host (last valid record in file for each canonical tic_id within run_id)
    final_by_tic: dict[str, str] = {}
    raw_spelling_by_tic: dict[str, str] = {}
    total_attempts = 0
    artifact_errors: list[str] = []
    if vet_jsonl.is_file() and vet_jsonl.stat().st_size > 0:
        for line_no, line in enumerate(vet_jsonl.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception as exc:
                artifact_errors.append(f"VETTING_JSONL_INVALID_LINE_{line_no}:{type(exc).__name__}")
                continue
            if not isinstance(rec, dict):
                artifact_errors.append(f"VETTING_JSONL_NON_OBJECT_LINE_{line_no}")
                continue
            if run_id is not None:
                rec_rid = str(rec.get("run_id") or "").strip()
                # R6-04: flag unscoped / blank-run-ID vetting rows BEFORE scoping to run_id
                if not rec_rid:
                    artifact_errors.append(f"VETTING_JSONL_EMPTY_RUN_ID_LINE_{line_no}")
                    continue
                if rec_rid != str(run_id):
                    continue
            total_attempts += 1
            raw_tid = str(rec.get("tic_id") or "").strip()
            ctid = _canon_tic(raw_tid)
            if not ctid:
                artifact_errors.append(f"VETTING_JSONL_EMPTY_TIC_LINE_{line_no}")
                continue
            # R7-03: require a valid non-null terminal final_status string (never coerce missing/None to UNKNOWN)
            raw_status = rec.get("final_status")
            if not _is_valid_terminal_status(raw_status):
                artifact_errors.append(f"VETTING_JSONL_INVALID_FINAL_STATUS_LINE_{line_no}:{raw_status!r}")
                continue
            if ctid in raw_spelling_by_tic and raw_spelling_by_tic[ctid] != raw_tid:
                artifact_errors.append(
                    f"VETTING_JSONL_ALIAS_SPELLING_MISMATCH:{ctid}:{raw_spelling_by_tic[ctid]!r}!={raw_tid!r}"
                )
            else:
                raw_spelling_by_tic[ctid] = raw_tid
            final_by_tic[ctid] = raw_status.strip()

    exp_canon: set[str] | None = None
    if expected_targets is not None:
        exp_canon = {_canon_tic(t) for t in expected_targets if _canon_tic(t)}
        if exp_canon:
            if (not vet_jsonl.is_file()) or vet_jsonl.stat().st_size == 0:
                artifact_errors.append("VETTING_JSONL_MISSING_OR_EMPTY")
            else:
                vet_canon = set(final_by_tic.keys())
                missing_vetted = sorted(exp_canon - vet_canon)
                if missing_vetted:
                    artifact_errors.append(
                        f"VETTING_JSONL_MISSING_EXPECTED_TARGETS:{len(missing_vetted)}:{missing_vetted[:5]}"
                    )
                # R7-03: require full canonical set equality (reject out-of-queue targets)
                unexpected_vetted = sorted(vet_canon - exp_canon)
                if unexpected_vetted:
                    artifact_errors.append(
                        f"VETTING_JSONL_UNEXPECTED_TARGETS:{len(unexpected_vetted)}:{unexpected_vetted[:5]}"
                    )

    final_candidate_tics = {tid for tid, st in final_by_tic.items() if st == "CANDIDATE"}

    n_raw_candidates = 0
    n_candidates = 0
    n_unreconciled_candidates = 0
    candidate_tics: list[str] = []
    if not cand_csv.is_file():
        if final_candidate_tics:
            artifact_errors.append(
                f"CANDIDATES_CSV_MISSING_FOR_FINAL_CANDIDATES:{sorted(final_candidate_tics)}"
            )
    elif cand_csv.stat().st_size == 0:
        if final_candidate_tics:
            artifact_errors.append(
                f"CANDIDATES_CSV_EMPTY_FOR_FINAL_CANDIDATES:{sorted(final_candidate_tics)}"
            )
    else:
        try:
            df_c = pd.read_csv(cand_csv, dtype=str)
        except Exception as exc:
            artifact_errors.append(f"CANDIDATES_CSV_UNREADABLE:{type(exc).__name__}")
            df_c = None
        if df_c is not None:
            required_cols = ["tic_id"] + (["run_id"] if run_id is not None else [])
            missing_cols = [c for c in required_cols if c not in df_c.columns]
            if missing_cols:
                n_raw_candidates = int(len(df_c))
                n_unreconciled_candidates = n_raw_candidates
                artifact_errors.append(f"CANDIDATES_CSV_MISSING_REQUIRED_COLUMNS:{missing_cols}")
            else:
                if run_id is not None:
                    rid_series = df_c["run_id"].fillna("").astype(str).str.strip()
                    # R5-04: flag rows with blank run_id BEFORE scoping to run_id
                    empty_rid_mask = rid_series == ""
                    if bool(empty_rid_mask.any()):
                        artifact_errors.append(f"CANDIDATES_CSV_EMPTY_RUN_ID_ROWS:{int(empty_rid_mask.sum())}")
                    df_c = df_c[rid_series == str(run_id)].copy()
                n_raw_candidates = int(len(df_c))
                raw_tic_series = df_c["tic_id"].fillna("").astype(str).str.strip()
                tic_series = raw_tic_series.map(_canon_tic)
                empty_tic_mask = tic_series == ""
                if bool(empty_tic_mask.any()):
                    artifact_errors.append(f"CANDIDATES_CSV_EMPTY_TIC_ROWS:{int(empty_tic_mask.sum())}")
                # R7-03: flag any same-run CSV TIC outside the expected canonical queue
                if exp_canon is not None:
                    unexp_csv_mask = (~empty_tic_mask) & (~tic_series.isin(exp_canon))
                    if bool(unexp_csv_mask.any()):
                        artifact_errors.append(
                            f"CANDIDATES_CSV_UNEXPECTED_TARGETS:{sorted(set(tic_series[unexp_csv_mask]))}"
                        )
                # R6-04: distinguish superseded candidates (present in final_by_tic with valid non-CANDIDATE status)
                # from orphan candidate rows whose TIC has NO valid same-run vetting ledger record at all.
                orphan_mask = (~empty_tic_mask) & (~tic_series.isin(final_by_tic))
                if bool(orphan_mask.any()):
                    orphan_tics = sorted(set(tic_series[orphan_mask]))
                    artifact_errors.append(f"CANDIDATES_CSV_ORPHAN_TICS_WITHOUT_VETTING_LEDGER:{orphan_tics}")
                # R3-08 / R4-04 / R5-04 / R7-03 / R8-04: reconcile canonically against final host ledger
                # and enforce signal-level uniqueness & consistent TIC spelling across retained CSV rows.
                keep_mask = (~empty_tic_mask) & tic_series.isin(final_candidate_tics)
                n_unreconciled_candidates = int((~keep_mask).sum())
                df_kept = df_c[keep_mask].copy()
                kept_raw_tics = raw_tic_series[keep_mask].tolist()
                kept_canon_tics = tic_series[keep_mask].tolist()
                csv_spelling_by_tic: dict[str, str] = {}
                for raw_t, ct in zip(kept_raw_tics, kept_canon_tics):
                    if ct in csv_spelling_by_tic and csv_spelling_by_tic[ct] != raw_t:
                        artifact_errors.append(
                            f"CANDIDATES_CSV_ALIAS_SPELLING_MISMATCH:{ct}:{csv_spelling_by_tic[ct]!r}!={raw_t!r}"
                        )
                    else:
                        csv_spelling_by_tic[ct] = raw_t
                if len(df_kept) > 1:
                    import candidate_membership as _cm
                    kept_records = df_kept.to_dict("records")
                    by_ctid: dict[str, list[dict[str, Any]]] = {}
                    for ct, rec_row in zip(kept_canon_tics, kept_records):
                        by_ctid.setdefault(ct, []).append(rec_row)
                    dup_tics: list[str] = []
                    for ct, group in by_ctid.items():
                        if len(group) < 2:
                            continue
                        found_dup = False
                        for i_row in range(len(group)):
                            for j_row in range(i_row + 1, len(group)):
                                if _cm.is_same_signal_ephemeris(
                                    group[i_row],
                                    group[j_row],
                                    period_cols=("period_days", "period_d"),
                                    t0_cols=("t0_btjd",),
                                    dur_cols=("duration_hours",),
                                ):
                                    found_dup = True
                                    break
                            if found_dup:
                                break
                        if found_dup:
                            dup_tics.append(ct)
                    if dup_tics:
                        artifact_errors.append(f"CANDIDATES_CSV_DUPLICATE_SIGNALS:{sorted(dup_tics)}")
                n_candidates = int(len(df_kept))
                candidate_tics = sorted(set(kept_canon_tics))
                missing_final_tics = sorted(final_candidate_tics - set(candidate_tics))
                if missing_final_tics:
                    artifact_errors.append(f"FINAL_CANDIDATE_TICS_MISSING_FROM_CSV:{missing_final_tics}")

    artifacts_valid = len(artifact_errors) == 0
    effective_pilot_status = str(pilot_status) if artifacts_valid else "INVALID_ARTIFACTS"

    status_counts: Counter[str] = Counter(final_by_tic.values())
    review_subclasses: Counter[str] = Counter({k: v for k, v in status_counts.items() if k.startswith("REVIEW")})
    n_hosts_processed = len(final_by_tic)
    n_review = sum(review_subclasses.values())
    n_errors = status_counts.get("ERROR", 0)
    n_dossier_cards = n_candidates + n_review
    scale_1000 = 1000.0 / max(1, n_hosts_processed)

    summary = {
        "schema": "v93_pilot01_summary_v5",
        "pilot_status": effective_pilot_status,
        "artifacts_valid": artifacts_valid,
        "artifact_errors": artifact_errors,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "sector": int(sector),
        "mode": mode,
        "n_hosts_processed": n_hosts_processed,
        "n_total_attempts": total_attempts,
        "n_candidate_rows_raw": n_raw_candidates,
        "n_candidate_rows_unreconciled": n_unreconciled_candidates,
        # R5-04: withhold candidate and workload counts on malformed evidence
        "n_candidate_rows": n_candidates if artifacts_valid else None,
        "n_unique_candidate_tics": len(candidate_tics) if artifacts_valid else None,
        "n_review_hosts": n_review,
        "n_error_hosts": n_errors,
        "status_counts": dict(sorted(status_counts.items())),
        "review_subclasses": dict(sorted(review_subclasses.items())),
        "rates_per_1000_hosts": (
            {
                "candidate_signals": round(n_candidates * scale_1000, 2),
                "candidate_hosts": round(len(candidate_tics) * scale_1000, 2),
                "review_hosts": round(n_review * scale_1000, 2),
                "error_hosts": round(n_errors * scale_1000, 2),
                "total_dossier_cards": round(n_dossier_cards * scale_1000, 2),
            }
            if artifacts_valid
            else None
        ),
        "estimated_human_review_hours": (
            {
                "n_cards": n_dossier_cards,
                "low_5min_per_card": round(n_dossier_cards * minutes_per_target_low / 60.0, 2),
                "high_10min_per_card": round(n_dossier_cards * minutes_per_target_high / 60.0, 2),
            }
            if artifacts_valid
            else None
        ),
    }
    sum_path = out_p / "pilot_summary.json"
    out_p.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_pilot_env(
    sector: int,
    *,
    mode: str = "smoke",
    limit: int | None = None,
    workers: int = 8,
    output_dir: str | Path | None = None,
    stellar_gaia_cache: str | Path | None = None,
    gaia_soft_cache: str | Path | None = None,
    gaia_soft_cache_sha256: str | None = None,
    target_queue_file: str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, str]:
    """Construct the strict v0.9.3 Cell A environment dict bound to `sector` and `output_dir` (P1-01, P1-02)."""
    sec = validate_pilot_sector(sector)
    max_targets = _validate_positive_limit(limit, mode)
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    out_resolved = str(Path(output_dir).resolve()) if output_dir else str((REPO_ROOT / "tess_results" / f"pilot01_sector_{sec}_{mode}").resolve())

    env = dict(os.environ)
    env.pop("PBS_ARRAY_INDEX", None)
    env.update({
        "ALDEBARAN_V93_PROFILE": "1",
        "ALDEBARAN_SECTOR": str(sec),
        "ALDEBARAN_PROTECTED_SECTORS": ",".join(str(s) for s in sorted(PROTECTED_SECTORS)),
        "ALDEBARAN_OUTPUT_DIR": out_resolved,
        "ALDEBARAN_MAX_TARGETS": str(max_targets),
        "ALDEBARAN_WORKERS": str(int(workers)),
        "ALDEBARAN_RUN_ID": run_id or _new_run_id(sec, mode),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    })
    if stellar_gaia_cache:
        env["ALDEBARAN_STELLAR_GAIA_CACHE"] = str(Path(stellar_gaia_cache).resolve())
    if gaia_soft_cache:
        env["ALDEBARAN_V93_GAIA_CACHE"] = str(Path(gaia_soft_cache).resolve())
    if gaia_soft_cache_sha256:
        env["ALDEBARAN_V93_GAIA_CACHE_SHA256"] = str(gaia_soft_cache_sha256)
    if target_queue_file:
        env["ALDEBARAN_TARGET_LIST_FILE"] = str(Path(target_queue_file).resolve())
    return env


def _target_list_sha256(targets: list[str]) -> str:
    clean_tics = sorted({str(t).strip().lstrip("0") for t in targets if str(t).strip().lstrip("0").isdigit()})
    return hashlib.sha256("\n".join(clean_tics).encode("utf-8")).hexdigest()


def _cache_matches_targets(cache_path: Path, sector: int, targets: list[str]) -> bool:
    if not cache_path.is_file():
        return False
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return payload.get("sector") == int(sector) and payload.get("target_list_sha256") == _target_list_sha256(targets)
    except Exception:
        return False


def _verify_child_run_identity(
    out_p: Path,
    run_id: str,
    expected_sector: int,
    *,
    min_mtime: float | None = None,
    expected_n_targets: int | None = None,
    expected_target_list_sha256: str | None = None,
) -> tuple[bool, str]:
    id_path = out_p / f"run_identity_{run_id}.json"
    if not id_path.is_file():
        return False, f"Missing child run identity file '{id_path.name}' in output_dir"
    if min_mtime is not None and id_path.stat().st_mtime < (float(min_mtime) - 0.5):
        return False, f"Stale child run identity '{id_path.name}' predates current pilot launch"
    try:
        rec = json.loads(id_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Unreadable child run identity file: {exc}"
    if str(rec.get("run_id", "")) != str(run_id):
        return False, f"Child run_id={rec.get('run_id')!r} != expected {run_id!r}"
    status = str(rec.get("status", "")).strip().upper()
    if status != "COMPLETE":
        return False, f"Child run identity status is {status!r}, expected 'COMPLETE'"
    spec = rec.get("input_spec") or {}
    actual_sec = spec.get("active_sector") if "active_sector" in spec else rec.get("active_sector")
    if actual_sec is None or int(actual_sec) != int(expected_sector):
        return False, f"Child active_sector={actual_sec!r} != requested sector {expected_sector}"
    if expected_n_targets is not None:
        actual_n = spec.get("n_targets") if "n_targets" in spec else rec.get("total")
        if actual_n is None or int(actual_n) != int(expected_n_targets):
            return False, f"Child n_targets={actual_n!r} != expected {int(expected_n_targets)}"
    if expected_target_list_sha256 is not None:
        if "target_list_sha256" in spec:
            actual_sha = spec.get("target_list_sha256")
            if str(actual_sha or "") != str(expected_target_list_sha256):
                return False, f"Child target_list_sha256={actual_sha!r} != expected {expected_target_list_sha256!r}"
        else:
            ident_sha = str(((rec.get("identity") or {}).get("input_sha256")) or "")
            if len(ident_sha) != 64:
                return False, f"Child missing bound target_list_sha256 and valid identity.input_sha256 (got {ident_sha!r})"
    return True, "OK"


def run_pilot(
    sector: int,
    *,
    mode: str = "smoke",
    limit: int | None = None,
    workers: int = 8,
    output_dir: str | Path | None = None,
    exclusion_path: str | Path = DEFAULT_EXCLUSION_FILE,
    chunk_size: int = 500,
    skip_prefetch: bool = False,
    dry_run_plan: bool = False,
    gaia_soft_cache: str | Path | None = None,
    gaia_soft_cache_sha256: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute or dry-run V93-PILOT-01 with strict Sector 108 guard, durable exclusion, and bound Cell A child."""
    sec = validate_pilot_sector(sector)
    max_targets = _validate_positive_limit(limit, mode)
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    effective_run_id = run_id or _new_run_id(sec, mode)
    out_p = Path(output_dir).resolve() if output_dir else (REPO_ROOT / "tess_results" / f"pilot01_sector_{sec}_{mode}_{effective_run_id}").resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    cache_path = out_p / f"sector_{sec}_{mode}_stellar_gaia_cache.json"
    queue_path = out_p / f"target_queue_{effective_run_id}.json"

    # Step 1: Race-free durable sector exclusion BEFORE any MAST call
    excl = record_pilot_sector_exclusion(sec, exclusion_path=exclusion_path)

    plan = {
        "pilot_id": "V93-PILOT-01",
        "run_id": effective_run_id,
        "sector": sec,
        "protected_sectors": sorted(PROTECTED_SECTORS),
        "mode": mode,
        "max_targets": max_targets,
        "workers": int(workers),
        "output_dir": str(out_p),
        "stellar_gaia_cache": str(cache_path),
        "target_queue_file": str(queue_path),
        "exclusion_ledger": str(Path(exclusion_path).resolve()),
        "excluded_sectors": [e["sector"] for e in excl["excluded_sectors"]],
        "v93_profile": True,
        "dry_run_plan": bool(dry_run_plan),
    }
    if dry_run_plan:
        (out_p / "pilot_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        return plan

    import aldebaran as ald

    ald.PROTECTED_SECTORS = frozenset(PROTECTED_SECTORS)
    ald.configure_environment(output_dir=str(out_p), run_id=effective_run_id)
    _, targets = ald.select_latest_sector_and_targets([sec], limit=max_targets)
    t_sha = _target_list_sha256(targets)
    queue_path.write_text(
        json.dumps({"sector": sec, "targets": targets, "target_list_sha256": t_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    if skip_prefetch:
        if not _cache_matches_targets(cache_path, sec, targets):
            raise ValueError(
                f"--skip-prefetch refused: cache '{cache_path}' is missing or does not match Sector {sec} "
                f"target_list_sha256={t_sha}"
            )
    else:
        if not _cache_matches_targets(cache_path, sec, targets):
            ald.prefetch_sector_stellar_gaia_cache(targets, str(cache_path), chunk_size=chunk_size, sector=sec)

    env = build_pilot_env(
        sec,
        mode=mode,
        limit=max_targets,
        workers=workers,
        output_dir=out_p,
        stellar_gaia_cache=cache_path,
        gaia_soft_cache=gaia_soft_cache,
        gaia_soft_cache_sha256=gaia_soft_cache_sha256,
        target_queue_file=queue_path,
        run_id=effective_run_id,
    )

    launch_time = time.time()
    cmd = [sys.executable, "-B", str(REPO_ROOT / "aldebaran.py")]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    plan["tier1_returncode"] = int(proc.returncode)
    ok_id, id_msg = _verify_child_run_identity(
        out_p,
        effective_run_id,
        sec,
        min_mtime=launch_time,
        expected_n_targets=len(targets),
        expected_target_list_sha256=t_sha,
    )
    plan["child_identity_verified"] = bool(ok_id)
    plan["child_identity_message"] = id_msg
    if proc.returncode != 0 or not ok_id:
        plan["pilot_status"] = "FAILED"
        if proc.returncode == 0 and not ok_id:
            plan["tier1_returncode"] = 4
        return plan

    summary = summarize_pilot_outputs(
        out_p, sector=sec, mode=mode, run_id=effective_run_id, pilot_status="COMPLETE",
        expected_targets=targets,
    )
    plan["summary"] = summary
    if not summary.get("artifacts_valid", True):
        plan["pilot_status"] = summary["pilot_status"]
        plan["tier1_returncode"] = 5
    else:
        plan["pilot_status"] = "COMPLETE"
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run V93-PILOT-01 uncalibrated live-sky sector scan (Rule R7).")
    parser.add_argument("--sector", type=int, required=True, help="Public TESS sector (Sector 108 is strictly refused).")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke", help="smoke<=1000 targets (R7) or full=15000.")
    parser.add_argument("--limit", type=int, default=None, help="Explicit positive target limit (smoke <= 1000).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (>= 1).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for pilot artifacts.")
    parser.add_argument("--exclusion-file", type=str, default=str(DEFAULT_EXCLUSION_FILE), help="Shared sector exclusion ledger JSON.")
    parser.add_argument("--gaia-soft-cache", type=str, default=None, help="Optional SHA-bound Gaia DR3 soft-flag cache path.")
    parser.add_argument("--gaia-soft-cache-sha256", type=str, default=None, help="Expected SHA-256 of gaia-soft-cache.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional explicit unique run identifier.")
    parser.add_argument("--skip-prefetch", action="store_true", help="Reuse existing verified TIC+Gaia cache.")
    parser.add_argument("--dry-run-plan", action="store_true", help="Validate sector, write exclusion & plan JSON, exit without network.")
    args = parser.parse_args(argv)
    res = run_pilot(
        args.sector,
        mode=args.mode,
        limit=args.limit,
        workers=args.workers,
        output_dir=args.output_dir,
        exclusion_path=args.exclusion_file,
        skip_prefetch=args.skip_prefetch,
        dry_run_plan=args.dry_run_plan,
        gaia_soft_cache=args.gaia_soft_cache,
        gaia_soft_cache_sha256=args.gaia_soft_cache_sha256,
        run_id=args.run_id,
    )
    print(json.dumps(res, indent=2))
    return int(res.get("tier1_returncode", 0))


if __name__ == "__main__":
    raise SystemExit(main())
