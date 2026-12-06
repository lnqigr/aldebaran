"""Shared Tier-1 candidate membership and REVIEW/non-candidate gate helpers.

Single-source guards imported by pleiades, antares_packager, ctoi_packager, and
merge_shards so non-candidate Tier-1 rows (REVIEW*, ARCHIVAL_REVIEW, REJECT*,
INCOMPLETE*, ERROR) and stale Tier-2 rows never enter downstream vetting or
CTOI packaging.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import pandas as pd

TIER1_STATUS_COLUMNS: Tuple[str, ...] = (
    "status",
    "vetting_status",
    "tier1_status",
    "candidate_status",
    "status_code",
    "disposition",
)
ARCHIVAL_LABEL_COLUMN = "archival_confirmation_label"
NON_DISPOSITION_STATUS_COLUMNS: Tuple[str, ...] = tuple(
    c for c in TIER1_STATUS_COLUMNS if c != "disposition"
)

_BLOCKED_EXACT_OR_PREFIXES: Tuple[str, ...] = (
    "REVIEW",
    "ARCHIVAL_REVIEW",
    "ARCHIVAL_REJECT",
    "ARCHIVAL_ERROR",
    "REJECT",
    "INCOMPLETE",
)
_REVIEW_PREFIXES: Tuple[str, ...] = ("REVIEW", "ARCHIVAL_REVIEW")


def clean_field_text(value: Any) -> str:
    """Return stripped text for a cell value, treating null/NaN as empty."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.upper() in ("", "NAN", "NULL"):
        return ""
    return text


def is_non_candidate_label(value: Any) -> bool:
    """True when a status/disposition label represents REVIEW*, REJECT*, INCOMPLETE*, or ERROR."""
    text = clean_field_text(value)
    if not text:
        return False
    upper = text.upper()
    if any(upper.startswith(prefix) for prefix in _BLOCKED_EXACT_OR_PREFIXES):
        return True
    if upper == "ERROR" or upper.startswith(("ERROR_", "ERROR ", "ERROR:")):
        return True
    return False


def is_review_label(value: Any) -> bool:
    """True specifically for REVIEW* and ARCHIVAL_REVIEW* labels."""
    text = clean_field_text(value)
    if not text:
        return False
    upper = text.upper()
    return any(upper.startswith(prefix) for prefix in _REVIEW_PREFIXES)


def _lower_key_map(row: Mapping[str, Any] | pd.Series) -> Dict[str, Any]:
    """Return a lowercase-keyed view of row values (preserving exact match precedence)."""
    lowered: Dict[str, Any] = {}
    for key, val in row.items():
        lk = str(key).strip().lower()
        if lk not in lowered or str(key) == lk:
            lowered[lk] = val
    return lowered


def non_candidate_reason(
    row: Mapping[str, Any] | pd.Series,
    include_disposition: bool = True,
    review_only_disposition: bool = False,
) -> Optional[str]:
    """Return a concise block reason if row carries a non-candidate/REVIEW state, else None.

    Inspects explicit status/disposition columns case-insensitively when present
    and non-empty. Valid archival_confirmation_label values such as 'NONE' or
    'ARCHIVAL_CONFIRMED_MODE2' remain valid; candidate_type, ephemeris_status,
    and operational_status are never treated as Tier-1 status columns.
    """
    row_map = _lower_key_map(row)
    cols = TIER1_STATUS_COLUMNS if include_disposition else NON_DISPOSITION_STATUS_COLUMNS
    for col in cols:
        if col not in row_map:
            continue
        text = clean_field_text(row_map.get(col))
        if not text:
            continue
        if col == "disposition" and review_only_disposition:
            if is_review_label(text):
                return f"non-candidate {col} ({text})"
        elif is_non_candidate_label(text):
            return f"non-candidate {col} ({text})"

    if ARCHIVAL_LABEL_COLUMN in row_map:
        label = clean_field_text(row_map.get(ARCHIVAL_LABEL_COLUMN))
        if label and is_non_candidate_label(label):
            return f"non-candidate {ARCHIVAL_LABEL_COLUMN} ({label})"
    return None


def filter_valid_candidates(
    df: pd.DataFrame,
    include_disposition: bool = True,
    review_only_disposition: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split df into (valid_candidates, blocked_non_candidates) with clean indices."""
    if len(df) == 0:
        return df.copy().reset_index(drop=True), df.iloc[0:0].copy().reset_index(drop=True)

    relevant_cols = set(TIER1_STATUS_COLUMNS) | {ARCHIVAL_LABEL_COLUMN}
    if not any(str(col).strip().lower() in relevant_cols for col in df.columns):
        return df.copy().reset_index(drop=True), df.iloc[0:0].copy().reset_index(drop=True)

    keep_mask = [
        non_candidate_reason(
            row,
            include_disposition=include_disposition,
            review_only_disposition=review_only_disposition,
        ) is None
        for _, row in df.iterrows()
    ]
    mask_series = pd.Series(keep_mask, index=df.index, dtype=bool)
    return (
        df[mask_series].copy().reset_index(drop=True),
        df[~mask_series].copy().reset_index(drop=True),
    )


def _first_finite(row_map: Mapping[str, Any], cols: Sequence[str]) -> Optional[float]:
    for c in cols:
        if c in row_map:
            v = _as_float(row_map.get(c))
            if v is not None:
                return v
    return None


def is_same_signal_ephemeris(
    row_a: Mapping[str, Any],
    row_b: Mapping[str, Any],
    period_cols: Sequence[str] = ("input_period_days", "refined_period_days", "period_days"),
    t0_cols: Sequence[str] = ("input_t0_btjd", "refined_t0_btjd", "t0_btjd"),
    dur_cols: Sequence[str] = ("fitted_duration_hours", "input_duration_hours", "duration_hours"),
    rel_period_tol: float = 0.02,
) -> bool:
    """Single-source symmetric signal identity predicate shared by Tier-1 merge and downstream stages (R3-07).

    Two rows on the same TIC represent the same signal iff:
      - periods agree within rel_period_tol (2%), AND
      - when both T0 values are finite, cyclic phase difference <= max(0.10 * p_ref, dur_a + dur_b)
        (symmetric sum of transit durations: reduces to 2*dur for equal durations and keeps
        non-overlapping unequal-duration transits distinct).
    Legacy tables lacking period information fall back to TIC-level deduplication (True).
    """
    ma, mb = _lower_key_map(row_a), _lower_key_map(row_b)
    pa, pb = _first_finite(ma, period_cols), _first_finite(mb, period_cols)
    if pa is None or pb is None or pa <= 0.0 or pb <= 0.0:
        return True
    if abs(pa - pb) / max(pa, pb) > rel_period_tol:
        return False
    t0a, t0b = _first_finite(ma, t0_cols), _first_finite(mb, t0_cols)
    if t0a is not None and t0b is not None:
        p_ref = 0.5 * (pa + pb)
        phase_diff = abs(((t0a - t0b + 0.5 * p_ref) % p_ref) - 0.5 * p_ref)
        da = _first_finite(ma, dur_cols)
        db = _first_finite(mb, dur_cols)
        da_d = (da / 24.0) if (da is not None and da > 0.0) else 0.0
        db_d = (db / 24.0) if (db is not None and db > 0.0) else 0.0
        t0_tol = max(0.10 * p_ref, da_d + db_d)
        if phase_diff > t0_tol:
            return False
    return True


_is_same_signal_ephemeris = is_same_signal_ephemeris


def _dedup_signal_rows(
    df: pd.DataFrame,
    keep: str = "first",
    period_cols: Sequence[str] = ("input_period_days", "refined_period_days", "period_days"),
    t0_cols: Sequence[str] = ("input_t0_btjd", "refined_t0_btjd", "t0_btjd"),
) -> pd.DataFrame:
    """Deduplicate identical signals on the same TIC while preserving distinct multi-planet signals."""
    if len(df) == 0 or "tic_id" not in df.columns:
        return df.copy().reset_index(drop=True)
    if not any(c in {str(col).strip().lower() for col in df.columns} for c in period_cols):
        return df.drop_duplicates(subset=["tic_id"], keep=keep).reset_index(drop=True)

    rows = list(df.iterrows())
    ordered = list(reversed(rows)) if keep == "last" else rows
    kept_by_tic: Dict[str, list[pd.Series]] = {}
    keep_indices: set[Any] = set()
    for idx, row in ordered:
        tid = str(row["tic_id"]).strip()
        prior = kept_by_tic.get(tid, [])
        if any(_is_same_signal_ephemeris(row, prev, period_cols=period_cols, t0_cols=t0_cols) for prev in prior):
            continue
        kept_by_tic.setdefault(tid, []).append(row)
        keep_indices.add(idx)
    return df.loc[[idx for idx, _ in rows if idx in keep_indices]].copy().reset_index(drop=True)


def filter_valid_tier1(
    df_t1: pd.DataFrame,
    keep: str = "first",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Strip REVIEW*/non-candidate rows from df_t1 before deduplicating identical signals per tic_id."""
    t1 = df_t1.copy()
    if "tic_id" in t1.columns:
        t1["tic_id"] = t1["tic_id"].astype(str).str.strip()
    valid_t1, blocked_t1 = filter_valid_candidates(t1)
    if "tic_id" in valid_t1.columns:
        valid_t1 = _dedup_signal_rows(
            valid_t1,
            keep=keep,
            period_cols=("period_days",),
            t0_cols=("t0_btjd",),
        )
    return valid_t1, blocked_t1


# CODEX-H2: a Tier-2 row is bound to the Tier-1 signal it vetted. Its input_* ephemeris is copied from the Tier-1
# row (pleiades.py), so only CSV round-trip noise may separate them; a refined ephemeris may legitimately differ.
TIER2_BINDING_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("input_period_days", "period_days"),
    ("input_t0_btjd", "t0_btjd"),
)
TIER1_DIGEST_COLUMN = "tier1_digest"
_ROUND_TRIP_REL_TOL = 1e-9


def _as_float(value: Any) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def tier2_binding_conflict(t2_row: Mapping[str, Any], t1_row: Mapping[str, Any]) -> Optional[str]:
    """Reason a Tier-2 row is proven bound to another Tier-1 signal of the same TIC, else None.

    Only a contradiction is a conflict: a field missing or empty on either side (legacy rows) is not evidence.
    """
    t2, t1 = _lower_key_map(t2_row), _lower_key_map(t1_row)
    for t2_col, t1_col in TIER2_BINDING_FIELDS:
        a, b = _as_float(t2.get(t2_col)), _as_float(t1.get(t1_col))
        if a is not None and b is not None and abs(a - b) > _ROUND_TRIP_REL_TOL * max(abs(a), abs(b), 1.0):
            return f"stale Tier-2 binding ({t2_col}={a!r} vs Tier-1 {t1_col}={b!r})"
    d2, d1 = clean_field_text(t2.get(TIER1_DIGEST_COLUMN)), clean_field_text(t1.get(TIER1_DIGEST_COLUMN))
    if d2 and d1 and d2 != d1:
        return f"stale Tier-2 binding ({TIER1_DIGEST_COLUMN} {d2} vs Tier-1 {d1})"
    return None


def match_tier2_to_valid_tier1(
    valid_t1: pd.DataFrame,
    df_t2: pd.DataFrame,
    keep: str = "first",
    filter_t2_review_only_disposition: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter REVIEW* rows from df_t2, drop rows bound to another Tier-1 signal, deduplicate per signal, restrict to valid_t1."""
    t2 = df_t2.copy()
    if "tic_id" in t2.columns:
        t2["tic_id"] = t2["tic_id"].astype(str).str.strip()
    t2_non_review, t2_review_blocked = filter_valid_candidates(
        t2,
        include_disposition=True,
        review_only_disposition=filter_t2_review_only_disposition,
    )
    t2_unbound = t2_non_review.iloc[0:0]
    if "tic_id" in t2_non_review.columns and "tic_id" in valid_t1.columns and len(t2_non_review):
        # Before deduplication, so a stale row of the same TIC can neither be exported nor shadow the current one.
        t1_by_tic: Dict[str, list[pd.Series]] = {}
        for _, r1 in valid_t1.iterrows():
            t1_by_tic.setdefault(str(r1["tic_id"]).strip(), []).append(r1)
        bound = pd.Series(
            [
                str(r["tic_id"]).strip() not in t1_by_tic
                or any(tier2_binding_conflict(r, r1) is None for r1 in t1_by_tic[str(r["tic_id"]).strip()])
                for _, r in t2_non_review.iterrows()
            ],
            index=t2_non_review.index,
            dtype=bool,
        )
        t2_unbound = t2_non_review[~bound]
        t2_non_review = t2_non_review[bound].reset_index(drop=True)
    if "tic_id" in t2_non_review.columns:
        t2_non_review = _dedup_signal_rows(
            t2_non_review,
            keep=keep,
            period_cols=("input_period_days", "refined_period_days", "period_days"),
            t0_cols=("input_t0_btjd", "refined_t0_btjd", "t0_btjd"),
        )

    valid_tics = set(valid_t1["tic_id"]) if "tic_id" in valid_t1.columns else set()
    in_t1_mask = (
        t2_non_review["tic_id"].isin(valid_tics)
        if "tic_id" in t2_non_review.columns
        else pd.Series(False, index=t2_non_review.index)
    )
    t2_matched = t2_non_review[in_t1_mask].copy().reset_index(drop=True)
    t2_stale = t2_non_review[~in_t1_mask].copy().reset_index(drop=True)
    dropped_t2 = pd.concat([t2_stale, t2_unbound, t2_review_blocked], ignore_index=True)
    return t2_matched, dropped_t2


def merge_tier1_and_tier2(
    df_left: pd.DataFrame,
    df_right: pd.DataFrame,
    *,
    left_is_tier2: bool = True,
    how: str = "left",
    suffixes: Tuple[str, str] = ("", "_t1"),
) -> pd.DataFrame:
    """Signal-aware merge between Tier-1 and Tier-2 tables preserving multi-planet same-TIC hosts."""
    if (
        len(df_left) == 0
        or len(df_right) == 0
        or "tic_id" not in df_left.columns
        or "tic_id" not in df_right.columns
    ):
        return pd.merge(df_left, df_right, on="tic_id", how=how, suffixes=suffixes)

    if df_left["tic_id"].is_unique and df_right["tic_id"].is_unique:
        return pd.merge(df_left, df_right, on="tic_id", how=how, suffixes=suffixes)

    t2_df = df_left.copy().reset_index(drop=True) if left_is_tier2 else df_right.copy().reset_index(drop=True)
    t1_df = df_right.copy().reset_index(drop=True) if left_is_tier2 else df_left.copy().reset_index(drop=True)
    t1_df["_sig_key"] = [f"t1_{i}" for i in range(len(t1_df))]

    t1_by_tic: Dict[str, list[Tuple[str, pd.Series]]] = {}
    for _, r1 in t1_df.iterrows():
        t1_by_tic.setdefault(str(r1["tic_id"]).strip(), []).append((str(r1["_sig_key"]), r1))

    t2_keys: list[str] = []
    used_t1_keys: set[str] = set()
    for i, r2 in t2_df.iterrows():
        tid = str(r2["tic_id"]).strip()
        candidates = t1_by_tic.get(tid, [])
        non_conflicting = [(k, r1) for k, r1 in candidates if tier2_binding_conflict(r2, r1) is None]
        chosen_key = None
        if len(non_conflicting) == 1:
            chosen_key = non_conflicting[0][0]
        elif len(non_conflicting) > 1:
            # Prefer an unused Tier-1 signal with closest period match
            p2 = _first_finite(_lower_key_map(r2), ("input_period_days", "refined_period_days", "period_days"))
            pool = [pair for pair in non_conflicting if pair[0] not in used_t1_keys] or non_conflicting
            if p2 is not None:
                def _p_dist(pair):
                    p1 = _first_finite(_lower_key_map(pair[1]), ("period_days",))
                    return abs(p1 - p2) if p1 is not None else float("inf")
                chosen_key = min(pool, key=_p_dist)[0]
            else:
                chosen_key = pool[0][0]
        if chosen_key is None:
            chosen_key = f"t2_unmatched_{i}"
        else:
            used_t1_keys.add(chosen_key)
        t2_keys.append(chosen_key)
    t2_df["_sig_key"] = t2_keys

    left_m, right_m = (t2_df, t1_df) if left_is_tier2 else (t1_df, t2_df)
    merged = pd.merge(left_m, right_m, on=["tic_id", "_sig_key"], how=how, suffixes=suffixes)
    return merged.drop(columns=["_sig_key"], errors="ignore")


def filter_same_run_tier1_and_tier2(
    df_t1: pd.DataFrame,
    df_t2: Optional[pd.DataFrame],
    keep: str = "first",
    filter_t2_review_only_disposition: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """Enforce valid Tier-1 CANDIDATE membership and same-run Tier-2 matching.

    Filters REVIEW*/non-candidate rows before tic_id deduplication on both tables
    so non-candidate rows never shadow valid rows regardless of input ordering.
    Returns (valid_t1, blocked_t1, matched_t2, dropped_t2).
    """
    valid_t1, blocked_t1 = filter_valid_tier1(df_t1, keep=keep)
    if df_t2 is None:
        return valid_t1, blocked_t1, None, df_t1.iloc[0:0].copy()
    t2_matched, dropped_t2 = match_tier2_to_valid_tier1(
        valid_t1,
        df_t2,
        keep=keep,
        filter_t2_review_only_disposition=filter_t2_review_only_disposition,
    )
    return valid_t1, blocked_t1, t2_matched, dropped_t2


def ctoi_export_block_reason(
    row: Mapping[str, Any] | pd.Series,
    tier2_present: bool = True,
    candidate_disposition_prefixes: Sequence[str] = (
        "TIER-2 HEURISTIC SCREEN PASS",
        "TIER-2 VETTED CANDIDATE",
    ),
    tier1_only_disposition: str = "TIER-1 CANDIDATE",
) -> Optional[str]:
    """Return block reason for CTOI export, or None if row is an eligible candidate.

    Preserves S3.13 fit_status / operational_status / disposition messages while
    blocking REVIEW* and ARCHIVAL_REVIEW across both disposition and status columns.
    """
    row_map = _lower_key_map(row)
    if clean_field_text(row_map.get("fit_status")).upper() == "FAILED":
        return "fit_status FAILED"
    if clean_field_text(row_map.get("operational_status")).upper() == "ERROR":
        return "operational_status ERROR"

    status_reason = non_candidate_reason(row_map, include_disposition=False)
    if status_reason is not None:
        return status_reason

    sec_not_eval = clean_field_text(row_map.get("secondary_not_evaluated_reason"))
    if sec_not_eval:
        return f"secondary not evaluated ({sec_not_eval})"

    disposition = clean_field_text(row_map.get("disposition"))
    if disposition and is_non_candidate_label(disposition):
        return f"non-candidate disposition ({disposition})"
    if not tier2_present and disposition == tier1_only_disposition:
        return None
    prefixes = tuple(p.upper() for p in candidate_disposition_prefixes)
    if disposition.upper().startswith(prefixes):
        return None
    return f"non-candidate disposition ({disposition or 'no Tier-2 record'})"
