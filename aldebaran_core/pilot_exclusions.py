"""Strict schema parser and SHA-256 binder for pilot_sector_exclusions.json (Rule R7 / R4-01)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

PILOT_EXCLUSION_SCHEMA = "pilot_sector_exclusions_v1"
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_pilot_exclusion_payload(data: Any, *, source: str = "<in-memory>") -> dict[str, Any]:
    """Strictly validate a parsed pilot_sector_exclusions_v1 payload dict (R4-01 / R5-01)."""
    if not isinstance(data, dict):
        raise ValueError(f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): top-level JSON must be an object")
    if data.get("schema") != PILOT_EXCLUSION_SCHEMA:
        raise ValueError(
            f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): expected schema={PILOT_EXCLUSION_SCHEMA!r}, "
            f"got {data.get('schema')!r}"
        )
    entries = data.get("excluded_sectors")
    if not isinstance(entries, list):
        raise ValueError(
            f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): 'excluded_sectors' must be a list"
        )

    sectors: set[int] = set()
    validated_entries: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}] must be an object, got {type(item).__name__}"
            )
        sec_raw = item.get("sector")
        if isinstance(sec_raw, bool) or not isinstance(sec_raw, int) or sec_raw < 1:
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].sector must be positive int, got {sec_raw!r}"
            )
        if sec_raw in sectors:
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): duplicate sector {sec_raw} in excluded_sectors"
            )
        pilot_id = item.get("pilot_id")
        if not isinstance(pilot_id, str) or not pilot_id.strip():
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].pilot_id must be a non-empty string"
            )
        recorded_utc = item.get("recorded_utc")
        if not isinstance(recorded_utc, str) or not recorded_utc.strip():
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].recorded_utc must be a non-empty string"
            )
        git_head = item.get("git_head")
        if not isinstance(git_head, str) or not _GIT_SHA_RE.match(git_head.strip().lower()):
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].git_head must be a 40-hex Git SHA, got {git_head!r}"
            )
        code_sha = item.get("staged_code_sha256")
        if not isinstance(code_sha, str) or not _SHA256_RE.match(code_sha.strip().lower()):
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].staged_code_sha256 must be a 64-hex SHA-256, "
                f"got {code_sha!r}"
            )
        note = item.get("note")
        if not isinstance(note, str):
            raise ValueError(
                f"INVALID_PILOT_EXCLUSION_LEDGER ({source}): entry[{idx}].note must be a string"
            )
        sectors.add(sec_raw)
        validated_entries.append(dict(item))

    return {
        "schema": PILOT_EXCLUSION_SCHEMA,
        "sectors": frozenset(sectors),
        "entries": validated_entries,
    }


def parse_pilot_exclusion_ledger(path: str | Path) -> dict[str, Any]:
    """Read, SHA-256 hash, and strictly validate a published pilot_sector_exclusions_v1 ledger.

    Raises FileNotFoundError if missing, or ValueError('INVALID_PILOT_EXCLUSION_LEDGER: ...')
    if the file is malformed, empty ({}), has an unexpected schema, or contains invalid entries.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Pilot exclusion ledger not found: {p}")
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"INVALID_PILOT_EXCLUSION_LEDGER ({p}): invalid JSON ({exc})") from exc

    validated = validate_pilot_exclusion_payload(data, source=str(p))
    return {
        "schema": validated["schema"],
        "path": str(p.resolve()),
        "sha256": digest,
        "sectors": validated["sectors"],
        "entries": validated["entries"],
    }
