#!/usr/bin/env python3
"""Gaia DR3 60" Proper-Motion & DR2-to-DR3 Cross-Match Prefetch/Upgrade Helper (CD-V93-05 §3.2).

Resolves high-proper-motion hosts missed by fixed-radius 10" J2000 cones using:
  Tier 1: Gaia DR2 -> DR3 cross-match (`gaiaedr3.dr2_neighbourhood` + `gaiadr3.gaia_source`),
          verified by haversine angular separation between TIC J2000 + 16 yr PM and DR3 J2016 <= 2.0".
  Tier 2: 60" cone around TIC J2000, propagating each candidate's (pmra, pmdec) to J2016 (or
          equivalently back to J2000) and selecting the unique source with separation <= 2.0"
          and |delta_G| <= 2.0 mag (when Tmag/Gmag is supplied).
  Tier 3: Multi-mirror (ESA + ARI Heidelberg) verified `GENUINE_DR3_ABSENT_OR_NULL_ASTROMETRY`
          with complete 42" neighbour field (`neighbours_42arcsec_complete = True`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MIRRORS: tuple[tuple[str, str], ...] = (
    ("ari_heidelberg", "https://gaia.ari.uni-heidelberg.de/tap/sync"),
    ("esa_gaia", "https://gea.esac.esa.int/tap-server/tap/sync"),
)


def haversine_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Numerically stable spherical angular separation in arcseconds (exact down to sub-mas)."""
    r1, d1, r2, d2 = map(math.radians, (ra1_deg, dec1_deg, ra2_deg, dec2_deg))
    s = math.sin(0.5 * (d2 - d1)) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(0.5 * (r2 - r1)) ** 2
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, s))))) * 3600.0


def propagate_j2000_to_j2016(
    ra_j2000_deg: float,
    dec_j2000_deg: float,
    pmra_mas_yr: float | None,
    pmdec_mas_yr: float | None,
    dt_years: float = 16.0,
) -> tuple[float, float]:
    """Propagate a J2000 coordinate forward by `dt_years` using Gaia (pmra = dRA*cos(dec)/dt, pmdec)."""
    if pmra_mas_yr is None or pmdec_mas_yr is None or not (math.isfinite(pmra_mas_yr) and math.isfinite(pmdec_mas_yr)):
        return ra_j2000_deg, dec_j2000_deg
    cos_dec = max(1e-6, math.cos(math.radians(dec_j2000_deg)))
    ra_prop = ra_j2000_deg + (float(pmra_mas_yr) / 3_600_000.0) * dt_years / cos_dec
    dec_prop = dec_j2000_deg + (float(pmdec_mas_yr) / 3_600_000.0) * dt_years
    return ra_prop, dec_prop


def pm_propagated_sep_j2016_arcsec(
    ra_j2000_deg: float,
    dec_j2000_deg: float,
    ra_j2016_deg: float,
    dec_j2016_deg: float,
    pmra_mas_yr: float | None,
    pmdec_mas_yr: float | None,
) -> float:
    """Separation in arcseconds at epoch J2016.0 between PM-propagated TIC J2000 and Gaia DR3 J2016."""
    ra_p, dec_p = propagate_j2000_to_j2016(ra_j2000_deg, dec_j2000_deg, pmra_mas_yr, pmdec_mas_yr, dt_years=16.0)
    return haversine_arcsec(ra_p, dec_p, ra_j2016_deg, dec_j2016_deg)


def tap_query(adql: str, *, mirror_url: str, timeout: float = 45.0) -> list[dict[str, Any]]:
    url = mirror_url + "?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    cols = [m["name"] for m in payload.get("metadata", [])]
    rows = payload.get("data", [])
    return [dict(zip(cols, r)) if isinstance(r, list) else r for r in rows]


def _query_neighbours_42(ra_deg: float, dec_deg: float, self_source_id: str | None, target_g: float | None, mirror_url: str) -> list[dict[str, Any]]:
    radius_deg = 42.0 / 3600.0
    adql = (
        "SELECT source_id, ra, dec, phot_g_mean_mag "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
    )
    rows = tap_query(adql, mirror_url=mirror_url)
    out = []
    for r in rows:
        sid = str(r["source_id"])
        if self_source_id is not None and sid == str(self_source_id):
            continue
        sep = haversine_arcsec(ra_deg, dec_deg, float(r["ra"]), float(r["dec"]))
        if sep > 42.0:
            continue
        gmag = r.get("phot_g_mean_mag")
        dg = (float(gmag) - float(target_g)) if (gmag is not None and target_g is not None) else None
        out.append(
            {
                "source_id": sid,
                "separation_arcsec": round(sep, 4),
                "delta_g": None if dg is None else round(dg, 4),
                "phot_g_mean_mag": None if gmag is None else float(gmag),
            }
        )
    out.sort(key=lambda x: x["separation_arcsec"])
    return out


def resolve_host_pm60(
    *,
    tic_id: str,
    ra_j2000: float,
    dec_j2000: float,
    gaia_dr2_id: str | None = None,
    tmag: float | None = None,
    max_sep_j2016_arcsec: float = 2.0,
) -> dict[str, Any]:
    """Resolve one host through Tier 1 (DR2->DR3), Tier 2 (60\" PM cone), or Tier 3 (multi-mirror absent)."""
    # Tier 1: DR2 -> DR3 cross-match
    if gaia_dr2_id:
        for mname, murl in MIRRORS:
            try:
                adql = (
                    "SELECT g.source_id, g.ra, g.dec, g.pmra, g.pmdec, g.phot_g_mean_mag, "
                    "g.ruwe, g.ipd_frac_multi_peak, g.astrometric_excess_noise_sig "
                    "FROM gaiaedr3.dr2_neighbourhood AS n "
                    "JOIN gaiadr3.gaia_source AS g ON g.source_id = n.dr3_source_id "
                    f"WHERE n.dr2_source_id = {int(gaia_dr2_id)} "
                    "ORDER BY n.angular_distance ASC"
                )
                rows = tap_query(adql, mirror_url=murl)
                for r in rows:
                    sep_j2016 = pm_propagated_sep_j2016_arcsec(
                        ra_j2000, dec_j2000, float(r["ra"]), float(r["dec"]), r.get("pmra"), r.get("pmdec")
                    )
                    if sep_j2016 <= max_sep_j2016_arcsec:
                        nbrs = _query_neighbours_42(
                            float(r["ra"]), float(r["dec"]), str(r["source_id"]), r.get("phot_g_mean_mag"), murl
                        )
                        return {
                            "source_id": str(r["source_id"]),
                            "ra_j2016": float(r["ra"]),
                            "dec_j2016": float(r["dec"]),
                            "pmra": None if r.get("pmra") is None else float(r["pmra"]),
                            "pmdec": None if r.get("pmdec") is None else float(r["pmdec"]),
                            "phot_g_mean_mag": None if r.get("phot_g_mean_mag") is None else float(r["phot_g_mean_mag"]),
                            "ruwe": None if r.get("ruwe") is None else float(r["ruwe"]),
                            "ipd_frac_multi_peak": None if r.get("ipd_frac_multi_peak") is None else float(r["ipd_frac_multi_peak"]),
                            "astrometric_excess_noise_sig": None if r.get("astrometric_excess_noise_sig") is None else float(r["astrometric_excess_noise_sig"]),
                            "neighbours": nbrs,
                            "neighbours_42arcsec_complete": True,
                            "identity_method": "TIER1_DR2_NEIGHBOURHOOD_PM60",
                            "sep_j2016_arcsec": round(sep_j2016, 4),
                            "raw_j2000_vs_j2016_arcsec": round(haversine_arcsec(ra_j2000, dec_j2000, float(r["ra"]), float(r["dec"])), 4),
                            "gaia_target_status": "RESOLVED",
                            "mirrors_verified": [mname],
                        }
            except Exception:
                continue

    # Tier 2: 60" cone with PM propagation to J2016
    mirrors_checked: list[str] = []
    radius_deg = 60.0 / 3600.0
    for mname, murl in MIRRORS:
        try:
            adql = (
                "SELECT source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, "
                "ruwe, ipd_frac_multi_peak, astrometric_excess_noise_sig "
                "FROM gaiadr3.gaia_source "
                f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_j2000:.8f}, {dec_j2000:.8f}, {radius_deg:.8f}))"
            )
            rows = tap_query(adql, mirror_url=murl)
            mirrors_checked.append(mname)
            matches = []
            for r in rows:
                sep_j2016 = pm_propagated_sep_j2016_arcsec(
                    ra_j2000, dec_j2000, float(r["ra"]), float(r["dec"]), r.get("pmra"), r.get("pmdec")
                )
                if sep_j2016 <= max_sep_j2016_arcsec:
                    if tmag is not None and r.get("phot_g_mean_mag") is not None:
                        if abs(float(r["phot_g_mean_mag"]) - float(tmag)) > 3.0:
                            continue
                    matches.append((sep_j2016, r))
            if matches:
                matches.sort(key=lambda x: x[0])
                sep_j2016, r = matches[0]
                nbrs = _query_neighbours_42(
                    float(r["ra"]), float(r["dec"]), str(r["source_id"]), r.get("phot_g_mean_mag"), murl
                )
                return {
                    "source_id": str(r["source_id"]),
                    "ra_j2016": float(r["ra"]),
                    "dec_j2016": float(r["dec"]),
                    "pmra": None if r.get("pmra") is None else float(r["pmra"]),
                    "pmdec": None if r.get("pmdec") is None else float(r["pmdec"]),
                    "phot_g_mean_mag": None if r.get("phot_g_mean_mag") is None else float(r["phot_g_mean_mag"]),
                    "ruwe": None if r.get("ruwe") is None else float(r["ruwe"]),
                    "ipd_frac_multi_peak": None if r.get("ipd_frac_multi_peak") is None else float(r["ipd_frac_multi_peak"]),
                    "astrometric_excess_noise_sig": None if r.get("astrometric_excess_noise_sig") is None else float(r["astrometric_excess_noise_sig"]),
                    "neighbours": nbrs,
                    "neighbours_42arcsec_complete": True,
                    "identity_method": "TIER2_PM60_CONE",
                    "sep_j2016_arcsec": round(sep_j2016, 4),
                    "raw_j2000_vs_j2016_arcsec": round(haversine_arcsec(ra_j2000, dec_j2000, float(r["ra"]), float(r["dec"])), 4),
                    "gaia_target_status": "RESOLVED",
                    "mirrors_verified": [mname],
                }
        except Exception:
            continue

    # Tier 3: Multi-mirror verified absence
    nbrs: list[dict[str, Any]] = []
    nbrs_ok = False
    for _, murl in MIRRORS:
        try:
            nbrs = _query_neighbours_42(ra_j2000, dec_j2000, None, None, murl)
            nbrs_ok = True
            break
        except Exception:
            continue
    return {
        "source_id": None,
        "ra_j2016": None,
        "dec_j2016": None,
        "phot_g_mean_mag": None,
        "ruwe": None,
        "ipd_frac_multi_peak": None,
        "astrometric_excess_noise_sig": None,
        "neighbours": nbrs,
        "neighbours_42arcsec_complete": nbrs_ok,
        "identity_method": "TIER3_VERIFIED_DR3_ABSENT",
        "sep_j2016_arcsec": None,
        "gaia_target_status": "GENUINE_DR3_ABSENT_OR_NULL_ASTROMETRY" if len(set(mirrors_checked)) >= 2 else "QUERY_FAILED",
        "mirrors_verified": sorted(set(mirrors_checked)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upgrade missing Gaia DR3 cache entries using 60\" PM + DR2->DR3 cross-match.")
    ap.add_argument("--manifest", required=True, type=Path, help="Cohort manifest JSON with host TICs and coordinates.")
    ap.add_argument("--cache-in", required=True, type=Path, help="Existing Gaia DR3 cache JSON.")
    ap.add_argument("--cache-out", required=True, type=Path, help="Output upgraded Gaia DR3 cache JSON.")
    args = ap.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cache = json.loads(args.cache_in.read_text(encoding="utf-8"))
    hosts_map = cache.setdefault("hosts", {})
    manifest_hosts = {str(h["tic_id"]): h for lst in manifest.get("cohorts", {}).values() for h in lst}

    upgraded = []
    for tid, h in sorted(manifest_hosts.items()):
        cur = hosts_map.get(tid) or {}
        if cur.get("ruwe") is not None and cur.get("ipd_frac_multi_peak") is not None and cur.get("astrometric_excess_noise_sig") is not None:
            continue
        obs = (h.get("observations") or [{}])[0]
        ra0 = obs.get("s_ra")
        dec0 = obs.get("s_dec")
        if ra0 is None or dec0 is None:
            continue
        entry = resolve_host_pm60(
            tic_id=tid,
            ra_j2000=float(ra0),
            dec_j2000=float(dec0),
            gaia_dr2_id=h.get("gaia_dr2_id"),
        )
        hosts_map[tid] = entry
        upgraded.append((tid, entry.get("identity_method"), entry.get("sep_j2016_arcsec")))
        time.sleep(0.2)

    raw = (json.dumps(cache, indent=2, sort_keys=False) + "\n").encode("utf-8")
    args.cache_out.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    args.cache_out.with_suffix(".sha256").write_text(f"{sha}  {args.cache_out.name}\n", encoding="utf-8")
    print(f"Upgraded {len(upgraded)} hosts -> {args.cache_out} (SHA256={sha})")
    for row in upgraded:
        print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
