"""CLI for the offline 48-hour dossier (aldebaran_core.dossier). No network access is used or needed.

Dossier inputs (exactly one):
  --bundle FILE.json            a dossier bundle (see aldebaran_core.dossier); arrays are plain lists
  --trace-record FILE.jsonl --case-id ID   a saved all-gate trace record (Run 8 bundle format): the dossier then holds
                                the gate tables, Model-Shift and Gaia soft flags; the light curve and the TPF print
                                NOT_AVAILABLE unless local FITS files are given (below)
  --tic ID --status S --period P --t0 T0 --duration D [--sde X] [--depth-ppm X]   a target given by hand
Local files (with --trace-record or --tic; read with astropy.io.fits, never downloaded):
  --lc-fits PATH [PATH ...]     SPOC 2-min *_lc.fits; the v9.3 production path (bitmask 175, 0.25 d gap rule, 1.0 d
                                biweight, flare_keep), several sectors stitched
  --tpf-fits PATH               SPOC 2-min *_tp.fits; dI and per-pixel sigma from aldebaran.vr_tpf_maps on the bitmask-175
                                cadences, target pixel from aldebaran._extract_tpf_target_xy (header RA/Dec + proper motion)
  --gaia-cache PATH             local Gaia DR3 JSON: the S5 cache ({"hosts": {tic: {...}}}), {tic: [stars]}, {"stars": [...]}
                                or a list of stars (source_id, ra, dec, optional pmra, pmdec, ref_epoch, phot_g_mean_mag or
                                delta_g, sep_arcsec, is_target); stars without ra/dec are listed as a degradation
Triage queue:
  --trace-jsonl FILE --out DIR  triage_index.json and .md: CANDIDATE apart from REVIEW_*, REVIEW items in the v9.3 zero-fit
                                order (SDE descending within each REVIEW subclass); no status is changed
Reviewer log (V93-PILOT-01):
  --record-review LOG.jsonl (--entry-json FILE | --tic ID --status S --minutes M --taxonomy T [--notes N])
  --summarize-reviews LOG.jsonl [--out DIR]
No review score is printed: ranker v1 is retired (REJECTED_P1_INVERTED_WEIGHTS) and the Ranker v2 fit is deferred to v9.4.
"""
import argparse
import datetime
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aldebaran_core import dossier  # noqa: E402

BTJD_OFFSET = 2457000.0
J2000_JD = 2451545.0
REVIEW_KEYS = {"tic_id", "status", "display_label", "review_seconds", "review_minutes", "taxonomy", "notes", "recorded_utc",
               "disclaimer"}


def _signal_identity_hash(tic_id, period_days, t0_btjd, *, case_id=None, peak_rank=None) -> str:
    tic = str(tic_id).strip()
    p_f = dossier._finite_or_none(period_days)
    t0_f = dossier._finite_or_none(t0_btjd)
    payload = json.dumps(
        {
            "tic_id": tic,
            "case_id": None if case_id is None else str(case_id).strip(),
            "peak_rank": None if peak_rank is None else int(peak_rank),
            "period_days": None if p_f is None else repr(float(p_f)),
            "t0_btjd": None if t0_f is None else repr(float(t0_f)),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _format_signal_tag(tic_id, period_days, t0_btjd, *, peak_rank=None, case_id=None, show_rank: bool = False) -> str:
    tic = str(tic_id).strip()
    p_f = dossier._finite_or_none(period_days)
    t0_f = dossier._finite_or_none(t0_btjd)
    h8 = _signal_identity_hash(tic, p_f, t0_f, case_id=case_id, peak_rank=peak_rank)
    if p_f is not None:
        tag = f"TIC_{tic}_P{p_f:.4f}"
        if t0_f is not None:
            tag = f"{tag}_T{t0_f:.3f}"
        if show_rank and peak_rank is not None:
            tag = f"{tag}_R{int(peak_rank)}"
        return f"{tag}_{h8}"
    if case_id:
        safe_cid = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(case_id).strip())
        if safe_cid:
            base = f"TIC_{tic}_{safe_cid}" + (f"_R{int(peak_rank)}" if (show_rank and peak_rank is not None) else "")
            return f"{base}_{h8}"
    if show_rank and peak_rank is not None:
        return f"TIC_{tic}_R{int(peak_rank)}_{h8}"
    return f"TIC_{tic}_{h8}"


def bundle_from_trace_record(record, *, peak_rank=None, signal_tag=None):
    """Dossier bundle from one saved trace record: for CANDIDATE pick the selected or first CANDIDATE peak;
    for REVIEW_* pick the first REVIEW peak (else first trace); otherwise first trace. No arrays.

    R3-07 / R4-03 / R5-03: always produces a deterministic, collision-free per-record / per-signal
    `signal_tag` incorporating full-precision ephemeris, case_id, and peak_rank identity hash so
    distinct signals (even with legacy record tags or near-rounded ephemerides across separate CLI
    calls) write to separate directories and share identical output identity with triage_index.
    """
    status = str(record["status"] if "status" in record else record.get("final_status", ""))
    peaks = {p["peak_rank"]: p for p in record.get("peaks", [])}
    traces = {t["peak_rank"]: t for t in record.get("all_gate_traces", [])}
    if not traces and peaks:
        traces = peaks
    degr = list(record.get("degradations", []))
    cand_ranks = [r for r in sorted(peaks) if peaks[r].get("disposition") == "CANDIDATE"]
    if peak_rank is not None:
        pick = peak_rank
        trace, peak = traces.get(pick, {}), peaks.get(pick, {})
    elif status == "CANDIDATE":
        pick = cand_ranks[0] if cand_ranks else None
        if pick is None or pick not in traces:
            degr.append(dict(code="CANDIDATE_PEAK_TRACE_MISSING", peak_rank=pick))
            trace, peak = {}, peaks.get(pick, {}) if pick is not None else {}
        else:
            trace, peak = traces[pick], peaks[pick]
    elif status.startswith("REVIEW_"):
        pick = next((r for r in sorted(peaks) if peaks[r].get("disposition") == "REVIEW"), None)
        if pick is None:
            pick = min(traces) if traces else None
        trace, peak = traces.get(pick, {}), peaks.get(pick, {})
    else:
        pick = min(traces) if traces else None
        trace, peak = traces.get(pick, {}), peaks.get(pick, {})
    gates = {g["gate"]: g.get("metrics") or {} for g in trace.get("gates", [])}
    p_val = trace.get("period_days", peak.get("period_days", float("nan")))
    t0_val = trace.get("t0_btjd", peak.get("t0_btjd", float("nan")))
    eff_peak_rank = pick if pick is not None else trace.get("peak_rank")
    if signal_tag:
        eff_tag = str(signal_tag).strip()
    else:
        # R6-03: always hash the full unrounded ephemeris AND effective peak_rank independently of readable tag
        eff_tag = _format_signal_tag(
            record["tic_id"],
            p_val,
            t0_val,
            peak_rank=eff_peak_rank,
            case_id=record.get("case_id"),
            show_rank=bool(len(cand_ranks) > 1 or peak_rank is not None),
        )
    bundle = dict(
        tic_id=record["tic_id"], case_id=record.get("case_id"), status=status, period_days=p_val,
        t0_btjd=t0_val, duration_days=trace.get("duration_days", peak.get("duration_days", float("nan"))),
        sde=trace.get("sde", peak.get("sde")), depth_ppm=(gates.get("DEPTH") or {}).get("core_depth_ppm"),
        trace=dict(trace, vetting_holds=peak.get("vetting_holds", trace.get("vetting_holds", []))),
        degradations=degr,
        signal_tag=eff_tag)
    return bundle


def bundles_from_trace_record(record) -> list:
    """Return one dossier bundle per CANDIDATE peak on multi-planet hosts (or [bundle_from_trace_record(record)])."""
    status = str(record["status"] if "status" in record else record.get("final_status", ""))
    peaks = {p["peak_rank"]: p for p in record.get("peaks", [])}
    cand_ranks = [r for r in sorted(peaks) if peaks[r].get("disposition") == "CANDIDATE"]
    if status == "CANDIDATE" and len(cand_ranks) > 1:
        return [bundle_from_trace_record(record, peak_rank=r) for r in cand_ranks]
    return [bundle_from_trace_record(record)]


# ---------------------------------------------------------------------------------------------- local FITS
def _production():
    from m_harness import prodpath
    return prodpath, prodpath.load_production()


def _norm_tic(v):
    s = str(v).strip()
    if s.upper().startswith("TIC"):
        s = s[3:].strip()
    return str(int(s))


def _validate_ephemeris(period, t0, duration):
    p, t, d = (dossier._finite_or_none(v) for v in (period, t0, duration))
    if p is None or t is None or d is None:
        raise ValueError("ephemeris needs finite period, t0 and duration")
    if not (p > 0.0 and 0.0 < d < p):
        raise ValueError(f"unphysical ephemeris: need period > 0 and 0 < duration < period (got period={p}, duration={d})")


def _validate_spoc_fits(path, expected_tic, kind):
    """Verify SPOC 2-min FITS identity (TICID, product kind, 120 s cadence, BTJD time system) before reading arrays."""
    from astropy.io import fits
    p = Path(path)
    with fits.open(p, memmap=False) as h:
        h0 = h[0].header
        h1 = h[1].header if len(h) > 1 else {}
        tic_hdr = h0.get("TICID") if h0.get("TICID") is not None else h1.get("TICID")
        if tic_hdr is None:
            raise ValueError(f"{p.name}: missing TICID header")
        if expected_tic is not None and _norm_tic(tic_hdr) != _norm_tic(expected_tic):
            raise ValueError(f"{p.name}: TICID mismatch (file has {tic_hdr}, target is {expected_tic})")
        extname = str(h1.get("EXTNAME") or "").upper()
        cols = set(h[1].data.names) if len(h) > 1 and h[1].data is not None else set()
        if kind == "lc":
            if extname != "LIGHTCURVE" or not {"TIME", "PDCSAP_FLUX", "QUALITY"} <= cols:
                raise ValueError(f"{p.name}: not a SPOC LIGHTCURVE product (EXTNAME={extname!r})")
        elif kind == "tpf":
            if extname != "PIXELS" or len(h) < 3 or not {"TIME", "FLUX", "QUALITY"} <= cols:
                raise ValueError(f"{p.name}: not a SPOC PIXELS target pixel file (EXTNAME={extname!r})")
        else:
            raise ValueError(f"unknown FITS product kind {kind!r}")
        timedel = dossier._finite_or_none(h1.get("TIMEDEL"))
        if timedel is None or not (115.0 <= timedel * 86400.0 <= 125.0):
            raise ValueError(f"{p.name}: not 120 s SPOC cadence (TIMEDEL={h1.get('TIMEDEL')!r})")
        bjdrefi = h1.get("BJDREFI")
        bjdreff = h1.get("BJDREFF")
        bjdrefi_f = None if isinstance(bjdrefi, bool) else dossier._finite_or_none(bjdrefi)
        bjdreff_f = None if isinstance(bjdreff, bool) else dossier._finite_or_none(bjdreff)
        if bjdrefi_f is None or bjdreff_f is None or bjdrefi_f != float(BTJD_OFFSET) or abs(bjdreff_f) > 1e-6:
            raise ValueError(f"{p.name}: expected BTJD (BJDREFI=2457000, BJDREFF=0), got BJDREFI={bjdrefi!r}, BJDREFF={bjdreff!r}")
        raw_timesys = h1.get("TIMESYS")
        timesys = str(raw_timesys).strip().upper() if raw_timesys is not None else ""
        if timesys != "TDB":
            raise ValueError(f"{p.name}: expected TIMESYS='TDB', got {raw_timesys!r}")
        raw_timeunit = h1.get("TIMEUNIT")
        timeunit = str(raw_timeunit).strip().lower() if raw_timeunit is not None else ""
        if timeunit != "d":
            raise ValueError(f"{p.name}: expected TIMEUNIT='d', got {raw_timeunit!r}")
        sector = h0.get("SECTOR") if h0.get("SECTOR") is not None else h1.get("SECTOR")
        return dict(file=p.name, kind=kind, tic_id=_norm_tic(tic_hdr),
                    sector=int(sector) if sector is not None else None,
                    timedel_s=round(timedel * 86400.0, 3))


def lc_from_fits(paths, expected_tic=None, period=None, t0=None, duration=None):
    """Flattened light curve dict(t=, f=) of one or more SPOC LC files on the v9.3 production path: the steps of
    m_harness.prodpath.production_flat(v93=True), with every sector passed to extract_and_stitch_arrays at once.
    When finite positive ephemeris (period, t0, duration) is supplied, masks +/-0.65 * duration around transit
    centers and selects the matching duration-scaled biweight window so long transits (T14 = 0.30-0.35 d) are
    not attenuated on the reviewer dossier card."""
    for p in paths:
        _validate_spoc_fits(p, expected_tic, "lc")
    prodpath, ald = _production()
    lcs = [prodpath.ArrayLightCurve(*prodpath.read_raw(p)) for p in paths]
    t, f, _ferr, _dx, _dy, _crowd = ald.extract_and_stitch_arrays(lcs, edge_trim_days=0.10, v93_preprocess=True)
    in_transit = None
    detrend_dur = None
    if period is not None and t0 is not None and duration is not None:
        p_f = dossier._finite_or_none(period)
        t0_f = dossier._finite_or_none(t0)
        d_f = dossier._finite_or_none(duration)
        if p_f is not None and p_f > 0.0 and t0_f is not None and d_f is not None and d_f > 0.0:
            phase_dist = np.abs(((t - t0_f + 0.5 * p_f) % p_f) - 0.5 * p_f)
            in_transit = phase_dist <= 0.65 * d_f
            detrend_dur = d_f
    flat = f / ald._detrend(t, f, in_transit, frozenset({"V93_BIWEIGHT"}), duration=detrend_dur)
    keep = ald.v93_pre.flare_keep(flat)
    return dict(t=t[keep], f=flat[keep])


def _spoc_wcs(h1):
    """The WCS lightkurve builds for a SPOC TPF: the FLUX column (5th) keywords of the pixel table header."""
    from astropy.wcs import WCS
    keys = {"1CTYP5": "CTYPE1", "2CTYP5": "CTYPE2", "1CRPX5": "CRPIX1", "2CRPX5": "CRPIX2", "1CRVL5": "CRVAL1",
            "2CRVL5": "CRVAL2", "1CUNI5": "CUNIT1", "2CUNI5": "CUNIT2", "1CDLT5": "CDELT1", "2CDLT5": "CDELT2",
            "11PC5": "PC1_1", "12PC5": "PC1_2", "21PC5": "PC2_1", "22PC5": "PC2_2", "NAXIS1": "NAXIS1", "NAXIS2": "NAXIS2"}
    return WCS({new: h1[old] for old, new in keys.items() if h1.get(old) is not None})


def tpf_from_fits(path, period, t0, duration, expected_tic=None):
    """(tpf dict for build_dossier or None, context dict(wcs, epoch_btjd, target_xy, diag), notes)."""
    from astropy.io import fits
    _validate_spoc_fits(path, expected_tic, "tpf")
    _prodpath, ald = _production()
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        t, cube, q = np.asarray(d["TIME"], float), np.asarray(d["FLUX"], float), np.asarray(d["QUALITY"], int)
        aperture = (np.asarray(h[2].data, int) & 2) > 0          # SPOC aperture bit 2: pixel in the optimal aperture
        wcs = _spoc_wcs(h[1].header)
        ok = np.isfinite(t) & ald.v93_pre.quality_valid(q, True) & np.any(np.isfinite(cube), axis=(1, 2))
        oot = np.nanmedian(cube[ok], axis=0)
        shim = SimpleNamespace(hdu=[h[0]], wcs=wcs, ra=h[0].header.get("RA_OBJ"), dec=h[0].header.get("DEC_OBJ"), meta={})
        xy, diag = ald._extract_tpf_target_xy(shim, aperture, oot, t_tpf=t[ok], return_diag=True)
    notes = []
    target_xy = xy                                                # never promote a helper-rejected raw WCS position as verified
    if xy is None:
        notes.append(f"TPF_TARGET_XY_REJECTED: {diag['wcs_fallback_reason']}; target pixel left unset")
    ctx = dict(wcs=wcs, epoch_btjd=diag["sector_epoch_btjd"], target_xy=target_xy, diag=diag)
    maps = ald.vr_tpf_maps(t[ok], cube[ok], period, t0, duration)
    if maps is None:
        notes.append("TPF_NO_TRANSIT_WINDOW: vr_tpf_maps found no in-transit and shoulder cadences in this TPF")
        return None, ctx, notes
    return (dict(dI=maps["dI"], sigma=maps["sigma"], dI_convention="OOT_MINUS_IN", ap_xy=diag["ap_xy"], target_xy=target_xy),
            ctx, notes)


def radec_to_xy(wcs, ra, dec, pmra=0.0, pmdec=0.0, ref_epoch_jyear=2016.0, epoch_btjd=None):
    """TPF pixel (x, y) of a star at (ra, dec) of `ref_epoch_jyear` (Gaia DR3: 2016.0), moved by its proper motion
    (mas/yr, pmra = mu_alpha*) to the TPF epoch: the formula of aldebaran._extract_tpf_target_xy, whose epoch is J2000."""
    pmra = dossier._finite_or_none(pmra)
    pmdec = dossier._finite_or_none(pmdec)
    ref_epoch_jyear = dossier._finite_or_none(ref_epoch_jyear)
    if ref_epoch_jyear is None:
        ref_epoch_jyear = 2016.0
    dt_yr = 0.0 if epoch_btjd is None else (epoch_btjd + BTJD_OFFSET - (J2000_JD + (ref_epoch_jyear - 2000.0) * 365.25)) / 365.25
    cos_dec = math.cos(math.radians(float(dec)))
    ra_p = float(ra) + float(pmra or 0.0) * dt_yr / (3600.0 * 1000.0 * (cos_dec if abs(cos_dec) > 1e-4 else 1.0))
    dec_p = float(dec) + float(pmdec or 0.0) * dt_yr / (3600.0 * 1000.0)
    return [float(v) for v in wcs.world_to_pixel_values(ra_p, dec_p)]


def _cache_stars(cache, tic):
    """Stars of one target from a local Gaia cache, normalised to dict(source_id, ra, dec, pmra, pmdec, ref_epoch,
    sep_arcsec, delta_g, g_mag, is_target)."""
    tic = str(tic)
    entry = cache
    if isinstance(cache, dict):
        if "hosts" in cache:
            entry = cache["hosts"].get(tic)
        elif tic in cache:
            entry = cache[tic]
        elif "stars" in cache:
            entry = cache["stars"]
        else:
            entry = None
    if entry is None:
        return []
    if isinstance(entry, dict):                                  # one S5 entry: the target plus neighbours (no positions)
        raw = [dict(entry, is_target=True, sep_arcsec=0.0, delta_g=0.0, neighbours=None)] + list(entry.get("neighbours") or [])
    else:
        raw = list(entry)
    out = []
    for s in raw:
        sep = s.get("sep_arcsec") if s.get("sep_arcsec") is not None else s.get("separation_arcsec")
        ref_ep = dossier._finite_or_none(s.get("ref_epoch"))
        out.append(dict(source_id=str(s.get("source_id")), ra=s.get("ra"), dec=s.get("dec"), pmra=s.get("pmra"),
                        pmdec=s.get("pmdec"), ref_epoch=2016.0 if ref_ep is None else ref_ep, sep_arcsec=sep,
                        delta_g=s.get("delta_g"),
                        g_mag=s.get("phot_g_mean_mag"), is_target=bool(s.get("is_target", False))))
    g_t = next((s["g_mag"] for s in out if s["is_target"] and s["g_mag"] is not None), None)
    for s in out:
        if s["delta_g"] is None and s["g_mag"] is not None and g_t is not None:
            s["delta_g"] = float(s["g_mag"]) - float(g_t)
    return out


def gaia_for_tpf(cache, tic, ctx):
    """(gaia list with TPF x, y for build_dossier, degradations). The target sits at the TPF target pixel (header
    RA/Dec + proper motion, as aldebaran.py), keeping the cache source_id; neighbours are projected from the cache."""
    stars = _cache_stars(cache, tic)
    tgt = next((s for s in stars if s["is_target"]), None)
    degr = []
    txy = ctx.get("target_xy")
    if txy is not None and len(txy) == 2 and all(dossier._finite_or_none(v) is not None for v in txy):
        gaia = [dict(source_id=tgt["source_id"] if tgt else f"TIC {tic}", sep_arcsec=0.0, delta_g=0.0, is_target=True,
                     x=ctx["target_xy"][0], y=ctx["target_xy"][1])]
    else:
        gaia = []
        degr.append(dict(code="TPF_TARGET_XY_UNAVAILABLE", tic_id=str(tic)))
    lost = []
    for s in stars:
        if s["is_target"]:
            continue
        if dossier._finite_or_none(s["ra"]) is None or dossier._finite_or_none(s["dec"]) is None:
            lost.append(s["source_id"])
            continue
        x, y = radec_to_xy(ctx["wcs"], s["ra"], s["dec"], s["pmra"], s["pmdec"], s["ref_epoch"], ctx["epoch_btjd"])
        gaia.append(dict(source_id=s["source_id"], sep_arcsec=s["sep_arcsec"], delta_g=s["delta_g"], is_target=False, x=x, y=y))
    if not stars:
        degr.append(dict(code="GAIA_CACHE_NO_ENTRY", tic_id=str(tic)))
    if lost:
        degr.append(dict(code="GAIA_NEIGHBOUR_NOT_PROJECTABLE", reason="no ra/dec in the cache entry", n=len(lost),
                         source_ids=lost))
    return gaia, degr


def add_local_files(bundle, a):
    """Attach the local LC, TPF and Gaia cache to a bundle (in place)."""
    P, T0, dur = (bundle.get(k) for k in ("period_days", "t0_btjd", "duration_days"))
    notes = bundle.setdefault("degradations", [])
    prods = bundle.setdefault("input_products", [])
    tic = bundle.get("tic_id")
    if a.lc_fits:
        prods.extend(_validate_spoc_fits(p, tic, "lc") for p in a.lc_fits)
        bundle["lc"] = lc_from_fits(a.lc_fits, expected_tic=tic, period=P, t0=T0, duration=dur)
    if a.tpf_fits:
        prods.append(_validate_spoc_fits(a.tpf_fits, tic, "tpf"))
        tpf, ctx, tnotes = tpf_from_fits(a.tpf_fits, float(P), float(T0), float(dur), expected_tic=tic)
        notes.extend(dict(code=n.split(":")[0], detail=n) for n in tnotes)
        if tpf is not None:
            bundle["tpf"] = tpf
        if a.gaia_cache:
            gaia, degr = gaia_for_tpf(json.loads(Path(a.gaia_cache).read_text(encoding="utf-8")), bundle["tic_id"], ctx)
            bundle["gaia"] = gaia
            notes.extend(degr)
    elif a.gaia_cache:
        raise SystemExit("--gaia-cache needs --tpf-fits (the stars are placed with the TPF WCS)")
    return bundle


# ---------------------------------------------------------------------------------------------- triage queue
def triage_index(records):
    """CANDIDATE apart from REVIEW_*, REVIEW items in the v9.3 zero-fit order; other statuses are only counted."""
    rows = []
    for rec in records:
        for b in bundles_from_trace_record(rec):
            rows.append(dict(case_id=rec.get("case_id"), tic_id=str(b["tic_id"]), signal_tag=b.get("signal_tag"),
                             peak_rank=(b.get("trace") or {}).get("peak_rank"),
                             status=str(b["status"]),
                             display_label=dossier.display_label(b["status"], b["trace"]), sde=dossier._finite_or_none(b["sde"]),
                             period_days=b["period_days"], t0_btjd=b.get("t0_btjd")))
    review = dossier.sort_review_items([r for r in rows if r["status"].startswith("REVIEW_")])
    for i, r in enumerate(review, 1):
        r["triage_rank"] = i
    other = {}
    for r in rows:
        if r["status"] != "CANDIDATE" and not r["status"].startswith("REVIEW_"):
            other[r["status"]] = other.get(r["status"], 0) + 1
    return dict(method=dossier.TRIAGE_METHOD, ml_ranker="DEFERRED_TO_V9_4",
                candidates=sorted(
                    (r for r in rows if r["status"] == "CANDIDATE"),
                    key=lambda r: (r["tic_id"].zfill(20), str(r.get("signal_tag") or ""),
                                   float(r["period_days"]) if dossier._finite_or_none(r.get("period_days")) is not None else float("inf")),
                ),
                review=review, not_triaged_counts=dict(sorted(other.items())),
                disclaimer="Reading order only: no status is changed, a REVIEW item stays REVIEW.")


def _triage_md(ix):
    lines = ["# Triage index", "", f"Method: {ix['method']} (SDE descending within each REVIEW subclass; ML ranker "
             f"{ix['ml_ranker']}).", "", f"> {ix['disclaimer']}", "", f"## CANDIDATE ({len(ix['candidates'])})", ""]
    lines += [f"- TIC {r['tic_id']} ({r['case_id']}, {r.get('signal_tag') or ''}), SDE {dossier._fmt(r['sde'])}" for r in ix["candidates"]] or ["none"]
    lines += ["", f"## REVIEW ({len(ix['review'])})", "", "| rank | subclass | TIC | case | SDE | label |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['triage_rank']} | {r['status']} | {r['tic_id']} | {r['case_id']} | {dossier._fmt(r['sde'])} | "
              f"{r['display_label']} |" for r in ix["review"]]
    lines += ["", "## Not triaged (counts)", ""] + [f"- {k}: {v}" for k, v in ix["not_triaged_counts"].items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------- reviewer log
def validate_review_entry(e):
    """A clean review log entry or ValueError. Minutes and seconds must agree when both are given."""
    if not isinstance(e, dict):
        raise ValueError("a review entry is a JSON object")
    extra = set(e) - REVIEW_KEYS
    if extra:
        raise ValueError(f"unknown review entry keys {sorted(extra)}")
    for k in ("tic_id", "status", "taxonomy"):
        if not str(e.get(k) or "").strip():
            raise ValueError(f"review entry needs {k}")
    if e["taxonomy"] not in dossier.REVIEW_TAXONOMY:
        raise ValueError(f"taxonomy {e['taxonomy']!r} not in {dossier.REVIEW_TAXONOMY}")
    sec, mins = e.get("review_seconds"), e.get("review_minutes")
    if sec is None and mins is None:
        raise ValueError("review entry needs review_seconds or review_minutes")
    sec = float(sec) if sec is not None else 60.0 * float(mins)
    if not (math.isfinite(sec) and sec >= 0):
        raise ValueError("review time must be finite and >= 0")
    if mins is not None and (not math.isfinite(float(mins)) or abs(float(mins) * 60.0 - sec) > 1.0):
        raise ValueError("review_minutes and review_seconds disagree")
    return dict(tic_id=str(e["tic_id"]), status=str(e["status"]), display_label=str(e.get("display_label") or e["status"]),
                review_seconds=round(sec, 1), review_minutes=round(sec / 60.0, 3), taxonomy=e["taxonomy"],
                notes=str(e.get("notes") or ""),
                recorded_utc=str(e.get("recorded_utc") or datetime.datetime.now(datetime.timezone.utc).isoformat()),
                disclaimer=dossier.REVIEW_LOG_DISCLAIMER)


def read_review_log(path):
    return [validate_review_entry(json.loads(x)) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def summarize_reviews(entries):
    """Count, minutes per target (an entry is one sitting; a target's minutes are summed) and the taxonomy breakdown."""
    per = {}
    for e in entries:
        per[e["tic_id"]] = per.get(e["tic_id"], 0.0) + e["review_minutes"]
    mins = list(per.values())
    tax = {}
    for e in entries:
        tax[e["taxonomy"]] = tax.get(e["taxonomy"], 0) + 1
    return dict(n_entries=len(entries), n_targets=len(per),
                minutes_per_target=dict(median=statistics.median(mins) if mins else None,
                                        mean=statistics.fmean(mins) if mins else None, total=sum(mins)),
                per_target_minutes=dict(sorted(per.items())), taxonomy_counts=dict(sorted(tax.items())),
                disclaimer=dossier.REVIEW_LOG_DISCLAIMER)


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle")
    ap.add_argument("--trace-record")
    ap.add_argument("--case-id")
    ap.add_argument("--trace-jsonl")
    ap.add_argument("--tic")
    ap.add_argument("--status")
    ap.add_argument("--period", type=float)
    ap.add_argument("--t0", type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--sde", type=float)
    ap.add_argument("--depth-ppm", type=float)
    ap.add_argument("--lc-fits", nargs="+")
    ap.add_argument("--tpf-fits")
    ap.add_argument("--gaia-cache")
    ap.add_argument("--record-review")
    ap.add_argument("--entry-json")
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--taxonomy")
    ap.add_argument("--notes", default="")
    ap.add_argument("--summarize-reviews")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    if a.record_review:
        try:
            raw = (json.loads(Path(a.entry_json).read_text(encoding="utf-8")) if a.entry_json else
                   dict(tic_id=a.tic, status=a.status, review_minutes=a.minutes, taxonomy=a.taxonomy, notes=a.notes))
            e = validate_review_entry(raw)
        except ValueError as exc:
            ap.error(f"review entry refused: {exc}")
        with open(a.record_review, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n")
        print(json.dumps(e, indent=1))
        return e
    if a.summarize_reviews:
        try:
            s = summarize_reviews(read_review_log(a.summarize_reviews))
        except ValueError as exc:
            ap.error(f"review log refused: {exc}")
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "review_summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(json.dumps(s, indent=1))
        return s

    if not a.out:
        ap.error("--out is required")
    if a.trace_jsonl:
        tr_path = Path(a.trace_jsonl)
        recs = [json.loads(x) for x in tr_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        gates_path = tr_path.with_name("rc2_all_gates.jsonl")
        if gates_path.is_file() and any("all_gate_traces" not in r for r in recs):
            by_key: dict[tuple[str, str], list[dict]] = {}
            by_tic: dict[str, list[dict]] = {}
            for line in gates_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                gt = json.loads(line)
                tid = str(gt.get("tic_id", ""))
                att = str(gt.get("attempt_id", ""))
                by_key.setdefault((tid, att), []).append(gt)
                by_tic.setdefault(tid, []).append(gt)
            for r in recs:
                if "all_gate_traces" not in r:
                    tid = str(r.get("tic_id", ""))
                    att = str(r.get("attempt_id", ""))
                    matched = by_key.get((tid, att)) or by_tic.get(tid) or []
                    if matched:
                        r["all_gate_traces"] = matched
        ix = triage_index(recs)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "triage_index.json").write_text(json.dumps(dossier._json_safe(ix), indent=1, allow_nan=False), encoding="utf-8")
        (Path(a.out) / "triage_index.md").write_text(_triage_md(ix), encoding="utf-8")
        print(json.dumps(dict(n_candidates=len(ix["candidates"]), n_review=len(ix["review"]), out=a.out), indent=1))
        return ix
    if sum(map(bool, (a.bundle, a.trace_record, a.tic))) != 1:
        ap.error("give exactly one of --bundle, --trace-record or --tic")
    if a.bundle:
        if a.lc_fits or a.tpf_fits or a.gaia_cache:
            ap.error("--bundle carries its own arrays; local FITS go with --trace-record or --tic")
        bundles = [json.loads(Path(a.bundle).read_text(encoding="utf-8"))]
    elif a.trace_record:
        if not a.case_id:
            ap.error("--trace-record needs --case-id")
        recs = [
            json.loads(x)
            for x in Path(a.trace_record).read_text(encoding="utf-8").splitlines()
            if x.strip() and json.loads(x).get("case_id") == a.case_id
        ]
        if not recs:
            ap.error(f"case {a.case_id} not found")
        bundles = []
        for rec in recs:
            bundles.extend(bundles_from_trace_record(rec))
    else:
        if a.status is None or None in (a.period, a.t0, a.duration):
            ap.error("--tic needs --status, --period, --t0 and --duration")
        try:
            _validate_ephemeris(a.period, a.t0, a.duration)
        except ValueError as exc:
            ap.error(str(exc))
        bundles = [dict(tic_id=a.tic, status=a.status, period_days=a.period, t0_btjd=a.t0, duration_days=a.duration,
                        sde=a.sde, depth_ppm=a.depth_ppm,
                        signal_tag=_format_signal_tag(a.tic, a.period, a.t0))]
    if a.lc_fits or a.tpf_fits or a.gaia_cache:
        try:
            for bundle in bundles:
                _validate_ephemeris(bundle.get("period_days"), bundle.get("t0_btjd"), bundle.get("duration_days"))
                add_local_files(bundle, a)
        except ValueError as exc:
            ap.error(str(exc))
    results = [dossier.build_dossier(b, a.out) for b in bundles]
    if len(results) == 1:
        res = results[0]
        print(json.dumps({k: res[k] for k in ("tic_id", "signal_tag", "status", "display_label", "runtime_s", "paths")}, indent=1))
        return res
    summary = dict(
        results[0],
        n_dossiers=len(results),
        dossiers=results,
        all_paths=[r["paths"] for r in results],
    )
    print(json.dumps([
        {k: r[k] for k in ("tic_id", "signal_tag", "status", "display_label", "runtime_s", "paths")}
        for r in results
    ], indent=1))
    return summary


if __name__ == "__main__":
    main()
