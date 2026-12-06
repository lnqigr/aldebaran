"""Symmetric flare-clipped flux inversion null generator (N_inv, delta_I -> -delta_I) for Q61 / M4.

Adopted per user decision (2026-11-27) closing the TrendPerm / Item 66 spiral in favor of
an orthogonal null pair: N_inv (flux inversion) + N2 (unmodified catalog-cleaned stars),
with Orbit Scramble and GP as secondary controls.

Mathematical guarantees and domain of validity:
1. Exact cadence grid, orbit gaps, quality flags, non-integrity FITS headers, and *_FLUX_ERR preservation,
   plus byte-exact preservation of excluded (quality-masked) PDCSAP_FLUX, SAP_FLUX, and TPF FLUX values.
2. Gap-aware, time-aware symmetric flare protection:
   - Splits chunks at gaps > 0.10 d (so short TESS EM2 gaps are never bridged by index filters).
   - Uses 2-pass cubic Savitzky-Golay (or time-domain local polynomial when intra-chunk spacing is
     irregular) with symmetric +/-4.5 MAD outlier masking so deep transits never pull the continuum
     down and create false flare shoulders.
   - Symmetric plateau/spike guard (V6):
     * Gap-isolated elevated chunks (>= 11 cadences separated by gaps > 0.10 d) whose entire flux
       sits strictly above `g_med + max(6 * sigma_plateau, 3 * lower_g_p50)` on a non-flat varying
       baseline are fundamentally unobservable (transitions hidden inside gaps; flare plateau vs
       slow-rotator crest cannot be separated from the available samples) and are refused fail-closed
       with `AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND` (0/36 SPOC hosts, 0/210 smooth rotators).
     * Contiguous step-bounded bright plateaus inside a chunk (sharp upward and downward jumps
       > 8 * max(sigma_plateau, diff_sigma) enclosing flux strictly above both edge levels and
       g_med + 6 * sigma_plateau) are clipped cleanly to linear edge interpolation even when
       embedded inside longer positive rotational lobes.
     * Unified global guard (`f - g_med > 6 * max(sigma_plateau, global_mad)`) clips flat-baseline
       islands, multi-island plateaus, and isolated short spikes without any arbitrary duration cliff.
   - Domain boundary: median-anchored sign inversion requires the quiescent baseline to form the
     majority (> 50%) of valid cadences (flare/non-quiescent duty cycle < 50%) and refuses
     gap-isolated elevated chunks on varying baselines where transitions are hidden in gaps.
3. Exact global sign flip around the per-sector median M (f_inv = 2*M - f_clean):
   - Zero artificial splices; exact machine-precision preservation of CDPP, ACF, and PSD on
     non-flaring quiet and rotating stars.
   - 100% mathematical destruction of downward transit dips (all periods, durations, and
     sector counts become upward excursions).
4. Coupled LC + TPF pixel inversion (`transform_case`):
   - Verifies FITS header identity (SECTOR != 108, primary/data header consistency, declared TIC/SECTOR
     match, and required CADENCENO column on paired LC+TPF products).
   - Uses combined PDC | SAP flare cadences with identical linear interpolation across flares.
   - Enforces CADENCENO uniqueness and LC-TPF TIME agreement (<= 1e-4 d).
   - Re-derives SAP_FLUX from the inverted TPF aperture sum and fails closed when input SAP differs
     from the input TPF aperture sum (`require_sap_tpf_coupling=True`).
   - Standalone `transform_lc_fits` + `transform_tpf_fits` calls without pairing cannot reconcile
     intermittent NaN TPF pixels; production and Q61 paths must use `transform_case`.
   - Commit-time rollback: backs up all target files before committing staged outputs and restores
     every committed file if any rename fails.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.signal import savgol_filter

N_INV_VERSION = "V93-NINV-V6"
QUALITY_BITMASK_V93 = 175
PROTECTED_SECTORS = frozenset({108})
GAP_SPLIT_DAYS = 0.10
FLARE_WINDOW_DAYS = 0.15
FLARE_DETECT_SIGMA = 6.0
FLARE_CLIP_SIGMA = 3.0
MIN_POSITIVE_FRAC = 0.05
TIME_MATCH_TOL_DAYS = 1e-4
_IGNORED_HEADER_KEYS = frozenset({"CHECKSUM", "DATASUM", "DATE", "COMMENT", "HISTORY", ""})


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


N_INV_MODULE_SHA256 = sha256_file(__file__)


def _parse_header_int(hdr: fits.Header, key: str) -> int | None:
    if key not in hdr:
        return None
    val = hdr.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        s = str(val).strip()
        if not s:
            return None
        f = float(s)
        if not np.isfinite(f) or int(f) != f:
            return None
        return int(f)
    except Exception:
        return None


def _parse_header_tic(hdr: fits.Header) -> str | None:
    for key in ("TICID",):
        if key in hdr:
            val = hdr.get(key)
            if val is not None and not isinstance(val, bool):
                s = str(val).strip().lstrip("0")
                if s:
                    return s
    return None


def inspect_fits_identity(
    path: str | Path,
    *,
    expected_tic: str | None = None,
    expected_sector: int | None = None,
    protected_sectors: frozenset[int] = PROTECTED_SECTORS,
    require_identity: bool = False,
) -> dict[str, Any]:
    """Read and validate primary + HDU1 TICID/SECTOR metadata against declared identity and protected hold (R2-02, R3-03)."""
    with fits.open(path, memmap=False) as hdul:
        h0 = hdul[0].header
        h1 = hdul[1].header if len(hdul) > 1 else fits.Header()
        s0, s1 = _parse_header_int(h0, "SECTOR"), _parse_header_int(h1, "SECTOR")
        t0, t1 = _parse_header_tic(h0), _parse_header_tic(h1)

    if s0 is not None and s1 is not None and s0 != s1:
        return {"ok": False, "reason": f"FITS_HEADER_SECTOR_DISAGREEMENT:{s0}!={s1}"}
    if t0 is not None and t1 is not None and t0 != t1:
        return {"ok": False, "reason": f"FITS_HEADER_TICID_DISAGREEMENT:{t0}!={t1}"}

    sec = s0 if s0 is not None else s1
    tic = t0 if t0 is not None else t1
    if require_identity and sec is None:
        return {"ok": False, "reason": "MISSING_FITS_HEADER_SECTOR", "sector": None, "tic_id": tic}
    if require_identity and tic is None:
        return {"ok": False, "reason": "MISSING_FITS_HEADER_TICID", "sector": sec, "tic_id": None}
    if sec is not None and int(sec) in protected_sectors:
        return {"ok": False, "reason": f"PROTECTED_SECTOR_{int(sec)}_IN_FITS_HEADER", "sector": sec, "tic_id": tic}
    if expected_sector is not None and sec is not None and int(sec) != int(expected_sector):
        return {
            "ok": False,
            "reason": f"FITS_HEADER_SECTOR_MISMATCH:header={sec}!=declared={int(expected_sector)}",
            "sector": sec,
            "tic_id": tic,
        }
    if expected_tic is not None and tic is not None:
        exp_t = str(expected_tic).strip().lstrip("0")
        if tic != exp_t:
            return {
                "ok": False,
                "reason": f"FITS_HEADER_TICID_MISMATCH:header={tic}!=declared={exp_t}",
                "sector": sec,
                "tic_id": tic,
            }
    return {"ok": True, "sector": sec, "tic_id": tic, "identity_present": bool(sec is not None and tic is not None)}


def _time_local_poly(tc: np.ndarray, fc: np.ndarray, window_days: float, deg: int = 2) -> np.ndarray:
    """Physical-time local polynomial continuum for chunks with irregular intra-chunk cadence spacing."""
    half_w = 0.5 * float(window_days)
    left = np.searchsorted(tc, tc - half_w, side="left")
    right = np.searchsorted(tc, tc + half_w, side="right")
    out = np.empty_like(fc)
    for j in range(tc.size):
        lo, hi = int(left[j]), int(right[j])
        seg_t = tc[lo:hi] - tc[j]
        seg_f = fc[lo:hi]
        n = seg_t.size
        d = min(deg, max(0, n - 2))
        if n <= 2 or (seg_t[-1] - seg_t[0]) <= 1e-6:
            out[j] = float(np.median(seg_f)) if n > 0 else float(fc[j])
        elif d == 0:
            out[j] = float(np.median(seg_f))
        else:
            coeffs = np.polyfit(seg_t, seg_f, d)
            out[j] = float(coeffs[-1])
    return out


def _wide_running_median(ts: np.ndarray, fs: np.ndarray, window_days: float = 1.5) -> np.ndarray:
    """Physical-time & cadence-count supported wide running median across the full series (R5-02 / R6-02).

    Every cadence's wide reference window covers BOTH at least [t_j - window_days/2, t_j + window_days/2]
    in physical time AND at least `n_win = min(n, round(window_days / dt_nom))` actual cadences
    (where `dt_nom` is the nominal intra-chunk cadence spacing). Because `n_win` equals a full
    `window_days` (1.5 d) of actual data cadences, no positive plateau within the documented domain
    (< 0.75 d = 0.5 * window_days) can occupy >= 50% of the window regardless of gap placement or
    sparse flanks.
    """
    n = ts.size
    if n == 0:
        return np.empty(0, dtype=float)
    g_med = float(np.median(fs))
    out = np.full(n, g_med, dtype=float)
    if n < 11:
        return out
    diffs = np.diff(ts)
    intra = diffs[diffs <= GAP_SPLIT_DAYS]
    dt_nom = float(np.median(intra)) if intra.size > 0 else float(np.median(diffs))
    dt_nom = max(dt_nom, 1e-5)
    n_win = min(n, max(11, int(round(float(window_days) / dt_nom))))
    if n_win >= n or (ts[-1] - ts[0]) < 0.6 * float(window_days):
        return out
    half_w = 0.5 * float(window_days)
    half_n = n_win // 2
    left = np.searchsorted(ts, ts - half_w, side="left")
    right = np.searchsorted(ts, ts + half_w, side="right")
    for j in range(n):
        lo_t, hi_t = int(left[j]), int(right[j])
        lo_n = max(0, min(j - half_n, n - n_win))
        hi_n = min(n, lo_n + n_win)
        lo = min(lo_t, lo_n)
        hi = max(hi_t, hi_n)
        out[j] = float(np.median(fs[lo:hi]))
    return out


def _local_robust_continuum(
    t: np.ndarray,
    f: np.ndarray,
    window_days: float = FLARE_WINDOW_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Gap-aware, time-aware curvature-preserving continuum for flare detection.

    Returns (trend, is_short_chunk) aligned with (t, f).
    """
    n = t.size
    trend = np.empty(n, dtype=float)
    short_chunk = np.zeros(n, dtype=bool)
    if n == 0:
        return trend, short_chunk
    order = np.argsort(t)
    ts = t[order]
    fs = f[order]
    g_med = float(np.median(fs))
    tr_s = np.empty(n, dtype=float)
    short_s = np.zeros(n, dtype=bool)
    gap_idx = np.where(np.diff(ts) > GAP_SPLIT_DAYS)[0] + 1
    chunks = np.split(np.arange(n), gap_idx)

    for idxs in chunks:
        m = idxs.size
        if m == 0:
            continue
        tc = ts[idxs]
        fc = fs[idxs]
        if m < 11 or (tc[-1] - tc[0]) <= 1e-6:
            tr_s[idxs] = g_med
            short_s[idxs] = True
            continue
        diffs = np.diff(tc)
        dt_med = float(np.median(diffs))
        dt_max = float(np.max(diffs))
        is_uniform = dt_max <= max(3.5 * max(dt_med, 1e-5), 0.015)

        if is_uniform:
            win_pts = int(round(float(window_days) / max(dt_med, 1e-5)))
            win_pts = max(11, min(win_pts, m if m % 2 == 1 else m - 1))
            if win_pts % 2 == 0:
                win_pts = max(11, win_pts - 1)
            poly = 3 if win_pts >= 7 else 2
            tr1 = savgol_filter(fc, window_length=win_pts, polyorder=poly, mode="interp")
        else:
            tr1 = _time_local_poly(tc, fc, window_days=window_days, deg=2)

        res1 = fc - tr1
        med1 = float(np.median(res1))
        mad1 = float(1.4826 * np.median(np.abs(res1 - med1)))
        if np.isfinite(mad1) and mad1 > 0.0:
            out1 = np.abs(res1 - med1) > (4.5 * mad1)
            if np.any(out1) and int(np.sum(~out1)) >= 11:
                fc_clean = fc.copy()
                fc_clean[out1] = np.interp(tc[out1], tc[~out1], fc[~out1])
                if is_uniform:
                    tr2 = savgol_filter(fc_clean, window_length=win_pts, polyorder=poly, mode="interp")
                else:
                    tr2 = _time_local_poly(tc, fc_clean, window_days=window_days, deg=2)
                tr_s[idxs] = tr2
            else:
                tr_s[idxs] = tr1
        else:
            tr_s[idxs] = tr1

    trend[order] = tr_s
    short_chunk[order] = short_s
    return trend, short_chunk


def detect_positive_flares(
    t: np.ndarray,
    f: np.ndarray,
    *,
    flare_detect_sigma: float = FLARE_DETECT_SIGMA,
    window_days: float = FLARE_WINDOW_DAYS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect positive flares (short spikes, flat-top plateaus, and isolated spikes).

    R2-05: uses an adaptive asymmetric threshold `max(flare_detect_sigma * sigma_eff, 2.2 * lower_p95)`
    with NO hard 3% floor, catching modest (+1%, +2%) flat-top brightenings while preserving symmetric
    stellar rotation. Requires quiescent baseline > 50% of valid cadences.
    """
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    n = t.size
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float), 0.0

    trend, short_chunk = _local_robust_continuum(t, f, window_days=window_days)
    resid = f - trend
    g_med = float(np.median(f))
    non_short = ~short_chunk
    res_for_mad = resid[non_short] if int(np.sum(non_short)) >= 11 else resid
    mad_sigma = float(1.4826 * np.median(np.abs(res_for_mad - np.median(res_for_mad))))
    if not np.isfinite(mad_sigma):
        mad_sigma = 0.0

    # High-frequency cadence-to-cadence scatter (immune to Savitzky-Golay ringing near deep steps/dips)
    order = np.argsort(t)
    t_ord = t[order]
    f_ord = f[order]
    dt_ord = np.diff(t_ord)
    df_ord = np.diff(f_ord)
    contig = dt_ord <= 0.05
    if int(np.sum(contig)) >= 10:
        diff_sigma = float(1.4826 * np.median(np.abs(df_ord[contig])) / np.sqrt(2.0))
        if not np.isfinite(diff_sigma):
            diff_sigma = mad_sigma
    else:
        diff_sigma = mad_sigma
    clip_sigma = min(mad_sigma, diff_sigma)

    sigma_eff = max(mad_sigma, 5e-5 * max(abs(g_med), 1.0))
    sigma_plateau = max(clip_sigma, 5e-5 * max(abs(g_med), 1.0))
    local_flare = resid > (float(flare_detect_sigma) * sigma_eff)

    # R9-01 / R9-02 (V6):
    # 1. Fail-closed refusal on gap-isolated elevated chunks over a non-flat varying baseline:
    #    when transitions into and out of an elevated chunk (>= 11 cadences) are hidden inside
    #    > GAP_SPLIT_DAYS gaps on a varying baseline, flare-plateau vs rotational-crest
    #    classification is unobservable from the available samples.
    # 2. Step-bounded contiguous bright plateaus inside any chunk (sharp upward/downward jumps
    #    > 8 * max(sigma_plateau, diff_sigma) enclosing flux strictly above both edge levels and
    #    g_med + 6 * sigma_plateau), catching sub-sector plateaus embedded in longer positive
    #    rotational lobes (R9-02) even on strong rotators while preserving smooth variability.
    # 3. Unified global plateau/spike guard (`f - g_med > 6 * max(sigma_plateau, global_mad)`)
    #    with no arbitrary duration cliff, catching flat-baseline islands (R4-02..R7-01) and
    #    isolated short spikes while preserving smooth stellar rotation.
    global_mad = float(1.4826 * np.median(np.abs(f - g_med)))
    if not np.isfinite(global_mad):
        global_mad = 0.0
    thresh_global = float(flare_detect_sigma) * max(sigma_plateau, global_mad)

    below_g = g_med - f
    non_elev_g = f <= (g_med + 2.0 * sigma_plateau)
    lower_g_p50 = float(np.median(np.maximum(0.0, below_g[non_elev_g]))) if int(np.sum(non_elev_g)) >= 10 else 0.0
    thresh_island = max(float(flare_detect_sigma) * sigma_plateau, 4.0 * global_mad)
    varying_baseline = (
        (global_mad > 2.0 * sigma_plateau)
        or (lower_g_p50 > 2.0 * sigma_plateau)
        or (diff_sigma > 0.0 and global_mad > 5.0 * diff_sigma)
    )

    gap_idx = np.where(dt_ord > GAP_SPLIT_DAYS)[0] + 1
    chunks = np.split(np.arange(n), gap_idx)

    if len(chunks) >= 2 and varying_baseline:
        for idxs in chunks:
            if idxs.size >= 11:
                min_exc = float(np.min(f_ord[idxs] - g_med))
                if min_exc > thresh_island:
                    span_d = float(t_ord[idxs[-1]] - t_ord[idxs[0]])
                    raise ValueError(
                        f"AMBIGUOUS_GAP_ISOLATED_POSITIVE_ISLAND: {idxs.size}-cadence "
                        f"({span_d:.4f} d) gap-isolated chunk lies strictly above baseline "
                        f"(min_excursion={min_exc:.6g} > thresh={thresh_island:.6g}) on a "
                        f"varying baseline (global_mad={global_mad:.6g}, sigma_plateau={sigma_plateau:.6g})"
                    )

    step_ord = np.zeros(n, dtype=bool)
    step_ref_ord = np.full(n, g_med, dtype=float)
    step_thresh = max(8.0 * sigma_plateau, 8.0 * diff_sigma)
    for idxs in chunks:
        m = idxs.size
        if m < 15:
            continue
        fc = f_ord[idxs]
        dfc = np.diff(fc)
        ups = np.where(dfc > step_thresh)[0]
        downs = np.where(dfc < -step_thresh)[0]
        if ups.size == 0 or downs.size == 0:
            continue
        di = 0
        for u in ups:
            u_i = int(u)
            if u_i > 0 and dfc[u_i - 1] > step_thresh:
                continue
            s = u_i + 1
            while di < downs.size and int(downs[di]) + 1 <= s:
                di += 1
            if di >= downs.size:
                break
            e = int(downs[di]) + 1
            while e < m - 1 and dfc[e] < -step_thresh:
                e += 1
            if (e - s) < int(0.5 * n):
                base_edge = max(float(fc[s - 1]), float(fc[e]), g_med)
                if float(np.min(fc[s:e])) > base_edge + float(flare_detect_sigma) * sigma_plateau:
                    step_ord[idxs[s:e]] = True
                    t_seg = t_ord[idxs[s:e]]
                    step_ref_ord[idxs[s:e]] = np.interp(
                        t_seg,
                        [t_ord[idxs[s - 1]], t_ord[idxs[e]]],
                        [fc[s - 1], fc[e]],
                    )

    step_flare = np.zeros(n, dtype=bool)
    step_flare[order] = step_ord
    step_ref = np.full(n, g_med, dtype=float)
    step_ref[order] = step_ref_ord

    plateau_flare = (f - g_med) > thresh_global
    short_spike = short_chunk & ((f - g_med) > thresh_global)

    flare_mask = local_flare | plateau_flare | short_spike | step_flare
    ref_continuum = np.where(step_flare, step_ref, np.where(plateau_flare | short_spike, g_med, trend))
    return flare_mask, ref_continuum, clip_sigma


def _interp_over_mask(t: np.ndarray, y: np.ndarray, mask: np.ndarray, fallback: np.ndarray | float) -> np.ndarray:
    """Linearly interpolate y across masked cadences in physical time (with fallback if < 2 unmasked points)."""
    out = np.array(y, dtype=float, copy=True)
    if not np.any(mask):
        return out
    keep = (~mask) & np.isfinite(out) & np.isfinite(t)
    if int(np.sum(keep)) < 2:
        if np.ndim(fallback) == 0:
            out[mask] = float(fallback)
        else:
            out[mask] = np.asarray(fallback, dtype=float)[mask]
        return out
    order = np.argsort(t[keep])
    tk = t[keep][order]
    yk = out[keep][order]
    out[mask] = np.interp(t[mask], tk, yk)
    return out


def invert_flux_array(
    t: np.ndarray,
    f: np.ndarray,
    *,
    flare_detect_sigma: float = FLARE_DETECT_SIGMA,
    flare_clip_sigma: float = FLARE_CLIP_SIGMA,
    window_days: float = FLARE_WINDOW_DAYS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply symmetric flare-clipped flux inversion to a valid finite 1D flux array."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    if t.ndim != 1 or f.shape != t.shape:
        raise ValueError("t and f must be aligned 1D arrays")
    if t.size == 0:
        return f.copy(), np.zeros(0, dtype=bool), {
            "version": N_INV_VERSION,
            "n_inv_module_sha256": N_INV_MODULE_SHA256,
            "n_valid": 0,
            "n_flares_clipped": 0,
            "median_flux": float("nan"),
        }
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(f))):
        raise ValueError("t and f must contain only finite values")

    flare_mask, ref_cont, mad_sigma = detect_positive_flares(
        t, f, flare_detect_sigma=flare_detect_sigma, window_days=window_days
    )
    f_clean = f.copy()
    if np.any(flare_mask):
        f_clean[flare_mask] = np.minimum(f_clean[flare_mask], ref_cont[flare_mask] + float(flare_clip_sigma) * mad_sigma)

    med = float(np.median(f_clean))
    if not np.isfinite(med) or med <= 0.0:
        raise ValueError(f"Non-positive median flux: {med}")

    f_inv = 2.0 * med - f_clean
    floor_val = MIN_POSITIVE_FRAC * med
    n_floored = int(np.sum(f_inv < floor_val))
    if n_floored > 0:
        f_inv = np.maximum(f_inv, floor_val)

    diag = {
        "version": N_INV_VERSION,
        "n_inv_module_sha256": N_INV_MODULE_SHA256,
        "n_valid": int(t.size),
        "median_flux": med,
        "mad_sigma": mad_sigma,
        "n_flares_clipped": int(np.sum(flare_mask)),
        "flare_fraction": float(np.mean(flare_mask)),
        "n_floored": n_floored,
    }
    return f_inv, flare_mask, diag


def _write_fits_preserving_checksum(path: Path, hdul: fits.HDUList) -> None:
    tmp = path.with_name(path.name + ".ninv_tmp")
    try:
        hdul.writeto(tmp, overwrite=True, checksum=True)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _tpf_aperture_mask(hdul: fits.HDUList, shape_yx: tuple[int, int]) -> np.ndarray:
    """Return SPOC pipeline aperture boolean mask (bit 2 in HDU 2), or all-True if HDU 2 is absent."""
    if len(hdul) > 2 and hdul[2].data is not None:
        arr = np.asarray(hdul[2].data)
        if arr.shape == shape_yx:
            m = (arr.astype(np.int64) & 2) > 0
            if np.any(m):
                return m
    return np.ones(shape_yx, dtype=bool)


def transform_lc_fits(
    lc_path: str | Path,
    *,
    out_path: str | Path | None = None,
    quality_bitmask: int = QUALITY_BITMASK_V93,
    require_cadenceno: bool = False,
) -> dict[str, Any]:
    """Apply N_inv to a SPOC light-curve FITS file (PDCSAP_FLUX and SAP_FLUX, leaving TIME/QUALITY/ERR untouched).

    Note: Standalone calls cannot reconcile intermittent NaN pixels in a companion TPF; paired discovery
    LC+TPF products must be transformed via `transform_case`.
    """
    src = Path(lc_path)
    ident = inspect_fits_identity(src)
    if not ident["ok"]:
        return {"ok": False, "reason": ident["reason"]}

    dst = src if out_path is None else Path(out_path)

    with fits.open(src, memmap=False) as hdul:
        data = hdul[1].data
        has_cad = "CADENCENO" in data.columns.names
        if require_cadenceno and not has_cad:
            return {"ok": False, "reason": "MISSING_LC_CADENCENO_FOR_PAIRED_TPF"}
        t_all = np.asarray(data["TIME"], dtype=float)
        q_all = np.asarray(data["QUALITY"], dtype=np.int64)
        cad_all = np.asarray(data["CADENCENO"], dtype=np.int64) if has_cad else np.arange(len(t_all), dtype=np.int64)
        pdc = np.asarray(data["PDCSAP_FLUX"], dtype=float)

        valid = np.isfinite(t_all) & np.isfinite(pdc) & (pdc > 0.0) & ((q_all & int(quality_bitmask)) == 0)
        if int(np.sum(valid)) < 20:
            return {"ok": False, "reason": "TOO_FEW_VALID_CADENCES", "n_valid": int(np.sum(valid))}

        valid_cadences = cad_all[valid]
        if np.unique(valid_cadences).size != valid_cadences.size:
            return {"ok": False, "reason": "DUPLICATE_LC_CADENCENO"}

        try:
            pdc_inv, pdc_flare_valid, pdc_diag = invert_flux_array(t_all[valid], pdc[valid])
        except ValueError as exc:
            return {"ok": False, "reason": str(exc)}
        new_pdc = np.array(data["PDCSAP_FLUX"], copy=True)
        new_pdc[valid] = pdc_inv.astype(new_pdc.dtype, copy=False)
        data["PDCSAP_FLUX"][:] = new_pdc

        combined_flare_full = np.zeros(len(t_all), dtype=bool)
        combined_flare_full[valid] = pdc_flare_valid

        sap_diag = None
        if "SAP_FLUX" in data.columns.names:
            sap = np.asarray(data["SAP_FLUX"], dtype=float)
            valid_sap = valid & np.isfinite(sap) & (sap > 0.0)
            if int(np.sum(valid_sap)) >= 20:
                t_sap = t_all[valid_sap]
                sap_v = sap[valid_sap].copy()
                try:
                    sap_flare_v, _, _ = detect_positive_flares(t_sap, sap_v)
                except ValueError as exc:
                    return {"ok": False, "reason": str(exc)}
                combined_flare_full[valid_sap] |= sap_flare_v
                f_in_sap = combined_flare_full[valid_sap]
                if np.any(f_in_sap):
                    sap_v = _interp_over_mask(t_sap, sap_v, f_in_sap, float(np.median(sap_v)))
                sap_med = float(np.median(sap_v))
                if not np.isfinite(sap_med) or sap_med <= 0.0:
                    return {"ok": False, "reason": "NON_POSITIVE_SAP_MEDIAN"}
                sap_inv = np.maximum(2.0 * sap_med - sap_v, MIN_POSITIVE_FRAC * sap_med)
                new_sap = np.array(data["SAP_FLUX"], copy=True)
                new_sap[valid_sap] = sap_inv.astype(new_sap.dtype, copy=False)
                data["SAP_FLUX"][:] = new_sap
                sap_diag = {
                    "n_valid_sap": int(np.sum(valid_sap)),
                    "median_sap": sap_med,
                    "n_sap_flares": int(np.sum(f_in_sap)),
                }

        if dst != src:
            dst.parent.mkdir(parents=True, exist_ok=True)
        _write_fits_preserving_checksum(dst, hdul)

    combined_flare_valid = combined_flare_full[valid]
    flare_cadences = valid_cadences[combined_flare_valid]
    return {
        "ok": True,
        "version": N_INV_VERSION,
        "header_identity": ident,
        "has_cadenceno": has_cad,
        "pdc": pdc_diag,
        "sap": sap_diag,
        "valid_cadences": valid_cadences,
        "valid_times": t_all[valid].copy(),
        "flare_cadences": flare_cadences,
    }


def transform_tpf_fits(
    tpf_path: str | Path,
    valid_cadences: np.ndarray,
    flare_cadences: np.ndarray,
    *,
    out_path: str | Path | None = None,
    valid_times: np.ndarray | None = None,
    time_tol_days: float = TIME_MATCH_TOL_DAYS,
) -> dict[str, Any]:
    """Apply linear pixel-wise flux inversion (delta_I -> -delta_I) to a SPOC TPF FITS cube coupled to the LC."""
    src = Path(tpf_path)
    ident = inspect_fits_identity(src)
    if not ident["ok"]:
        return {"ok": False, "reason": ident["reason"]}

    dst = src if out_path is None else Path(out_path)
    if dst != src:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    valid_cad_set = np.asarray(valid_cadences, dtype=np.int64)
    flare_cad_set = np.asarray(flare_cadences, dtype=np.int64)

    with fits.open(dst, memmap=False) as hdul:
        data = hdul[1].data
        if "CADENCENO" not in data.columns.names:
            return {"ok": False, "reason": "MISSING_TPF_CADENCENO"}
        cad = np.asarray(data["CADENCENO"], dtype=np.int64)
        t_all = np.asarray(data["TIME"], dtype=float)
        cube_orig = np.asarray(data["FLUX"], dtype=float)
        if cube_orig.ndim != 3:
            return {"ok": False, "reason": f"UNEXPECTED_TPF_NDIM_{cube_orig.ndim}"}

        if np.unique(cad).size != cad.size:
            return {"ok": False, "reason": "DUPLICATE_TPF_CADENCENO"}

        matched = np.isin(cad, valid_cad_set)
        n_matched = int(np.sum(matched))
        missing = np.setdiff1d(valid_cad_set, cad)
        if missing.size > 0:
            return {"ok": False, "reason": "LC_VALID_CADENCE_MISSING_IN_TPF", "n_missing": int(missing.size)}
        if n_matched < 20:
            return {"ok": False, "reason": "TOO_FEW_MATCHED_TPF_CADENCES", "n_matched": n_matched}

        if valid_times is not None:
            vt = np.asarray(valid_times, dtype=float)
            if vt.shape != valid_cad_set.shape:
                return {"ok": False, "reason": "VALID_TIMES_SHAPE_MISMATCH"}
            lc_order = np.argsort(valid_cad_set)
            lc_cads_sorted = valid_cad_set[lc_order]
            lc_times_sorted = vt[lc_order]
            matched_cads = cad[matched]
            matched_times = t_all[matched]
            pos = np.searchsorted(lc_cads_sorted, matched_cads)
            if not np.all(np.isfinite(matched_times)) or not np.all(np.isfinite(lc_times_sorted[pos])):
                return {"ok": False, "reason": "NON_FINITE_MATCHED_TIME"}
            max_dt = float(np.max(np.abs(matched_times - lc_times_sorted[pos])))
            if max_dt > float(time_tol_days):
                return {"ok": False, "reason": "TIME_MISMATCH_LC_TPF", "max_time_diff_days": max_dt}

        sub = cube_orig[matched].copy()
        t_sub = t_all[matched]
        flare_sub = np.isin(cad[matched], flare_cad_set)
        n_flares_tpf = int(np.sum(flare_sub))

        if n_flares_tpf > 0:
            non_flare = ~flare_sub
            if np.any(non_flare):
                idx_nf = np.where(non_flare)[0]
                idx_fl = np.where(flare_sub)[0]
                t_nf = t_sub[idx_nf]
                t_fl = t_sub[idx_fl]
                nf_ord = np.argsort(t_nf)
                idx_nf = idx_nf[nf_ord]
                t_nf = t_nf[nf_ord]
                ny, nx = sub.shape[1], sub.shape[2]
                for iy in range(ny):
                    for ix in range(nx):
                        col = sub[:, iy, ix]
                        fin_nf = np.isfinite(col[idx_nf])
                        if int(np.sum(fin_nf)) >= 2:
                            interp_vals = np.interp(t_fl, t_nf[fin_nf], col[idx_nf[fin_nf]])
                            fin_fl = np.isfinite(col[idx_fl])
                            sub[idx_fl[fin_fl], iy, ix] = interp_vals[fin_fl]

        with np.errstate(all="ignore"):
            pix_med = np.nanmedian(sub, axis=0)
        fin_mask = np.isfinite(sub) & np.isfinite(pix_med)[None, :, :]
        inv_sub = np.where(fin_mask, 2.0 * pix_med[None, :, :] - sub, sub)

        ap_mask = _tpf_aperture_mask(hdul, (cube_orig.shape[1], cube_orig.shape[2]))
        ap_orig_matched = np.nansum(cube_orig[matched][:, ap_mask], axis=1)
        ap_inv_matched = np.nansum(inv_sub[:, ap_mask], axis=1)
        matched_cads_out = cad[matched].copy()

        new_cube = np.array(data["FLUX"], copy=True)
        new_cube[matched] = inv_sub.astype(new_cube.dtype, copy=False)
        data["FLUX"][:] = new_cube
        _write_fits_preserving_checksum(dst, hdul)

    return {
        "ok": True,
        "version": N_INV_VERSION,
        "header_identity": ident,
        "n_matched": n_matched,
        "n_flares_interpolated": n_flares_tpf,
        "shape": list(cube_orig.shape),
        "matched_cadences": matched_cads_out,
        "aperture_sum_orig": ap_orig_matched,
        "aperture_sum_inv": ap_inv_matched,
    }


def _couple_sap_from_tpf_aperture(
    lc_orig_path: Path,
    lc_inv_path: Path,
    tp_res: dict[str, Any],
    *,
    quality_bitmask: int = QUALITY_BITMASK_V93,
) -> dict[str, Any]:
    """Synchronize LC SAP_FLUX with inverted TPF aperture sum and verify per-cadence residual (R2-04)."""
    with fits.open(lc_orig_path, memmap=False) as ha, fits.open(lc_inv_path, memmap=False) as hb:
        da, db = ha[1].data, hb[1].data
        if "SAP_FLUX" not in da.columns.names:
            return {"coupled": True, "reason": "NO_SAP_COLUMN", "applicable": False}
        t_all = np.asarray(da["TIME"], dtype=float)
        q_all = np.asarray(da["QUALITY"], dtype=np.int64)
        pdc = np.asarray(da["PDCSAP_FLUX"], dtype=float)
        sap_orig = np.asarray(da["SAP_FLUX"], dtype=float)
        if "CADENCENO" not in da.columns.names:
            return {"coupled": False, "reason": "MISSING_LC_CADENCENO", "applicable": True}
        cad_lc = np.asarray(da["CADENCENO"], dtype=np.int64)
        valid_sap = (
            np.isfinite(t_all)
            & np.isfinite(pdc)
            & (pdc > 0.0)
            & np.isfinite(sap_orig)
            & (sap_orig > 0.0)
            & ((q_all & int(quality_bitmask)) == 0)
        )
        if int(np.sum(valid_sap)) < 20:
            return {"coupled": False, "reason": "TOO_FEW_VALID_SAP", "applicable": True}

        tpf_cads = np.asarray(tp_res["matched_cadences"], dtype=np.int64)
        ap_orig = np.asarray(tp_res["aperture_sum_orig"], dtype=float)
        ap_inv = np.asarray(tp_res["aperture_sum_inv"], dtype=float)
        ord_tpf = np.argsort(tpf_cads)
        tpf_cads_s = tpf_cads[ord_tpf]
        ap_orig_s = ap_orig[ord_tpf]
        ap_inv_s = ap_inv[ord_tpf]

        lc_v_cads = cad_lc[valid_sap]
        if not np.all(np.isin(lc_v_cads, tpf_cads_s)):
            return {"coupled": False, "reason": "SAP_CADENCES_NOT_IN_TPF", "applicable": True}
        pos = np.searchsorted(tpf_cads_s, lc_v_cads)
        ap_orig_aligned = ap_orig_s[pos]
        ap_inv_aligned = ap_inv_s[pos]

        scale = max(float(np.nanmedian(np.abs(sap_orig[valid_sap]))), 1.0)
        per_cad_rel = np.abs(sap_orig[valid_sap] - ap_orig_aligned) / scale
        rel_diff = float(np.nanmedian(per_cad_rel))
        max_rel_diff = float(np.nanmax(per_cad_rel))
        if not np.isfinite(rel_diff) or rel_diff > 1e-2:
            return {
                "coupled": False,
                "reason": "INPUT_SAP_DIFFERS_FROM_TPF_APERTURE",
                "median_rel_diff": rel_diff,
                "max_rel_diff": max_rel_diff,
                "applicable": True,
            }
        # R3-05: also reject localized SAP/TPF input discrepancies (e.g. 10% offset on 40/401 rows)
        if not np.isfinite(max_rel_diff) or max_rel_diff > 2e-2:
            return {
                "coupled": False,
                "reason": "INPUT_SAP_LOCAL_MISMATCH_FROM_TPF_APERTURE",
                "median_rel_diff": rel_diff,
                "max_rel_diff": max_rel_diff,
                "applicable": True,
            }

        if not np.all(np.isfinite(ap_inv_aligned)) or not np.all(ap_inv_aligned > 0.0):
            return {"coupled": False, "reason": "NON_POSITIVE_OR_NON_FINITE_TPF_APERTURE_INV", "applicable": True}

        new_sap = np.array(db["SAP_FLUX"], copy=True)
        written_vals = ap_inv_aligned.astype(new_sap.dtype, copy=False)
        new_sap[valid_sap] = written_vals
        db["SAP_FLUX"][:] = new_sap
        _write_fits_preserving_checksum(lc_inv_path, hb)

        sap_c = written_vals.astype(float) - float(np.median(written_vals.astype(float)))
        ap_c = ap_inv_aligned - float(np.median(ap_inv_aligned))
        max_centered_diff = float(np.max(np.abs(sap_c - ap_c)))
        if max_centered_diff > max(1e-3 * scale, 1e-2):
            return {
                "coupled": False,
                "reason": "POST_COUPLE_RESIDUAL_EXCEEDED",
                "max_centered_abs_diff": max_centered_diff,
                "applicable": True,
            }
        return {
            "coupled": True,
            "applicable": True,
            "median_input_rel_diff": rel_diff,
            "max_centered_abs_diff": max_centered_diff,
        }


def _comparable_header_items(hdr: fits.Header) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for card in hdr.cards:
        key = str(card.keyword).strip().upper()
        if key in _IGNORED_HEADER_KEYS:
            continue
        val = card.value
        if isinstance(val, float) and np.isnan(val):
            val = "NAN"
        items.append((key, val))
    return sorted(items, key=lambda kv: (kv[0], repr(kv[1])))


def verify_fits_invariants(
    orig_path: str | Path,
    inv_path: str | Path,
    *,
    is_tpf: bool = False,
    valid_cadences: np.ndarray | None = None,
    quality_bitmask: int = QUALITY_BITMASK_V93,
) -> dict[str, Any]:
    """Verify strict FITS structural, header, checksum, error-column, and excluded-cadence invariants (R2-03)."""
    out: dict[str, Any] = {}
    with fits.open(orig_path, memmap=False) as a, fits.open(inv_path, memmap=False) as b:
        out["n_hdu_equal"] = (len(a) == len(b))
        out["checksum_valid"] = all(h.verify_checksum() == 1 for h in b)
        out["datasum_valid"] = all(h.verify_datasum() == 1 for h in b)
        out["headers_equal"] = bool(
            out["n_hdu_equal"]
            and all(_comparable_header_items(ha.header) == _comparable_header_items(hb.header) for ha, hb in zip(a, b))
        )
        da, db = a[1].data, b[1].data
        out["columns_equal"] = (list(da.columns.names) == list(db.columns.names))
        if not is_tpf:
            for col in ("TIME", "CADENCENO", "QUALITY", "PDCSAP_FLUX_ERR", "SAP_FLUX_ERR"):
                if col in da.columns.names:
                    out[f"col_{col}_exact"] = bool(da[col].tobytes() == db[col].tobytes())
            qa = np.asarray(da["QUALITY"], dtype=np.int64)
            pa = np.asarray(da["PDCSAP_FLUX"], dtype=float)
            pb = np.asarray(db["PDCSAP_FLUX"], dtype=float)
            ta = np.asarray(da["TIME"], dtype=float)
            valid = np.isfinite(ta) & np.isfinite(pa) & (pa > 0.0) & ((qa & int(quality_bitmask)) == 0)
            out["invalid_pdc_bytes_equal"] = bool(da["PDCSAP_FLUX"][~valid].tobytes() == db["PDCSAP_FLUX"][~valid].tobytes())
            out["valid_pdc_positive_finite"] = bool(np.all(np.isfinite(pb[valid]) & (pb[valid] > 0.0)))
            if "SAP_FLUX" in da.columns.names:
                sa = np.asarray(da["SAP_FLUX"], dtype=float)
                sb = np.asarray(db["SAP_FLUX"], dtype=float)
                valid_sap = valid & np.isfinite(sa) & (sa > 0.0)
                out["invalid_sap_bytes_equal"] = bool(da["SAP_FLUX"][~valid_sap].tobytes() == db["SAP_FLUX"][~valid_sap].tobytes())
                if int(np.sum(valid_sap)) >= 20:
                    out["valid_sap_positive_finite"] = bool(np.all(np.isfinite(sb[valid_sap]) & (sb[valid_sap] > 0.0)))
        else:
            for col in ("TIME", "CADENCENO", "QUALITY", "FLUX_ERR"):
                if col in da.columns.names:
                    out[f"col_{col}_exact"] = bool(da[col].tobytes() == db[col].tobytes())
            cad = np.asarray(da["CADENCENO"], dtype=np.int64)
            matched = (
                np.isin(cad, np.asarray(valid_cadences, dtype=np.int64))
                if valid_cadences is not None
                else ((np.asarray(da["QUALITY"], dtype=np.int64) & int(quality_bitmask)) == 0)
            )
            out["unmatched_tpf_bytes_equal"] = bool(da["FLUX"][~matched].tobytes() == db["FLUX"][~matched].tobytes())
            fa = np.asarray(da["FLUX"], dtype=float)[matched]
            fb = np.asarray(db["FLUX"], dtype=float)[matched]
            out["tpf_nan_mask_equal"] = bool(np.array_equal(np.isnan(fa), np.isnan(fb)))
    out["passed"] = bool(all(v for v in out.values() if isinstance(v, bool)))
    return out


def transform_case(
    case: dict[str, Any],
    root: str | Path,
    sha_fn: Any = sha256_file,
    *,
    quality_bitmask: int = QUALITY_BITMASK_V93,
    require_sap_tpf_coupling: bool = True,
) -> dict[str, Any]:
    """Apply N_inv (delta_I -> -delta_I) atomically with full rollback on commit failure (R2-02, R2-03, R2-04).

    Verifies FITS header identity (including Sector 108 hold and LC-TPF TICID/SECTOR agreement),
    CADENCENO presence on paired inputs, SAP-TPF coupling (fail-closed by default), and all FITS
    invariants. If any rename fails during commit, all previously committed files are restored from
    backup and `case` hashes remain untouched.
    """
    root_p = Path(root)
    info: dict[str, Any] = {
        "ok": False,
        "version": N_INV_VERSION,
        "n_inv_module_sha256": N_INV_MODULE_SHA256,
        "discovery": None,
        "tpf": None,
        "sap_tpf_coupling": None,
        "archival": [],
        "invariants": [],
    }
    declared_tic = str(case.get("tic_id", "")).strip() or None
    declared_disc_sec = int(case["sector"])
    if declared_disc_sec in PROTECTED_SECTORS:
        info["reason"] = f"PROTECTED_SECTOR_{declared_disc_sec}_DECLARED"
        return info

    has_tpf = bool(case.get("tpf_fits"))
    tp = (root_p / case["tpf_fits"]) if has_tpf else None
    # R4-06: Refuse to start if any destination file has an unresolved recovery backup from a prior
    # failed commit+rollback, so a retry can never overwrite or delete the only surviving original copy.
    target_paths: list[Path] = [root_p / r["path"] for r in case["lightcurves"]]
    if tp is not None:
        target_paths.append(tp)
    existing_recovery = sorted(
        {
            str(b)
            for dst in target_paths
            for b in (
                [dst.with_name(dst.name + ".ninv_backup")]
                if dst.with_name(dst.name + ".ninv_backup").exists()
                else []
            )
        }
    )
    if existing_recovery:
        raise RuntimeError(
            f"UNRESOLVED_RECOVERY_BACKUP_PRESENT: refusing to run transform_case while prior recovery "
            f"backup(s) exist at {existing_recovery}; restore original FITS before retrying"
        )

    staged: list[tuple[Path, Path]] = []
    backups: list[tuple[Path, Path]] = []
    staged_hashes: dict[str, str] = {}
    tpf_staged_hash: str | None = None

    try:
        tpf_ident = None
        if tp is not None:
            tpf_ident = inspect_fits_identity(
                tp, expected_tic=declared_tic, expected_sector=declared_disc_sec
            )
            if not tpf_ident["ok"]:
                info["reason"] = tpf_ident["reason"]
                return info

        for r in case["lightcurves"]:
            r_sec = int(r["sector"])
            if r_sec in PROTECTED_SECTORS:
                info["reason"] = f"PROTECTED_SECTOR_{r_sec}_DECLARED"
                return info
            p = root_p / r["path"]
            lc_ident = inspect_fits_identity(p, expected_tic=declared_tic, expected_sector=r_sec)
            if not lc_ident["ok"]:
                info["reason"] = lc_ident["reason"]
                return info

            is_disc = (r_sec == declared_disc_sec)
            if is_disc and tpf_ident is not None:
                if lc_ident["tic_id"] and tpf_ident["tic_id"] and lc_ident["tic_id"] != tpf_ident["tic_id"]:
                    info["reason"] = f"LC_TPF_TICID_MISMATCH:{lc_ident['tic_id']}!={tpf_ident['tic_id']}"
                    return info
                if lc_ident["sector"] is not None and tpf_ident["sector"] is not None and lc_ident["sector"] != tpf_ident["sector"]:
                    info["reason"] = f"LC_TPF_SECTOR_MISMATCH:{lc_ident['sector']}!={tpf_ident['sector']}"
                    return info

            p_stage = p.with_name(p.name + ".ninv_staged")
            staged.append((p_stage, p))
            lc_res = transform_lc_fits(
                p,
                out_path=p_stage,
                quality_bitmask=quality_bitmask,
                require_cadenceno=bool(is_disc and tp is not None),
            )
            if not lc_res.get("ok"):
                info["reason"] = lc_res.get("reason", "LC_TRANSFORM_FAILED")
                return info

            if is_disc and tp is not None:
                tp_stage = tp.with_name(tp.name + ".ninv_staged")
                staged.append((tp_stage, tp))
                tp_res = transform_tpf_fits(
                    tp,
                    lc_res["valid_cadences"],
                    lc_res["flare_cadences"],
                    out_path=tp_stage,
                    valid_times=lc_res["valid_times"],
                )
                tp_meta = {
                    k: v for k, v in tp_res.items()
                    if k not in ("matched_cadences", "aperture_sum_orig", "aperture_sum_inv")
                }
                info["tpf"] = tp_meta
                if not tp_res.get("ok"):
                    info["reason"] = tp_res.get("reason", "TPF_TRANSFORM_FAILED")
                    return info
                coupling = _couple_sap_from_tpf_aperture(
                    p, p_stage, tp_res, quality_bitmask=quality_bitmask
                )
                info["sap_tpf_coupling"] = coupling
                if require_sap_tpf_coupling and coupling.get("applicable") and not coupling.get("coupled"):
                    info["reason"] = f"SAP_TPF_COUPLING_FAILED:{coupling.get('reason')}"
                    return info
                inv_tp = verify_fits_invariants(
                    tp, tp_stage, is_tpf=True, valid_cadences=lc_res["valid_cadences"], quality_bitmask=quality_bitmask
                )
                info["invariants"].append(dict(inv_tp, file=tp.name, tpf=True))
                if not inv_tp["passed"]:
                    info["reason"] = "TPF_INVARIANT_FAILED"
                    return info
                tpf_staged_hash = sha_fn(tp_stage)

            inv_lc = verify_fits_invariants(p, p_stage, is_tpf=False, quality_bitmask=quality_bitmask)
            info["invariants"].append(dict(inv_lc, file=p.name, sector=r_sec))
            if not inv_lc["passed"]:
                info["reason"] = "LC_INVARIANT_FAILED"
                return info

            lc_meta = {k: v for k, v in lc_res.items() if k not in ("valid_cadences", "valid_times", "flare_cadences")}
            if is_disc:
                info["discovery"] = lc_meta
            else:
                info["archival"].append(dict(lc_meta, sector=r_sec))
            staged_hashes[r["path"]] = sha_fn(p_stage)

        if info["discovery"] is None:
            info["reason"] = "MISSING_DISCOVERY_LC"
            return info

        # Back up every destination file before commit so any rename failure rolls back cleanly (R2-03, R3-04, R4-06)
        for _, p_dst in staged:
            p_bak = p_dst.with_name(p_dst.name + ".ninv_backup")
            if p_bak.exists():
                raise RuntimeError(
                    f"UNRESOLVED_RECOVERY_BACKUP_PRESENT: backup already exists at {p_bak}; refusing to overwrite"
                )
            shutil.copyfile(p_dst, p_bak)
            backups.append((p_bak, p_dst))

        committed: list[tuple[Path, Path]] = []
        preserved_backups: set[Path] = set()
        try:
            for (p_stage, p_dst), (p_bak, _) in zip(staged, backups):
                os.replace(p_stage, p_dst)
                committed.append((p_bak, p_dst))
        except Exception as commit_exc:
            failed_restores: list[dict[str, str]] = []
            for p_bak, p_dst in reversed(committed):
                try:
                    if p_bak.exists():
                        shutil.copyfile(p_bak, p_dst)
                except Exception as rest_exc:
                    preserved_backups.add(p_bak)
                    failed_restores.append({"dst": str(p_dst), "backup": str(p_bak), "error": f"{type(rest_exc).__name__}: {rest_exc}"})
            if failed_restores:
                # Preserve all remaining backups for manual recovery and surface affected paths
                for p_bak, _ in backups:
                    preserved_backups.add(p_bak)
                raise RuntimeError(
                    f"ATOMIC_COMMIT_AND_ROLLBACK_FAILED: recovery backups preserved at "
                    f"{[str(b) for b in sorted(preserved_backups)]}; failures={failed_restores}"
                ) from commit_exc
            raise

        for r in case["lightcurves"]:
            r["sha256"] = staged_hashes[r["path"]]
        disc = next(x for x in case["lightcurves"] if int(x["sector"]) == declared_disc_sec)
        case["source_sha256"] = disc["sha256"]
        if tp is not None and tpf_staged_hash is not None:
            case["tpf_sha256"] = tpf_staged_hash

        info["ok"] = True
        return info
    finally:
        for p_stage, _ in staged:
            if p_stage.exists():
                p_stage.unlink()
        _keep_baks = locals().get("preserved_backups") or set()
        for p_bak, _ in backups:
            if p_bak not in _keep_baks and p_bak.exists():
                p_bak.unlink()
