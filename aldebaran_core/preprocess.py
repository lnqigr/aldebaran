"""V93_PREPROCESS and V93_BIWEIGHT: TESS quality bitmask, orbit-gap trimming, residual flare clip, biweight detrending."""
import numpy as np

QUALITY_DEFAULT_BITMASK = 175  # lightkurve "default": AttitudeTweak, SafeMode, CoarsePoint, EarthPoint, Desat, ManualExclude
ORBIT_GAP_DAYS = 0.25          # edges are trimmed only around gaps at least this long (v9.2.0 used 0.04 d)
BIWEIGHT_BANK_DAYS = (0.5, 1.0, 1.5)
MIN_SEGMENT_DAYS = 0.5         # SCI-65: a segment shorter than this gets its median, not a filter


def quality_valid(qual, v93_preprocess=True):
    """v9.2.0: qual == 0. V93_PREPROCESS: no bit of the default bitmask (175) set."""
    qual = np.asarray(qual, dtype=int)
    return (qual & QUALITY_DEFAULT_BITMASK) == 0 if v93_preprocess else qual == 0


def gap_trim_mask(t, edge_trim_days=0.10, gap_days=ORBIT_GAP_DAYS):
    """Boolean mask keeping cadences outside +-edge_trim_days of outer ends and internal gaps > gap_days."""
    t = np.asarray(t, float)
    if edge_trim_days <= 0 or len(t) <= 100:
        return np.ones(len(t), dtype=bool)
    dt = np.diff(t)
    gap_indices = np.where(dt > gap_days)[0]
    edge_keep = (t >= (t[0] + edge_trim_days)) & (t <= (t[-1] - edge_trim_days))
    for g_idx in gap_indices:
        t_before_gap = t[g_idx]
        t_after_gap = t[g_idx + 1]
        edge_keep &= ~((t >= (t_before_gap - edge_trim_days)) & (t <= (t_after_gap + edge_trim_days)))
    return edge_keep


def window_for_duration(duration_days, bank=BIWEIGHT_BANK_DAYS):
    """Smallest bank window with W >= 3 * T14; the largest window when none qualifies."""
    for w in sorted(bank):
        if w >= 3.0 * duration_days:
            return float(w)
    return float(max(bank))


def _single_pass_biweight(t, f_work, window_days, gap_days=ORBIT_GAP_DAYS, min_segment_days=MIN_SEGMENT_DAYS):
    from wotan import flatten
    trend = np.ones_like(f_work)
    for seg in np.split(np.arange(len(t)), np.where(np.diff(t) >= gap_days)[0] + 1):
        if len(seg) == 0:
            continue
        if len(seg) < 15 or (t[seg[-1]] - t[seg[0]]) < min_segment_days:
            trend[seg] = np.nanmedian(f_work[seg])
            continue
        _, tr = flatten(t[seg], f_work[seg], method='biweight', window_length=window_days, break_tolerance=gap_days,
                        edge_cutoff=0.0, return_trend=True)
        tr = np.asarray(tr, float)
        bad = ~np.isfinite(tr)
        if bad.all():
            tr[:] = np.nanmedian(f_work[seg])
        elif bad.any():
            tr[bad] = np.interp(t[seg][bad], t[seg][~bad], tr[~bad])
        trend[seg] = tr
    return np.where(np.isfinite(trend) & (trend > 0.1), trend, 1.0)


def biweight_trend(t, f, window_days, mask=None, gap_days=ORBIT_GAP_DAYS, min_segment_days=MIN_SEGMENT_DAYS,
                   iterative_mask=False, mask_sigma=3.0):
    """wotan biweight trend per segment (split at gaps >= gap_days); points under `mask` are interpolated over first,
    as piecewise_savgol_detrend does. When iterative_mask is True and mask is None, performs a second pass after
    interpolating over downward transit excursions (< med - mask_sigma * MAD). Same return contract: a trend array,
    1.0 where the filter is not finite or <= 0.1."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    if mask is None:
        f_work = f.copy()
    else:
        mask = np.asarray(mask, dtype=bool)
        if np.sum(~mask) < 50:
            return np.ones_like(f)
        f_work = np.interp(t, t[~mask], f[~mask])
    trend = _single_pass_biweight(t, f_work, window_days, gap_days=gap_days, min_segment_days=min_segment_days)
    if iterative_mask and mask is None:
        res = f / trend
        med = np.nanmedian(res)
        sig = 1.4826 * np.nanmedian(np.abs(res - med))
        dip_mask = res < (med - mask_sigma * max(sig, 1e-12))
        if np.any(dip_mask) and np.sum(~dip_mask) >= 50:
            f_work2 = np.interp(t, t[~dip_mask], f[~dip_mask])
            trend = _single_pass_biweight(t, f_work2, window_days, gap_days=gap_days, min_segment_days=min_segment_days)
    return trend


def multi_window_biweight_trends(t, f, bank=BIWEIGHT_BANK_DAYS, mask=None, gap_days=ORBIT_GAP_DAYS,
                                 min_segment_days=MIN_SEGMENT_DAYS, iterative_mask=False):
    """Evaluate biweight_trend across all windows in `bank`, returning {float(w): trend_array}."""
    return {float(w): biweight_trend(t, f, float(w), mask=mask, gap_days=gap_days,
                                     min_segment_days=min_segment_days, iterative_mask=iterative_mask)
            for w in sorted(bank)}


def flare_keep(flat_f, nsigma=3.5, iterations=3):
    """Upper-only iterative clip on detrended residuals; a transit (below 1) is never removed."""
    flat_f = np.asarray(flat_f, float)
    keep = np.isfinite(flat_f)
    for _ in range(iterations):
        med = np.median(flat_f[keep])
        sig = 1.4826 * np.median(np.abs(flat_f[keep] - med))
        new = keep & (flat_f < med + nsigma * max(sig, 1e-12))
        if new.sum() == keep.sum():
            break
        keep = new
    return keep
