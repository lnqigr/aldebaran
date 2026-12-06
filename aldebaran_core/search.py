"""V93_SEARCH_GRID, V93_SCALE_SDE, V93_ENGINE_BLS / V93_ENGINE_TLS / V93_ENGINE_BLS_TLS and the 13.7 d orbit diagnostic."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import median_filter

G_SI, RSUN_M, MSUN_KG = 6.6743e-11, 6.957e8, 1.98847e30
DUTY_MAX = 0.095
D_MIN, D_CAP = 0.04, 0.35
ORBIT_PERIODS = (13.7, 6.85)


def t14_max_days(period, r_star, m_star, rp_rs=0.10, ecc_factor=1.38):
    """Keplerian maximum transit duration (days), consistent with Filter 5 (KEPLER_DURATION_LONG): includes 1-sigma
    stellar radius/mass margin (1.08 R*, 0.90 M*), planet-to-star radius ratio (1 + rp_rs), and e <= 0.30 apastron
    factor (1.38x). NaN inputs default to a solar star."""
    r = (r_star if np.isfinite(r_star) and r_star > 0 else 1.0) * 1.08
    m = max(0.08, (m_star if np.isfinite(m_star) and m_star > 0 else 1.0) * 0.90)
    p = np.asarray(period, float)
    a = (G_SI * m * MSUN_KG * (p * 86400.0) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    ratio = np.minimum((r * RSUN_M * (1.0 + rp_rs)) / a, 0.9999)
    return ecc_factor * (p / np.pi) * np.arcsin(ratio)


def duration_grid(max_period, r_star, m_star, window_days=None, n=14):
    """Log-spaced trial durations, 0.04 d to min(0.35 d, T14_max at max_period, W/3 when a biweight window is given)."""
    hi = min(D_CAP, float(t14_max_days(max_period, r_star, m_star)))
    if window_days is not None:
        hi = min(hi, window_days / 3.0)
    return np.geomspace(D_MIN, max(hi, 1.5 * D_MIN), n)


def duration_cap(periods, r_star, m_star):
    """Per-period longest allowed duration: Keplerian T14_max and T14/P <= 0.095, never below D_MIN."""
    return np.maximum(np.minimum(t14_max_days(periods, r_star, m_star), DUTY_MAX * np.asarray(periods)), D_MIN)


def log_period_grid(min_period, max_period, baseline_days, oversample=3.0, max_points=400_000):
    """Uniform in ln P with the phase drift over the baseline below d_min / oversample (SCI-66). Returns
    (periods, resolution_limited): resolution_limited is True when max_points coarsened the grid."""
    step = D_MIN / (oversample * max(baseline_days, 1.0))
    n = int(np.ceil(np.log(max_period / min_period) / step)) + 1
    limited = n > max_points
    return np.exp(np.linspace(np.log(min_period), np.log(max_period), min(n, max_points))), limited


def select_distinct_peaks(periods, power_arr, max_peaks=3, min_sep_frac=0.04, harmonic_tol=0.02):
    """Harmonic 2P / P/2 check + 4% period deduplication fallback."""
    periods = np.asarray(periods, float)
    power_clean = np.nan_to_num(np.asarray(power_arr, float), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
    sorted_indices = np.argsort(power_clean)[::-1]
    selected_indices = []
    selected_periods = []
    for idx in sorted_indices:
        p_cand = float(periods[idx])
        is_duplicate = False
        for p_sel in selected_periods:
            if (
                abs(p_cand - p_sel) / p_sel < min_sep_frac
                or abs(p_cand - 2.0 * p_sel) / (2.0 * p_sel) < harmonic_tol
                or abs(2.0 * p_cand - p_sel) / p_sel < harmonic_tol
            ):
                is_duplicate = True
                break
        if not is_duplicate:
            selected_indices.append(int(idx))
            selected_periods.append(p_cand)
            if len(selected_indices) >= max_peaks:
                break
    return selected_indices


def bls_capped(t, f, dy, periods, durations, r_star, m_star, n_bands=8):
    """Astropy BLS over the period grid in n_bands log bands; each band only tries durations <= its cap at the band's
    shortest period. Same cost as one call. Returns an object with period, power, duration, transit_time, depth."""
    from astropy.timeseries import BoxLeastSquares
    bls = BoxLeastSquares(t, f, dy=dy)
    out = {k: np.zeros(len(periods)) for k in ('power', 'duration', 'transit_time', 'depth')}
    for idx in np.array_split(np.arange(len(periods)), n_bands):
        if len(idx) == 0:
            continue
        cap = float(duration_cap(periods[idx[-1]], r_star, m_star))
        durs = durations[durations <= cap]
        durs = durs if len(durs) else durations[:1]
        r = bls.power(periods[idx], durs)
        for k in out:
            out[k][idx] = np.asarray(getattr(r, k))
    return SimpleNamespace(period=np.asarray(periods), **out)


def scale_invariant_sde(power, duration, periods, half_width_lnp=0.25):
    """SDE from astropy log-likelihood power: signal residue, a running median over +-half_width_lnp in ln P (a fixed
    log-period span on the log grid, reflect at the edges), then MAD normalization per duration class (short, mid, long)
    so a duration class with a different noise level does not dominate. Returns (sde, whitened)."""
    power_clean = np.nan_to_num(np.asarray(power, float), nan=0.0, posinf=0.0, neginf=0.0)
    sr = np.sqrt(2.0 * np.maximum(0.0, power_clean))
    dlnp = float(np.median(np.diff(np.log(periods)))) if len(periods) > 1 else 1.0
    win = int(max(11, 2 * round(half_width_lnp / max(dlnp, 1e-9)) + 1))
    win = min(win, (len(sr) // 2) * 2 - 1) if len(sr) > 11 else 1
    base = median_filter(sr, size=win, mode='reflect') if win >= 11 else np.nanmedian(sr)
    white = sr - base
    cls = np.digitize(duration, [0.08, 0.18])
    sde = np.zeros_like(white)
    for c in np.unique(cls):
        m = cls == c
        med = np.median(white[m])
        mad = 1.4826 * np.median(np.abs(white[m] - med)) + 1e-12 if m.sum() > 20 else 1.4826 * np.median(np.abs(white - np.median(white))) + 1e-12
        sde[m] = (white[m] - med) / mad
    return np.nan_to_num(sde, nan=0.0, posinf=0.0, neginf=0.0), white


def _tls_stellar_kwargs(r_star, m_star):
    from transitleastsquares import tls_constants

    kw = {}
    for name, value, lo, hi in (("R_star", r_star, 0.01, 10000.0), ("M_star", m_star, 0.01, 1000.0)):
        # Match TLS period_grid limits and expand its default duration bounds to contain the star.
        value = float(np.clip(value, lo, hi)) if np.isfinite(value) and value > 0 else 1.0
        kw[name] = value
        kw[name + "_min"] = min(value, getattr(tls_constants, name.upper() + "_MIN"))
        kw[name + "_max"] = max(value, getattr(tls_constants, name.upper() + "_MAX"))
    return kw


def tls_search(t, f, dy, min_period, max_period, r_star, m_star, threads=1):
    """CPU transitleastsquares (C2). Returns (periods, sde spectrum); duration and T0 of other peaks come from
    box_ephemeris, so every engine hands the same box quantities to the gate cascade."""
    from transitleastsquares import transitleastsquares
    kw = _tls_stellar_kwargs(r_star, m_star)
    r = transitleastsquares(t, f, dy).power(period_min=min_period, period_max=max_period, use_threads=threads,
                                            show_progress_bar=False, **kw)
    per = np.asarray(r.periods, float)
    sde = np.nan_to_num(np.asarray(r.power, float), nan=0.0, posinf=0.0, neginf=0.0)
    return per, sde


def mad_sde_from_sr(sr, periods, half_width_lnp=0.25):
    """MAD-whitened SDE applied directly to raw TLS Signal Residue r.SR = min(chi2)/chi2.
    Uses the same running median in ln P (half_width_lnp=0.25, mode='reflect') and 1.4826 * MAD
    standardization as scale_invariant_sde, without taking sqrt(2*power) on an already-normalized array."""
    per = np.asarray(periods, float)
    sr_arr = np.asarray(sr, float)
    if per.ndim != 1 or len(per) == 0 or sr_arr.ndim != 1 or len(sr_arr) != len(per):
        zeros = np.zeros(len(per) if per.ndim == 1 else 0, float)
        return zeros, zeros.copy()
    finite = np.isfinite(sr_arr)
    if not np.any(finite):
        zeros = np.zeros(len(per), float)
        return zeros, zeros.copy()
    fill_val = float(np.median(sr_arr[finite]))
    sr_clean = np.where(finite, sr_arr, fill_val)
    dlnp = float(np.median(np.abs(np.diff(np.log(per))))) if len(per) > 1 else 1.0
    win = int(max(11, 2 * round(half_width_lnp / max(dlnp, 1e-9)) + 1))
    win = min(win, (len(sr_clean) // 2) * 2 - 1) if len(sr_clean) > 11 else 1
    base = median_filter(sr_clean, size=win, mode='reflect') if win >= 11 else float(np.median(sr_clean))
    white = sr_clean - base
    med = float(np.median(white))
    mad = 1.4826 * float(np.median(np.abs(white - med)))
    if not np.isfinite(mad) or mad <= 1e-12:
        return np.zeros_like(white), white
    sde = (white - med) / (mad + 1e-12)
    return np.nan_to_num(sde, nan=0.0, posinf=0.0, neginf=0.0), white


def _valid_tls_ephemeris(r_obj):
    dur = getattr(r_obj, 'duration', np.nan)
    t0 = getattr(r_obj, 'T0', np.nan)
    dep = getattr(r_obj, 'depth', np.nan)
    return bool(np.isfinite(dur) and float(dur) > 0.0 and np.isfinite(t0) and np.isfinite(dep))


def tls_mad_search(t, f, dy, min_period, max_period, r_star, m_star, durations=None,
                   max_peaks=3, threads=1, local_window_frac=0.01):
    """MAD-normalized TLS 2.3.0 engine (V93_ENGINE_TLS_MAD) with native TLS top-3 ephemerides.
    Applies running-median + 1.4826*MAD directly to raw r.SR, preserves global mad_sde for every
    selected peak (never overwriting with narrow-window r.power), and extracts native TLS
    (duration, T0, 1.0 - depth) for top peaks via global result or narrow local TLS refinement."""
    from transitleastsquares import transitleastsquares
    kw = _tls_stellar_kwargs(r_star, m_star)
    tls_model = transitleastsquares(t, f, dy)
    r = tls_model.power(period_min=min_period, period_max=max_period, use_threads=threads,
                        show_progress_bar=False, **kw)
    per = np.asarray(r.periods, float)
    mad_sde, _ = mad_sde_from_sr(getattr(r, 'SR', None), per, half_width_lnp=0.25)
    res = SimpleNamespace(
        period=per,
        power=mad_sde,
        duration=np.zeros(len(per), float),
        transit_time=np.zeros(len(per), float),
        depth=np.zeros(len(per), float),
        peak_ephemeris_source={},
    )
    if len(per) == 0:
        return res, mad_sde
    fallback_durs = durations if durations is not None and len(durations) else duration_grid(max_period, r_star, m_star)
    top = select_distinct_peaks(per, mad_sde, max_peaks=max_peaks)
    r_period = getattr(r, 'period', np.nan)
    r_period_valid = bool(np.isfinite(r_period) and float(r_period) > 0.0)
    for idx in top:
        p_cand = float(per[idx])
        if r_period_valid and abs(p_cand - float(r_period)) / float(r_period) < 1e-3 and _valid_tls_ephemeris(r):
            res.duration[idx] = float(r.duration)
            res.transit_time[idx] = float(r.T0)
            res.depth[idx] = max(0.0, 1.0 - float(r.depth))
            res.peak_ephemeris_source[int(idx)] = 'tls_global'
            continue
        p_lo = max(float(min_period), p_cand * (1.0 - local_window_frac))
        p_hi = min(float(max_period), p_cand * (1.0 + local_window_frac))
        fallback_reason = None
        if p_hi > p_lo * 1.0002:
            try:
                r_loc = tls_model.power(period_min=p_lo, period_max=p_hi, use_threads=threads,
                                        show_progress_bar=False, **kw)
                loc_p = getattr(r_loc, 'period', np.nan)
                if (_valid_tls_ephemeris(r_loc)
                        and np.isfinite(loc_p)
                        and abs(float(loc_p) - p_cand) / max(p_cand, 1e-9) <= 2.0 * local_window_frac):
                    res.duration[idx] = float(r_loc.duration)
                    res.transit_time[idx] = float(r_loc.T0)
                    res.depth[idx] = max(0.0, 1.0 - float(r_loc.depth))
                    res.peak_ephemeris_source[int(idx)] = 'tls_local'
                    continue
                fallback_reason = 'invalid_local_tls_ephemeris'
            except Exception as exc:
                fallback_reason = f'{type(exc).__name__}'
        else:
            fallback_reason = 'narrow_period_bounds'
        d_b, t0_b, dep_b = box_ephemeris(t, f, dy, p_cand, fallback_durs)
        res.duration[idx] = d_b
        res.transit_time[idx] = t0_b
        res.depth[idx] = dep_b
        res.peak_ephemeris_source[int(idx)] = f'box_fallback:{fallback_reason}'
    return res, mad_sde


def bls_tls_hybrid_search(t, f, dy, periods, durations, min_period, max_period, r_star, m_star,
                          n_candidates=5, window_frac=0.02, threads=1):
    """Hybrid BLS -> TLS engine (V93_ENGINE_BLS_TLS): upgraded star-scaled BLS with scale-invariant SDE finds top
    distinct candidate periods, then CPU TLS rescans narrow +-window_frac bands around each candidate to rerank."""
    from transitleastsquares import transitleastsquares
    bls_res = bls_capped(t, f, dy, periods, durations, r_star, m_star)
    bls_sde, _ = scale_invariant_sde(bls_res.power, bls_res.duration, periods)
    cand_idx = select_distinct_peaks(periods, bls_sde, max_peaks=n_candidates)
    sde_out = np.array(bls_sde, copy=True) * 0.5  # non-rescanned background stays below rescanned TLS peaks
    kw = _tls_stellar_kwargs(r_star, m_star)
    tls_model = transitleastsquares(t, f, dy)
    for idx in cand_idx:
        p0 = float(periods[idx])
        p_lo = max(float(min_period), p0 * (1.0 - window_frac))
        p_hi = min(float(max_period), p0 * (1.0 + window_frac))
        if p_hi <= p_lo * 1.001:
            sde_out[idx] = float(bls_sde[idx])
            continue
        try:
            r = tls_model.power(period_min=p_lo, period_max=p_hi, use_threads=threads, show_progress_bar=False, **kw)
            t_per = np.asarray(r.periods, float)
            t_pow = np.nan_to_num(np.asarray(r.power, float), nan=0.0, posinf=0.0, neginf=0.0)
            if len(t_pow):
                best_j = int(np.argmax(t_pow))
                best_p = float(t_per[best_j])
                grid_idx = int(np.argmin(np.abs(periods - best_p)))
                sde_out[grid_idx] = max(float(sde_out[grid_idx]), float(t_pow[best_j]))
                d, t0, dep = box_ephemeris(t, f, dy, float(periods[grid_idx]), durations)
                bls_res.duration[grid_idx] = d
                bls_res.transit_time[grid_idx] = t0
                bls_res.depth[grid_idx] = dep
        except Exception:
            sde_out[idx] = float(bls_sde[idx])
    return bls_res, sde_out


def box_ephemeris(t, f, dy, period, durations):
    """Box duration and T0 at a fixed period (astropy BLS, one period)."""
    from astropy.timeseries import BoxLeastSquares
    r = BoxLeastSquares(t, f, dy=dy).power(np.array([period]), durations)
    return float(r.duration[0]), float(r.transit_time[0]), float(r.depth[0])


def engine_result(t, f, dy, periods, sde, durations):
    """A bls_res-like object for peak selection from a (periods, sde) spectrum, with box duration and T0 per period
    filled lazily by box_ephemeris for the peaks that are asked for (see the callers)."""
    return SimpleNamespace(period=np.asarray(periods), power=np.asarray(sde), duration=np.zeros(len(periods)),
                           transit_time=np.zeros(len(periods)), depth=np.zeros(len(periods)))


def fill_peaks(res, t, f, dy, peak_indices, durations):
    for i in peak_indices:
        res.duration[i], res.transit_time[i], res.depth[i] = box_ephemeris(t, f, dy, float(res.period[i]), durations)
    return res


def orbit_gap_artifact(t, period, t0, duration, gap_min_days=0.25, near_frac=0.03):
    """Diagnostic for the 13.7 d (6.85 d) TESS orbit artifact. flag is True only when at least half of the predicted
    transit epochs (and at least two) fall within max(duration, 0.05 d) of a data gap >= gap_min_days. A period near
    13.7 d or 6.85 d alone never sets it."""
    t = np.sort(np.asarray(t, float))
    gi = np.where(np.diff(t) >= gap_min_days)[0]
    edges = np.concatenate([t[gi], t[gi + 1]]) if len(gi) else np.array([])
    n0, n1 = int(np.ceil((t[0] - t0) / period)), int(np.floor((t[-1] - t0) / period))
    epochs = t0 + period * np.arange(n0, n1 + 1)
    tol = max(duration, 0.05)
    at_gap = int(sum(bool(len(edges)) and np.min(np.abs(edges - e)) <= tol for e in epochs))
    near = any(abs(period - p) / p < near_frac for p in ORBIT_PERIODS)
    return dict(flag=bool(len(epochs) >= 2 and at_gap >= 0.5 * len(epochs)), n_epochs=int(len(epochs)),
                n_epochs_at_gap=at_gap, period_near_orbit=bool(near))
