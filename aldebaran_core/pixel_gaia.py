"""Offline pixel and Gaia diagnostics. No network access in detector workers."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def _dilate_aperture(ap):
    out = ap.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                sy0, sy1 = max(0, dy), ap.shape[0] + min(0, dy)
                sx0, sx1 = max(0, dx), ap.shape[1] + min(0, dx)
                out[sy0:sy1, sx0:sx1] |= ap[max(0, -dy):ap.shape[0] + min(0, -dy),
                                            max(0, -dx):ap.shape[1] + min(0, -dx)]
    return out


def _fit_signed_2d_gaussian(d, s, valid, init_xy=None, box_half_width=None):
    """Fit signed 2D Gaussian M = A * exp(-((x-x0)^2 + (y-y0)^2)/(2*sigma_psf^2)) on dI."""
    if int(np.sum(valid)) < 5:
        return None, 'TOO_FEW_VALID_PIXELS'
    yy, xx = np.indices(d.shape)
    vx = xx[valid].astype(float)
    vy = yy[valid].astype(float)
    vd = d[valid].astype(float)
    vs = s[valid].astype(float)

    if init_xy is None:
        d_masked = np.where(valid, d, -np.inf)
        pk_y, pk_x = np.unravel_index(int(np.argmax(d_masked)), d.shape)
        x_init, y_init = float(pk_x), float(pk_y)
        a_init = float(d[pk_y, pk_x])
    else:
        x_init, y_init = float(init_xy[0]), float(init_xy[1])
        a_init = float(np.max(vd))

    if not np.isfinite(a_init) or a_init <= 0:
        return None, 'NO_POSITIVE_SIGNAL'

    if box_half_width is not None:
        x_lo = max(float(vx.min()) - 0.5, x_init - float(box_half_width))
        x_hi = min(float(vx.max()) + 0.5, x_init + float(box_half_width))
        y_lo = max(float(vy.min()) - 0.5, y_init - float(box_half_width))
        y_hi = min(float(vy.max()) + 0.5, y_init + float(box_half_width))
    else:
        x_lo, x_hi = float(vx.min()) - 0.5, float(vx.max()) + 0.5
        y_lo, y_hi = float(vy.min()) - 0.5, float(vy.max()) + 0.5

    x_init = float(np.clip(x_init, x_lo + 1e-6, x_hi - 1e-6))
    y_init = float(np.clip(y_init, y_lo + 1e-6, y_hi - 1e-6))
    a_hi = max(10.0 * a_init, float(np.max(np.abs(vd))) * 10.0 + 1.0)
    p0 = np.array([a_init, x_init, y_init, 1.0], dtype=float)
    bounds = ([0.0, x_lo, y_lo, 0.6], [a_hi, x_hi, y_hi, 1.5])

    def residual(params):
        amp, x0, y0, sig_psf = params
        model = amp * np.exp(-0.5 * ((vx - x0) ** 2 + (vy - y0) ** 2) / (sig_psf ** 2))
        return (model - vd) / vs

    res = least_squares(residual, p0, bounds=bounds, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=250)
    amp_fit, x0_fit, y0_fit, sig_psf_fit = [float(v) for v in res.x]
    model_val = amp_fit * np.exp(-0.5 * ((vx - x0_fit) ** 2 + (vy - y0_fit) ** 2) / (sig_psf_fit ** 2))
    resid_raw = vd - model_val
    ss_res = float(np.sum(resid_raw ** 2))
    ss_tot = float(np.sum(vd ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    chi2_red = float(np.sum(res.fun ** 2) / max(len(vd) - 4, 1))
    snr = float(np.sqrt(np.sum((model_val / vs) ** 2)))

    j3 = res.jac[:, :3]
    cov3 = np.linalg.pinv(j3.T @ j3, rcond=1e-10)
    var_xy = float(max(cov3[1, 1], 0.0) + max(cov3[2, 2], 0.0))

    neg_resid_snr = float(np.max(-resid_raw / vs)) if len(resid_raw) else 0.0
    neg_resid_frac = float(np.max(-resid_raw) / max(amp_fit, 1e-12)) if len(resid_raw) else 0.0
    is_dipole = (neg_resid_snr >= 4.0) and (neg_resid_frac >= 0.35) and (r2 < 0.65)

    return dict(
        amp=amp_fit,
        xy=np.array([x0_fit, y0_fit], dtype=float),
        sigma_psf_px=sig_psf_fit,
        r2=r2,
        chi2_red=chi2_red,
        snr=snr,
        var_xy=var_xy,
        is_dipole=is_dipole,
        model_valid=model_val,
    ), 'OK'


def empirical_tpf_2d_errors(t_tpf, f_tpf, period, t0, dur, aperture, d_i, sigma, pixel_scale_arcsec=21.):
    """Empirical 2D per-transit scatter (N_ev >= 6) and OOT pseudo-transit floor (10-20 windows for N_ev < 6)."""
    t_tpf = np.asarray(t_tpf, float)
    f_tpf = np.asarray(f_tpf, float)
    d_i = np.asarray(d_i, float)
    sigma = np.asarray(sigma, float)
    ap = np.asarray(aperture, bool)
    out = dict(n_valid_events=0, n_oot_windows=0, per_transit_scatter_arcsec=None,
               empirical_oot_floor=None, empirical_error_arcsec=None)
    if t_tpf.ndim != 1 or f_tpf.ndim != 3 or not ap.any():
        return out

    support = _dilate_aperture(ap)
    valid = support & np.isfinite(d_i) & np.isfinite(sigma) & (sigma > 0)
    full_fit, _ = _fit_signed_2d_gaussian(d_i, sigma, valid)
    if full_fit is None:
        return out

    finite_ap = np.any(np.isfinite(f_tpf[:, ap]), axis=1)
    tau = ((t_tpf - t0 + 0.5 * period) % period) - 0.5 * period
    epoch = np.round((t_tpf - t0) / period).astype(np.int64)
    in_m = (np.abs(tau) < 0.45 * dur) & finite_ap
    sh_m = (np.abs(tau) > 0.75 * dur) & (np.abs(tau) < 2.5 * dur) & finite_ap

    ev_x, ev_y = [], []
    n_valid_events = 0
    for e in np.unique(epoch[in_m | sh_m]):
        sel_sh = sh_m & (epoch == e)
        sel_in = in_m & (epoch == e)
        if not np.any(sel_sh) or not np.any(sel_in):
            continue
        n_valid_events += 1
        with np.errstate(invalid='ignore'):
            d_e = np.nanmean(f_tpf[sel_sh], axis=0) - np.nanmean(f_tpf[sel_in], axis=0)
        v_e = valid & np.isfinite(d_e)
        fit_e, _ = _fit_signed_2d_gaussian(d_e, sigma, v_e, init_xy=full_fit['xy'], box_half_width=2.0)
        if fit_e is not None:
            ev_x.append(float(fit_e['xy'][0]))
            ev_y.append(float(fit_e['xy'][1]))

    out['n_valid_events'] = int(n_valid_events)
    per_transit_err = None
    if len(ev_x) >= 2:
        xs, ys = np.asarray(ev_x, float), np.asarray(ev_y, float)
        sx = float(1.4826 * np.median(np.abs(xs - np.median(xs))) / np.sqrt(len(xs)))
        sy = float(1.4826 * np.median(np.abs(ys - np.median(ys))) / np.sqrt(len(ys)))
        per_transit_err = float(np.hypot(sx, sy) * pixel_scale_arcsec)
        out['per_transit_scatter_arcsec'] = per_transit_err

    # OOT pseudo-transit floor from 10-20 non-transit windows in the same sector
    oot_floor = None
    n_oot_windows = 0
    if len(t_tpf) >= 20:
        t_fin = t_tpf[finite_ap]
        if len(t_fin) >= 20:
            t_min, t_max = float(np.min(t_fin)), float(np.max(t_fin))
            span = t_max - t_min
            if span > 6.0 * dur:
                step = max(3.0 * dur, span / 22.0)
                centers = np.arange(t_min + 2.5 * dur, t_max - 2.5 * dur + 1e-9, step)
                if len(centers) > 20:
                    centers = centers[np.linspace(0, len(centers) - 1, 20, dtype=int)]
                yy, xx = np.indices(d_i.shape)
                model_full = full_fit['amp'] * np.exp(
                    -0.5 * ((xx - full_fit['xy'][0]) ** 2 + (yy - full_fit['xy'][1]) ** 2) / (full_fit['sigma_psf_px'] ** 2)
                )
                dx_oot, dy_oot = [], []
                for tc in centers:
                    p_in = (np.abs(t_tpf - tc) < 0.45 * dur) & finite_ap & (np.abs(tau) > 2.5 * dur)
                    p_sh = (np.abs(t_tpf - tc) > 0.75 * dur) & (np.abs(t_tpf - tc) < 2.5 * dur) & finite_ap & (np.abs(tau) > 2.5 * dur)
                    if np.sum(p_in) < 3 or np.sum(p_sh) < 10:
                        continue
                    with np.errstate(invalid='ignore'):
                        d_oot = np.nanmean(f_tpf[p_sh], axis=0) - np.nanmean(f_tpf[p_in], axis=0)
                    v_k = valid & np.isfinite(d_oot)
                    fit_k, _ = _fit_signed_2d_gaussian(model_full + d_oot, sigma, v_k, init_xy=full_fit['xy'], box_half_width=2.0)
                    if fit_k is not None:
                        dx_oot.append(float(fit_k['xy'][0] - full_fit['xy'][0]))
                        dy_oot.append(float(fit_k['xy'][1] - full_fit['xy'][1]))
                n_oot_windows = len(dx_oot)
                if n_oot_windows >= 3:
                    dxs, dys = np.asarray(dx_oot, float), np.asarray(dy_oot, float)
                    ox = float(1.4826 * np.median(np.abs(dxs - np.median(dxs))) / np.sqrt(max(n_valid_events, 1)))
                    oy = float(1.4826 * np.median(np.abs(dys - np.median(dys))) / np.sqrt(max(n_valid_events, 1)))
                    oot_floor = float(np.hypot(ox, oy) * pixel_scale_arcsec)

    out['n_oot_windows'] = int(n_oot_windows)
    out['empirical_oot_floor'] = oot_floor
    if n_valid_events >= 6 and per_transit_err is not None:
        out['empirical_error_arcsec'] = per_transit_err
    elif per_transit_err is not None and oot_floor is not None:
        out['empirical_error_arcsec'] = float(max(per_transit_err, oot_floor))
    else:
        out['empirical_error_arcsec'] = per_transit_err if per_transit_err is not None else oot_floor
    return out


def difference_centroid(difference, sigma, oot_image, target_xy=None, pixel_scale_arcsec=21., floor_arcsec=2.5,
                        aperture=None, *, empirical_errors=None):
    """Signed 2D Gaussian centroid fit on dI with empirical 2D error / OOT floor and systematic floor."""
    d, s, oot = [np.asarray(x, float) for x in (difference, sigma, oot_image)]
    ap = None if aperture is None else np.asarray(aperture, bool)
    if d.ndim != 2 or s.shape != d.shape or oot.shape != d.shape or (ap is not None and ap.shape != d.shape):
        raise ValueError('Unaligned centroid images')
    if not (np.isfinite(pixel_scale_arcsec) and pixel_scale_arcsec > 0 and
            np.isfinite(floor_arcsec) and floor_arcsec >= 2.5):
        raise ValueError('Invalid pixel scale/systematic floor')
    emp = empirical_errors or {}
    result = dict(
        status='NOT_EVALUATED', outcome='REVIEW', floor_arcsec=float(floor_arcsec),
        offset_arcsec=None, significance_sigma=None, method='SIGNED_2D_GAUSSIAN_FIT',
        gauss_xy=None, sigma_psf_px=None, gauss_offset_arcsec=None, gauss_sigma=None,
        gauss_fit_r2=None, gauss_chi2_red=None, gauss_status='NOT_EVALUATED',
        n_valid_events=emp.get('n_valid_events'), n_oot_windows=emp.get('n_oot_windows'),
        per_transit_scatter_arcsec=emp.get('per_transit_scatter_arcsec'),
        empirical_oot_floor=emp.get('empirical_oot_floor'),
        empirical_error_arcsec=emp.get('empirical_error_arcsec'),
        reason='UNINITIALIZED',
    )
    has_ap = ap is not None and bool(ap.any())
    support = _dilate_aperture(ap) if has_ap else np.ones(d.shape, bool)
    valid = support & np.isfinite(d) & np.isfinite(s) & (s > 0)
    if not np.any(valid) or not np.isfinite(oot).any():
        result['reason'] = 'NO_VALID_PIXELS'
        return result

    fit, fit_reason = _fit_signed_2d_gaussian(d, s, valid)
    if fit is None:
        result['reason'] = fit_reason
        return result

    yy, xx = np.indices(d.shape)
    ring = np.ones(d.shape, bool)
    if min(d.shape) > 2:
        ring[1:-1, 1:-1] = False
    bg = np.nanmedian(oot[ring])
    ow = np.maximum(np.nan_to_num(oot - bg, nan=0.), 0.)
    if has_ap:
        ow = np.where(ap, ow, 0.)
    if target_xy is None:
        if ow.sum() <= 0:
            result['reason'] = 'EMPTY_OOT_REFERENCE'
            return result
        reference = np.array([np.sum(xx * ow), np.sum(yy * ow)]) / ow.sum()
        reference_method = 'OOT_MOMENT'
    else:
        reference = np.asarray(target_xy, float)
        if reference.shape != (2,) or not np.isfinite(reference).all():
            result['reason'] = 'INVALID_WCS_REFERENCE'
            return result
        reference_method = 'WCS_TARGET'

    xy = fit['xy']
    distance = float(np.linalg.norm(xy - reference) * pixel_scale_arcsec)
    formal_err_arcsec = float(np.sqrt(fit['var_xy']) * pixel_scale_arcsec)
    emp_err = emp.get('empirical_error_arcsec')
    combined_stat_err = max(formal_err_arcsec, float(emp_err)) if emp_err is not None and np.isfinite(emp_err) else formal_err_arcsec
    error = float(np.hypot(combined_stat_err, floor_arcsec))
    snr = float(fit['snr'])
    pos_sum = float(np.sum(np.where(valid, np.maximum(d, 0.0), 0.0)))
    neg = float(np.sum(np.where(valid, np.maximum(-d, 0.0), 0.0))) / pos_sum if pos_sum > 0 else 0.0
    sigma_val = float(distance / error)

    result.update(
        centroid_xy=xy.tolist(),
        reference_xy=reference.tolist(),
        reference_method=reference_method,
        offset_arcsec=distance,
        significance_sigma=sigma_val,
        error_arcsec=error,
        formal_error_arcsec=formal_err_arcsec,
        integrated_snr=snr,
        negative_fraction=neg,
        gauss_xy=xy.tolist(),
        sigma_psf_px=float(fit['sigma_psf_px']),
        gauss_offset_arcsec=distance,
        gauss_sigma=sigma_val,
        gauss_fit_r2=float(fit['r2']),
        gauss_chi2_red=float(fit['chi2_red']),
    )
    if snr < 5.0 or fit['is_dipole']:
        result['reason'] = 'WEAK_OR_DIPOLE_IMAGE'
        return result
    if float(fit['r2']) < 0.60:
        result['reason'] = 'LOW_GAUSS_FIT_R2'
        return result

    is_off = sigma_val > 3.0
    result.update(
        status='ASSESSED',
        gauss_status='OK',
        outcome='REVIEW' if is_off else 'PASS',
        reason='OFFSET_GT_3SIGMA' if is_off else 'OK',
    )
    return result


def core_vs_halo(t_tpf, f_tpf, aperture, period, t0, dur, tmag=None):
    """Twicken et al. (2018) Core-vs-Halo ghost diagnostic in absolute e-/s."""
    t_tpf = np.asarray(t_tpf, float)
    f_tpf = np.asarray(f_tpf, float)
    core = np.asarray(aperture, bool)
    tmag_val = float(tmag) if tmag is not None and np.isfinite(float(tmag)) else None
    out = dict(
        status='NOT_EVALUATED', reason='UNINITIALIZED', n_valid_events=0,
        Tmag=tmag_val, flux_max=None, SNR_core=None, SNR_halo=None,
        dF_core=None, dF_halo=None, dF_halo_to_core=None,
        n_pix_core=int(core.sum()) if core.ndim == 2 else 0, n_pix_halo=0,
        ring_bg_median=None, saturation_flag=bool(tmag_val is not None and tmag_val < 8.0),
        bleed_column=False,
    )
    if t_tpf.ndim != 1 or f_tpf.ndim != 3 or core.ndim != 2 or f_tpf.shape[1:] != core.shape or f_tpf.shape[0] != t_tpf.shape[0]:
        out['reason'] = 'INVALID_SHAPES'
        return out
    dilated = _dilate_aperture(core)
    halo = dilated & ~core
    n_pix_core = int(core.sum())
    n_pix_halo = int(halo.sum())
    out.update(n_pix_core=n_pix_core, n_pix_halo=n_pix_halo)
    if n_pix_core == 0 or n_pix_halo == 0:
        out['reason'] = 'EMPTY_CORE_OR_HALO'
        return out

    outer_mask = ~dilated
    if not np.any(outer_mask):
        outer_mask = ~core
    with np.errstate(invalid='ignore'):
        med_img = np.nanmedian(f_tpf, axis=0)
    outer_vals = med_img[outer_mask]
    finite_outer = outer_mask & np.isfinite(med_img)
    if not np.any(finite_outer):
        out['reason'] = 'NO_FINITE_OUTER_BG'
        return out
    faint_thresh = float(np.nanmedian(outer_vals))
    bg_pixels = finite_outer & (med_img <= faint_thresh)
    if not np.any(bg_pixels):
        bg_pixels = finite_outer

    with np.errstate(invalid='ignore'):
        bg_i = np.nanmedian(f_tpf[:, bg_pixels], axis=1)
    ring_bg_median = float(np.nanmedian(bg_i)) if np.any(np.isfinite(bg_i)) else None
    if ring_bg_median is None:
        out['reason'] = 'DEGENERATE_BG'
        return out
    out['ring_bg_median'] = ring_bg_median
    bg_i = np.where(np.isfinite(bg_i), bg_i, ring_bg_median)

    f_sub = f_tpf - bg_i[:, None, None]
    finite_cad = np.isfinite(t_tpf) & np.all(np.isfinite(f_sub[:, core]), axis=1) & np.all(np.isfinite(f_sub[:, halo]), axis=1)
    if np.sum(finite_cad) < 13:
        out['reason'] = 'INSUFFICIENT_FINITE_CADENCES'
        return out

    core_lc = np.sum(f_sub[:, core], axis=1)
    halo_lc = np.sum(f_sub[:, halo], axis=1)
    tau = ((t_tpf - t0 + 0.5 * period) % period) - 0.5 * period
    epoch = np.round((t_tpf - t0) / period).astype(np.int64)
    in_m = (np.abs(tau) < 0.45 * dur) & finite_cad
    sh_m = (np.abs(tau) > 0.75 * dur) & (np.abs(tau) < 2.5 * dur) & finite_cad

    r_in_c, r_out_c, r_in_h, r_out_h = [], [], [], []
    n_ev = 0
    for e in np.unique(epoch[in_m | sh_m]):
        sel_sh = sh_m & (epoch == e)
        sel_in = in_m & (epoch == e)
        if not np.any(sel_sh) or not np.any(sel_in):
            continue
        n_ev += 1
        base_c = float(np.median(core_lc[sel_sh]))
        base_h = float(np.median(halo_lc[sel_sh]))
        r_out_c.append(core_lc[sel_sh] - base_c)
        r_in_c.append(core_lc[sel_in] - base_c)
        r_out_h.append(halo_lc[sel_sh] - base_h)
        r_in_h.append(halo_lc[sel_in] - base_h)
    out['n_valid_events'] = int(n_ev)

    oot_src = f_tpf[sh_m] if np.any(sh_m) else f_tpf[finite_cad]
    with np.errstate(invalid='ignore'):
        oot_img = np.nanmedian(oot_src, axis=0)
    if np.any(np.isfinite(oot_img[core])):
        flux_max = float(np.nanmax(oot_img[core]))
        out['flux_max'] = flux_max
        out['saturation_flag'] = bool((tmag_val is not None and tmag_val < 8.0) or (flux_max >= 1.5e5))
        core_masked_oot = np.where(core & np.isfinite(oot_img), oot_img, -np.inf)
        pk_r, pk_c = np.unravel_index(int(np.argmax(core_masked_oot)), core.shape)
        ny, nx = core.shape
        outer_mad = max(float(1.4826 * np.nanmedian(np.abs(oot_img[bg_pixels] - ring_bg_median))), 1.0)
        edge_excess = max(
            float(oot_img[0, pk_c] - ring_bg_median) if np.isfinite(oot_img[0, pk_c]) else 0.0,
            float(oot_img[ny - 1, pk_c] - ring_bg_median) if np.isfinite(oot_img[ny - 1, pk_c]) else 0.0,
        )
        halo_col = halo[:, pk_c]
        halo_col_excess = float(np.nanmax(oot_img[halo_col, pk_c] - ring_bg_median)) if np.any(halo_col) else edge_excess
        out['bleed_column'] = bool(edge_excess > 10.0 * outer_mad and halo_col_excess > 10.0 * outer_mad)

    if not r_in_c or not r_out_c:
        out['reason'] = 'INSUFFICIENT_TPF_CADENCES'
        return out

    ric, roc = np.concatenate(r_in_c), np.concatenate(r_out_c)
    rih, roh = np.concatenate(r_in_h), np.concatenate(r_out_h)
    df_core = float(np.mean(roc) - np.mean(ric))
    df_halo = float(np.mean(roh) - np.mean(rih))
    sig_core = float(np.hypot(
        1.4826 * np.median(np.abs(ric - np.median(ric))) / np.sqrt(len(ric)),
        1.4826 * np.median(np.abs(roc - np.median(roc))) / np.sqrt(len(roc)),
    ))
    sig_halo = float(np.hypot(
        1.4826 * np.median(np.abs(rih - np.median(rih))) / np.sqrt(len(rih)),
        1.4826 * np.median(np.abs(roh - np.median(roh))) / np.sqrt(len(roh)),
    ))
    if sig_core <= 0 or sig_halo <= 0 or not np.isfinite(sig_core) or not np.isfinite(sig_halo):
        out['reason'] = 'DEGENERATE_NOISE'
        return out

    snr_core = float(df_core / sig_core)
    snr_halo = float(df_halo / sig_halo)
    ratio = float(df_halo / df_core) if df_core > 0 else None
    out.update(
        status='OK',
        reason='OK',
        SNR_core=snr_core,
        SNR_halo=snr_halo,
        dF_core=df_core,
        dF_halo=df_halo,
        dF_halo_to_core=ratio,
    )
    return out


def read_gaia_cache(path, expected_sha256, tic_id):
    """Fail soft on missing/invalid cache; never query a service or infer a pass."""
    missing = dict(status='NOT_EVALUATED', reason='MISSING_OR_INVALID_CACHE', flags=[], hard_reject=False)
    if not path or not expected_sha256:
        return missing
    try:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            return dict(missing, reason='CACHE_SHA256_MISMATCH')
        cache = json.loads(raw)
        if not isinstance(cache, dict):
            return missing
        hosts = cache.get('hosts')
        if not isinstance(hosts, dict):
            return missing
        allow_key = next((k for k in ('allowed_tics', 'cohort_tics', 'tics', 's5_tics') if k in cache), None)
        if allow_key is not None:
            allowed = cache[allow_key]
            if not isinstance(allowed, (list, tuple, set)):
                return missing
            allowed_set = {str(x) for x in allowed}
            if str(tic_id) not in allowed_set or {str(x) for x in hosts} != allowed_set:
                return dict(missing, reason='CACHE_SCOPE_MISMATCH')
        elif str(tic_id) not in hosts:
            return dict(missing, reason='CACHE_SCOPE_MISMATCH')
        entry = hosts[str(tic_id)]
        return gaia_soft_flags(entry)
    except (OSError, ValueError, KeyError, TypeError):
        return missing


def _is_finite_real_number(val):
    return (not isinstance(val, (bool, np.bool_))) and isinstance(val, (int, float, np.number)) and bool(np.isfinite(val))


def gaia_soft_flags(entry):
    """Gaia evidence is annotation only, including when suspicious or absent."""
    required = ('ipd_frac_multi_peak', 'astrometric_excess_noise_sig', 'ruwe', 'neighbours')
    if not isinstance(entry, dict):
        return dict(status='NOT_EVALUATED', reason='INVALID_GAIA_ENTRY_TYPE', flags=[],
                    hard_reject=False, candidate_status_unchanged=True, diagnostics={})
    out = dict(status='ASSESSED', flags=[], hard_reject=False, candidate_status_unchanged=True,
               diagnostics={k: entry.get(k) for k in required})
    n42_complete = entry.get('neighbours_42arcsec_complete')
    if n42_complete is not None and not isinstance(n42_complete, bool):
        out.update(status='NOT_EVALUATED', reason='INVALID_GAIA_FIELD_TYPES')
        return out
    if n42_complete is False:
        out.update(status='PARTIAL', reason='UNCERTAIN_IDENTITY_OR_INCOMPLETE_NEIGHBOUR_CONE')
        out['diagnostics'].update(neighbour_42arcsec_flux_is_lower_bound=True,
                                  identity_method=entry.get('identity_method'))
    if any(entry.get(k) is None for k in required):
        out.update(status='NOT_EVALUATED', reason='MISSING_GAIA_FIELDS')
        return out
    ipd, excess, ruwe = (entry[k] for k in required[:3])
    if not all(_is_finite_real_number(x) for x in (ipd, excess, ruwe)):
        out.update(status='NOT_EVALUATED', reason='NONFINITE_OR_INVALID_GAIA_FIELDS')
        return out
    neighbours = entry['neighbours']
    if not isinstance(neighbours, list):
        out.update(status='NOT_EVALUATED', reason='INVALID_GAIA_NEIGHBOURS_TYPE')
        return out
    dilution = {21: 0., 42: 0.}
    for neighbour in neighbours:
        if not isinstance(neighbour, dict):
            out.update(status='NOT_EVALUATED', reason='INVALID_GAIA_NEIGHBOUR_ENTRY')
            return out
        sep, dm = neighbour.get('separation_arcsec'), neighbour.get('delta_g')
        # R5-06: validate any supplied (non-None) measurement strictly BEFORE skipping missing (None) pairs
        if sep is not None:
            if (not _is_finite_real_number(sep)) or float(sep) < 0.0:
                out.update(status='NOT_EVALUATED', reason='INVALID_GAIA_NEIGHBOUR_FIELD_TYPES')
                return out
        if dm is not None:
            if not _is_finite_real_number(dm):
                out.update(status='NOT_EVALUATED', reason='INVALID_GAIA_NEIGHBOUR_FIELD_TYPES')
                return out
        if sep is None or dm is None:
            continue
        for radius in dilution:
            if sep <= radius:
                dilution[radius] += float(10.**(-.4*dm))
    out['diagnostics']['neighbour_flux_ratio_21arcsec'] = dilution[21]
    out['diagnostics']['neighbour_flux_ratio_42arcsec'] = dilution[42]
    # These exploratory thresholds affect flags only, never detector disposition.
    if ipd > 0 or excess > 2 or ruwe > 1.4 or dilution[42] > .1:
        out['flags'] = ['REVIEW_NEB_SUSPECT']
    return out
