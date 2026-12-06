"""Opt-in S5 vetting diagnostics; all times in days and flux errors in ppm."""
import numpy as np


def oot_block_scatter(t, flux, pure, duration, min_cad, cadence, baseline, min_blocks=6):
    """Exact gap-split block/MAD construction extracted from odd/even v2."""
    ids = np.flatnonzero(pure)
    bt, bf = t[ids], flux[ids]
    if not len(bt):
        return dict(status='NOT_EVALUATED', reason='NO_OOT', sigma_block_ppm=None, n_blocks=0)
    block_width = .9*duration
    block_ids = np.floor((bt-bt[0])/block_width).astype(np.int64)
    split = np.flatnonzero((np.diff(block_ids) != 0) | (np.diff(bt) > 1.5*cadence))+1
    depths = []
    for inds in np.split(np.arange(len(bt)), split):
        if len(inds) >= min_cad:
            depths.append(float((baseline-np.mean(bf[inds]))*1e6))
    if len(depths) < min_blocks:
        return dict(status='NOT_EVALUATED', reason='INSUFFICIENT_OOT_BLOCKS', sigma_block_ppm=None, n_blocks=len(depths))
    bd = np.array(depths)
    sigma = float(1.4826*np.median(abs(bd-np.median(bd))))
    return dict(status='ASSESSED', sigma_block_ppm=sigma, n_blocks=len(depths), cadence_days=cadence,
                min_cadences=min_cad, block_width_days=block_width)


def block_noise(t, flux, oot, duration, min_blocks=6, *, phase, orbit_num, period, baseline):
    """Verified event-supported OOT block noise, including secondary exclusion.

    The event support and OOT construction match compute_odd_even_v2, while
    this estimator also works for the 2-vs-1 case that legacy parity skips.
    """
    t, flux, phase, orbit_num = [np.asarray(x, float) for x in (t, flux, phase, orbit_num)]
    oot = np.asarray(oot, bool)
    if t.ndim != 1 or any(x.shape != t.shape for x in (flux, oot, phase, orbit_num)):
        raise ValueError('Unaligned block-noise inputs')
    if not all(np.isfinite(x) for x in (duration, period, baseline)) or not 0 < duration < period or min_blocks < 2:
        raise ValueError('Invalid block duration/support')
    order = np.argsort(t, kind='stable')
    t, flux, oot, phase, orbit_num = [x[order] for x in (t, flux, oot, phase, orbit_num)]
    finite = np.isfinite(t) & np.isfinite(flux) & np.isfinite(phase) & np.isfinite(orbit_num)
    if np.any(np.diff(t[np.isfinite(t)]) <= 0):
        raise ValueError('Duplicate timestamps')
    if np.any(orbit_num[finite] != np.rint(orbit_num[finite])):
        raise ValueError('Non-integer orbit indices')
    inside = finite & (abs(phase) < .45*duration)
    counts = [int(np.sum(inside & (orbit_num == o))) for o in np.unique(orbit_num[inside])]
    if not counts:
        return dict(status='NOT_EVALUATED', reason='NO_TRANSIT_EVENTS', sigma_block_ppm=None, n_blocks=0)
    min_cad = max(3, int(np.ceil(.60*max(counts))))
    dt = np.diff(t[finite])
    if not len(dt):
        return dict(status='NOT_EVALUATED', reason='NO_CADENCE', sigma_block_ppm=None, n_blocks=0)
    cadence = float(np.median(dt))
    pure = finite & oot & (abs(abs(phase)-.5*period) > max(.06*period, 1.2*duration))
    return oot_block_scatter(t, flux, pure, duration, min_cad, cadence, baseline, min_blocks)


def mean_error_ppm(white_error_ppm, noise, n_events):
    """Error on an event mean, retaining the white floor and independent-event scaling."""
    if not np.isfinite(white_error_ppm) or white_error_ppm < 0 or n_events < 1:
        raise ValueError('Invalid white error/event count')
    if noise['status'] != 'ASSESSED':
        return float(white_error_ppm)
    return float(max(white_error_ppm, noise['sigma_block_ppm']/np.sqrt(n_events)))


def epochs_overlap(times, period, t0, duration, known_period, known_t0, known_duration):
    """Whether an observed candidate transit overlaps a known masked transit.

    Evaluate at candidate event centers over the observed baseline; overlap
    uses the candidate half-width and the production known-mask buffer
    (+/- one known T14), including grazing/partial overlaps.
    """
    values = (period, t0, duration, known_period, known_t0, known_duration)
    if not all(np.isfinite(x) for x in values) or min(period, duration, known_period, known_duration) <= 0:
        raise ValueError('Invalid resonance ephemeris')
    t = np.asarray(times, float)
    t = t[np.isfinite(t)]
    if not len(t):
        return False
    lo = int(np.ceil((t.min()-duration/2-t0)/period))
    hi = int(np.floor((t.max()+duration/2-t0)/period))
    centers = t0+np.arange(lo, hi+1)*period
    if not len(centers):
        return False
    # An event in a data gap must not count as an observed overlap.
    indices = np.searchsorted(np.sort(t), centers)
    st = np.sort(t)
    distance = np.minimum(abs(st[np.clip(indices, 0, len(st)-1)]-centers),
                          abs(st[np.clip(indices-1, 0, len(st)-1)]-centers))
    phase = (centers-known_t0+.5*known_period) % known_period-.5*known_period
    return bool(np.any((distance <= duration/2) & (abs(phase) <= duration/2+known_duration)))


def full_t14_depth(phase, flux, duration, baseline):
    phase, flux = np.asarray(phase, float), np.asarray(flux, float)
    if phase.shape != flux.shape or not np.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid full-T14 inputs')
    mask = np.isfinite(flux) & np.isfinite(phase) & (abs(phase) < .5*duration)
    return float((baseline-np.mean(flux[mask]))*1e6) if mask.any() else float('nan')


def odd_even_2vs1(t, flux, phase, orbits, duration, baseline, period):
    """OOT-calibrated contrast for replicated or singleton parity, telemetry only.

    This is an OOT noise-standardized feature, not an exact Gaussian p-value.
    Event correlations and the finite block estimate remain limitations.
    """
    t, flux, phase, orbits = [np.asarray(x) for x in (t, flux, phase, orbits)]
    if any(x.shape != t.shape for x in (flux, phase, orbits)):
        raise ValueError('Unaligned odd/even inputs')
    inside = (abs(phase) < .45*duration) & np.isfinite(flux)
    oot = (abs(phase) > .65*duration) & np.isfinite(flux)
    noise = block_noise(t, flux, oot, duration, phase=phase, orbit_num=orbits, period=period, baseline=baseline)
    events = [(int(o), float((baseline-np.mean(flux[inside & (orbits == o)]))*1e6))
              for o in np.unique(orbits[inside]) if np.sum(inside & (orbits == o)) >= 3]
    odd = [d for o, d in events if o % 2]
    even = [d for o, d in events if not o % 2]
    result = dict(status='NOT_EVALUATED', hard_reject=False, calibrated_tail=False, noise=noise,
                  n_odd=len(odd), n_even=len(even), z_oe=None)
    if not odd or not even or noise['status'] != 'ASSESSED':
        return result
    sigma_cad = float(1.4826*np.median(abs(flux[oot]-np.median(flux[oot])))*1e6)
    variance = []
    for parity in (1, 0):
        counts = [np.sum(inside & (orbits == o)) for o, _ in events if o % 2 == parity]
        variance.append(max(sigma_cad**2*sum(1/n for n in counts)/len(counts)**2,
                            noise['sigma_block_ppm']**2/len(counts)))
    error = max(float(np.sqrt(sum(variance))), 1.)
    z = float(abs(np.mean(odd)-np.mean(even))/error)
    result.update(status='ASSESSED', z_oe=z, contrast_error_ppm=error, flag=bool(z > 2.8))
    return result


def model_shift_uniqueness(t, flat_f, period, t0, duration, baseline=None):
    """Full-phase Model-Shift uniqueness (Pri/Sec/Ter/Pos) standardized with Pont (2006) sigma_block."""
    t, flat_f = np.asarray(t, float), np.asarray(flat_f, float)
    out = dict(status='NOT_EVALUATED', reason='UNINITIALIZED', n_valid_events=0,
               sigma_block_ppm=None, pri_snr=None, pri_depth_ppm=None,
               sec_snr=None, sec_phi=None, sec_depth_ppm=None, sec_to_pri_depth_ratio=None,
               ter_snr=None, pos_snr=None, uniqueness_margin=None)
    if (t.ndim != 1 or flat_f.shape != t.shape or not np.isfinite(period) or not np.isfinite(t0)
            or not np.isfinite(duration) or period <= 0 or not 0 < duration < period):
        out['reason'] = 'INVALID_INPUTS'
        return out
    fin = np.isfinite(t) & np.isfinite(flat_f)
    t, flat_f = t[fin], flat_f[fin]
    if len(t) < 25:
        out['reason'] = 'INSUFFICIENT_POINTS'
        return out
    order = np.argsort(t, kind='stable')
    t, flat_f = t[order], flat_f[order]
    # Guard duplicate timestamps for block_noise
    keep_uniq = np.concatenate(([True], np.diff(t) > 0))
    t, flat_f = t[keep_uniq], flat_f[keep_uniq]

    tau = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    phi = ((t - t0) / period) % 1.0
    orbit_num = np.rint((t - t0) / period).astype(np.int64)
    pri_mask = np.abs(tau) <= 0.5 * duration
    oot_mask = np.abs(tau) > 1.5 * duration
    n_ev_pri = int(len(np.unique(orbit_num[pri_mask])))
    out['n_valid_events'] = n_ev_pri
    if np.sum(pri_mask) < 3 or np.sum(oot_mask) < 20 or n_ev_pri < 1:
        out['reason'] = 'INSUFFICIENT_POINTS'
        return out

    oot_base = float(np.median(flat_f[oot_mask])) if baseline is None or not np.isfinite(baseline) else float(baseline)
    oot_noise_ppm = float(1.4826 * np.median(np.abs(flat_f[oot_mask] - oot_base)) * 1e6)
    if not np.isfinite(oot_noise_ppm) or oot_noise_ppm <= 0:
        out['reason'] = 'DEGENERATE_OOT_NOISE'
        return out

    noise = block_noise(t, flat_f, oot_mask, duration, phase=tau, orbit_num=orbit_num, period=period, baseline=oot_base)
    if noise['status'] != 'ASSESSED':
        out['reason'] = noise.get('reason', 'INSUFFICIENT_OOT_BLOCKS')
        return out
    out['sigma_block_ppm'] = float(noise['sigma_block_ppm'])

    pri_depth_ppm = float((oot_base - np.mean(flat_f[pri_mask])) * 1e6)
    pri_err = max(mean_error_ppm(oot_noise_ppm / np.sqrt(np.sum(pri_mask)), noise, n_ev_pri), 1.0)
    pri_snr = float(pri_depth_ppm / pri_err)

    dur_phase = duration / period
    min_phi = 1.5 * dur_phase
    if min_phi >= 0.48:
        out['reason'] = 'ECLIPSE_ZONE_TOO_NARROW'
        out['pri_snr'] = pri_snr
        out['pri_depth_ppm'] = pri_depth_ppm
        return out

    n_steps = max(40, int(np.ceil((1.0 - 2.0 * min_phi) / max(0.25 * dur_phase, 1e-3))))
    trial_phases = np.linspace(min_phi + 0.5 * dur_phase, 1.0 - min_phi - 0.5 * dur_phase, n_steps)
    half_box = 0.5 * dur_phase
    ph_oot = phi[oot_mask]
    f_oot = flat_f[oot_mask]
    orb_oot = orbit_num[oot_mask]

    windows = []
    for phi_c in trial_phases:
        dphi = np.abs(((ph_oot - phi_c + 0.5) % 1.0) - 0.5)
        win = dphi <= half_box
        n_pts = int(np.sum(win))
        if n_pts < 5:
            continue
        n_ev = int(len(np.unique(orb_oot[win])))
        if n_ev < 1:
            continue
        dep_ppm = float((oot_base - np.mean(f_oot[win])) * 1e6)
        err_ppm = max(mean_error_ppm(oot_noise_ppm / np.sqrt(n_pts), noise, n_ev), 1.0)
        windows.append((float(phi_c), float(dep_ppm / err_ppm), dep_ppm))

    if not windows:
        out['reason'] = 'NO_PHASE_WINDOWS'
        out['pri_snr'] = pri_snr
        out['pri_depth_ppm'] = pri_depth_ppm
        return out

    sec_phi, sec_snr, sec_depth_ppm = max(windows, key=lambda x: x[1])
    pos_snr = max(-w[1] for w in windows)
    ter_candidates = [w for w in windows if abs(((w[0] - sec_phi + 0.5) % 1.0) - 0.5) > 1.5 * dur_phase]
    ter_snr = max(w[1] for w in ter_candidates) if ter_candidates else 0.0
    ratio = float(sec_depth_ppm / pri_depth_ppm) if pri_depth_ppm > 0 else None
    margin = float(pri_snr - max(ter_snr, pos_snr))

    out.update(
        status='OK',
        reason='OK',
        pri_snr=pri_snr,
        pri_depth_ppm=pri_depth_ppm,
        sec_snr=float(sec_snr),
        sec_phi=float(sec_phi),
        sec_depth_ppm=float(sec_depth_ppm),
        sec_to_pri_depth_ratio=ratio,
        ter_snr=float(ter_snr),
        pos_snr=float(pos_snr),
        uniqueness_margin=margin,
    )
    return out


def loto_dominance(t, flat_f, phase, orbit_num, duration, period, baseline, *,
                   n_transits_before_edge_trim=None, n_transits_after_edge_trim=None):
    """Leave-One-Transit-Out (LOTO) and max_SES / MES dominance from per-transit depths."""
    t, flat_f, phase, orbit_num = [np.asarray(x, float) for x in (t, flat_f, phase, orbit_num)]
    out = dict(status='NOT_EVALUATED', reason='UNINITIALIZED', n_valid_events=0,
               per_transit_depths_ppm=[], per_transit_ses=[], max_SES=None, MES=None,
               max_ses_to_mes=None, loto_snr=None, sigma_block_ppm=None,
               n_transits_before_edge_trim=n_transits_before_edge_trim,
               n_transits_after_edge_trim=n_transits_after_edge_trim)
    if (t.ndim != 1 or any(x.shape != t.shape for x in (flat_f, phase, orbit_num))
            or not np.isfinite(duration) or not np.isfinite(period) or not np.isfinite(baseline)
            or duration <= 0 or period <= 0):
        out['reason'] = 'INVALID_INPUTS'
        return out
    fin = np.isfinite(t) & np.isfinite(flat_f) & np.isfinite(phase) & np.isfinite(orbit_num)
    if np.sum(fin) < 10:
        out['reason'] = 'INSUFFICIENT_POINTS'
        return out
    t, flat_f, phase, orbit_num = [x[fin] for x in (t, flat_f, phase, orbit_num)]
    order = np.argsort(t, kind='stable')
    t, flat_f, phase, orbit_num = [x[order] for x in (t, flat_f, phase, orbit_num)]
    keep_uniq = np.concatenate(([True], np.diff(t) > 0))
    t, flat_f, phase, orbit_num = [x[keep_uniq] for x in (t, flat_f, phase, orbit_num)]

    inside = np.abs(phase) < 0.5 * duration
    oot = np.abs(phase) > 0.65 * duration
    if np.sum(oot) < 10:
        out['reason'] = 'INSUFFICIENT_OOT_POINTS'
        return out
    sigma_cad_ppm = float(1.4826 * np.median(np.abs(flat_f[oot] - baseline)) * 1e6)
    if not np.isfinite(sigma_cad_ppm) or sigma_cad_ppm <= 0:
        out['reason'] = 'DEGENERATE_OOT_NOISE'
        return out

    noise = block_noise(t, flat_f, oot, duration, phase=phase, orbit_num=orbit_num, period=period, baseline=baseline)
    out['sigma_block_ppm'] = noise.get('sigma_block_ppm')

    depths_ppm, errs_ppm, ses_list = [], [], []
    for orb in np.unique(orbit_num[inside]):
        m = inside & (orbit_num == orb)
        n_k = int(np.sum(m))
        if n_k < 3:
            continue
        dep = float((baseline - np.mean(flat_f[m])) * 1e6)
        white_err = sigma_cad_ppm / np.sqrt(n_k)
        err_k = max(mean_error_ppm(white_err, noise, 1), 1.0)
        depths_ppm.append(dep)
        errs_ppm.append(err_k)
        ses_list.append(float(dep / err_k))

    n_ev = len(depths_ppm)
    out['n_valid_events'] = n_ev
    if n_transits_after_edge_trim is None:
        out['n_transits_after_edge_trim'] = n_ev
    if n_ev < 2:
        out['reason'] = 'TOO_FEW_VALID_TRANSITS'
        out['per_transit_depths_ppm'] = depths_ppm
        out['per_transit_ses'] = ses_list
        return out

    d_arr = np.asarray(depths_ppm, float)
    e_arr = np.asarray(errs_ppm, float)
    w_arr = 1.0 / (e_arr ** 2)
    mes = float(np.sum(w_arr * d_arr) / np.sqrt(np.sum(w_arr)))
    ses_arr = np.asarray(ses_list, float)
    idx_max = int(np.argmax(ses_arr))
    max_ses = float(ses_arr[idx_max])
    rem = np.arange(n_ev) != idx_max
    loto_snr = float(np.sum(w_arr[rem] * d_arr[rem]) / np.sqrt(np.sum(w_arr[rem])))
    max_ses_to_mes = float(max_ses / mes) if mes > 0 else None

    out.update(
        status='OK',
        reason='OK',
        per_transit_depths_ppm=depths_ppm,
        per_transit_ses=ses_list,
        max_SES=max_ses,
        MES=mes,
        max_ses_to_mes=max_ses_to_mes,
        loto_snr=loto_snr,
    )
    return out


def sweet_p2_quadrature(t_raw, f_raw, sector_id_raw, transit_mask_raw, period, t0, duration, depth_ppm=None):
    """Phase-locked SWEET quadrature fit on pre-wotan raw PDCSAP with transits masked and red-noise errors."""
    t_raw = np.asarray(t_raw, float)
    f_raw = np.asarray(f_raw, float)
    sector_id_raw = np.asarray(sector_id_raw, np.int64)
    transit_mask_raw = np.asarray(transit_mask_raw, bool)
    out = dict(status='NOT_EVALUATED', reason='UNINITIALIZED', n_valid_events=0,
               A_quad=None, A_sin=None, sigma_A_quad=None, sweet_p2_snr=None,
               A_p=None, sigma_A_p=None, sweet_p_snr=None,
               a_quad_to_depth=None, a_quad_to_sin_ratio=None)
    if (t_raw.ndim != 1 or any(x.shape != t_raw.shape for x in (f_raw, sector_id_raw, transit_mask_raw))
            or not np.isfinite(period) or not np.isfinite(t0) or not np.isfinite(duration)
            or period <= 0 or duration <= 0):
        out['reason'] = 'INVALID_INPUTS'
        return out

    keep = np.isfinite(t_raw) & np.isfinite(f_raw) & (f_raw > 0) & (~transit_mask_raw)
    if np.sum(keep) < 50:
        out['reason'] = 'INSUFFICIENT_OOT_POINTS'
        return out

    tk, fk, sk = t_raw[keep], f_raw[keep], sector_id_raw[keep]
    order = np.argsort(tk, kind='stable')
    tk, fk, sk = tk[order], fk[order], sk[order]
    keep_uniq = np.concatenate(([True], np.diff(tk) > 0))
    tk, fk, sk = tk[keep_uniq], fk[keep_uniq], sk[keep_uniq]

    # Drop sectors with too few points to fit an intercept + linear slope cleanly.
    valid_secs = [s for s in np.unique(sk) if np.sum(sk == s) >= 10]
    if not valid_secs:
        out['reason'] = 'INSUFFICIENT_SECTOR_POINTS'
        return out
    sec_mask = np.isin(sk, valid_secs)
    tk, fk, sk = tk[sec_mask], fk[sec_mask], sk[sec_mask]
    if len(tk) < 50:
        out['reason'] = 'INSUFFICIENT_OOT_POINTS'
        return out

    yk = np.empty_like(fk)
    nuisance_cols = []
    for s in valid_secs:
        ms = (sk == s)
        med_s = float(np.median(fk[ms]))
        if not np.isfinite(med_s) or med_s <= 0:
            out['reason'] = 'DEGENERATE_SECTOR_MEDIAN'
            return out
        yk[ms] = ((fk[ms] - med_s) / med_s) * 1e6
        c_col = ms.astype(float)
        ts = tk[ms]
        span_s = max(float(ts.max() - ts.min()) * 0.5, 1.0)
        slope_col = np.zeros_like(tk)
        slope_col[ms] = (ts - float(np.mean(ts))) / span_s
        nuisance_cols.extend([c_col, slope_col])

    phi = ((tk - t0) / period) % 1.0
    x_quad = -np.cos(4.0 * np.pi * phi)
    x_sin = np.sin(4.0 * np.pi * phi)
    X_p2 = np.column_stack([x_quad, x_sin, *nuisance_cols])
    if np.linalg.matrix_rank(X_p2) < X_p2.shape[1]:
        out['reason'] = 'SINGULAR_DESIGN_MATRIX'
        return out

    beta_p2, _, _, _ = np.linalg.lstsq(X_p2, yk, rcond=None)
    res_p2 = yk - X_p2 @ beta_p2
    a_quad, a_sin = float(beta_p2[0]), float(beta_p2[1])

    sigma_cad_p2 = float(1.4826 * np.median(np.abs(res_p2 - np.median(res_p2))))
    if not np.isfinite(sigma_cad_p2) or (sigma_cad_p2 <= 0 and float(np.std(yk)) <= 0):
        out['reason'] = 'DEGENERATE_RESIDUAL_NOISE'
        return out

    # Red-noise scaling from block scatter on residuals + inter-cycle scatter
    cov_p2 = np.linalg.pinv(X_p2.T @ X_p2)
    se_white_quad = sigma_cad_p2 * float(np.sqrt(max(cov_p2[0, 0], 0.0)))

    dt = np.diff(tk)
    dt = dt[dt > 0]
    cad = float(np.median(dt)) if len(dt) else 2.0 / 1440.0
    q_dur = min(max(duration, 0.05), 0.25 * period)
    min_cad_q = max(3, int(np.ceil(0.5 * q_dur / max(cad, 1e-6))))
    blk_p2 = oot_block_scatter(tk, 1.0 + res_p2 * 1e-6, np.ones(len(tk), dtype=bool), q_dur, min_cad_q, cad, 1.0, min_blocks=4)
    if blk_p2['status'] == 'ASSESSED':
        white_blk = sigma_cad_p2 / np.sqrt(min_cad_q)
        red_factor_p2 = max(1.0, float(blk_p2['sigma_block_ppm']) / max(white_blk, 1e-6))
    else:
        red_factor_p2 = 1.0
    sigma_ols_red = red_factor_p2 * se_white_quad

    # Inter-cycle scatter across orbital cycles
    y_det = yk - X_p2[:, 2:] @ beta_p2[2:]
    cyc_id = np.floor((tk - t0) / period).astype(np.int64)
    cyc_amps = []
    for c in np.unique(cyc_id):
        mc = (cyc_id == c)
        if np.sum(mc) < 20 or np.std(x_quad[mc]) < 0.25 or np.std(x_sin[mc]) < 0.25:
            continue
        Xc = np.column_stack([np.ones(np.sum(mc)), x_quad[mc], x_sin[mc]])
        if np.linalg.matrix_rank(Xc) == 3:
            bc, _, _, _ = np.linalg.lstsq(Xc, y_det[mc], rcond=None)
            cyc_amps.append(float(bc[1]))

    n_cyc = len(np.unique(cyc_id))
    out['n_valid_events'] = int(n_cyc)
    if len(cyc_amps) >= 4:
        ca = np.asarray(cyc_amps, float)
        sigma_cyc = float(1.4826 * np.median(np.abs(ca - np.median(ca))) / np.sqrt(len(ca)))
        sigma_a_quad = max(sigma_ols_red, sigma_cyc, 1.0)
    else:
        sigma_a_quad = max(sigma_ols_red, 1.0)
    sweet_p2_snr = float(a_quad / sigma_a_quad)

    # Separate period-P modulation (non-rejecting REVIEW feature)
    x_cos_p = np.cos(2.0 * np.pi * phi)
    x_sin_p = np.sin(2.0 * np.pi * phi)
    X_p = np.column_stack([x_cos_p, x_sin_p, *nuisance_cols])
    if np.linalg.matrix_rank(X_p) == X_p.shape[1]:
        beta_p, _, _, _ = np.linalg.lstsq(X_p, yk, rcond=None)
        res_p = yk - X_p @ beta_p
        sigma_cad_p = float(1.4826 * np.median(np.abs(res_p - np.median(res_p))))
        cov_p = np.linalg.pinv(X_p.T @ X_p)
        a_cos_p, a_sin_p = float(beta_p[0]), float(beta_p[1])
        a_p = float(np.hypot(a_cos_p, a_sin_p))
        p_dur = min(max(duration, 0.05), 0.5 * period)
        min_cad_p = max(3, int(np.ceil(0.5 * p_dur / max(cad, 1e-6))))
        blk_p = oot_block_scatter(tk, 1.0 + res_p * 1e-6, np.ones(len(tk), dtype=bool), p_dur, min_cad_p, cad, 1.0, min_blocks=4)
        red_factor_p = max(1.0, float(blk_p['sigma_block_ppm']) / max(sigma_cad_p / np.sqrt(min_cad_p), 1e-6)) if blk_p['status'] == 'ASSESSED' else 1.0
        var_ap = ((a_cos_p ** 2) * max(cov_p[0, 0], 0.0) + (a_sin_p ** 2) * max(cov_p[1, 1], 0.0)
                  + 2.0 * a_cos_p * a_sin_p * cov_p[0, 1]) / max(a_p ** 2, 1e-12)
        sigma_a_p = max(red_factor_p * sigma_cad_p * float(np.sqrt(max(var_ap, 0.0))), 1.0)
        sweet_p_snr = float(a_p / sigma_a_p)
    else:
        a_p, sigma_a_p, sweet_p_snr = None, None, None

    out.update(
        status='OK',
        reason='OK',
        A_quad=a_quad,
        A_sin=a_sin,
        sigma_A_quad=float(sigma_a_quad),
        sweet_p2_snr=sweet_p2_snr,
        A_p=a_p,
        sigma_A_p=sigma_a_p,
        sweet_p_snr=sweet_p_snr,
        a_quad_to_depth=float(a_quad / depth_ppm) if depth_ppm is not None and np.isfinite(depth_ppm) and depth_ppm > 0 else None,
        a_quad_to_sin_ratio=float(abs(a_quad) / max(abs(a_sin), 1e-9)),
    )
    return out
