"""48-hour astronomer dossier: one self-contained HTML plus Markdown and JSON per target (V93-P2c, stages P2c-1 and 1b).

Offline by construction: this module imports no network client. Gaia neighbours come from a local cache the caller
passes in, and the source-ranking step runs on the difference image and those cached positions.
Nothing here reads or changes a host status: the dossier describes a result, it never decides one.

Conventions (pinned by tests):
  * difference image dI = mean(OOT) - mean(IN), the sign of aldebaran.py (`d_i`): a source that dims in transit is
    POSITIVE. A bundle may say `tpf['dI_convention'] = 'IN_MINUS_OOT'` and the image is negated; an image with no
    positive source at all is reported as NO_POSITIVE_SOURCE (never silently ranked).
  * odd/even and phase-0.5 errors use the Pont, Zucker and Queloz (2006) block noise of aldebaran_core.vetting
    (`block_noise`, out-of-transit scatter) through `mean_error_ppm`, not in-transit scatter and not white noise alone.
  * the review ranker v1 is retired (REJECTED_P1_INVERTED_WEIGHTS) and the Ranker v2 ML fit is deferred to v9.4: no score
    is printed. v9.3 triage of REVIEW items is zero-fit: SDE descending within each REVIEW subclass (sort_review_items).
  * dossier.html carries an offline reviewer timing and disposition panel (inline script, no external URL); its JSON
    log entries never change a status.
  * `gaussian_psf_source_rank` is a lightweight stand-in, NOT Higgins and Bell (2023) TESS-Localize (no TESS PRF).

Input `bundle` (dict; every array-like part is optional and a missing part prints NOT_AVAILABLE):
  tic_id, status, period_days, t0_btjd, duration_days, sde, depth_ppm
  trace      one per-rank all-gate trace entry (gates list) as saved by the all-gate trace
  lc         dict(t=, f=) flattened light curve (relative flux)
  tpf        dict(dI=2-D difference image, dI_convention=, ap_xy=(x, y), target_xy=(x, y), variance=per-pixel variance
             (scalar or array, optional), sigma=per-pixel 1-sigma error of dI as vr_tpf_maps returns it (used as
             variance = sigma**2 when no variance is given; pixels with non-finite sigma are masked))
  gaia       list of dict(source_id, sep_arcsec, delta_g, x, y) from the local Gaia DR3 cache
  degradations  list of dict(code, ...) recorded by the run
"""
import base64
import html
import io
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import vetting

PSF_SIGMA_PX = 1.0          # circular Gaussian stand-in for the TESS PRF; the real PRF is wider and position dependent
CHI2_RED_WARN = 3.0         # best-fit reduced chi-square above this: the supplied stars may not contain the source
MIN_SOURCE_SNR = 3.0        # a star must fit a positive (dimming) amplitude at least this many sigma, else nothing is ranked
TRIAGE_METHOD = "DETERMINISTIC_SDE_DESC_BY_SUBCLASS"
RANKER_V1_STATUS = ("NOT_AVAILABLE: review ranker v1 retired (REJECTED_P1_INVERTED_WEIGHTS); the Ranker v2 ML fit is deferred to "
                    "v9.4 (Shortened Path A, ROADMAP_V9_4.md). v9.3 manual triage order (zero-fit): SDE descending within each "
                    "REVIEW subclass (" + TRIAGE_METHOD + "); no score is printed")
REVIEW_TAXONOMY = ("PLANET_LIKE", "EB_SECONDARY", "EB_ODD_EVEN", "NEB_OFFSET", "CROWDING_BLEND", "SYSTEMATIC_GLITCH",
                   "INSUFFICIENT_DATA", "OTHER")
REVIEW_LOG_DISCLAIMER = "A review log entry never changes a Tier-1 status: a REVIEW item stays REVIEW."


def _finite_or_none(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def sort_review_items(items):
    """v9.3 zero-fit triage order of REVIEW items (Ranker v2 deferred to v9.4): grouped by subclass (the status), SDE
    descending inside each, a missing or non-finite SDE last, ties by tic_id. CANDIDATE or any non-REVIEW_ status is
    refused (SCI-83: triage never mixes in or promotes). Returns a new list; the items are not changed."""
    items = list(items)
    bad = [str(i.get("status")) for i in items if not str(i.get("status")).startswith("REVIEW_")]
    if bad:
        raise ValueError(f"sort_review_items takes REVIEW_* items only, got {sorted(set(bad))}")

    def key(i):
        sde = _finite_or_none(i.get("sde"))
        return str(i["status"]), sde is None, -(sde or 0.0), str(i.get("tic_id")).zfill(20)
    return sorted(items, key=key)


# ---------------------------------------------------------------------------------------------- analysis parts
def fold(t, f, period, t0, duration, nbins=60):
    """Binned phase fold in units of the duration: (phase_in_durations, binned_flux, n_per_bin)."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    x = ph / duration
    keep = np.abs(x) <= 6
    edges = np.linspace(-6, 6, nbins + 1)
    idx = np.digitize(x[keep], edges) - 1
    cen = 0.5 * (edges[1:] + edges[:-1])
    flux = np.array([np.nanmedian(f[keep][idx == i]) if np.any(idx == i) else math.nan for i in range(nbins)])
    cnt = np.array([int(np.sum(idx == i)) for i in range(nbins)])
    return cen, flux, cnt


def _geometry(t, f, period, t0, duration):
    """Sorted finite arrays with the signed phase offset (days) from the nearest primary, the orbit number and the
    out-of-transit baseline."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    order = np.argsort(t, kind="stable")
    t, f = t[order], f[order]
    orbit = np.round((t - t0) / period)
    phase = (t - t0) - orbit * period
    oot = np.abs(phase) > 0.65 * duration
    base = float(np.median(f[oot])) if np.any(oot) else math.nan
    return t, f, phase, orbit, oot, base


def _block_noise(t, f, phase, orbit, oot, period, duration, base):
    """Pont (2006) block noise of the out-of-transit flux (aldebaran_core.vetting.block_noise). A failure is reported
    as NOT_EVALUATED, never as zero noise."""
    try:
        return vetting.block_noise(t, f, oot, duration, phase=phase, orbit_num=orbit, period=period, baseline=base)
    except ValueError as exc:
        return dict(status="NOT_EVALUATED", reason=f"BLOCK_NOISE_INPUT: {exc}", sigma_block_ppm=None, n_blocks=0)


def _white_cadence_ppm(f, oot):
    """Per-cadence scatter (ppm) from the out-of-transit flux, 1.4826 MAD: ingress and egress curvature in the transit
    window cannot enter it."""
    x = f[oot]
    return float(1.4826 * np.median(np.abs(x - np.median(x))) * 1e6) if x.size else math.nan


def _event_mean(f, base, sel, orbit, min_cad=3):
    """Mean depth (ppm) over the FINITE cadences of the selected window, the finite count k and the number of events
    (orbits) holding at least min_cad finite cadences. `f` is already finite-only (see _geometry)."""
    ev = [o for o in np.unique(orbit[sel]) if np.sum(sel & (orbit == o)) >= min_cad]
    use = sel & np.isin(orbit, ev)
    k = int(np.sum(use))
    depth = float((base - np.mean(f[use])) * 1e6) if k else math.nan
    return depth, k, len(ev)


def _error_ppm(sigma_cad, k, n_events, noise):
    """White error sigma/sqrt(k) floored by the block-noise term of mean_error_ppm; NaN when there is no data."""
    if not (k and math.isfinite(sigma_cad)):
        return math.nan
    white = sigma_cad / math.sqrt(k)
    if noise.get("status") == "ASSESSED":
        return float(vetting.mean_error_ppm(white, noise, max(n_events, 1)))
    return float(white)


def odd_even(t, f, period, t0, duration):
    """Mean in-transit depth (ppm) of odd and even events. k counts finite cadences only; the error is the white
    out-of-transit error floored by Pont (2006) block noise over the events (`noise_status` says whether the block
    estimate was available)."""
    t, f, phase, orbit, oot, base = _geometry(t, f, period, t0, duration)
    inn = np.abs(phase) < 0.5 * duration
    sig = _white_cadence_ppm(f, oot)
    noise = _block_noise(t, f, phase, orbit, oot, period, duration, base)
    res = {}
    for name, par in (("odd", 1), ("even", 0)):
        d, k, n_ev = _event_mean(f, base, inn & (orbit % 2 == par), orbit)
        res[name] = dict(depth_ppm=d, err_ppm=_error_ppm(sig, k, n_ev, noise), n=k, n_events=n_ev)
    de = res["odd"]["depth_ppm"] - res["even"]["depth_ppm"]
    se = math.hypot(res["odd"]["err_ppm"], res["even"]["err_ppm"])
    res["difference_sigma"] = float(abs(de) / se) if math.isfinite(se) and se > 0 else math.nan
    res["noise_status"] = noise.get("status")
    res["sigma_block_ppm"] = noise.get("sigma_block_ppm")
    return res


def secondary_depth(t, f, period, t0, duration):
    """Depth (ppm) and significance in the phase-0.5 window (circular-orbit secondary), with the same error model as
    odd_even (finite cadences, out-of-transit scatter, Pont block noise)."""
    t, f, phase, orbit, oot, base = _geometry(t, f, period, t0, duration)
    half = np.abs(np.abs(phase) - 0.5 * period) < 0.5 * duration                                # window at phase 0.5
    ref = oot & (np.abs(np.abs(phase) - 0.5 * period) > 1.0 * duration) & (np.abs(np.abs(phase) - 0.5 * period) < 3.0 * duration)
    d, k, n_ev = _event_mean(f, base, half, np.floor((t - t0) / period), min_cad=1)   # a secondary is one event, not two primary labels
    if k < 3 or not np.any(ref):
        return dict(depth_ppm=math.nan, snr=math.nan, n=k, noise_status="NOT_EVALUATED")
    noise = _block_noise(t, f, phase, orbit, oot, period, duration, base)
    sig = _white_cadence_ppm(f, oot)
    e = _error_ppm(sig, k, n_ev, noise)
    return dict(depth_ppm=d, snr=float(d / e) if math.isfinite(e) and e > 0 else math.nan, n=k, n_events=n_ev,
                noise_status=noise.get("status"))


def _prf(shape, x, y, sigma=PSF_SIGMA_PX):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    g = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)
    s = g.sum()
    return g / s if s > 0 else g        # an underflowed (all-zero) template stays zero; the caller drops it as out of stamp


def _signed_snr(T, w, img):
    """Signed amplitude SNR a_free / sqrt(sw / det) of the weighted fit img = b + a T, or None for an unusable template."""
    if not (np.all(np.isfinite(T)) and T.sum() > 0):
        return None
    sw, swT, swTT = w.sum(), (w * T).sum(), (w * T * T).sum()
    det = sw * swTT - swT ** 2
    if not det > 0:
        return None
    a_free = (sw * (w * T * img).sum() - swT * (w * img).sum()) / det
    return float(a_free / math.sqrt(sw / det))


def _grid_pos_neg(img, w, points, sigma_psf):
    """(max signed SNR, max negated signed SNR) over the templates centred on `points` (x, y); (0, 0) if none usable."""
    z = [_signed_snr(_prf(img.shape, x, y, sigma_psf), w, img) for x, y in points]
    z = [v for v in z if v is not None]
    return (max(z), max(-v for v in z)) if z else (0.0, 0.0)


def gaussian_psf_source_rank(dI, stars, variance=None, sigma_psf=PSF_SIGMA_PX, convention="OOT_MINUS_IN"):
    """Rank the supplied (cached Gaia) stars as the source of the difference image. NOT TESS-Localize.

    Higgins and Bell (2023) TESS-Localize fits the real, position-dependent TESS PRF to the pixel time series. This is a
    lightweight stand-in: a circular Gaussian of fixed sigma (`sigma_psf` pixels) per star, fitted to the difference
    image only, with a free constant background offset b and a non-negative amplitude a:
        dI = b + a * T_k,   chi2_k = sum((dI - b - a T_k)^2 / var)       (per-pixel variance `var`)
    Hypotheses are single-source and uniform. `weight_k` is the relative likelihood exp(-0.5 * delta_chi2_k / s)
    normalised over the supplied stars, with s = max(1, chi2_red of the best star): a poor fit widens the weights
    instead of looking confident. The weights are conditional on the supplied stars: they are not probabilities of the
    source being on the target, and `uncatalogued_source_warning` says when chi2_red is high enough that the source may
    not be in the list at all.
    dI must follow dI = OOT - IN (positive for a source that dims in transit); convention='IN_MINUS_OOT' negates it.
    Sign rule (Carbon item 63.1): OK only if the best signed star amplitude SNR is >= MIN_SOURCE_SNR, it exceeds the
    largest negative star SNR, and over a template grid (every finite pixel and every star) the largest positive SNR
    exceeds the largest negative one; n_pixels_pos_neg is a diagnostic. Fewer than 3 finite pixels is NO_DATA.
    SIGNIFICANT_NEGATIVE_RESIDUAL_WARNING (item 64): on OK, the same grid on the residual of the best signed star model
    reaches MIN_SOURCE_SNR (residual_grid_neg_max_snr); it changes no status.
    Returns dict(method, status, warnings, chi2_red_best, ranking) with status OK, NO_DATA or NO_POSITIVE_SOURCE."""
    out = dict(method="gaussian_psf_source_rank", not_tess_localize=True, sigma_psf_px=float(sigma_psf),
               dI_convention=convention, status="NO_DATA", warnings=[], chi2_red_best=None, ranking=[])
    dI = np.asarray(dI, float) if dI is not None else np.zeros(0)
    if not stars or dI.ndim != 2 or int(np.isfinite(dI).sum()) < 3:   # (a, b) need >= 3 finite pixels for dof >= 1
        return out
    if convention not in ("OOT_MINUS_IN", "IN_MINUS_OOT"):
        raise ValueError(f"unknown dI convention {convention!r}")
    finite = np.isfinite(dI)                                   # NaN pixels are masked (weight 0), never read as zero signal
    img = np.where(finite, dI, 0.0)
    if convention == "IN_MINUS_OOT":
        img = -img
    if variance is None:
        edge = np.zeros(img.shape, bool)
        edge[[0, -1], :] = edge[:, [0, -1]] = True                 # a mask: each stamp corner counted once
        border = img[edge & finite]
        s, src = (1.4826 * float(np.median(np.abs(border - np.median(border)))) if border.size else 0.0), "VARIANCE_FROM_BORDER_MAD"
        if not s:
            s, src = float(np.std(img[finite])), "VARIANCE_FROM_STAMP_STD"
        if not s:
            s, src = 1.0, "VARIANCE_UNIT_FALLBACK"
        var = np.full(img.shape, s * s)
        out["border_sigma"] = s
        out["variance_source"] = src
        out["warnings"].append(f"{src}: no per-pixel variance supplied, a constant estimate is used")
    else:
        var = np.broadcast_to(np.asarray(variance, float), img.shape)
        if not np.all(np.isfinite(var[finite]) & (var[finite] > 0)):
            raise ValueError("variance must be finite and positive on every finite dI pixel")
        var = np.where(finite, var, 1.0)
    w = np.where(finite, 1.0 / var, 0.0)
    rows, out["out_of_stamp"] = [], []
    for st in stars:
        T = _prf(img.shape, st["x"], st["y"], sigma_psf)
        if not (np.all(np.isfinite(T)) and T.sum() > 0):       # a star far outside the stamp underflows its template
            out["out_of_stamp"].append(str(st["source_id"]))
            continue
        # weighted least squares of img on [1, T]; amplitude clipped at 0, background refitted for a == 0
        sw, swT, swTT = w.sum(), (w * T).sum(), (w * T * T).sum()
        swy, swTy = (w * img).sum(), (w * T * img).sum()
        det = sw * swTT - swT ** 2
        a_free = (sw * swTy - swT * swy) / det if det > 0 else 0.0
        a_snr = float(a_free / math.sqrt(sw / det)) if det > 0 else 0.0
        a = max(0.0, float(a_free))
        b = float((swy - a * swT) / sw)
        chi2 = float(np.sum(w * (img - b - a * T) ** 2))
        b_free = float((swy - a_free * swT) / sw)                 # signed (unconstrained) model, item 63.1
        chi2_signed = float(np.sum(w * (img - b_free - a_free * T) ** 2))
        rows.append(dict(source_id=str(st["source_id"]), x=float(st["x"]), y=float(st["y"]), amplitude=a, amplitude_free=float(a_free), amplitude_snr=a_snr,
                         background=b, chi2=chi2, background_free=b_free, chi2_signed=chi2_signed,
                         is_target=bool(st.get("is_target", False)), sep_arcsec=st.get("sep_arcsec")))
    if out["out_of_stamp"]:
        out["warnings"].append(f"OUT_OF_STAMP: {len(out['out_of_stamp'])} supplied star(s) lie too far outside the stamp to "
                               f"form a template and were dropped: {', '.join(out['out_of_stamp'])}")
    if not rows:
        return out                                              # every star was out of the stamp: status stays NO_DATA
    z = (img[finite] - np.median(img[finite])) / np.sqrt(var[finite])
    out["n_pixels_pos_neg"] = [int(np.sum(z > MIN_SOURCE_SNR)), int(np.sum(z < -MIN_SOURCE_SNR))]   # diagnostic only
    # Item 63.1 (CODEX-D1): the sign is decided by the same signed fit [1, T] that ranks the stars, not by pixel counts
    # (the median of a small stamp samples the source wings). The grid of templates on every finite pixel and every
    # star guards against an uncatalogued negative blob that a distant Gaia star would fit with a positive amplitude.
    grid = [(gx, gy) for gy, gx in zip(*np.nonzero(finite))] + [(r["x"], r["y"]) for r in rows]
    z_pos_grid, z_neg_grid = _grid_pos_neg(img, w, grid, sigma_psf)
    out["grid_pos_neg_max_snr"] = [float(z_pos_grid), float(z_neg_grid)]
    best = max(r["amplitude_snr"] for r in rows)
    if not (best >= MIN_SOURCE_SNR and best > max(-r["amplitude_snr"] for r in rows) and z_pos_grid > z_neg_grid):
        out.update(status="NO_POSITIVE_SOURCE")
        out["warnings"].append(f"NO_POSITIVE_SOURCE: no star fits a positive (dimming) source at {MIN_SOURCE_SNR:g} sigma; check "
                               "the dI sign convention (dI = OOT - IN) or the event window. Nothing is ranked.")
        return out
    chi_min = min(r["chi2"] for r in rows)
    dof = max(int(np.sum(finite)) - 2, 1)
    chi2_red = chi_min / dof
    scale = max(1.0, chi2_red)
    wt = np.array([math.exp(-0.5 * (r["chi2"] - chi_min) / scale) for r in rows])
    wt = wt / wt.sum()
    for r, x in zip(rows, wt):
        r["delta_chi2"] = r["chi2"] - chi_min
        r["weight"] = float(x)
    # Item 64: the warning reads the same grid on the residual of the best signed star model. On the raw image an
    # isolated source alone gives off-source templates a negative signed SNR (free background), so z_neg_grid would
    # warn on every clean source above ~28 sigma (11x11), ~14 sigma (5x5) or ~4.4 sigma (3x3). The status gate above
    # and grid_pos_neg_max_snr stay on the raw image (item 63.1).
    top = max(rows, key=lambda r: r["amplitude_snr"])
    resid = img - top["background_free"] - top["amplitude_free"] * _prf(img.shape, top["x"], top["y"], sigma_psf)
    out["residual_grid_neg_max_snr"] = float(_grid_pos_neg(np.where(finite, resid, 0.0), w, grid, sigma_psf)[1])
    if out["residual_grid_neg_max_snr"] >= MIN_SOURCE_SNR:
        out["warnings"].append(f"SIGNIFICANT_NEGATIVE_RESIDUAL_WARNING: a negative template of "
                               f"{out['residual_grid_neg_max_snr']:.1f} sigma fits the residual after subtracting the best "
                               "positive star model; check the event window and the dI sign convention.")
    out.update(status="OK", chi2_red_best=float(chi2_red), uncatalogued_source_warning=bool(chi2_red > CHI2_RED_WARN),
               ranking=sorted(rows, key=lambda r: -r["weight"]))
    if chi2_red > CHI2_RED_WARN:
        out["warnings"].append(f"UNCATALOGUED_SOURCE_WARNING: best reduced chi2 {chi2_red:.1f} > {CHI2_RED_WARN}; the source may "
                               "not be among the supplied stars, or the fixed Gaussian PSF is wrong; weights are widened")
    return out


# ---------------------------------------------------------------------------------------------- plots
def _png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _plot_fold(cen, flux, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ax.plot(cen, (flux - 1) * 1e6, "o-", ms=3, lw=0.8)
    ax.axvspan(-0.5, 0.5, color="0.9")
    ax.set_xlabel("phase (transit durations)")
    ax.set_ylabel("flux - 1 (ppm)")
    ax.set_title(title, fontsize=9)
    return _png(fig)


def _plot_di(dI, tpf, stars, loc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    im = ax.imshow(dI, origin="lower", cmap="RdBu_r", vmin=-np.nanmax(np.abs(dI)), vmax=np.nanmax(np.abs(dI)))
    fig.colorbar(im, ax=ax, fraction=0.046)
    for s in stars:
        ax.plot(s["x"], s["y"], "k*" if s.get("is_target") else "g+", ms=9)
    if tpf.get("ap_xy") is not None:
        ax.plot(*tpf["ap_xy"], "mx", ms=9, label="OOT/aperture centre")
    if loc:
        ax.plot(loc[0]["x"], loc[0]["y"], "o", mfc="none", mec="orange", ms=14, label="top-ranked source")
    ax.set_xlim(-0.5, dI.shape[1] - 0.5)
    ax.set_ylim(-0.5, dI.shape[0] - 0.5)
    ax.set_title("difference image (OOT - in)", fontsize=9)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7, loc="upper right")
    return _png(fig)


# ---------------------------------------------------------------------------------------------- the dossier
def _gate(trace, name):
    for g in (trace or {}).get("gates", []):
        if g.get("gate") == name:
            return g
    return {}


def _fmt(x, nd=3):
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return html.escape(str(x))
    return f"{v:.{nd}g}" if math.isfinite(v) else "n/a"


def display_label(status, trace):
    """Presentation class only. REVIEW_DIFF_IMAGE_OFFSET is not a production status; it labels a REVIEW item that carries
    a REVIEW_DIFF_IMAGE_CENTROID hold. The hold says the difference-image centroid is offset, not that a neighbouring
    eclipsing binary is the cause: in Run 8 it sits on 39 injected on-target M1 peaks as well as 16 M3 peaks."""
    s = str(status)
    if s.startswith("REVIEW_"):
        holds = (trace or {}).get("vetting_holds") or []
        if any("DIFF_IMAGE_CENTROID" in str(h) for h in holds):
            return "REVIEW_DIFF_IMAGE_OFFSET (display label)"
    return s


def build_dossier(bundle, out_dir):
    """Write dossier.html, dossier.md and dossier.json under out_dir/TIC_<id>/. Returns the dict that is saved
    as JSON (plus the output paths). Never raises on a missing optional part."""
    t_start = time.perf_counter()
    tic = str(bundle["tic_id"])
    status = str(bundle["status"])
    trace = bundle.get("trace") or {}
    P, T0, dur = (math.nan if bundle.get(k) is None else float(bundle[k]) for k in ("period_days", "t0_btjd", "duration_days"))
    sections, imgs, notes = {}, {}, []

    lc = bundle.get("lc")
    if lc is not None and all(math.isfinite(v) for v in (P, T0, dur)):
        cen, flux, cnt = fold(lc["t"], lc["f"], P, T0, dur)
        imgs["fold"] = _plot_fold(cen, flux, f"TIC {tic} phase fold, P={P:.5f} d")
        sections["odd_even"] = odd_even(lc["t"], lc["f"], P, T0, dur)
        sections["secondary_phase_half"] = secondary_depth(lc["t"], lc["f"], P, T0, dur)
    else:
        notes.append("light curve NOT_AVAILABLE: no phase fold, odd/even or phase-0.5 scan")

    ms = _gate(trace, "MODEL_SHIFT").get("metrics")
    sections["model_shift"] = ms if ms else "NOT_AVAILABLE"
    oe = (trace or {}).get("odd_even_diagnostics")
    if oe:
        sections["odd_even_trace"] = dict(status=trace.get("odd_even_status"), z_emp=oe.get("z_emp"), z_oot=oe.get("z_oot"))

    gaia = bundle.get("gaia") or []
    tpf = bundle.get("tpf") or {}
    rank = None
    if tpf.get("dI") is not None:
        stars = [dict(s) for s in gaia]
        conv = tpf.get("dI_convention", "OOT_MINUS_IN")
        if conv not in ("OOT_MINUS_IN", "IN_MINUS_OOT"):
            raise ValueError(f"unknown dI convention {conv!r}")
        dI, var = np.asarray(tpf["dI"], float), tpf.get("variance")
        sig = None if var is not None or tpf.get("sigma") is None else np.asarray(tpf["sigma"], float)
        if sig is not None and sig.shape != dI.shape:
            # the sigma contract is one value per dI pixel (vr_tpf_maps); anything else is ignored, never broadcast
            notes.append(f"TPF_SIGMA_SHAPE_MISMATCH: sigma {sig.shape} vs dI {dI.shape}; sigma ignored")
        elif sig is not None:
            # empirical per-pixel error of vr_tpf_maps (photon + jitter scatter); its invalid pixels (sigma = inf) are masked
            ok = np.isfinite(sig) & (sig > 0)
            dI, var = np.where(ok, dI, math.nan), np.where(ok, sig, 1.0) ** 2
        if gaia:
            rank = gaussian_psf_source_rank(dI, stars, variance=var, convention=conv)
            notes.extend(rank["warnings"])
        else:
            notes.append("Gaia cache NOT_AVAILABLE: difference image rendered without source ranking")
        di = dI * (-1.0 if conv == "IN_MINUS_OOT" else 1.0)     # always plotted as OOT - in
        imgs["di"] = _plot_di(di, tpf, stars, rank["ranking"] if rank is not None else [])
    else:
        notes.append("TPF difference image NOT_AVAILABLE: no dI map and no source ranking")
    sections["gaussian_psf_source_rank"] = (dict(rank, ranking=rank["ranking"][:5]) if rank is not None else "NOT_AVAILABLE")
    sections["gaia_neighbours"] = [{k: s.get(k) for k in ("source_id", "sep_arcsec", "delta_g")} for s in gaia] or "NOT_AVAILABLE"
    if bundle.get("input_products"):
        sections["input_products"] = list(bundle["input_products"])

    label = display_label(status, trace)
    is_review = status.startswith("REVIEW_")
    sections["review_ranker_score"] = RANKER_V1_STATUS if is_review else "NOT_APPLICABLE (not a REVIEW item)"
    sections["review_triage"] = (dict(method=TRIAGE_METHOD, subclass=status, display_label=label,
                                      sde=_finite_or_none(bundle.get("sde")), ml_ranker="DEFERRED_TO_V9_4")
                                 if is_review else "NOT_APPLICABLE (not a REVIEW item)")

    degr = list(bundle.get("degradations") or [])
    case_id = bundle.get("case_id")
    peak_rank = (trace or {}).get("peak_rank") if isinstance(trace, dict) else None
    result = dict(tic_id=tic, case_id=case_id, peak_rank=peak_rank, status=status, display_label=label,
                  period_days=P, t0_btjd=T0, duration_days=dur,
                  sde=bundle.get("sde"), depth_ppm=bundle.get("depth_ppm"), sections=sections, degradations=degr,
                  notes=notes, network_calls=0,
                  disclaimer="Descriptive dossier. It never changes a status; a REVIEW item stays REVIEW.")
    sig_tag = str(bundle.get("signal_tag") or "").strip()
    if not sig_tag and P is not None:
        if T0 is not None:
            sig_tag = f"TIC_{tic}_P{P:.4f}_T{T0:.3f}"
        else:
            sig_tag = f"TIC_{tic}_P{P:.4f}"
    safe_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", sig_tag).strip("._") if sig_tag else f"TIC_{tic}"
    if not safe_dir:
        safe_dir = f"TIC_{tic}"
    result["signal_tag"] = safe_dir
    base = Path(out_dir) / safe_dir
    existing_json = base / "dossier.json"
    if existing_json.is_file():
        # R5-03: refuse to overwrite an existing dossier directory holding a distinct signal identity
        try:
            prev = json.loads(existing_json.read_text(encoding="utf-8"))
        except Exception:
            prev = None
        if isinstance(prev, dict):
            prev_tic = str(prev.get("tic_id") or "").strip()
            prev_cid = prev.get("case_id")
            prev_pr = prev.get("peak_rank")
            prev_p = _finite_or_none(prev.get("period_days"))
            prev_t0 = _finite_or_none(prev.get("t0_btjd"))
            conflict = (
                prev_tic != tic
                or (None if prev_cid is None else str(prev_cid)) != (None if case_id is None else str(case_id))
                or prev_pr != peak_rank
                or prev_p != P
                or prev_t0 != T0
            )
            if conflict:
                raise FileExistsError(
                    f"DOSSIER_IDENTITY_CONFLICT: directory '{base}' already contains a different signal "
                    f"(existing tic={prev_tic!r}, case_id={prev_cid!r}, P={prev_p!r}, T0={prev_t0!r}; "
                    f"incoming tic={tic!r}, case_id={case_id!r}, P={P!r}, T0={T0!r})"
                )
    base.mkdir(parents=True, exist_ok=True)
    (base / "dossier.json").write_text(json.dumps(_json_safe(result), indent=1, allow_nan=False, default=str), encoding="utf-8")
    (base / "dossier.md").write_text(_markdown(result), encoding="utf-8")
    (base / "dossier.html").write_text(_html(result, imgs), encoding="utf-8")
    result["runtime_s"] = round(time.perf_counter() - t_start, 3)
    result["paths"] = {k: str(base / f"dossier.{k}") for k in ("html", "md", "json")}
    return result


def _json_safe(x):
    """NaN and Inf become null: dossier.json must be strict JSON (JavaScript JSON.parse rejects the NaN token)."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.datetime64, np.timedelta64)):          # CODEX-D-P3-1: before np.integer (timedelta64 subclasses it)
        return None if np.isnat(x) else str(x)                  # readable time ('2026-11-25T12:00:00', '5 seconds'), never ticks
    if isinstance(x, np.floating):                              # explicit: np.longdouble.item() stays np.longdouble
        x = float(x)
    elif isinstance(x, np.integer):
        x = int(x)
    elif isinstance(x, np.bool_):
        x = bool(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _markdown(r):
    s = r["sections"]
    lines = [f"# Dossier TIC {r['tic_id']}", "", f"Status: **{r['status']}** ({r['display_label']})", "",
             f"P = {_fmt(r['period_days'], 8)} d, T0 = {_fmt(r['t0_btjd'], 9)} BTJD, T14 = {_fmt(r['duration_days'])} d, "
             f"SDE = {_fmt(r['sde'])}, depth = {_fmt(r['depth_ppm'])} ppm", "", f"> {r['disclaimer']}", ""]
    if r["degradations"]:
        lines += ["## Degradation flags", ""] + [f"- `{json.dumps(d, default=str)}`" for d in r["degradations"]] + [""]
    else:
        lines += ["## Degradation flags", "", "none recorded", ""]
    tr = s.get("review_triage", "NOT_APPLICABLE (not a REVIEW item)")
    lines += ["## Review priority", "", str(s["review_ranker_score"]), "",
              str(tr) if isinstance(tr, str) else
              f"Triage (v9.3, zero-fit): {tr['method']}: SDE descending within subclass {tr['subclass']}; this item's SDE = "
              f"{_fmt(tr['sde'])}; ML ranker {tr['ml_ranker']}. The order only sets which REVIEW item is read first.",
              "", "## Odd/even", "",
              f"`{json.dumps(s.get('odd_even', 'NOT_AVAILABLE'), default=str)}`", "", "## Phase 0.5 (secondary)", "",
              f"`{json.dumps(s.get('secondary_phase_half', 'NOT_AVAILABLE'), default=str)}`", "", "## Model-Shift", "",
              f"`{json.dumps(s['model_shift'], default=str)}`", "", "## Gaussian-PSF source ranking (offline, Gaia cache; not TESS-Localize)", ""]
    rk = s["gaussian_psf_source_rank"]
    if rk == "NOT_AVAILABLE":
        lines.append("NOT_AVAILABLE")
    else:
        lines += [f"Status {rk['status']}, dI = OOT - IN, fixed Gaussian sigma {rk['sigma_psf_px']} px, reduced chi2 of the best star "
                  f"{_fmt(rk['chi2_red_best'])}. Weights are relative likelihoods over the supplied stars, not probabilities.", ""]
        if rk["ranking"]:
            lines += ["| source_id | weight | delta_chi2 | is_target |", "|---|---|---|---|"]
            lines += [f"| {x['source_id']} | {x['weight']:.3f} | {x['delta_chi2']:.1f} | {x['is_target']} |" for x in rk["ranking"]]
    lines += ["", "## Gaia DR3 neighbours (local cache)", ""]
    g = s["gaia_neighbours"]
    if g == "NOT_AVAILABLE":
        lines.append("NOT_AVAILABLE")
    else:
        lines += ["| source_id | sep (arcsec) | dG |", "|---|---|---|"] + [f"| {x['source_id']} | {_fmt(x['sep_arcsec'])} | {_fmt(x['delta_g'])} |" for x in g]
    if s.get("input_products"):
        lines += ["", "## Local input products", "", "| kind | file | TIC | sector | cadence (s) |", "|---|---|---|---|---|"]
        lines += [f"| {p['kind']} | {p['file']} | {p['tic_id']} | {p.get('sector')} | {_fmt(p.get('timedel_s'))} |"
                  for p in s["input_products"]]
    if r["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(lines) + "\n"


_REVIEW_JS = """(function(){
var CTX=__CTX__,acc=0,t0=null,iv=null,$=function(i){return document.getElementById(i);};
function secs(){return acc+(t0===null?0:(Date.now()-t0)/1000);}
function show(){var s=Math.floor(secs());$('rv-clock').textContent=String(Math.floor(s/60)).padStart(2,'0')+':'+
 String(s%60).padStart(2,'0')+' ('+(s/60).toFixed(1)+' min)';}
function start(){if(t0===null){t0=Date.now();iv=setInterval(show,500);}}
function pause(){if(t0!==null){acc+=(Date.now()-t0)/1000;t0=null;clearInterval(iv);}show();}
function entry(){var s=Math.round(secs()*10)/10;if(!$('rv-tax').value){$('rv-out').textContent='choose a taxonomy first';return null;}
 var e=Object.assign({},CTX,{review_seconds:s,review_minutes:Math.round(s/60*1000)/1000,taxonomy:$('rv-tax').value,
 notes:$('rv-notes').value,recorded_utc:new Date().toISOString()});$('rv-out').textContent=JSON.stringify(e,null,1);return e;}
function save(){var e=entry();if(!e)return;var a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(e)+'\\n'],{type:'application/json'}));
 a.download='review_TIC_'+CTX.tic_id+'.json';a.click();setTimeout(function(){URL.revokeObjectURL(a.href);},1000);}
function copy(){var e=entry();if(!e)return;var txt=JSON.stringify(e);
 if(typeof navigator!=='undefined'&&navigator.clipboard&&navigator.clipboard.writeText){
  navigator.clipboard.writeText(txt).then(function(){$('rv-copy-msg').textContent='Copied to clipboard.';},
   function(){$('rv-copy-msg').textContent='Clipboard copy failed: copy manually from the box below or use Download JSON.';});
 }else{$('rv-copy-msg').textContent='Clipboard API unavailable: copy manually from the box below or use Download JSON.';}}
$('rv-start').onclick=start;$('rv-pause').onclick=pause;$('rv-stop').onclick=function(){pause();entry();};
$('rv-dl').onclick=save;$('rv-copy').onclick=copy;show();})();"""


def _review_panel(r):
    """Reviewer timing and disposition panel (V93-PILOT-01): offline inline script, no external URL; it only builds a
    JSON log entry for tools/generate_dossier.py --record-review and never changes a status."""
    ctx = dict(tic_id=r["tic_id"], status=r["status"], display_label=r["display_label"], disclaimer=REVIEW_LOG_DISCLAIMER)
    opts = "".join(f"<option value='{t}'>{t}</option>" for t in REVIEW_TAXONOMY)
    js = _REVIEW_JS.replace("__CTX__", json.dumps(ctx).replace("<", "\\u003c"))
    return ("<section id='review-panel'><h2>Reviewer timing and disposition</h2>"
            f"<p>{html.escape(REVIEW_LOG_DISCLAIMER)} Offline: the entry is only downloaded or copied.</p>"
            "<p><span id='rv-clock'>00:00</span> <button id='rv-start'>Start</button> <button id='rv-pause'>Pause</button> "
            "<button id='rv-stop'>Stop</button></p>"
            f"<p><label>Taxonomy <select id='rv-tax'><option value=''>(choose)</option>{opts}</select></label></p>"
            "<p><label>Notes<br><textarea id='rv-notes' rows='3' cols='60'></textarea></label></p>"
            "<p><button id='rv-dl'>Download JSON</button> <button id='rv-copy'>Copy JSON</button> <span id='rv-copy-msg'></span></p>"
            f"<pre id='rv-out'></pre></section><script>{js}</script>")


def _html(r, imgs):
    md = html.escape(_markdown(r))
    pics = "".join(f'<figure><img alt="{k}" src="data:image/png;base64,{v}"><figcaption>{k}</figcaption></figure>'
                   for k, v in imgs.items())
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Dossier TIC {html.escape(r['tic_id'])}</title>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<style>body{font:14px/1.45 system-ui,sans-serif;max-width:60rem;margin:1rem auto;padding:0 1rem}"
            "pre{white-space:pre-wrap;background:#f4f4f4;padding:.6rem}figure{display:inline-block;margin:0 1rem 1rem 0}"
            "img{max-width:100%}textarea{max-width:100%}</style></head><body>"
            f"<h1>TIC {html.escape(r['tic_id'])}: {html.escape(r['display_label'])}</h1>{pics}<pre>{md}</pre>"
            f"{_review_panel(r)}</body></html>")
