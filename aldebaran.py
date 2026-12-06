import os
import io
import ssl
import json
import shutil
import hashlib
import glob
import logging
import warnings
import urllib.error
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Optional
import certifi
import requests

try:
    from decision_ledger import ObserverContext, SubmissionLedger
except ImportError:
    ObserverContext = None
    SubmissionLedger = None

from ephemeris_contract import (
    days_to_hours,
    BTJD_OFFSET,
    fold_phase_0to1,
    fold_phase_centered,
    cyclic_orbital_distance,
    compute_orbit_number,
    cramer_rao_timing_uncertainty
)

logger = logging.getLogger(__name__)

# Priority P1: Enforce verified TLS context anchored to certifi CA bundle
CA_BUNDLE_PATH = certifi.where()
os.environ["SSL_CERT_FILE"] = CA_BUNDLE_PATH
os.environ["REQUESTS_CA_BUNDLE"] = CA_BUNDLE_PATH
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=CA_BUNDLE_PATH)


def safe_http_get(url: str, params: dict = None, headers: dict = None, timeout: int = 45) -> requests.Response:
    """Execute an HTTPS GET with certifi verification; propagate certificate errors."""
    resp = requests.get(url, params=params, headers=headers, timeout=timeout, verify=CA_BUNDLE_PATH)
    resp.raise_for_status()
    return resp


def safe_urlopen(req_or_url, timeout: int = 45):
    """Open a URL with certifi verification; propagate certificate errors."""
    ctx = ssl.create_default_context(cafile=CA_BUNDLE_PATH)
    try:
        return urllib.request.urlopen(req_or_url, timeout=timeout, context=ctx)
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLError):
            raise exc.reason from exc
        raise


# Suppress non-critical library import warnings across multiprocessing workers
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore", category=UserWarning)

# Lock internal BLAS/OpenMP threads to 1 per process to prevent CPU oversubscription on i9-14900HX
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import medfilt, savgol_filter
from scipy.ndimage import median_filter
from astropy.timeseries import BoxLeastSquares
import lightkurve as lk
from astroquery.mast import Observations, Catalogs
import known_signals
import run_identity as ri
from aldebaran_core import preprocess as v93_pre, search as v93_search, multisector as v93_ms
from aldebaran_core import vetting as v93_vet, pixel_gaia as v93_pixel
from lightcurve_helpers import (  # C9: shared copies, see lightcurve_helpers.py
    to_numpy, calc_max_keplerian_duration_hours, compute_keplerian_duration_bounds_hours)

# Accepted Cp policy: ARGON_DECISIONS items 12-14 and 17-20.
# PORT-CP-01: ordinary source; no runtime replay dependency.
VR_DT_GRID = 0.045 / 10.0           # item 12: main-search minimum duration / astropy oversample 10 (days)
VR_ALPHA_CIRC = 0.001               # item 13
VR_FULL_TRANSIT_FRACTION = 0.75     # preregistration D-3
VR_CADENCE_DAYS = 2.0 / 1440.0      # TESS 2-min cadence used by VALIDATION-02
# Item 31.10 (SCI-08): Mode 2 archival passes are conditional on a period fit to the same archival data.
ARCHIVAL_MODE2_LABEL = "Multi-Epoch_Refined (Conditional on Archival Period Search)"
AR_JOURNAL_FILENAME = "all_ranks_journal.jsonl"  # S3.3 all-ranks journal (accepted Cp-AR arm, no D1)


# ---------------------------------------------------------------- item 12: archival timing and refinement
def vr_timing(best_t0, best_p, best_dur, sde, t_curr, archival_times_by_sector):
    """Pivot epoch, interim floor sigma_T0', sigma_P' (D-1) and per-sector sigma_pred (D-2)."""
    baseline = float(np.max(t_curr) - np.min(t_curr))
    n_cyc = max(1.0, baseline / best_p)
    s0 = 0.5 * best_dur / max(float(sde), 5.0)
    sigma_t0 = float(np.sqrt(s0 ** 2 + VR_DT_GRID ** 2 / 12.0 + (0.08 * best_dur) ** 2))
    sigma_p = float(np.sqrt(12.0) * sigma_t0 / n_cyc)
    t0_pivot = float(best_t0 + np.round((float(np.median(t_curr)) - best_t0) / best_p) * best_p)
    pred, cycles = {}, {}
    for sec, ts in archival_times_by_sector:
        n_s = int(np.round((float(np.median(ts)) - t0_pivot) / best_p))
        pred[int(sec)] = float(np.sqrt(sigma_t0 ** 2 + (n_s * sigma_p) ** 2)); cycles[int(sec)] = n_s
    return dict(t0_pivot=t0_pivot, sigma_t0=sigma_t0, sigma_p=sigma_p, n_cycles=n_cyc, sigma_pred=pred, n_s=cycles,
                max_sigma_pred=max(pred.values()), mode1=max(pred.values()) <= 0.25 * best_dur)


def vr_box_stats(t, y, dy, period, t0, dur):
    """Weighted box depth, its error and the BLS likelihood power at one (P, t0, duration)."""
    w = 1.0 / np.asarray(dy, float) ** 2
    tau = np.abs(((np.asarray(t, float) - t0 + 0.5 * period) % period) - 0.5 * period)
    m = tau < 0.5 * dur
    w_in, w_out = w[m].sum(), w[~m].sum()
    if w_in <= 0 or w_out <= 0:
        return np.nan, np.nan, 0.0
    depth = (w[~m] * y[~m]).sum() / w_out - (w[m] * y[m]).sum() / w_in
    err = np.sqrt(1.0 / w_in + 1.0 / w_out)
    return float(depth), float(err), float(0.5 * depth ** 2 * w_in) if depth > 0 else 0.0


def vr_constrained_box_search(t, y, dy, periods, durations, t0_pivot, half_window, step):
    """Box search over P x t0 x duration with t0 restricted to t0_pivot +/- half_window (D-4).

    Same likelihood objective as astropy BoxLeastSquares (0.5 * depth^2 * W_in, dips only). Returns the best
    (period, t0, duration, power) and the evaluated offsets, so tests can confirm none lies outside the window.
    """
    t = np.asarray(t, float); y = np.asarray(y, float); w = 1.0 / np.asarray(dy, float) ** 2
    W, WY = w.sum(), (w * y).sum()
    offsets = np.arange(-half_window, half_window + 0.5 * step, step)
    offsets = offsets[np.abs(offsets) <= half_window + 1e-12]
    best = (np.nan, np.nan, np.nan, -np.inf)
    reach = half_window + 0.5 * float(np.max(durations))
    for P in np.asarray(periods, float):
        d = ((t - t0_pivot + 0.5 * P) % P) - 0.5 * P
        near = np.abs(d) < reach
        if not np.any(near):
            continue
        order = np.argsort(d[near])
        ds = d[near][order]; cw = np.concatenate([[0.0], np.cumsum(w[near][order])])
        cwy = np.concatenate([[0.0], np.cumsum((w[near] * y[near])[order])])
        for dur in np.asarray(durations, float):
            lo = np.searchsorted(ds, offsets - 0.5 * dur, side="right")
            hi = np.searchsorted(ds, offsets + 0.5 * dur, side="left")
            w_in = cw[hi] - cw[lo]; wy_in = cwy[hi] - cwy[lo]
            ok = (w_in > 0) & (W - w_in > 0)
            if not np.any(ok):
                continue
            depth = np.where(ok, (WY - wy_in) / np.where(ok, W - w_in, 1.0) - wy_in / np.where(ok, w_in, 1.0), 0.0)
            power = np.where(ok & (depth > 0), 0.5 * depth ** 2 * w_in, 0.0)
            k = int(np.argmax(power))
            if power[k] > best[3]:
                best = (float(P), float(t0_pivot + offsets[k]), float(dur), float(power[k]))
    return dict(period=best[0], t0=best[1], duration=best[2], power=best[3], offsets=offsets)


def vr_count_full_transits(t, period, t0, dur):
    """Archival transits with >= 75% of expected 2-min cadences inside |phase| < 0.45 T14 (D-3)."""
    t = np.asarray(t, float)
    tau = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    m = np.abs(tau) < 0.45 * dur
    if not np.any(m):
        return 0
    epochs = np.round((t[m] - t0) / period).astype(np.int64)
    expected = 0.9 * dur / VR_CADENCE_DAYS
    _, counts = np.unique(epochs, return_counts=True)
    return int(np.sum(counts >= VR_FULL_TRANSIT_FRACTION * expected))


def vr_period_scan(t, y, dy, periods, durations, t0_pivot, half_window, step):
    """Per-period best of the constrained search (same objective and epoch window as vr_constrained_box_search)."""
    out = []
    for P in np.asarray(periods, float):
        r = vr_constrained_box_search(t, y, dy, [P], durations, t0_pivot, half_window, step)
        out.append((float(P), r['t0'], r['duration'], r['power']))
    return out


def vr_refine_p3(t, y, dy, p_min, p_max, n_trials, durations, t0_pivot, half_window, step, n_max, dur):
    """Item 18 (P3): period grid with half-step drift <= T14/8 at max|n_s|; two stages above 4000 points."""
    W = float(p_max - p_min)
    n_req = int(np.ceil(4.0 * W * n_max / dur)) + 1
    if n_req <= 4000:
        n = int(np.clip(max(4 * n_trials, n_req), 60, 4000))
        r = vr_constrained_box_search(t, y, dy, np.linspace(p_min, p_max, n), durations, t0_pivot, half_window, step)
        # S3.3 (31.4 diagnostic only): actual spacing of the grid that supplied the solution.
        r.update(n_req=n_req, n_grid=n, stages=1, grid_step_d=float(W / (n - 1)), grid_source='SINGLE')
        return r
    coarse = np.linspace(p_min, p_max, 4000); step1 = W / 3999.0
    scan = vr_period_scan(t, y, dy, coarse, durations, t0_pivot, half_window, step)
    power = np.array([s[3] for s in scan]); order = np.argsort(-power); tops = []
    for k in order:
        if all(abs(k - j) > 2 for j in tops):
            tops.append(int(k))
        if len(tops) == 3:
            break
    step2 = dur / (8.0 * max(n_max, 1))
    best = dict(period=scan[order[0]][0], t0=scan[order[0]][1], duration=scan[order[0]][2], power=scan[order[0]][3])
    win_step, win_source = float(step1), 'COARSE'  # S3.3 (31.4 diagnostic only); selection below is unchanged
    n2_total = 0
    for k in tops:
        lo, hi = max(p_min, coarse[k] - 2 * step1), min(p_max, coarse[k] + 2 * step1)
        n2 = int(np.ceil((hi - lo) / step2)) + 1; n2_total += n2
        r = vr_constrained_box_search(t, y, dy, np.linspace(lo, hi, n2), durations, t0_pivot, half_window, step)
        if r['power'] > best['power']:
            best = dict(period=r['period'], t0=r['t0'], duration=r['duration'], power=r['power'])
            win_step, win_source = float((hi - lo) / (n2 - 1)) if n2 > 1 else float('nan'), 'FINE'
    best.update(grid_step_d=win_step, grid_source=win_source)
    best.update(n_req=n_req, n_grid=4000 + n2_total, stages=2, offsets=np.arange(-half_window, half_window + 0.5 * step, step))
    return best


# ---------------------------------------------------------------- item 13: circular-zone Sidak threshold
def vr_z_crit_circ(period, dur, alpha=VR_ALPHA_CIRC):
    n_eff = max(1.0, 1.0 + 0.08 / (0.85 * dur / period))
    p_crit = 1.0 - (1.0 - alpha) ** (1.0 / n_eff)
    return float(stats.norm.isf(p_crit)), float(n_eff)


# ---------------------------------------------------------------- item 14: TPF local noise and hierarchy
def vr_tpf_maps(t, flux, period, t0, dur):
    """Per-transit baseline-subtracted difference image dI, MAD-based sigma_pix and z (frozen windows)."""
    t = np.asarray(t, float); f = np.asarray(flux, float)
    tau = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    epoch = np.round((t - t0) / period).astype(np.int64)
    in_m = np.abs(tau) < 0.45 * dur
    sh_m = (np.abs(tau) > 0.75 * dur) & (np.abs(tau) < 2.5 * dur)
    r_in, r_out = [], []
    for e in np.unique(epoch[in_m | sh_m]):
        sel_sh = sh_m & (epoch == e); sel_in = in_m & (epoch == e)
        if not np.any(sel_sh):
            continue
        base = np.nanmedian(f[sel_sh], axis=0)
        r_out.append(f[sel_sh] - base)
        if np.any(sel_in):
            r_in.append(f[sel_in] - base)
    if not r_in or not r_out:
        return None
    r_in = np.concatenate(r_in); r_out = np.concatenate(r_out)
    n_in = np.sum(np.isfinite(r_in), axis=0); n_out = np.sum(np.isfinite(r_out), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d_i = np.nanmean(r_out, axis=0) - np.nanmean(r_in, axis=0)
        mad_in = 1.4826 * np.nanmedian(np.abs(r_in - np.nanmedian(r_in, axis=0)), axis=0)
        mad_out = 1.4826 * np.nanmedian(np.abs(r_out - np.nanmedian(r_out, axis=0)), axis=0)
        sig = np.sqrt(mad_in ** 2 / n_in + mad_out ** 2 / n_out)
        z = d_i / sig
    bad = ~np.isfinite(z) | (sig <= 0)
    d_i = np.where(np.isfinite(d_i), d_i, 0.0); z = np.where(bad, 0.0, z); sig = np.where(bad, np.inf, sig)
    return dict(dI=d_i, sigma=sig, z=z, n_in=int(np.max(n_in)), n_out=int(np.max(n_out)), valid_mask=~bad)


def vr_tpf_decide(d_i, sig, z, aperture):
    """Item 14 order: off-target test first, then weak localization, then dipole. Returns (outcome, reason, info).

    Always computes the full metric vector (no early return before recording off-target/weak/dipole metrics).
    Degenerate apertures (zero finite valid pixels) return explicit NOT_EVALUATED instead of PASS.
    """
    d_i = np.asarray(d_i, float)
    sig = np.asarray(sig, float)
    z = np.asarray(z, float)
    ap = np.asarray(aperture, bool); off = ~ap
    nr, nc = ap.shape
    valid_ap = ap & np.isfinite(d_i) & np.isfinite(sig) & (sig > 0) & np.isfinite(z)
    n_finite_in_ap = int(np.sum(valid_ap))
    if n_finite_in_ap == 0:
        info = dict(
            in_max_pixel=None, dI_in_max=None, z_in_star=None, z_in_min=None,
            dipole_ratio_min=None, n_finite_in_ap=0, off_peak_pixel=None,
            z_off_peak=None, z_diff_peak=None, off_peak_is_border=None,
            vr_tpf_status='NOT_EVALUATED',
        )
        return "NOT_EVALUATED", "TPF_DEGENERATE_APERTURE", info

    in_flat = np.where(valid_ap, d_i, -np.inf)
    i_max = np.unravel_index(int(np.argmax(in_flat)), ap.shape)
    def zdiff(ix):
        return float((d_i[ix] - d_i[i_max]) / np.sqrt(sig[ix] ** 2 + sig[i_max] ** 2))

    d_in_max = float(d_i[i_max])
    z_in_star = float(np.max(np.where(valid_ap, z, -np.inf)))
    z_in_min = float(np.min(np.where(valid_ap, z, np.inf)))
    d_in_min = float(np.min(np.where(valid_ap, d_i, np.inf)))
    dipole_ratio_min = float(d_in_min / d_in_max) if d_in_max > 0 else None

    info = dict(
        in_max_pixel=[int(i_max[1]), int(i_max[0])],
        dI_in_max=d_in_max,
        z_in_star=z_in_star,
        z_in_min=z_in_min,
        dipole_ratio_min=dipole_ratio_min,
        n_finite_in_ap=n_finite_in_ap,
        off_peak_pixel=None,
        z_off_peak=None,
        z_diff_peak=None,
        off_peak_is_border=None,
        vr_tpf_status='OK',
    )

    valid_off = off & np.isfinite(d_i) & np.isfinite(sig) & (sig > 0) & np.isfinite(z)
    off_decision = None
    if np.any(valid_off):
        off_flat = np.where(valid_off, d_i, -np.inf)
        ip = np.unravel_index(int(np.argmax(off_flat)), ap.shape)
        zd = zdiff(ip)
        is_border = not (1 <= ip[0] <= nr - 2 and 1 <= ip[1] <= nc - 2)
        info.update(off_peak_pixel=[int(ip[1]), int(ip[0])], z_off_peak=float(z[ip]),
                    z_diff_peak=zd, off_peak_is_border=bool(is_border))
        if z[ip] >= 5.0 and zd >= 3.0:
            if not is_border:
                off_decision = ("REJECT", f"Off-target source! Pixel (col={ip[1]}, row={ip[0]}) z={z[ip]:.1f}, z_diff={zd:.1f} -> BEB")
            else:
                off_decision = ("REVIEW", f"REVIEW_TPF_EDGE_OR_MARGINAL: border pixel (col={ip[1]}, row={ip[0]}) z={z[ip]:.1f}, z_diff={zd:.1f}")
        else:
            for ix in zip(*np.nonzero(valid_off & (z >= 3.5))):
                zd_x = zdiff(ix)
                if zd_x >= 2.0:
                    off_decision = ("REVIEW", f"REVIEW_TPF_EDGE_OR_MARGINAL: pixel (col={ix[1]}, row={ix[0]}) z={z[ix]:.1f}, z_diff={zd_x:.1f}")
                    break

    if off_decision is not None:
        return off_decision[0], off_decision[1], info
    if z_in_star < 3.0:
        return "PASS", "OK_WEAK_LOCALIZATION", info
    dip = valid_ap & (d_i < -0.25 * d_in_max) & (z <= -4.0)
    if np.any(dip):
        ix = tuple(int(v[0]) for v in np.nonzero(dip))
        return "REVIEW", f"REVIEW_TPF_DIPOLE_JITTER: pixel (col={ix[1]}, row={ix[0]}) z={z[ix]:.1f}", info
    return "PASS", "OK", info


PIPELINE_VERSION = "0.9.3-dev"  # AUD-13: was "v9.0"; version scheme 0.x (owner 2026-11-23), stage-independent; written to candidate records and the run header
CANDIDATE_SCHEMA_VERSION = "v1.1"

CANDIDATE_COLUMNS = [
    "schema_version",
    "pipeline_version",
    "run_id",
    "tic_id",
    "sector",
    "is_toi_host",
    "known_toi_context",
    "candidate_type",
    "ephemeris_source",
    "ephemeris_status",
    "ephemeris_fallback_reason",
    "time_system",
    "time_standard",
    "epoch_offset_btjd",
    "period_units",
    "duration_units",
    "depth_units",
    "transit_measurement_source",
    "timing_uncertainty_source",
    "period_days",
    "t0_btjd",
    "discovery_period_days",
    "discovery_t0_btjd",
    "refined_period_days",
    "refined_t0_btjd",
    "duration_hours",
    "min_kepler_dur_hours",
    "max_kepler_dur_hours",
    "n_transits",
    "depth_ppm",
    "crowdsap",
    "sde",
    "r_planet_earth",
    "r_star_sun",
    "m_star_sun",
    "teff_k",
    "gaia_ruwe",
    "odd_even_sigma",
    "centroid_shift_arcsec",
    "archival_sectors",
    "n_archival_sectors",
    "archival_sectors_requested",
    "archival_sectors_attempted",
    "archival_sectors_used",
    "archival_products_requested",
    "archival_products_attempted",
    "archival_products_used",
    "archival_products_failed",
    "archival_snr_sigma",
    "archival_trials",
    "archival_snr_crit",
    # Heuristic multi-sector SDE proxy (SCI-07): discovery SDE * sqrt(1 + 0.5 * n_archival_sectors),
    # not a recomputed multi-sector BLS SDE.
    "est_multi_sde_proxy",
    "multi_sde",
    "cramer_rao_sigma_p_sec",
    "cramer_rao_sigma_t0_sec",
    "covariance_p_t0",
    "plot_path",
    "exofop_url"
]


def _get_stable_product_id(row, sec_num: int, idx: int) -> str:
    """Extract a stable product ID from search result row if available, otherwise explicit fallback."""
    for attr in ("obsid", "productFilename", "obs_id", "target_name"):
        try:
            val = getattr(row, attr, None)
            if val is not None and str(val).strip():
                return str(val).strip()
        except Exception:
            pass
    try:
        table_row = getattr(row, "table", row)
        for key in ("obsid", "productFilename", "obs_id", "target_name"):
            if hasattr(table_row, "colnames") and key in table_row.colnames:
                val = table_row[key]
                if val is not None and str(val).strip():
                    return str(val).strip()
    except Exception:
        pass
    try:
        if hasattr(row, "__getitem__"):
            for key in ("obsid", "productFilename", "obs_id", "target_name"):
                if key in row:
                    val = row[key]
                    if val is not None and str(val).strip():
                        return str(val).strip()
    except Exception:
        pass
    return f"UNAVAILABLE_attempt_{idx}_sec_{int(sec_num):04d}"


def _serialize_metadata_list(items) -> str:
    """Serializes a list or dict of provenance items into an unambiguous JSON string."""
    if items is None:
        return "[]"
    if isinstance(items, str):
        return items
    return json.dumps(items)


AUTO_PURGE_CACHE = True       # Automatically deletes raw FITS files of non-candidates to keep cache at ~0 MB

# Lightkurve does NOT read a LIGHTKURVE_CACHE_DIR env var by itself; apply it explicitly so HPC jobs
# keep all FITS downloads on node-local scratch (re-executed in every spawned/forked worker on import).
if os.environ.get("LIGHTKURVE_CACHE_DIR"):
    os.makedirs(os.environ["LIGHTKURVE_CACHE_DIR"], exist_ok=True)
    lk.conf.cache_dir = os.environ["LIGHTKURVE_CACHE_DIR"]

# Newest released sectors (108 down to 80; Sectors 99-106 completed in Run 1)
PREFERRED_SECTORS = [
    108, 107, 98, 97, 96, 95, 94, 93,
    92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80,
    106, 105, 104, 103, 102, 101, 100, 99
]

# Multi-Node PBS Array Coordinator (v8.0 Zero-Lock Sharding) + Explicit Pilot/Run Overrides (P1-01)
def _parse_int_csv_env(name: str) -> list:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    out = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out


def load_excluded_pilot_sectors(exclusion_path: Optional[str] = None) -> frozenset:
    """R2-08 / R3-09 / R4-01: Read and strictly validate pilot_sector_exclusions.json.

    Fails closed (FileNotFoundError if missing, ValueError if schema-invalid) when an explicit
    path or ALDEBARAN_EXCLUSION_LEDGER is set.
    """
    explicit_env = os.environ.get("ALDEBARAN_EXCLUSION_LEDGER", "").strip()
    path = exclusion_path if exclusion_path is not None else explicit_env
    if not path:
        return frozenset()
    from aldebaran_core.pilot_exclusions import parse_pilot_exclusion_ledger
    return parse_pilot_exclusion_ledger(path)["sectors"]


PROTECTED_SECTORS = frozenset(_parse_int_csv_env("ALDEBARAN_PROTECTED_SECTORS")) | load_excluded_pilot_sectors()
_EXPLICIT_SECTORS = _parse_int_csv_env("ALDEBARAN_SECTOR") or _parse_int_csv_env("ALDEBARAN_PREFERRED_SECTORS")
ARRAY_IDX = int(os.environ.get("PBS_ARRAY_INDEX", "0"))
if _EXPLICIT_SECTORS:
    PREFERRED_SECTORS = list(_EXPLICIT_SECTORS)
    OUTPUT_DIR = os.environ.get("ALDEBARAN_OUTPUT_DIR") or os.path.join("tess_results", f"sector_{PREFERRED_SECTORS[0]}")
    DEFAULT_WORKERS = 8
    DEFAULT_TARGETS = 15000
elif ARRAY_IDX > 0:
    target_sec = PREFERRED_SECTORS[(ARRAY_IDX - 1) % len(PREFERRED_SECTORS)]
    PREFERRED_SECTORS = [target_sec]
    OUTPUT_DIR = os.environ.get("ALDEBARAN_OUTPUT_DIR") or os.path.join("tess_results", f"sector_{target_sec}")
    DEFAULT_WORKERS = 8
    DEFAULT_TARGETS = 15000
else:
    OUTPUT_DIR = os.environ.get("ALDEBARAN_OUTPUT_DIR") or "tess_results"
    DEFAULT_WORKERS = 16
    DEFAULT_TARGETS = 1000

MAX_TARGETS = int(os.environ.get("ALDEBARAN_MAX_TARGETS", DEFAULT_TARGETS))
MAX_WORKERS = int(os.environ.get("ALDEBARAN_WORKERS", DEFAULT_WORKERS))
MAX_PEAKS_PER_STAR = 3    # Inspect top 3 distinct BLS peaks per star before rejecting
PRIORITY_TICS = []        # Add specific TIC IDs here to force-test them first

os.makedirs(OUTPUT_DIR, exist_ok=True)
HISTORY_FILE = os.path.join(OUTPUT_DIR, "scanned_tics.txt")
CATALOG_CACHE_FILE = os.path.join("tess_results", "known_catalog_cache.txt")
TOI_EPHEMERIS_CACHE_FILE = os.path.join("tess_results", "toi_ephemerides_cache.json")
KNOWN_SIGNALS_REGISTRY_CACHE_FILE = os.path.join("tess_results", "known_signals_registry.json")
STELLAR_GAIA_CACHE_FILE = os.environ.get("ALDEBARAN_STELLAR_GAIA_CACHE", "")
_STELLAR_GAIA_CACHE_MEM = {"path": None, "mtime_ns": None, "data": {}}
SEARCH_TOI_COMPANIONS = os.environ.get("ALDEBARAN_SEARCH_TOI_COMPANIONS", "1").lower() not in ("0", "false", "no")
GLOBAL_TOI_EPHEMERIDES = {}
GLOBAL_KNOWN_SIGNALS_REGISTRY = None
REPORT_FILE = os.path.join(OUTPUT_DIR, "candidates_report.csv")
LOG_FILE = os.path.join(OUTPUT_DIR, "pipeline_run.log")
EVENTS_LOG_FILE = os.path.join(OUTPUT_DIR, "pipeline_events.log")
CURRENT_RUN_ID = os.environ.get("ALDEBARAN_RUN_ID", "default_run")
ARCHIVAL_DIAGNOSTICS_FILE = os.path.join(OUTPUT_DIR, "archival_vetting_diagnostics.jsonl")
KNOWN_SIGNAL_CACHE_STATUS = {
    "registry_cache_failures": 0,
    "toi_cache_failures": 0,
    "catalog_cache_failures": 0,
    "last_error": None,
    "state": "OK",
}


def reset_known_signal_cache_status() -> None:
    """Reset the counted known-signal cache failure state."""
    KNOWN_SIGNAL_CACHE_STATUS["registry_cache_failures"] = 0
    KNOWN_SIGNAL_CACHE_STATUS["toi_cache_failures"] = 0
    KNOWN_SIGNAL_CACHE_STATUS["catalog_cache_failures"] = 0
    KNOWN_SIGNAL_CACHE_STATUS["last_error"] = None
    KNOWN_SIGNAL_CACHE_STATUS["state"] = "OK"


def record_known_signal_cache_failure(cache_kind: str, exc: Exception, path: str = "") -> None:
    """C1b: record unreadable known-signal/TOI/catalog caches as an explicit counted state."""
    key = f"{cache_kind}_cache_failures"
    if key in KNOWN_SIGNAL_CACHE_STATUS:
        KNOWN_SIGNAL_CACHE_STATUS[key] += 1
    KNOWN_SIGNAL_CACHE_STATUS["state"] = "NOT_EVALUATED"
    KNOWN_SIGNAL_CACHE_STATUS["last_error"] = f"{cache_kind} ({path}): {type(exc).__name__}: {exc}"
    record_suppressed_failure(f"known_signal_cache.{cache_kind}", exc)
    logger.warning("Known-signal %s cache unreadable at %s: %s", cache_kind, path, exc)


def compute_known_transit_mask(times: np.ndarray, known_transits: Optional[list]) -> np.ndarray:
    """SCI-09: compute boolean mask (|phase| <= 1.0 * duration) for known transit ephemerides on `times`."""
    t_arr = np.asarray(times, dtype=float)
    mask = np.zeros(len(t_arr), dtype=bool)
    if not known_transits or len(t_arr) == 0:
        return mask
    for kp in known_transits:
        try:
            pk = float(kp["period"])
            t0k = float(kp["t0"])
            durk = float(kp["duration"])
        except Exception:
            continue
        if not (np.isfinite(pk) and pk > 0 and np.isfinite(t0k) and np.isfinite(durk) and durk > 0):
            continue
        phk = ((t_arr - t0k + 0.5 * pk) % pk) - 0.5 * pk
        mask |= (np.abs(phk) <= (1.0 * durk))
    return mask


def is_commensurate_period(p1: float, p2: float, tol: float = 0.02, max_k: Optional[int] = None) -> bool:
    """ARGON_DECISIONS item 28.3: return True if p1 and p2 are commensurate (k:1 or 1:k for any integer k >= 1)."""
    if not (np.isfinite(p1) and np.isfinite(p2) and p1 > 0 and p2 > 0):
        return True
    ratio = max(float(p1), float(p2)) / min(float(p1), float(p2))
    k = int(round(ratio))
    if k >= 1 and (max_k is None or k <= max_k) and abs(ratio - k) / k <= tol:
        return True
    return False


def _mask_non_commensurate_companions(t_eval, f_eval, best_p, vetting_diagnostics, current_peak):
    """ARGON_DECISIONS item 28.3 (SCI-79): mask confirmed non-commensurate CANDIDATE transits before secondary scan."""
    keep = np.ones(len(t_eval), dtype=bool)
    masked_ranks = []
    for stronger in vetting_diagnostics:
        if stronger is current_peak or stronger.get('disposition') != 'CANDIDATE':
            continue
        p_other = stronger.get('period_days')
        t0_other = stronger.get('t0_btjd')
        dur_other = stronger.get('duration_days')
        if p_other is None or t0_other is None or dur_other is None:
            continue
        if is_commensurate_period(best_p, p_other):
            continue
        ph_other = ((t_eval - float(t0_other) + 0.5 * float(p_other)) % float(p_other)) - 0.5 * float(p_other)
        keep &= (np.abs(ph_other) > (0.6 * float(dur_other)))
        masked_ranks.append(int(stronger.get('peak_rank', 0)))
    if masked_ranks and np.any(~keep) and np.sum(keep) >= 50:
        return t_eval[keep], f_eval[keep]
    return t_eval, f_eval


def configure_environment(
    output_dir: str = None,
    toi_ephemerides: dict = None,
    log_file: str = None,
    run_id: str = None,
    known_signals_registry = None,
    catalog_cache_file: str = None,
    toi_ephemeris_cache_file: str = None,
    known_signals_registry_cache_file: str = None,
    stellar_gaia_cache_file: str = None,
):
    """
    Explicitly configure pipeline paths and global catalog context.
    Ensures that worker processes (under both fork and spawn) have consistent
    output directories, log file locations, in-memory TOI ephemeris tables,
    known signals registry context, cache file locations, and run identifiers for isolated artifact generation.
    """
    global OUTPUT_DIR, LOG_FILE, EVENTS_LOG_FILE, REPORT_FILE, HISTORY_FILE, GLOBAL_TOI_EPHEMERIDES, CURRENT_RUN_ID, ARCHIVAL_DIAGNOSTICS_FILE, GLOBAL_KNOWN_SIGNALS_REGISTRY
    global CATALOG_CACHE_FILE, TOI_EPHEMERIS_CACHE_FILE, KNOWN_SIGNALS_REGISTRY_CACHE_FILE, STELLAR_GAIA_CACHE_FILE
    if run_id is not None:
        CURRENT_RUN_ID = run_id
    if output_dir is not None:
        OUTPUT_DIR = output_dir
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        LOG_FILE = os.path.join(OUTPUT_DIR, "pipeline_run.log") if log_file is None else log_file
        EVENTS_LOG_FILE = os.path.join(OUTPUT_DIR, "pipeline_events.log")
        REPORT_FILE = os.path.join(OUTPUT_DIR, "candidates_report.csv")
        HISTORY_FILE = os.path.join(OUTPUT_DIR, "scanned_tics.txt")
        ARCHIVAL_DIAGNOSTICS_FILE = os.path.join(OUTPUT_DIR, "archival_vetting_diagnostics.jsonl")
    elif log_file is not None:
        LOG_FILE = log_file
    if toi_ephemerides is not None:
        GLOBAL_TOI_EPHEMERIDES = dict(toi_ephemerides)
    if known_signals_registry is not None:
        GLOBAL_KNOWN_SIGNALS_REGISTRY = known_signals_registry
    if catalog_cache_file is not None:
        CATALOG_CACHE_FILE = catalog_cache_file
    if toi_ephemeris_cache_file is not None:
        TOI_EPHEMERIS_CACHE_FILE = toi_ephemeris_cache_file
    if known_signals_registry_cache_file is not None:
        KNOWN_SIGNALS_REGISTRY_CACHE_FILE = known_signals_registry_cache_file
    if stellar_gaia_cache_file is not None:
        STELLAR_GAIA_CACHE_FILE = stellar_gaia_cache_file
    if any(x is not None for x in (toi_ephemerides, known_signals_registry, catalog_cache_file, toi_ephemeris_cache_file, known_signals_registry_cache_file)):
        reset_known_signal_cache_status()


RUN_CONFIG_NAMES = ("OUTPUT_DIR", "LOG_FILE", "EVENTS_LOG_FILE", "REPORT_FILE", "HISTORY_FILE", "ARCHIVAL_DIAGNOSTICS_FILE",
                    "CURRENT_RUN_ID", "GLOBAL_TOI_EPHEMERIDES", "GLOBAL_KNOWN_SIGNALS_REGISTRY", "CATALOG_CACHE_FILE",
                    "TOI_EPHEMERIS_CACHE_FILE", "KNOWN_SIGNALS_REGISTRY_CACHE_FILE", "STELLAR_GAIA_CACHE_FILE",
                    "PROTECTED_SECTORS",
                    "RC2_SWITCHES", "RC2_RECORD_ALL_GATES",
                    "V93_GAIA_CACHE_PATH", "V93_GAIA_CACHE_SHA256",
                    "V93_SINGLE_SDE_THRESHOLD", "V93_MULTISECTOR_SDE_THRESHOLD",
                    "V93_JOINT_MAX_SECTORS", "V93_JOINT_MAX_SPAN_DAYS", "V93_SEARCH_WINDOW_DAYS")


def run_config() -> dict:
    """C10: the run configuration this process holds (set by configure_environment and the catalog load), with the
    known-signal cache status, as one explicit object for the worker initializer."""
    config = {name: globals()[name] for name in RUN_CONFIG_NAMES}
    config["KNOWN_SIGNAL_CACHE_STATUS"] = dict(KNOWN_SIGNAL_CACHE_STATUS)
    return config


def apply_run_config(config: dict) -> None:
    """C10 worker initializer: workers get the parent's run configuration under fork, spawn and forkserver alike,
    instead of relying on inherited module state."""
    config = dict(config)
    status = config.pop("KNOWN_SIGNAL_CACHE_STATUS")
    if set(config) != set(RUN_CONFIG_NAMES):
        raise ValueError(f"Run configuration names differ: {sorted(set(config) ^ set(RUN_CONFIG_NAMES))}")
    globals().update(config)
    KNOWN_SIGNAL_CACHE_STATUS.update(status)


class AnalysisResult(tuple):
    """
    4-element tuple (tic_id, status_code, message, cand_data) preserving strict
    backwards-compatibility for unpacking, while providing result-owned metadata
    for current attempt isolation (run_id, attempt_id, archival_diagnostic, archival_diagnostics,
    extra_candidates for multi-planet systems).
    """
    def __new__(cls, tic_id, status, message, cand_data, run_id=None, attempt_id=None, archival_diagnostics=None,
                degradations=None, extra_candidates=None):
        return super().__new__(cls, (tic_id, status, message, cand_data))

    def __init__(self, tic_id, status, message, cand_data, run_id=None, attempt_id=None, archival_diagnostics=None,
                 degradations=None, extra_candidates=None):
        self.run_id = run_id
        self.attempt_id = attempt_id
        self.archival_diagnostics = list(archival_diagnostics or [])
        self.archival_diagnostic = self.archival_diagnostics[-1] if self.archival_diagnostics else None
        self.degradations = list(degradations or [])  # AUD-12, empty on a nominal run
        self.extra_candidates = list(extra_candidates or [])

    @property
    def all_candidates(self) -> list:
        """All independent passing candidate dicts for this host (primary + multi-planet extras)."""
        return ([self[3]] + list(self.extra_candidates)) if self[3] is not None else list(self.extra_candidates)

    def __reduce__(self):
        return (AnalysisResult, (self[0], self[1], self[2], self[3], self.run_id, self.attempt_id,
                                 self.archival_diagnostics, self.degradations, self.extra_candidates))


def record_archival_diagnostic(target_diag: dict):
    """
    Persists bounded JSON-safe archival vetting diagnostics for an inspected target/peak.
    Ensures that run_id, attempt_id, timestamp, product IDs, failure stages, and fallback
    reasons survive all exits, including archival rejections and post-preparation evaluation failures.
    On failure to persist, raises RuntimeError to avoid silently dropping evidence.
    """
    global ARCHIVAL_DIAGNOSTICS_FILE
    if not ARCHIVAL_DIAGNOSTICS_FILE:
        ARCHIVAL_DIAGNOSTICS_FILE = os.path.join(OUTPUT_DIR, "archival_vetting_diagnostics.jsonl")
    diag_dir = os.path.dirname(os.path.abspath(ARCHIVAL_DIAGNOSTICS_FILE))
    os.makedirs(diag_dir, exist_ok=True)
    diag_copy = dict(target_diag)
    if "run_id" not in diag_copy or not diag_copy["run_id"]:
        diag_copy["run_id"] = CURRENT_RUN_ID
    if "attempt_id" not in diag_copy or not diag_copy["attempt_id"]:
        diag_copy["attempt_id"] = "unknown_attempt"
    if "timestamp" not in diag_copy or not diag_copy["timestamp"]:
        from datetime import datetime, timezone
        diag_copy["timestamp"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(diag_copy) + "\n"
    try:
        _locked_append_text(ARCHIVAL_DIAGNOSTICS_FILE, line)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to persist archival vetting diagnostic to '{ARCHIVAL_DIAGNOSTICS_FILE}': {exc}"
        ) from exc


def get_latest_archival_diagnostic(
    tic_id: str,
    sector: int = None,
    output_dir: str = None,
    run_id: str = None,
    attempt_id: str = None
) -> dict | None:
    """
    Retrieves the most recent archival vetting diagnostic record matching tic_id,
    and optionally sector, run_id, and attempt_id.
    Searches archival_vetting_diagnostics.jsonl in output_dir (or configured OUTPUT_DIR).
    Returns dict or None.
    """
    base_dir = output_dir if output_dir is not None else OUTPUT_DIR
    diag_file = os.path.join(base_dir, "archival_vetting_diagnostics.jsonl")
    if not os.path.exists(diag_file) or os.path.getsize(diag_file) == 0:
        return None
    tid_str = str(tic_id).lstrip("0")
    matching = []
    try:
        with open(diag_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if str(rec.get("tic_id", "")).lstrip("0") != tid_str:
                        continue
                    if sector is not None and int(rec.get("sector", -1)) != int(sector):
                        continue
                    if run_id is not None and str(rec.get("run_id", "")) != str(run_id):
                        continue
                    if attempt_id is not None and str(rec.get("attempt_id", "")) != str(attempt_id):
                        continue
                    matching.append(rec)
                except Exception as exc:
                    record_suppressed_failure("get_latest_archival_diagnostic:line", exc)  # C1d
                    continue
    except Exception as exc:
        record_suppressed_failure("get_latest_archival_diagnostic:file", exc)  # C1d
        return None
    return matching[-1] if matching else None


def load_archival_diagnostics(output_dir: str = None) -> list:
    """Reads all diagnostic records from archival_vetting_diagnostics.jsonl."""
    base_dir = output_dir if output_dir is not None else OUTPUT_DIR
    diag_file = os.path.join(base_dir, "archival_vetting_diagnostics.jsonl")
    if not os.path.exists(diag_file) or os.path.getsize(diag_file) == 0:
        return []
    records = []
    try:
        with open(diag_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception as exc:
                    record_suppressed_failure("load_archival_diagnostics:line", exc)  # C1d
                    continue
    except Exception as exc:
        record_suppressed_failure("load_archival_diagnostics:file", exc)  # C1d
        return []
    return records


SUPPRESSED_FAILURES_FILENAME = "suppressed_failures.jsonl"
SUPPRESSED_FAILURE_COUNTS = {}


def _acquire_file_lock(lock_fh):
    """Acquire an advisory exclusive OS file lock on lock_fh (POSIX fcntl or Windows msvcrt)."""
    try:
        import fcntl
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return "fcntl"
    except ImportError:
        import msvcrt
        lock_fh.seek(0)
        for _ in range(2000):
            try:
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                return "msvcrt"
            except OSError:
                time.sleep(0.005)
        msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
        return "msvcrt"


def _release_file_lock(lock_fh, backend):
    try:
        if backend == "fcntl":
            import fcntl
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        elif backend == "msvcrt":
            import msvcrt
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def _locked_append_text(path: str, text: str) -> None:
    """Append text to a shared JSONL/text sink under an exclusive inter-process file lock."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    lock_path = path + ".lock"
    with open(lock_path, "a+b") as lock_fh:
        backend = _acquire_file_lock(lock_fh)
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
        finally:
            _release_file_lock(lock_fh, backend)


def _locked_append_csv_rows(csv_path: str, rows: list) -> None:
    """Append dict rows to a shared CSV sink under an exclusive inter-process file lock, aligning to existing header."""
    if not rows:
        return
    import csv as _csv
    parent = os.path.dirname(os.path.abspath(csv_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    lock_path = csv_path + ".lock"
    with open(lock_path, "a+b") as lock_fh:
        backend = _acquire_file_lock(lock_fh)
        try:
            need_header = (not os.path.exists(csv_path)) or (os.path.getsize(csv_path) == 0)
            df_rows = pd.DataFrame(rows)
            if not need_header:
                with open(csv_path, "r", encoding="utf-8", newline="") as existing_fh:
                    existing_cols = next(_csv.reader(existing_fh), None)
                if existing_cols:
                    df_rows = df_rows.reindex(columns=existing_cols)
            df_rows.to_csv(csv_path, mode="a", header=need_header, index=False)
        finally:
            _release_file_lock(lock_fh, backend)


def record_suppressed_failure(site: str, exc: BaseException = None) -> None:
    """Count a failure that a non-decision handler keeps from stopping the run (C1d, OPS-12).

    The count is kept in this process and appended to OUTPUT_DIR/suppressed_failures.jsonl, so failures in worker
    processes reach the run summary. If that file cannot be written either, the failure goes to stderr. This function
    never raises: the handlers it serves are observability paths, and no detector decision depends on them.
    """
    SUPPRESSED_FAILURE_COUNTS[site] = SUPPRESSED_FAILURE_COUNTS.get(site, 0) + 1
    detail = f"{type(exc).__name__}: {exc}"[:150] if exc is not None else ""
    try:
        _locked_append_text(
            os.path.join(OUTPUT_DIR, SUPPRESSED_FAILURES_FILENAME),
            json.dumps({"run_id": str(CURRENT_RUN_ID), "site": str(site), "error": detail,
                        "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n",
        )
    except Exception as write_exc:
        try:
            import sys
            sys.stderr.write(f"[aldebaran] suppressed failure at {site} ({detail}); "
                             f"also not recorded: {type(write_exc).__name__}\n")
        except Exception:
            pass


def count_suppressed_failures(output_dir: str = None, run_id: str = None) -> dict:
    """Counts of recorded suppressed failures by site for one run (C1d). An unreadable file is itself counted."""
    path = os.path.join(output_dir if output_dir is not None else OUTPUT_DIR, SUPPRESSED_FAILURES_FILENAME)
    counts = {}
    if not os.path.exists(path):
        return counts
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    counts["unreadable_record"] = counts.get("unreadable_record", 0) + 1
                    continue
                if run_id is not None and str(rec.get("run_id")) != str(run_id):
                    continue
                site = str(rec.get("site"))
                counts[site] = counts.get(site, 0) + 1
    except Exception as exc:
        counts[f"unreadable_file: {type(exc).__name__}"] = 1
    return counts


def write_log(message: str, print_to_console: bool = True):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if print_to_console:
        print(message, flush=True)
    try:
        log_dir = os.path.dirname(os.path.abspath(LOG_FILE))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")
    except Exception as exc:
        record_suppressed_failure("write_log", exc)  # OPS-12


def write_event(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        event_dir = os.path.dirname(os.path.abspath(EVENTS_LOG_FILE))
        if event_dir:
            os.makedirs(event_dir, exist_ok=True)
        with open(EVENTS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {message}\n")
    except Exception as exc:
        record_suppressed_failure("write_event", exc)  # OPS-12


def fetch_csv_with_headers(url: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        resp = safe_http_get(url, headers=headers, timeout=45)
        return pd.read_csv(io.StringIO(resp.text), comment="#", on_bad_lines="skip")
    except requests.exceptions.SSLError:
        raise
    except Exception:
        req = urllib.request.Request(url, headers=headers)
        with safe_urlopen(req, timeout=45) as response:
            raw_text = response.read().decode("utf-8", errors="replace")
            return pd.read_csv(io.StringIO(raw_text), comment="#", on_bad_lines="skip")


def _extract_source_input(fix_entry: Any, catalog_name: str, default_url: str):
    """
    Extracts DataFrame, raw payload sha256, payload_hash_kind, raw_source_path_or_url, and original_retrieval_utc.
    Accurately distinguishes raw file bytes vs in-memory string vs dataframe serialization.
    """
    df = None
    raw_sha = None
    hash_kind = "dataframe_serialization"
    source_path_or_url = default_url
    orig_utc = None

    repo_root = os.path.dirname(os.path.abspath(__file__))
    manifest_info = {}
    manifest_paths = [
        os.path.join(repo_root, "24702696_20261016_025524", "audit", "catalog_audit", "source_manifest.json"),
        os.path.join(os.path.dirname(str(fix_entry)), "source_manifest.json") if isinstance(fix_entry, str) else "",
        "24702696_20261016_025524/audit/catalog_audit/source_manifest.json",
    ]
    for mp in manifest_paths:
        if mp and os.path.isfile(mp):
            try:
                with open(mp, "r", encoding="utf-8") as f:
                    mf = json.load(f)
                    if catalog_name in mf:
                        manifest_info = mf[catalog_name]
                        break
            except Exception as exc:
                record_suppressed_failure("_extract_source_input:fixture_manifest", exc)  # C1d

    if isinstance(fix_entry, pd.DataFrame):
        df = fix_entry
        raw_sha = known_signals.compute_payload_sha256(fix_entry)
        hash_kind = "dataframe_serialization"
        source_path_or_url = "in_memory_dataframe"
        orig_utc = None
    elif isinstance(fix_entry, bytes):
        raw_sha = hashlib.sha256(fix_entry).hexdigest()
        hash_kind = "raw_bytes"
        source_path_or_url = "in_memory_bytes"
        df = pd.read_csv(io.BytesIO(fix_entry), comment="#", on_bad_lines="skip")
    elif isinstance(fix_entry, str):
        file_candidate = fix_entry if os.path.isfile(fix_entry) else os.path.join(repo_root, fix_entry)
        if "\n" not in fix_entry and os.path.isfile(file_candidate):
            with open(file_candidate, "rb") as f:
                b = f.read()
            raw_sha = hashlib.sha256(b).hexdigest()
            hash_kind = "raw_file_bytes"
            source_path_or_url = file_candidate
            df = pd.read_csv(io.BytesIO(b), comment="#", on_bad_lines="skip")
            if manifest_info and manifest_info.get("sha256") == raw_sha:
                orig_utc = manifest_info.get("retrieved_utc")
                if manifest_info.get("url"):
                    source_path_or_url = manifest_info.get("url")
        else:
            b = fix_entry.encode("utf-8")
            raw_sha = hashlib.sha256(b).hexdigest()
            hash_kind = "raw_string_bytes"
            source_path_or_url = "in_memory_string"
            df = pd.read_csv(io.StringIO(fix_entry), comment="#", on_bad_lines="skip")
            if manifest_info and manifest_info.get("sha256") == raw_sha:
                orig_utc = manifest_info.get("retrieved_utc")
                if manifest_info.get("url"):
                    source_path_or_url = manifest_info.get("url")

    return df, raw_sha, hash_kind, source_path_or_url, orig_utc


def load_known_catalogs_and_toi_ephemerides(offline_fixtures: Optional[dict] = None) -> tuple:
    """
    Ingests official TOI catalog ephemerides (P, T0, T_dur, depth, disp), confirmed planet hosts
    (preserving all planets, transit ephemerides, durations, and depths), ExoFOP CTOIs,
    and cataloged EBs from VizieR (Prša et al. 2022).
    
    Populates the canonical versioned KnownSignalsRegistry (available via get_known_signals_registry()
    and get_known_signal_context_for_tic(tic_id)) while strictly preserving the legacy return tuple.
    
    Returns:
        known_catalog_tics: set of all cataloged TICs (legacy union)
        known_eb_tics: set of confirmed/cataloged Eclipsing Binary stars (Prša et al. 2022)
        toi_ephemerides: dict[str, list[dict]] mapping TIC string to list of known TOI planets
    """
    global GLOBAL_TOI_EPHEMERIDES, GLOBAL_KNOWN_SIGNALS_REGISTRY
    known_catalog_tics = set()
    known_eb_tics = set()
    toi_ephemerides = {}

    registry = None
    if os.path.exists(KNOWN_SIGNALS_REGISTRY_CACHE_FILE):
        try:
            registry = known_signals.KnownSignalsRegistry.load_from_json(
                KNOWN_SIGNALS_REGISTRY_CACHE_FILE, mark_as_cached=True
            )
            GLOBAL_KNOWN_SIGNALS_REGISTRY = registry
            known_catalog_tics.update(registry.export_legacy_catalog_tics())
            known_eb_tics.update(registry.export_legacy_eb_tics())
            toi_ephemerides.update(registry.export_legacy_toi_ephemerides())
            GLOBAL_TOI_EPHEMERIDES = toi_ephemerides
        except Exception as exc:
            record_known_signal_cache_failure("registry", exc, KNOWN_SIGNALS_REGISTRY_CACHE_FILE)
            write_log(f"      [!] Warning: Failed to load known_signals_registry from cache ({exc})")

    if registry is None:
        registry = known_signals.KnownSignalsRegistry()

    if not toi_ephemerides and os.path.exists(TOI_EPHEMERIS_CACHE_FILE):
        try:
            with open(TOI_EPHEMERIS_CACHE_FILE, "r", encoding="utf-8") as f:
                toi_ephemerides = json.load(f)
            GLOBAL_TOI_EPHEMERIDES = toi_ephemerides
        except Exception as exc:
            record_known_signal_cache_failure("toi", exc, TOI_EPHEMERIS_CACHE_FILE)

    if not known_catalog_tics and os.path.exists(CATALOG_CACHE_FILE):
        try:
            with open(CATALOG_CACHE_FILE, "r", encoding="utf-8") as f:
                cached = set(line.strip() for line in f if line.strip())
            known_catalog_tics.update(cached)
        except Exception as exc:
            record_known_signal_cache_failure("catalog", exc, CATALOG_CACHE_FILE)

    fixtures = offline_fixtures or {}
    is_offline = os.environ.get("ALDEBARAN_OFFLINE", "0").lower() in ("1", "true", "yes")
    allow_network = (offline_fixtures is None) and (not is_offline)

    def _apply_source_or_preserve(src_name: str, signals: list, snap, df_len: int, log_desc: str):
        if snap.status == "FAILED":
            if src_name in registry.source_snapshots and registry.source_snapshots[src_name].status in ("SUCCESS", "CACHED"):
                existing = registry.source_snapshots[src_name]
                existing.last_attempt_status = "FAILED"
                existing.last_attempt_utc = snap.retrieval_utc
                existing.last_attempt_error = snap.error_message
                registry.record_failed_attempt(snap, signals)
                cov = registry.get_coverage_status()
                for host in registry.hosts.values():
                    host.coverage_status = cov
                write_log(f"      [!] Warning: Failed to parse {log_desc} table: {snap.error_message}. Preserving existing coherent data.")
                return
            registry.replace_source_signals(src_name, signals, snap)
            write_log(f"      [!] Warning: Failed to parse {log_desc} table: {snap.error_message}.")
        else:
            if src_name in registry.source_snapshots and registry.source_snapshots[src_name].status in ("SUCCESS", "CACHED"):
                existing = registry.source_snapshots[src_name]
                if existing.payload_sha256 == snap.payload_sha256:
                    existing.last_attempt_status = "SUCCESS"
                    existing.last_attempt_utc = snap.retrieval_utc
                    existing.last_attempt_error = None
                    existing.status = "SUCCESS"
                    cov = registry.get_coverage_status()
                    statuses = registry.get_source_statuses()
                    for host in registry.hosts.values():
                        host.source_statuses = dict(statuses)
                        host.coverage_status = cov
                    write_log(f"      -> Loaded {df_len} {log_desc} entries (re-verified coherent selected snapshot {existing.snapshot_id}).")
                    return
            registry.replace_source_signals(src_name, signals, snap)
            write_log(f"      -> Loaded {df_len} {log_desc} entries.")

    # [1/5] NASA TOI
    write_log("[1/5] Fetching official TOI catalog & ephemerides from NASA Exoplanet Archive...")
    df_toi = None
    toi_sha = None
    toi_hash_kind = "dataframe_serialization"
    toi_src_path = "offline_fixture"
    toi_orig_utc = None
    toi_retrieval_utc = datetime.now(timezone.utc).isoformat()
    toi_query = (
        "select tid, toi, pl_tranmid, pl_tranmiderr1, pl_tranmiderr2, pl_orbper, "
        "pl_orbpererr1, pl_orbpererr2, pl_trandurh, pl_trandurherr1, pl_trandurherr2, "
        "pl_trandep, pl_trandeperr1, pl_trandeperr2, tfopwg_disp from toi"
    )
    toi_url_or_src = "offline_fixture" if "nasa_toi" in fixtures else "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=" + urllib.parse.quote(toi_query) + "&format=csv"

    if "nasa_toi" in fixtures:
        raw_fix = fixtures["nasa_toi"]
        try:
            df_toi, toi_sha, toi_hash_kind, toi_src_path, toi_orig_utc = _extract_source_input(raw_fix, "nasa_toi", toi_url_or_src)
        except Exception as exc:
            registry.record_source_attempt("nasa_toi", status="FAILED", error_message=f"Failed to parse fixture: {exc}", provider="NASA Exoplanet Archive", query_or_url=toi_url_or_src)
    elif allow_network:
        try:
            df_toi = fetch_csv_with_headers(toi_url_or_src)
            toi_src_path = toi_url_or_src
        except Exception as e:
            write_log(f"      [!] Warning: Could not load TOI ephemeris table (using cache): {e}")
            registry.record_source_attempt("nasa_toi", status="FAILED", error_message=str(e), provider="NASA Exoplanet Archive", query_or_url=toi_url_or_src)
    else:
        if "nasa_toi" not in registry.source_snapshots:
            registry.record_source_attempt("nasa_toi", status="UNAVAILABLE", error_message="Offline mode and no fixture provided", provider="NASA Exoplanet Archive", query_or_url=toi_url_or_src)

    if df_toi is not None and not df_toi.empty:
        signals_toi, snap_toi = known_signals.ingest_nasa_toi_df(
            df_toi,
            query_or_url=toi_url_or_src,
            retrieval_utc=toi_retrieval_utc,
            raw_payload_sha256=toi_sha,
            payload_hash_kind=toi_hash_kind,
            raw_source_path_or_url=toi_src_path,
            original_retrieval_utc=toi_orig_utc,
        )
        _apply_source_or_preserve("nasa_toi", signals_toi, snap_toi, len(df_toi), "TOI planet")
    elif df_toi is not None and df_toi.empty:
        registry.record_source_attempt("nasa_toi", status="INCOMPLETE", error_message="Empty TOI response/fixture", provider="NASA Exoplanet Archive", query_or_url=toi_url_or_src)

    # [2/5] NASA Confirmed (pscomppars)
    write_log("[2/5] Fetching confirmed exoplanets (pscomppars) from NASA Exoplanet Archive...")
    df_ps = None
    ps_sha = None
    ps_hash_kind = "dataframe_serialization"
    ps_src_path = "offline_fixture"
    ps_orig_utc = None
    ps_retrieval_utc = datetime.now(timezone.utc).isoformat()
    ps_query = (
        "select tic_id, pl_name, hostname, discoverymethod, pl_orbper, pl_orbpererr1, pl_orbpererr2, "
        "pl_tranmid, pl_tranmiderr1, pl_tranmiderr2, pl_trandur, pl_trandurerr1, pl_trandurerr2, "
        "pl_trandep, pl_trandeperr1, pl_trandeperr2 from pscomppars where tic_id is not null"
    )
    ps_url_or_src = "offline_fixture" if "nasa_confirmed" in fixtures else "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=" + urllib.parse.quote(ps_query) + "&format=csv"

    if "nasa_confirmed" in fixtures:
        raw_fix = fixtures["nasa_confirmed"]
        try:
            df_ps, ps_sha, ps_hash_kind, ps_src_path, ps_orig_utc = _extract_source_input(raw_fix, "nasa_confirmed", ps_url_or_src)
        except Exception as exc:
            registry.record_source_attempt("nasa_confirmed", status="FAILED", error_message=f"Failed to parse fixture: {exc}", provider="NASA Exoplanet Archive", query_or_url=ps_url_or_src)
    elif allow_network:
        try:
            df_ps = fetch_csv_with_headers(ps_url_or_src)
            ps_src_path = ps_url_or_src
        except Exception as e:
            write_log(f"      [!] Warning: Could not load confirmed planets table (using cache): {e}")
            registry.record_source_attempt("nasa_confirmed", status="FAILED", error_message=str(e), provider="NASA Exoplanet Archive", query_or_url=ps_url_or_src)
    else:
        if "nasa_confirmed" not in registry.source_snapshots:
            registry.record_source_attempt("nasa_confirmed", status="UNAVAILABLE", error_message="Offline mode and no fixture provided", provider="NASA Exoplanet Archive", query_or_url=ps_url_or_src)

    if df_ps is not None and not df_ps.empty:
        signals_ps, snap_ps = known_signals.ingest_nasa_confirmed_df(
            df_ps,
            query_or_url=ps_url_or_src,
            retrieval_utc=ps_retrieval_utc,
            raw_payload_sha256=ps_sha,
            payload_hash_kind=ps_hash_kind,
            raw_source_path_or_url=ps_src_path,
            original_retrieval_utc=ps_orig_utc,
        )
        _apply_source_or_preserve("nasa_confirmed", signals_ps, snap_ps, len(signals_ps), "confirmed planet")
    elif df_ps is not None and df_ps.empty:
        registry.record_source_attempt("nasa_confirmed", status="INCOMPLETE", error_message="Empty confirmed planets response/fixture", provider="NASA Exoplanet Archive", query_or_url=ps_url_or_src)

    # [3/5] ExoFOP CTOI
    write_log("[3/5] Fetching Community TOI (CTOI) catalog from ExoFOP-TESS...")
    df_ctoi = None
    ctoi_sha = None
    ctoi_hash_kind = "dataframe_serialization"
    ctoi_src_path = "offline_fixture"
    ctoi_orig_utc = None
    ctoi_retrieval_utc = datetime.now(timezone.utc).isoformat()
    ctoi_url_or_src = "offline_fixture" if "exofop_ctoi" in fixtures else "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"

    if "exofop_ctoi" in fixtures:
        raw_fix = fixtures["exofop_ctoi"]
        try:
            df_ctoi, ctoi_sha, ctoi_hash_kind, ctoi_src_path, ctoi_orig_utc = _extract_source_input(raw_fix, "exofop_ctoi", ctoi_url_or_src)
        except Exception as exc:
            registry.record_source_attempt("exofop_ctoi", status="FAILED", error_message=f"Failed to parse fixture: {exc}", provider="ExoFOP-TESS", query_or_url=ctoi_url_or_src)
    elif allow_network:
        try:
            df_ctoi = fetch_csv_with_headers(ctoi_url_or_src)
            ctoi_src_path = ctoi_url_or_src
        except Exception as e:
            write_log(f"      [!] Warning: Could not load ExoFOP CTOI table (using cache): {e}")
            registry.record_source_attempt("exofop_ctoi", status="FAILED", error_message=str(e), provider="ExoFOP-TESS", query_or_url=ctoi_url_or_src)
    else:
        if "exofop_ctoi" not in registry.source_snapshots:
            registry.record_source_attempt("exofop_ctoi", status="UNAVAILABLE", error_message="Offline mode and no fixture provided", provider="ExoFOP-TESS", query_or_url=ctoi_url_or_src)

    if df_ctoi is not None and not df_ctoi.empty:
        signals_ctoi, snap_ctoi = known_signals.ingest_exofop_ctoi_df(
            df_ctoi,
            query_or_url=ctoi_url_or_src,
            retrieval_utc=ctoi_retrieval_utc,
            raw_payload_sha256=ctoi_sha,
            payload_hash_kind=ctoi_hash_kind,
            raw_source_path_or_url=ctoi_src_path,
            original_retrieval_utc=ctoi_orig_utc,
        )
        _apply_source_or_preserve("exofop_ctoi", signals_ctoi, snap_ctoi, len(signals_ctoi), "Community TOI (CTOI)")
    elif df_ctoi is not None and df_ctoi.empty:
        registry.record_source_attempt("exofop_ctoi", status="INCOMPLETE", error_message="Empty CTOI response/fixture", provider="ExoFOP-TESS", query_or_url=ctoi_url_or_src)

    # [4/5] VizieR TESS EB
    write_log("[4/5] Fetching TESS Eclipsing Binary Catalogue (Prša et al. 2022) from VizieR TAP...")
    df_eb = None
    eb_sha = None
    eb_hash_kind = "dataframe_serialization"
    eb_src_path = "offline_fixture"
    eb_orig_utc = None
    eb_retrieval_utc = datetime.now(timezone.utc).isoformat()
    adql_eb = 'SELECT distinct TIC FROM "J/ApJS/258/16/tess-ebs"'
    eb_url_or_src = "offline_fixture" if "vizier_tess_eb" in fixtures else "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY=" + urllib.parse.quote(adql_eb)

    if "vizier_tess_eb" in fixtures:
        raw_fix = fixtures["vizier_tess_eb"]
        try:
            df_eb, eb_sha, eb_hash_kind, eb_src_path, eb_orig_utc = _extract_source_input(raw_fix, "vizier_tess_eb", eb_url_or_src)
        except Exception as exc:
            registry.record_source_attempt("vizier_tess_eb", status="FAILED", error_message=f"Failed to parse fixture: {exc}", provider="VizieR TAP (Prsa et al. 2022)", query_or_url=eb_url_or_src)
    elif allow_network:
        try:
            df_eb = fetch_csv_with_headers(eb_url_or_src)
            eb_src_path = eb_url_or_src
        except Exception as e:
            write_log(f"      [!] Warning: Could not load VizieR TESS EB table (using cache): {e}")
            registry.record_source_attempt("vizier_tess_eb", status="FAILED", error_message=str(e), provider="VizieR TAP (Prsa et al. 2022)", query_or_url=eb_url_or_src)
    else:
        if "vizier_tess_eb" not in registry.source_snapshots:
            registry.record_source_attempt("vizier_tess_eb", status="UNAVAILABLE", error_message="Offline mode and no fixture provided", provider="VizieR TAP (Prsa et al. 2022)", query_or_url=eb_url_or_src)

    if df_eb is not None and not df_eb.empty:
        signals_eb, snap_eb = known_signals.ingest_vizier_eb_df(
            df_eb,
            query_or_url=eb_url_or_src,
            retrieval_utc=eb_retrieval_utc,
            raw_payload_sha256=eb_sha,
            payload_hash_kind=eb_hash_kind,
            raw_source_path_or_url=eb_src_path,
            original_retrieval_utc=eb_orig_utc,
        )
        _apply_source_or_preserve("vizier_tess_eb", signals_eb, snap_eb, len(signals_eb), "TESS Eclipsing Binary (EB)")
    elif df_eb is not None and df_eb.empty:
        registry.record_source_attempt("vizier_tess_eb", status="INCOMPLETE", error_message="Empty VizieR EB response/fixture", provider="VizieR TAP (Prsa et al. 2022)", query_or_url=eb_url_or_src)

    GLOBAL_KNOWN_SIGNALS_REGISTRY = registry

    # Synchronize legacy active return structures (SCI-11, SCI-61, C1e)
    if "nasa_toi" in registry.source_snapshots and registry.source_snapshots["nasa_toi"].status in ("SUCCESS", "CACHED"):
        toi_ephem_export = registry.export_legacy_toi_ephemerides()
        toi_ephemerides = toi_ephem_export
        GLOBAL_TOI_EPHEMERIDES = dict(toi_ephemerides)
        try:
            with open(TOI_EPHEMERIS_CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(toi_ephemerides, f)
        except Exception:
            pass

    known_catalog_tics.update(registry.export_legacy_catalog_tics())
    known_eb_tics.update(registry.export_legacy_eb_tics())

    if registry.total_signals() > 0 or len(registry.source_snapshots) > 0:
        try:
            registry.save_to_json(KNOWN_SIGNALS_REGISTRY_CACHE_FILE)
        except Exception as exc:
            registry.persistence_status = "FAILED"
            registry.persistence_error = str(exc)
            write_log(f"      [!] Warning: Could not persist known_signals_registry to cache: {exc}")

    if known_catalog_tics:
        try:
            with open(CATALOG_CACHE_FILE, "w", encoding="utf-8") as f:
                f.write("\n".join(sorted(known_catalog_tics)) + "\n")
        except Exception:
            pass

    return known_catalog_tics, known_eb_tics, toi_ephemerides


def get_known_signals_registry():
    """
    Retrieves the canonical KnownSignalsRegistry instance, loading from cache if uninitialized.
    Returns None or KnownSignalsRegistry.
    """
    global GLOBAL_KNOWN_SIGNALS_REGISTRY
    if GLOBAL_KNOWN_SIGNALS_REGISTRY is not None:
        return GLOBAL_KNOWN_SIGNALS_REGISTRY
    if os.path.exists(KNOWN_SIGNALS_REGISTRY_CACHE_FILE):
        try:
            GLOBAL_KNOWN_SIGNALS_REGISTRY = known_signals.KnownSignalsRegistry.load_from_json(
                KNOWN_SIGNALS_REGISTRY_CACHE_FILE, mark_as_cached=True
            )
            return GLOBAL_KNOWN_SIGNALS_REGISTRY
        except Exception as exc:
            record_known_signal_cache_failure("registry", exc, KNOWN_SIGNALS_REGISTRY_CACHE_FILE)
    return None


def get_known_signal_context_for_tic(tic_id: str):
    """
    Retrieves structured HostCatalogContext for a target star from the canonical registry.
    Distinguishes star with no signals in complete coverage from unavailable coverage.
    """
    reg = get_known_signals_registry()
    if reg is not None:
        return reg.get_host_context(tic_id)
    return known_signals.HostCatalogContext(
        tic_id=str(tic_id),
        signals=[],
        source_statuses={src: "UNAVAILABLE" for src in known_signals.CANONICAL_SOURCES},
        coverage_status="UNAVAILABLE",
        registry_available=False,
    )


def _filter_non_fp_transits(entries: list) -> list:
    """SCI-11: exclude FP/FA/EB dispositions from known-planet transit masks."""
    fp_disps = {"FP", "FA", "FALSE POSITIVE", "FALSE ALARM", "EB", "ECLIPSING BINARY"}
    out = []
    for kp in entries or []:
        disp = str(kp.get("disp", kp.get("raw_disposition", ""))).strip().upper()
        canon = str(kp.get("disposition", "")).strip().upper()
        if disp in fp_disps or canon in ("FALSE_POSITIVE", "ECLIPSING_BINARY"):
            continue
        out.append(kp)
    return out


def get_known_transits_for_tic(tic_id: str) -> list:
    """Retrieves cached known planet/TOI ephemerides for a target star (SCI-10, SCI-11, SCI-61)."""
    tid_str = str(tic_id).lstrip("0")
    reg = get_known_signals_registry()
    if reg is not None:
        exported = reg.export_known_planet_ephemerides()
        if tid_str in exported:
            return exported[tid_str]
    if tid_str in GLOBAL_TOI_EPHEMERIDES:
        return _filter_non_fp_transits(GLOBAL_TOI_EPHEMERIDES[tid_str])
    if os.path.exists(TOI_EPHEMERIS_CACHE_FILE):
        try:
            with open(TOI_EPHEMERIS_CACHE_FILE, "r", encoding="utf-8") as f:
                ephems = json.load(f)
                GLOBAL_TOI_EPHEMERIDES.update(ephems)
                return _filter_non_fp_transits(GLOBAL_TOI_EPHEMERIDES.get(tid_str, []))
        except Exception as exc:
            record_known_signal_cache_failure("toi", exc, TOI_EPHEMERIS_CACHE_FILE)
    return []


def get_known_exoplanet_tics() -> set:
    """Legacy compatibility helper."""
    reg = get_known_signals_registry()
    if reg is not None and reg.total_signals() > 0:
        return reg.export_legacy_catalog_tics()
    known_cats, _, _ = load_known_catalogs_and_toi_ephemerides()
    return known_cats


def purge_target_cache(tic_id: str):
    """Removes cached FITS light curves and TPFs for a processed target to keep disk usage near 0 MB."""
    try:
        cache_root = lk.config.get_cache_dir()
    except Exception:
        cache_root = os.path.join(os.path.expanduser("~"), ".cache", "lightkurve")
    if not os.path.exists(cache_root):
        return
    padded_tic = str(tic_id).zfill(16)
    # MAST filenames always embed the zero-padded 16-digit TIC; an unpadded substring pattern
    # (e.g. "*674490*") would also match other targets being processed by parallel workers.
    for pattern in [f"*-{padded_tic}-*"]:
        for path in glob.glob(os.path.join(cache_root, "**", pattern), recursive=True):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                elif os.path.isfile(path):
                    os.remove(path)
            except Exception:
                pass


def purge_corrupted_cache(tic_id: str):
    purge_target_cache(tic_id)


def _record_mast_product_evidence(lk_obj, tic_id: str) -> None:
    """Record SHA256 of downloaded MAST product files atomically for OPS-33."""
    paths = ri.extract_mast_product_paths(lk_obj)
    if not paths:
        return
    prod_dir = os.path.join(OUTPUT_DIR, "mast_products")
    os.makedirs(prod_dir, exist_ok=True)
    for p in paths:
        digest = ri.sha256_file(p)
        key = ri.sha256_bytes(f"{CURRENT_RUN_ID}:{p}".encode("utf-8"))[:24]
        rec_path = os.path.join(prod_dir, f"mast_{key}.json")
        if os.path.exists(rec_path):
            existing = ri.load_verified_json(rec_path, required_keys=("path", "sha256"))
            if existing.get("sha256") != digest:
                raise ri.RunIdentityError(
                    f"STALE_MAST_PRODUCT: MAST product '{p}' changed during run "
                    f"(recorded {existing.get('sha256')}, got {digest})"
                )
            continue
        ri.atomic_write_json(
            rec_path,
            {
                "run_id": str(CURRENT_RUN_ID),
                "tic_id": str(tic_id),
                "path": p,
                "sha256": digest,
                "size_bytes": os.path.getsize(p),
            },
        )


def safe_download(search_obj, tic_id: str, download_all: bool = False, quality_bitmask=None):
    read_kwargs = {} if quality_bitmask is None else {'quality_bitmask': quality_bitmask}
    try:
        res = search_obj.download_all(**read_kwargs) if download_all else search_obj.download(**read_kwargs)
    except Exception:
        purge_corrupted_cache(tic_id)
        res = search_obj.download_all(**read_kwargs) if download_all else search_obj.download(**read_kwargs)
    _record_mast_product_evidence(res, tic_id)
    return res


def load_scanned_history() -> set:
    if not os.path.exists(HISTORY_FILE):
        return set()
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def append_scanned_history(tic_id: str):
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(f"{tic_id}\n")


# Target statuses that stay retryable on resume: never written to the scanned history. ERROR as before; and
# INCOMPLETE_ARCHIVAL_UNAVAILABLE (ARGON_DECISIONS item 31.6), because a transient archival outage must not become a
# permanent exclusion (S3.1 review P2-1, clean-resume rationale of item 29.1).
RETRYABLE_TARGET_STATUSES = frozenset({"ERROR", "INCOMPLETE_ARCHIVAL_UNAVAILABLE"})


def record_target_history(tic_id: str, status_code: str) -> bool:
    """Write a finished target to the scanned history unless its status is retryable. Returns True when written."""
    if status_code in RETRYABLE_TARGET_STATUSES:
        return False
    append_scanned_history(tic_id)
    return True


def select_latest_sector_and_targets(sector_list: list, limit: int) -> tuple:
    limit = int(limit)
    if limit <= 0:
        raise ValueError(f"limit must be a positive integer, got {limit}")
    known_catalog_tics, known_eb_tics, toi_ephemerides = load_known_catalogs_and_toi_ephemerides()
    scanned_tics = load_scanned_history() - set(PRIORITY_TICS)

    write_log("[5/5] Probing MAST archive for the newest available TESS SPOC sector...")
    chosen_sector = None
    available_tics = []
    chosen_raw_tics = set()
    raw_count = 0
    toi_in_sec_count = 0
    known_other_in_sec_count = 0
    novel_count = 0
    toi_host_set = set(toi_ephemerides.keys()) - known_eb_tics
    # Audit #7: non-EB stars listed in RV (pscomppars) or CTOI catalogs have no TOI ephemeris in
    # toi_ephemerides; subtracting known_catalog_tics without queuing them silently dropped valid targets.
    rv_or_ctoi_host_set = (known_catalog_tics - known_eb_tics) - set(toi_ephemerides.keys())

    for sec in sector_list:
        if int(sec) in PROTECTED_SECTORS:
            write_log(f"      -> Sector {sec}: Skipping protected sector (PROTECTED_SECTORS={sorted(PROTECTED_SECTORS)}).")
            continue
        try:
            obs_table = Observations.query_criteria(
                obs_collection="TESS",
                dataproduct_type="timeseries",
                sequence_number=sec,
                provenance_name="SPOC"
            )
            if len(obs_table) == 0:
                write_log(f"      -> Sector {sec}: Not released on MAST yet, checking next...")
                continue

            raw_tics = set(str(t).lstrip("0") for t in obs_table["target_name"] if str(t).isdigit())
            
            # Known TOI candidate/confirmed planetary systems (excluding cataloged EBs)
            toi_in_sec = [t for t in sorted(raw_tics & toi_host_set) if t not in scanned_tics]
            known_other_in_sec = [t for t in sorted(raw_tics & rv_or_ctoi_host_set) if t not in scanned_tics]
            novel_tics = [t for t in sorted(raw_tics - known_catalog_tics) if t not in scanned_tics]

            if SEARCH_TOI_COMPANIONS:
                # Prioritize known TOI systems, then non-EB RV/CTOI planet hosts, then novel stars
                combined_unsearched = toi_in_sec + known_other_in_sec + novel_tics
                write_log(
                    f"      -> Sector {sec}: Found {len(raw_tics)} SPOC stars | "
                    f"{len(toi_in_sec)} known TOI hosts + {len(known_other_in_sec)} non-EB RV/CTOI hosts queued | "
                    f"{len(novel_tics)} unsearched novel stars."
                )
            else:
                combined_unsearched = novel_tics

            if len(combined_unsearched) == 0:
                write_log(f"      -> Sector {sec}: All {len(raw_tics)} targets already scanned, moving to next...")
                continue

            chosen_sector = sec
            available_tics = combined_unsearched
            chosen_raw_tics = raw_tics
            raw_count = len(raw_tics)
            toi_in_sec_count = len(toi_in_sec)
            known_other_in_sec_count = len(known_other_in_sec)
            novel_count = len(novel_tics)
            break
        except Exception as e:
            write_log(f"      -> Sector {sec} query error ({e}), trying next...")
            continue

    if chosen_sector is None:
        raise RuntimeError("No available unsearched SPOC targets found in any of the PREFERRED_SECTORS.")

    final_queue = []
    for ptic in PRIORITY_TICS:
        ptic_clean = str(ptic).strip().lstrip("0")
        if chosen_raw_tics and ptic_clean not in chosen_raw_tics:
            write_log(f"      [i] Skipping off-sector priority target TIC {ptic_clean} (not in Sector {chosen_sector}).")
            continue
        if ptic_clean in known_catalog_tics and ptic_clean not in toi_host_set and ptic_clean not in rv_or_ctoi_host_set:
            write_log(f"      [i] Note: Priority target TIC {ptic_clean} is already listed in catalogs.")
        if ptic_clean not in final_queue:
            final_queue.append(ptic_clean)

    for tic in available_tics:
        if tic not in final_queue:
            final_queue.append(tic)

    n_toi_queued = sum(1 for t in final_queue[:limit] if t in toi_host_set)
    lock_msg = (
        f"Sector {chosen_sector} locked | Total SPOC: {raw_count} | "
        f"Unsearched: {len(available_tics)} (TOI Hosts: {toi_in_sec_count}, RV/CTOI Hosts: {known_other_in_sec_count}, Novel: {novel_count}) | "
        f"Queued: {min(limit, len(final_queue))} (TOI Sibling Targets: {n_toi_queued})"
    )
    write_log(f"[5/5] {lock_msg}\n")
    write_event(lock_msg)
    return chosen_sector, final_queue[:limit]


def _tic_proper_motion_mas_yr(row, names: tuple) -> float:
    """TIC proper motion (mas/yr) from the first present column; zero if absent, masked or non-finite."""
    for name in names:
        if name in row.colnames:
            val = float(to_numpy(row[name]))
            return val if np.isfinite(val) else 0.0
    return 0.0


def _normalize_stellar_gaia_entry(raw_entry: dict) -> dict:
    """Convert a cached TIC+Gaia record into the canonical get_stellar_and_gaia_params schema."""
    out = {
        "r_star": np.nan, "e_r_star": np.nan,
        "m_star": np.nan, "e_m_star": np.nan,
        "teff": np.nan, "ruwe": np.nan, "has_params": False,
        "tic_query_error": None, "gaia_query_error": None,
    }
    if not isinstance(raw_entry, dict):
        return out
    def _num(val):
        try:
            x = float(val)
            return x if np.isfinite(x) else np.nan
        except Exception:
            return np.nan
    r_val = _num(raw_entry.get("r_star", raw_entry.get("rad")))
    t_val = _num(raw_entry.get("teff", raw_entry.get("Teff")))
    er_val = _num(raw_entry.get("e_r_star", raw_entry.get("e_rad")))
    m_val = _num(raw_entry.get("m_star", raw_entry.get("mass")))
    em_val = _num(raw_entry.get("e_m_star", raw_entry.get("e_mass")))
    ruwe_val = _num(raw_entry.get("ruwe"))
    if np.isfinite(r_val) and r_val > 0 and np.isfinite(t_val) and t_val > 0:
        out["r_star"] = r_val
        out["e_r_star"] = er_val if (np.isfinite(er_val) and er_val > 0) else (0.10 * r_val)
        out["teff"] = t_val
        m_clean = m_val if (np.isfinite(m_val) and m_val > 0) else (r_val ** 1.1)
        out["m_star"] = m_clean
        out["e_m_star"] = em_val if (np.isfinite(em_val) and em_val > 0) else (0.12 * m_clean)
        out["has_params"] = True
    if np.isfinite(ruwe_val):
        out["ruwe"] = ruwe_val
    if raw_entry.get("tic_query_error"):
        out["tic_query_error"] = str(raw_entry["tic_query_error"])[:150]
    if raw_entry.get("gaia_query_error"):
        out["gaia_query_error"] = str(raw_entry["gaia_query_error"])[:150]
    return out


def _extract_exact_gaia_id_str(raw_val) -> Optional[str]:
    """Extract an exact integer Gaia source_id string without float64 precision loss (P2-01)."""
    if raw_val is None or np.ma.is_masked(raw_val):
        return None
    if isinstance(raw_val, (bool, np.bool_)):
        return None
    if isinstance(raw_val, (int, np.integer)):
        return str(int(raw_val)) if int(raw_val) > 0 else None
    if isinstance(raw_val, (bytes, bytearray)):
        raw_val = raw_val.decode("utf-8", errors="ignore")
    if isinstance(raw_val, str):
        s = raw_val.strip()
        return s if s.isdigit() and int(s) > 0 else None
    # Reject floats: IEEE-754 float64 loses precision on 19-digit Gaia DR3 source_ids
    return None


def _load_stellar_gaia_cache(cache_path: str) -> dict:
    """Load an optional pre-fetched sector TIC+Gaia cache (JSON or CSV), memoized by (path, mtime_ns)."""
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        mtime_ns = os.stat(cache_path).st_mtime_ns
    except OSError:
        return {}
    if _STELLAR_GAIA_CACHE_MEM["path"] == cache_path and _STELLAR_GAIA_CACHE_MEM["mtime_ns"] == mtime_ns:
        return _STELLAR_GAIA_CACHE_MEM["data"]
    data = {}
    try:
        if cache_path.lower().endswith(".csv"):
            df_cache = pd.read_csv(cache_path)
            for rec in df_cache.to_dict("records"):
                tid = str(rec.get("tic_id", rec.get("ID", ""))).strip().lstrip("0")
                if tid:
                    data[tid] = rec
        else:
            with open(cache_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            raw_map = payload.get("targets", payload) if isinstance(payload, dict) else {}
            if isinstance(raw_map, dict):
                for k, v in raw_map.items():
                    tid = str(k).strip().lstrip("0")
                    if tid and isinstance(v, dict):
                        data[tid] = v
    except Exception as exc:
        record_suppressed_failure("stellar_gaia_cache.load", exc)
        return {}
    _STELLAR_GAIA_CACHE_MEM["path"] = cache_path
    _STELLAR_GAIA_CACHE_MEM["mtime_ns"] = mtime_ns
    _STELLAR_GAIA_CACHE_MEM["data"] = data
    return data


def prefetch_sector_stellar_gaia_cache(
    tic_ids: list,
    out_path: str,
    chunk_size: int = 500,
    *,
    sector: Optional[int] = None,
) -> dict:
    """Batch-fetch TIC stellar parameters and Gaia DR3 RUWE for a sector target list and persist JSON cache.

    Preserves exact 64-bit Gaia source_ids (never via pandas iterrows/float64), isolates per-chunk TAP
    failures with explicit `gaia_query_error` records, and binds target_list_sha256 for cache validation.
    """
    clean_tics = sorted({str(t).strip().lstrip("0") for t in tic_ids if str(t).strip().lstrip("0").isdigit()})
    target_list_sha256 = ri.sha256_bytes("\n".join(clean_tics).encode("utf-8"))
    targets = {}
    gaia_id_to_tics = {}
    step = max(1, int(chunk_size))
    for i in range(0, len(clean_tics), step):
        chunk = clean_tics[i:i + step]
        try:
            tic_table = Catalogs.query_criteria(catalog="Tic", ID=[int(t) for t in chunk])
        except (requests.exceptions.SSLError, ssl.SSLError):
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"[:150]
            for tid in chunk:
                rec = _normalize_stellar_gaia_entry({})
                rec["tic_query_error"] = err_msg
                targets[tid] = rec
            continue
        for row in tic_table:
            tid = str(int(to_numpy(row["ID"]))).lstrip("0")
            entry = {
                "rad": float(to_numpy(row["rad"])) if "rad" in row.colnames else np.nan,
                "e_rad": float(to_numpy(row["e_rad"])) if "e_rad" in row.colnames else np.nan,
                "mass": float(to_numpy(row["mass"])) if "mass" in row.colnames else np.nan,
                "e_mass": float(to_numpy(row["e_mass"])) if "e_mass" in row.colnames else np.nan,
                "Teff": float(to_numpy(row["Teff"])) if "Teff" in row.colnames else np.nan,
                "ruwe": np.nan,
            }
            targets[tid] = _normalize_stellar_gaia_entry(entry)
            if "GAIA" in row.colnames:
                gid_str = _extract_exact_gaia_id_str(row["GAIA"])
                if gid_str is not None:
                    gaia_id_to_tics.setdefault(gid_str, []).append(tid)
    gaia_ids = sorted(gaia_id_to_tics.keys())
    for i in range(0, len(gaia_ids), step):
        gchunk = gaia_ids[i:i + step]
        in_clause = ",".join(gchunk)
        adql = f"SELECT source_id, ruwe FROM gaiadr3.gaia_source WHERE source_id IN ({in_clause})"
        gaia_url = (
            "https://gea.esac.esa.int/tap-server/tap/sync?REQUEST=doQuery"
            f"&LANG=ADQL&FORMAT=csv&QUERY={urllib.parse.quote(adql)}"
        )
        try:
            df_g = fetch_csv_with_headers(gaia_url)
        except (requests.exceptions.SSLError, ssl.SSLError):
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"[:150]
            for gid in gchunk:
                for tid in gaia_id_to_tics.get(gid, ()):
                    targets[tid]["gaia_query_error"] = err_msg
            continue
        if df_g is not None and not df_g.empty and "source_id" in df_g.columns and "ruwe" in df_g.columns:
            # P2-01: iterate columnar arrays directly (never df.iterrows(), which casts int64+float64 to float64!)
            sids = df_g["source_id"].tolist()
            ruwes = df_g["ruwe"].tolist()
            for raw_sid, raw_ruwe in zip(sids, ruwes):
                sid = _extract_exact_gaia_id_str(raw_sid)
                if sid is None:
                    continue
                try:
                    rval = float(raw_ruwe)
                except Exception:
                    continue
                if np.isfinite(rval):
                    for tid in gaia_id_to_tics.get(sid, ()):
                        targets[tid]["ruwe"] = rval
    payload = {
        "schema": "stellar_gaia_cache_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sector": int(sector) if sector is not None else None,
        "target_list_sha256": target_list_sha256,
        "n_targets": len(targets),
        "targets": _evidence_safe(targets),
    }
    ri.atomic_write_json(out_path, payload)
    return targets


def get_stellar_and_gaia_params(tic_id: str) -> dict:
    """TIC stellar parameters and Gaia DR3 RUWE for one target.

    Checks local pre-fetched batch cache (STELLAR_GAIA_CACHE_FILE / ALDEBARAN_STELLAR_GAIA_CACHE) first
    to avoid per-target MAST/ESA TAP calls on full-sector runs.

    A failed query is reported, never read as "no parameters" or "no Gaia source" (ARGON_DECISIONS item 29):
    tic_query_error is set when the TIC query or the reading of its row raises, and gaia_query_error when the Gaia
    lookup raises. Each is None on success. An empty TIC result keeps has_params False, and a Gaia query without a
    source keeps RUWE NaN, as before. Certificate errors still propagate (C12).
    """
    cache_path = STELLAR_GAIA_CACHE_FILE or os.environ.get("ALDEBARAN_STELLAR_GAIA_CACHE", "")
    if cache_path:
        cached_map = _load_stellar_gaia_cache(cache_path)
        tid_key = str(tic_id).strip().lstrip("0")
        if tid_key in cached_map:
            return _normalize_stellar_gaia_entry(cached_map[tid_key])

    result = {
        "r_star": np.nan, "e_r_star": np.nan,
        "m_star": np.nan, "e_m_star": np.nan,
        "teff": np.nan, "ruwe": np.nan, "has_params": False,
        "tic_query_error": None, "gaia_query_error": None,
    }
    try:
        tic_data = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
        if len(tic_data) == 0:
            return result
            
        row = tic_data[0]
        r_val = float(to_numpy(row["rad"]))
        t_val = float(to_numpy(row["Teff"]))
        er_val = float(to_numpy(row["e_rad"])) if "e_rad" in row.colnames else np.nan
        m_val = float(to_numpy(row["mass"])) if "mass" in row.colnames else np.nan
        em_val = float(to_numpy(row["e_mass"])) if "e_mass" in row.colnames else np.nan
        
        if np.isfinite(r_val) and r_val > 0 and np.isfinite(t_val) and t_val > 0:
            result["r_star"] = r_val
            result["e_r_star"] = er_val if (np.isfinite(er_val) and er_val > 0) else (0.10 * r_val)
            result["teff"] = t_val
            m_clean = m_val if (np.isfinite(m_val) and m_val > 0) else (r_val ** 1.1)
            result["m_star"] = m_clean
            result["e_m_star"] = em_val if (np.isfinite(em_val) and em_val > 0) else (0.12 * m_clean)
            result["has_params"] = True
    except (requests.exceptions.SSLError, ssl.SSLError):
        raise
    except Exception as exc:
        result["tic_query_error"] = f"{type(exc).__name__}: {str(exc)}"[:150]
        return result
    try:
        ra = float(to_numpy(row["ra"]))
        dec = float(to_numpy(row["dec"]))
        
        # Proper-motion propagation from TIC coordinates (J2000.0) to Gaia DR3 epoch (2016.0)
        dt_yr = 16.0
        pm_ra = _tic_proper_motion_mas_yr(row, ("pmRA", "pmra"))
        pm_dec = _tic_proper_motion_mas_yr(row, ("pmDEC", "pmdec"))
        cos_dec = np.cos(np.radians(dec))
        ra_ep2016 = ra + (pm_ra * dt_yr) / (3600.0 * 1000.0 * (cos_dec if abs(cos_dec) > 1e-4 else 1.0))
        dec_ep2016 = dec + (pm_dec * dt_yr) / (3600.0 * 1000.0)

        adql = (
            f"SELECT TOP 1 ruwe, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_ep2016:.6f}, {dec_ep2016:.6f})) AS dist_deg "
            f"FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_ep2016:.6f}, {dec_ep2016:.6f}, 0.001389)) "
            f"ORDER BY dist_deg ASC"
        )
        gaia_url = (
            "https://gea.esac.esa.int/tap-server/tap/sync?REQUEST=doQuery"
            f"&LANG=ADQL&FORMAT=csv&QUERY={urllib.parse.quote(adql)}"
        )
        df_gaia = fetch_csv_with_headers(gaia_url)
        if len(df_gaia) > 0:
            ruwe_val = float(df_gaia["ruwe"].iloc[0])
            if np.isfinite(ruwe_val):
                result["ruwe"] = ruwe_val
    except (requests.exceptions.SSLError, ssl.SSLError):
        raise
    except Exception as exc:
        result["gaia_query_error"] = f"{type(exc).__name__}: {str(exc)}"[:150]
    return result


from typing import NamedTuple


class OddEvenV2Result(NamedTuple):
    status: str
    reason: str
    sigma: float
    odd_depth: float
    even_depth: float
    odd_err: float
    even_err: float
    diagnostics: dict


def _student_t_to_gaussian_z(abs_t: float, df: float) -> float:
    """Map a Student reference tail to Z, not calibrate observed event depths.

    norm.sf(Z) == t.sf(abs_t, df). The two-sided factors of two cancel.
    Independent, Gaussian, equal-variance event assumptions are NOT guaranteed
    by detrending, event selection or the OOT noise floor.
    """
    from scipy.special import betaln, ndtri_exp
    if np.isnan(abs_t) or abs_t < 0 or not np.isfinite(df) or df <= 0:
        raise ValueError('Invalid Student reference statistic/degrees of freedom')
    if abs_t == 0:
        return 0.0
    if np.isposinf(abs_t):
        return np.inf
    log_sf = float(stats.t.logsf(abs_t, df=df))
    if not np.isfinite(log_sf):
        # The incomplete-beta small-x expansion has a relative O(x) correction.
        # It is used only after SciPy's tail underflows, not as sqrt(-2 log p).
        log_x = float(np.log(df) - np.logaddexp(np.log(df), 2*np.log(abs_t)))
        a = df/2.0
        if log_x >= np.log(1e-8):
            raise ArithmeticError('Student log-tail failed outside small-x domain')
        log_sf = -np.log(2.) + a*log_x - np.log(a) - betaln(a,.5)
    return max(0.0, float(-ndtri_exp(log_sf)))


def compute_odd_even_v2(
    t: np.ndarray, flat_f: np.ndarray, phase: np.ndarray,
    in_tr: np.ndarray, out_tr: np.ndarray, orbit_num: np.ndarray,
    best_p: float, best_dur: float, baseline: float,
    min_complete_frac: float = .60, prior_block_df: int = 0,
    min_oot_blocks: int = 6,
) -> OddEvenV2Result:
    """Experimental Argon event/OOT-block diagnostic, not a calibrated test.

    Unweighted event depths, pooled empirical event variance and a separate
    OOT floor retain Argon's main construction without adding white variance
    twice. min(Z_emp,Z_oot) is a diagnostic score, not a universal exact tail.
    Relative cadence support .60 and six OOT blocks are heuristic engineering
    settings, not guarantees of full-event coverage or independent blocks.
    No unestimated pseudo-prior df is used: singleton parity is INCONCLUSIVE.
    The errors are component diagnostics; score != delta/hypot(errors) generally.
    """
    if prior_block_df != 0:
        raise ValueError('Unestimated prior_block_df is unsupported; use zero')
    if not(0 < min_complete_frac <= 1) or min_oot_blocks < 2:
        raise ValueError('Invalid support settings')
    if not(np.isfinite(best_p) and np.isfinite(best_dur) and np.isfinite(baseline)
           and best_p > 0 and 0 < best_dur < best_p):
        raise ValueError('Invalid period/duration/baseline')
    t, flat_f, phase, orbit_num = [np.asarray(x,dtype=float) for x in (t,flat_f,phase,orbit_num)]
    in_tr, out_tr = np.asarray(in_tr,dtype=bool), np.asarray(out_tr,dtype=bool)
    arrays=(t,flat_f,phase,orbit_num,in_tr,out_tr)
    if any(x.ndim != 1 or x.shape != t.shape for x in arrays):
        raise ValueError('Unaligned odd/even inputs')
    if np.any(in_tr & out_tr):
        raise ValueError('Overlapping in/out masks')
    order=np.argsort(t,kind='stable')
    t,flat_f,phase,orbit_num,in_tr,out_tr=[x[order] for x in arrays]
    finite=np.isfinite(t)&np.isfinite(flat_f)&np.isfinite(phase)&np.isfinite(orbit_num)
    if np.any(np.diff(t[np.isfinite(t)])<=0):
        raise ValueError('Duplicate timestamps')
    if np.any(orbit_num[finite] != np.rint(orbit_num[finite])):
        raise ValueError('Non-integer orbit indices')
    info=dict(method='ODD_EVEN_V2_EXPERIMENTAL',prior_df=0,calibrated=False,
              support_fraction=min_complete_frac,min_oot_blocks=min_oot_blocks,
              support_definition='count relative to most-supported observed event; not proof of geometric completeness')
    odd_depth=even_depth=odd_err=even_err=np.nan
    def inconclusive(reason):
        return OddEvenV2Result('INCONCLUSIVE',reason,np.nan,odd_depth,even_depth,odd_err,even_err,dict(info))
    events=[]
    for orb in np.unique(orbit_num[finite&in_tr]):
        m=finite&in_tr&(orbit_num==orb);n=int(m.sum())
        if n:events.append((int(orb),n,float((baseline-np.mean(flat_f[m]))*1e6)))
    info['events_before_support']=len(events)
    if not events:return inconclusive('NO_FINITE_TRANSIT_EVENTS')
    max_cad=max(x[1] for x in events)
    min_cad=max(3,int(np.ceil(min_complete_frac*max_cad)))
    supported=[x for x in events if x[1]>=min_cad]
    odd=[x for x in supported if x[0]%2];even=[x for x in supported if not x[0]%2]
    no,ne=len(odd),len(even)
    info.update(n_odd=no,n_even=ne,min_supported_cadences=min_cad,
                supported_orbits=[x[0] for x in supported],excluded_orbits=[x[0] for x in events if x[1]<min_cad])
    if no:odd_depth=float(np.mean([x[2] for x in odd]))
    if ne:even_depth=float(np.mean([x[2] for x in even]))
    dt=np.diff(t[finite]);dt=dt[dt>0]
    if len(dt):
        cadence=float(np.median(dt))
        pure=finite&out_tr&(np.abs(np.abs(phase)-.5*best_p)>max(.06*best_p,1.2*best_dur))
        noise=v93_vet.oot_block_scatter(t, flat_f, pure, best_dur, min_cad, cadence, baseline, min_oot_blocks)
        info.update(n_oot_blocks=noise['n_blocks'],cadence_days=cadence,sigma_block_ppm=noise.get('sigma_block_ppm'))
    if no<2 or ne<2:return inconclusive('UNREPLICATED_PARITY_NO_VALIDATED_PRIOR')
    od=np.array([x[2] for x in odd]);ed=np.array([x[2] for x in even])
    nc_o=np.array([x[1] for x in odd]);nc_e=np.array([x[1] for x in even])
    if not len(dt):return inconclusive('NO_CADENCE_SCALE')
    if np.sum(pure)<min_cad*min_oot_blocks:return inconclusive('INSUFFICIENT_OOT_SUPPORT')
    sigma_cad=float(1.4826*np.median(np.abs(flat_f[finite&out_tr]-baseline))*1e6)
    if noise['status'] != 'ASSESSED':return inconclusive('INSUFFICIENT_OOT_BLOCKS')
    sigma_block = noise['sigma_block_ppm']
    var_o=sigma_cad**2*np.sum(1/nc_o)/no**2
    var_e=sigma_cad**2*np.sum(1/nc_e)/ne**2
    oe_oot=float(np.sqrt(max(var_o,sigma_block**2/no)))
    ee_oot=float(np.sqrt(max(var_e,sigma_block**2/ne)))
    se_oot=max(float(np.hypot(oe_oot,ee_oot)),1.0)
    df=no+ne-2
    s2_pool=float((np.sum((od-odd_depth)**2)+np.sum((ed-even_depth)**2))/df)
    oe_emp=float(np.sqrt(s2_pool/no));ee_emp=float(np.sqrt(s2_pool/ne))
    se_emp=float(np.hypot(oe_emp,ee_emp));delta=abs(odd_depth-even_depth)
    z_emp=0. if delta==0 else _student_t_to_gaussian_z(delta/se_emp if se_emp>0 else np.inf,df)
    z_oot=delta/se_oot
    score=float(min(z_emp,z_oot))
    odd_err=max(oe_emp,oe_oot);even_err=max(ee_emp,ee_oot)
    info.update(reference_df=df,pooled_event_variance_ppm2=s2_pool,z_emp=z_emp,z_oot=z_oot,
                se_emp_ppm=se_emp,se_oot_ppm=se_oot,sigma_cad_ppm=sigma_cad,
                sigma_block_ppm=sigma_block,contrast_numerical_floor_ppm=1.,
                empirical_odd_err_ppm=oe_emp,empirical_even_err_ppm=ee_emp,
                oot_odd_err_ppm=oe_oot,oot_even_err_ppm=ee_oot)
    if not np.isfinite(score):return inconclusive('NONFINITE_REFERENCE_SCORE')
    return OddEvenV2Result('ASSESSED','POOLED_T_REFERENCE_WITH_OOT_FLOOR',score,odd_depth,even_depth,odd_err,even_err,info)


def compute_whitened_kovacs_sde(power_arr: np.ndarray, window_pts: int = 501) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts Astropy quadratic log-likelihood power (0.5 * dChi^2) into linear Signal Residue (SR),
    removes the low-frequency 1/f periodogram ramp via a running median filter, and normalizes by MAD.
    Returns: (sde_array, whitened_sr_array)
    """
    sr = np.sqrt(2.0 * np.maximum(0.0, np.asarray(power_arr, dtype=np.float64)))
    win = min(window_pts, (len(sr) // 4) * 2 + 1)
    if win >= 11:
        local_baseline = median_filter(sr, size=win, mode="nearest")
    else:
        local_baseline = np.nanmedian(sr)
        
    sr_whitened = sr - local_baseline
    med_w = float(np.nanmedian(sr_whitened))
    mad_w = float(1.4826 * np.nanmedian(np.abs(sr_whitened - med_w)) + 1e-12)
    sde_arr = (sr_whitened - med_w) / mad_w
    return sde_arr, sr_whitened


def scan_full_orbit_secondary_eclipse(
    t: np.ndarray,
    flat_f: np.ndarray,
    period: float,
    t0: float,
    dur: float,
    primary_depth_ppm: float
) -> tuple[bool, float, float, float, float]:
    """
    Scans all out-of-transit orbital phases phi in [min_phi, 1 - min_phi] using a sliding
    box of width 0.85 * dur to detect eccentric secondary eclipses (e > 0.1).
    Applies Sidak-Bonferroni trials-factor correction for alpha = 0.001 false-alarm rate.
    Returns: (is_eb_flag, max_sec_snr, max_sec_depth_ppm, best_sec_phase, z_crit_threshold)
    Note: z_crit is the eccentric trials-factor threshold and is retained in the return tuple
    even when the circular branch is selected. When circular is selected, best_sec_phase is 0.50.
    """
    phase_0to1 = fold_phase_0to1(t, t0, period)
    dur_phase = dur / period
    min_phi = max(0.06, 1.6 * dur_phase)
    
    if min_phi >= 0.45:
        return False, 0.0, 0.0, 0.5, 4.0
        
    oot_mask = (phase_0to1 >= min_phi) & (phase_0to1 <= (1.0 - min_phi))
    if np.sum(oot_mask) < 50:
        return False, 0.0, 0.0, 0.5, 4.0
        
    oot_baseline = float(np.nanmedian(flat_f[oot_mask]))
    oot_noise = float(1.4826 * np.nanmedian(np.abs(flat_f[oot_mask] - oot_baseline)) + 1e-12)
    
    # Number of independent duration-wide windows across the out-of-transit orbit
    n_indep_win = max(5, int((1.0 - 2.0 * min_phi) / max(dur_phase, 0.005)))
    # Sidak-Bonferroni critical sigma for alpha = 0.001 family-wise false-alarm rate
    z_crit = float(stats.norm.isf(0.001 / n_indep_win))
    
    # Evaluate sliding box on a half-duration-spaced phase grid
    n_steps = max(20, n_indep_win * 2)
    trial_phases = np.linspace(min_phi + 0.5 * dur_phase, 1.0 - min_phi - 0.5 * dur_phase, n_steps)
    half_box = 0.425 * dur_phase
    
    ph_oot = phase_0to1[oot_mask]
    f_oot = flat_f[oot_mask]
    sort_idx = np.argsort(ph_oot)
    ph_sorted = ph_oot[sort_idx]
    f_sorted = f_oot[sort_idx]
    
    left_idx = np.searchsorted(ph_sorted, trial_phases - half_box, side="left")
    right_idx = np.searchsorted(ph_sorted, trial_phases + half_box, side="right")
    
    circ_max_snr, circ_max_depth = 0.0, 0.0
    ecc_max_snr, ecc_max_depth, ecc_best_phi = 0.0, 0.0, 0.5
    
    for phi_c, l_i, r_i in zip(trial_phases, left_idx, right_idx):
        n_pts = r_i - l_i
        if n_pts < 5:
            continue
        dip_ppm = float((oot_baseline - np.nanmean(f_sorted[l_i:r_i])) * 1e6)
        err_ppm = (oot_noise * 1e6) / np.sqrt(n_pts)
        snr = dip_ppm / max(err_ppm, 1.0)
        
        if abs(phi_c - 0.50) <= 0.04:
            if snr > circ_max_snr:
                circ_max_snr = snr
                circ_max_depth = dip_ppm
        else:
            if snr > ecc_max_snr:
                ecc_max_snr = snr
                ecc_max_depth = dip_ppm
                ecc_best_phi = float(phi_c)
                
    # Circular zone (|phi - 0.50| <= 0.04): 1 hypothesis test, fixed legacy threshold SNR > 3.1 (the A2 path uses the Sidak z_crit_circ)
    circ_eb = (circ_max_snr > 3.1) and (circ_max_depth > 100.0) and (circ_max_depth >= 0.10 * primary_depth_ppm)
    # Eccentric zone (|phi - 0.50| > 0.04): N independent trials -> Sidak-Bonferroni z_crit
    ecc_eb = (ecc_max_snr > z_crit) and (ecc_max_depth > 100.0) and (ecc_max_depth >= 0.10 * primary_depth_ppm)
    
    # ALD-013: Independent circular and eccentric qualifying branches (logical OR).
    # Selection occurs only among qualifying branches. A nonqualifying raw peak in one
    # zone must not suppress an independently qualifying peak in the other zone.
    if circ_eb and ecc_eb:
        is_eb = True
        if circ_max_snr >= ecc_max_snr:
            max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
        else:
            max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
    elif circ_eb:
        is_eb = True
        max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
    elif ecc_eb:
        is_eb = True
        max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
    else:
        is_eb = False
        if circ_max_snr > ecc_max_snr:
            max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
        else:
            max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
            
    return is_eb, max_snr, max_depth_ppm, best_phi, z_crit



def _inter_epoch_floor(err_ppm: float, flux: np.ndarray, orbit: np.ndarray, baseline: float) -> float:
    """Item 62 (Q58.2): the error of a window mean is never below the scatter of its per-cycle depths (1.4826 MAD over
    sqrt(n)), taken over the cycles with at least 2 cadences, when at least 4 such cycles exist."""
    depths = []
    for u in np.unique(orbit):
        f_u = flux[orbit == u]
        if len(f_u) >= 2:
            depths.append((baseline - np.mean(f_u)) * 1e6)
    if len(depths) < 4:
        return err_ppm
    depths = np.asarray(depths)
    return float(max(err_ppm, 1.4826 * np.median(np.abs(depths - np.median(depths))) / np.sqrt(len(depths))))


def _loo_threshold(k: int, z_zone: float) -> float:
    """Item 62 (Q58.2): the threshold of a window without its deepest of k >= 2 cycles."""
    return float(max(2.2, np.sqrt((k - 1) / k) * z_zone - 1.65 / np.sqrt(k - 1)))


def _leave_one_epoch_out(flux, orbit, baseline, noise, red_noise):
    """Item 62 (Q58.2): (K cycles, depth_ppm, snr) of a window without the one cycle that carries the most deficit;
    (K, None, None) when K < 2 or fewer than 3 cadences remain."""
    cycles = np.unique(orbit)
    k = len(cycles)
    if k < 2:
        return k, None, None
    u_max = cycles[int(np.argmax([np.sum(baseline - flux[orbit == u]) for u in cycles]))]
    keep = orbit != u_max
    n_loo = int(np.sum(keep))
    if n_loo < 3:
        return k, None, None
    dip = float((baseline - np.mean(flux[keep])) * 1e6)
    err = (noise * 1e6) / np.sqrt(n_loo)
    if red_noise is not None:
        err = v93_vet.mean_error_ppm(err, red_noise, k - 1)
    err = _inter_epoch_floor(err, flux[keep], orbit[keep], baseline)
    return k, dip, float(dip / max(err, 1.0))


def _scan_full_orbit_secondary_eclipse_cp(
    t: np.ndarray,
    flat_f: np.ndarray,
    period: float,
    t0: float,
    dur: float,
    primary_depth_ppm: float,
    details: Optional[dict] = None,
    archival_loo: bool = False
) -> tuple[bool, float, float, float, float]:
    """
    Scans all out-of-transit orbital phases phi in [min_phi, 1 - min_phi] using a sliding
    box of width 0.85 * dur to detect eccentric secondary eclipses (e > 0.1).
    Applies Sidak-Bonferroni trials-factor correction for alpha = 0.001 false-alarm rate.
    Returns: (is_eb_flag, max_sec_snr, max_sec_depth_ppm, best_sec_phase, z_crit_threshold)
    Note: z_crit is the eccentric trials-factor threshold and is retained in the return tuple
    even when the circular branch is selected. When circular is selected, best_sec_phase is 0.50.
    SCI-04 (C1): when the scan cannot test the orbit, details["not_evaluated_reason"] says why; the returned values
    and the decision are unchanged, so the caller must read that key to tell "not evaluated" from "no secondary".
    archival_loo (item 62, Q58.2; Filter 7 only): finite cadences, the inter-epoch MAD floor, and every window over its
    threshold must stay over a leave-one-epoch-out threshold to make an EB; one window never hides another.
    details["single_epoch_unconfirmed"] marks a window over threshold that only one cycle supports (K < 2, or under 3
    cadences left without the deepest cycle).
    """
    phase_0to1 = fold_phase_0to1(t, t0, period)
    dur_phase = dur / period
    min_phi = max(0.06, 1.6 * dur_phase)
    
    if min_phi >= 0.45:
        if details is not None:
            details["not_evaluated_reason"] = "ECLIPSE_ZONE_TOO_NARROW"
        return False, 0.0, 0.0, 0.5, 4.0
        
    oot_mask = (phase_0to1 >= min_phi) & (phase_0to1 <= (1.0 - min_phi))
    if np.sum(oot_mask) < 50:
        if details is not None:
            details["not_evaluated_reason"] = "TOO_FEW_OUT_OF_TRANSIT_POINTS"
        return False, 0.0, 0.0, 0.5, 4.0
        
    oot_baseline = float(np.nanmedian(flat_f[oot_mask]))
    oot_noise = float(1.4826 * np.nanmedian(np.abs(flat_f[oot_mask] - oot_baseline)) + 1e-12)
    
    # Number of independent duration-wide windows across the out-of-transit orbit
    n_indep_win = max(5, int((1.0 - 2.0 * min_phi) / max(dur_phase, 0.005)))
    # Sidak-Bonferroni critical sigma for alpha = 0.001 family-wise false-alarm rate
    z_crit = float(stats.norm.isf(0.001 / n_indep_win))
    
    # Evaluate sliding box on a half-duration-spaced phase grid
    n_steps = max(20, n_indep_win * 2)
    trial_phases = np.linspace(min_phi + 0.5 * dur_phase, 1.0 - min_phi - 0.5 * dur_phase, n_steps)
    half_box = 0.425 * dur_phase
    
    ph_oot = phase_0to1[oot_mask]
    f_oot = flat_f[oot_mask]
    sort_idx = np.argsort(ph_oot)
    ph_sorted = ph_oot[sort_idx]
    f_sorted = f_oot[sort_idx]
    
    left_idx = np.searchsorted(ph_sorted, trial_phases - half_box, side="left")
    right_idx = np.searchsorted(ph_sorted, trial_phases + half_box, side="right")
    
    circ_max_snr, circ_max_depth = 0.0, 0.0
    ecc_max_snr, ecc_max_depth, ecc_best_phi = 0.0, 0.0, 0.5
    n_windows_evaluated = 0
    red_noise = None
    if 'V93_REDNOISE_VETTING' in rc2_switches():
        red_noise = v93_vet.block_noise(t, flat_f, oot_mask, dur,
            phase=fold_phase_centered(t, t0, period, in_days=True), orbit_num=compute_orbit_number(t, t0, period),
            period=period, baseline=oot_baseline)
        if details is not None:
            details['v93_block_noise'] = red_noise
    if archival_loo:
        # Cycles are cut at phi = 0, outside every window: compute_orbit_number cuts at phi = 0.50, inside the circular ones.
        orbit_sorted = np.floor((np.asarray(t)[oot_mask] - t0) / period).astype(np.int64)[sort_idx]
    elif red_noise is not None:
        orbit_sorted = compute_orbit_number(np.asarray(t)[oot_mask], t0, period)[sort_idx]
    # VETTING-REPLAY-01 A2 (ARGON_DECISIONS item 13): Sidak threshold over N_eff_circ, white-noise error kept.
    z_crit_circ, n_eff_circ = vr_z_crit_circ(period, dur)
    circ_loo, ecc_loo, circ_marg, single_epoch = None, None, None, False
    # Item 63.2 (Q59.2 / CODEX-H1): track highest-SNR qualifying window per zone when V93_REDNOISE_VETTING is active.
    _track_qual = (not archival_loo) and (red_noise is not None)
    circ_qual, ecc_qual = None, None

    for phi_c, l_i, r_i in zip(trial_phases, left_idx, right_idx):
        n_pts = r_i - l_i
        if n_pts < 5:
            continue
        f_win = f_sorted[l_i:r_i]
        orb_win = orbit_sorted[l_i:r_i] if (red_noise is not None or archival_loo) else None
        if archival_loo:
            finite = np.isfinite(f_win)
            f_win, orb_win = f_win[finite], orb_win[finite]
            n_pts = len(f_win)
            if n_pts < 5:
                continue
        n_windows_evaluated += 1
        dip_ppm = float((oot_baseline - np.nanmean(f_win)) * 1e6)
        err_ppm = (oot_noise * 1e6) / np.sqrt(n_pts)
        if red_noise is not None:
            err_ppm = v93_vet.mean_error_ppm(err_ppm, red_noise, len(np.unique(orb_win)))
        if archival_loo:
            err_ppm = _inter_epoch_floor(err_ppm, f_win, orb_win, oot_baseline)
        snr = dip_ppm / max(err_ppm, 1.0)

        is_circ = abs(phi_c - 0.50) <= 0.04
        if archival_loo and dip_ppm > 100.0 and dip_ppm >= 0.10 * primary_depth_ppm:
            z_zone = z_crit_circ if is_circ else z_crit
            over = snr > z_zone
            marginal = is_circ and 3.1 < snr < z_crit_circ
            if over or marginal:
                k, dip_loo, snr_loo = _leave_one_epoch_out(f_win, orb_win, oot_baseline, oot_noise, red_noise)
                if over:
                    if k < 2 or dip_loo is None:         # one cycle, or under 3 cadences without the deepest one
                        single_epoch = True
                    elif (dip_loo is not None and dip_loo > 100.0 and dip_loo >= 0.10 * primary_depth_ppm
                          and snr_loo >= _loo_threshold(k, z_zone)):
                        if is_circ:
                            if circ_loo is None or snr > circ_loo[0]:
                                circ_loo = (snr, dip_ppm)
                        elif ecc_loo is None or snr > ecc_loo[0]:
                            ecc_loo = (snr, dip_ppm, float(phi_c))
                if (marginal and dip_loo is not None and snr_loo >= 2.0 and dip_loo >= max(100.0, 0.10 * primary_depth_ppm)
                        and (circ_marg is None or snr > circ_marg[0])):
                    circ_marg = (snr, dip_ppm)

        if is_circ:
            if snr > circ_max_snr:
                circ_max_snr = snr
                circ_max_depth = dip_ppm
            if _track_qual and snr > z_crit_circ and dip_ppm > 100.0 and dip_ppm >= 0.10 * primary_depth_ppm:
                if circ_qual is None or snr > circ_qual[0]:
                    circ_qual = (snr, dip_ppm)
        else:
            if snr > ecc_max_snr:
                ecc_max_snr = snr
                ecc_max_depth = dip_ppm
                ecc_best_phi = float(phi_c)
            if _track_qual and snr > z_crit and dip_ppm > 100.0 and dip_ppm >= 0.10 * primary_depth_ppm:
                if ecc_qual is None or snr > ecc_qual[0]:
                    ecc_qual = (snr, dip_ppm, float(phi_c))
                
    # Circular zone (|phi - 0.50| <= 0.04): the legacy fixed SNR > 3.1 is replaced here by the Sidak z_crit_circ
    if details is not None:
        details.update(circ_snr=float(circ_max_snr), circ_depth=float(circ_max_depth), z_crit_circ=z_crit_circ, n_eff_circ=n_eff_circ)
        details["n_windows_evaluated"] = int(n_windows_evaluated)
        if not (np.isfinite(oot_baseline) and np.isfinite(oot_noise)):
            details["not_evaluated_reason"] = "NON_FINITE_OUT_OF_TRANSIT_FLUX"
        elif n_windows_evaluated == 0:
            details["not_evaluated_reason"] = "NO_PHASE_WINDOW_WITH_5_POINTS"
        if _track_qual:
            details.update(
                circ_qual_snr=None if circ_qual is None else float(circ_qual[0]),
                circ_qual_depth=None if circ_qual is None else float(circ_qual[1]),
                ecc_qual_snr=None if ecc_qual is None else float(ecc_qual[0]),
                ecc_qual_depth=None if ecc_qual is None else float(ecc_qual[1]),
                ecc_qual_phi=None if ecc_qual is None else float(ecc_qual[2]),
            )
    if _track_qual:
        circ_eb = circ_qual is not None
        ecc_eb = ecc_qual is not None
        if circ_eb:
            circ_max_snr, circ_max_depth = circ_qual
        if ecc_eb:
            ecc_max_snr, ecc_max_depth, ecc_best_phi = ecc_qual
    else:
        circ_eb = (circ_max_snr > z_crit_circ) and (circ_max_depth > 100.0) and (circ_max_depth >= 0.10 * primary_depth_ppm)
        # Eccentric zone (|phi - 0.50| > 0.04): N independent trials -> Sidak-Bonferroni z_crit
        ecc_eb = (ecc_max_snr > z_crit) and (ecc_max_depth > 100.0) and (ecc_max_depth >= 0.10 * primary_depth_ppm)
    if archival_loo:
        # Item 62: only windows that survive leave-one-epoch-out may make an EB; their values replace the raw maxima.
        circ_eb, ecc_eb = circ_loo is not None, ecc_loo is not None
        if circ_eb:
            circ_max_snr, circ_max_depth = circ_loo
        if ecc_eb:
            ecc_max_snr, ecc_max_depth, ecc_best_phi = ecc_loo
        if details is not None:
            details.update(single_epoch_unconfirmed=bool(single_epoch), circ_marg_ok=circ_marg is not None,
                           circ_marg_snr=None if circ_marg is None else float(circ_marg[0]),
                           circ_marg_depth=None if circ_marg is None else float(circ_marg[1]))

    # ALD-013: Independent circular and eccentric qualifying branches (logical OR).
    # Selection occurs only among qualifying branches. A nonqualifying raw peak in one
    # zone must not suppress an independently qualifying peak in the other zone.
    if circ_eb and ecc_eb:
        is_eb = True
        if circ_max_snr >= ecc_max_snr:
            max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
        else:
            max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
    elif circ_eb:
        is_eb = True
        max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
    elif ecc_eb:
        is_eb = True
        max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
    else:
        is_eb = False
        if circ_max_snr > ecc_max_snr:
            max_snr, max_depth_ppm, best_phi = circ_max_snr, circ_max_depth, 0.50
        else:
            max_snr, max_depth_ppm, best_phi = ecc_max_snr, ecc_max_depth, ecc_best_phi
            
    return is_eb, max_snr, max_depth_ppm, best_phi, (z_crit_circ if (is_eb and circ_eb and best_phi == 0.50) else z_crit)


# ARGON_DECISIONS item 34 (owner-approved 2026-11-11): Filter 4 without usable centroid data.
CENTROID_NOT_EVALUATED = "CENTROID_NOT_EVALUATED"
CENTROID_EVALUATED = "EVALUATED"
CENTROID_MIN_FINITE_FRACTION = 0.50
CENTROID_MIN_N_IN = 5
CENTROID_MIN_N_OUT = 20
# ARGON_DECISIONS item 35 (owner-approved 2026-11-13): gap-aware support of the centroid high-pass and of the gate.
CENTROID_HP_HALF_WINDOW = 200
CENTROID_HP_MIN_WINDOW_FRACTION = 0.75
CENTROID_LOCAL_OOT_TIME_HALF_WIDTH = 205
CENTROID_LOCAL_OOT_MIN_N = 20
CENTROID_LOCAL_OOT_MIN_FRACTION = 0.50


def _centroid_highpass_pair(x: np.ndarray, y: np.ndarray, max_kernel: int = 401) -> tuple:
    """Item 35 rule A: high-pass of the centroid pair on the original cadence grid, without compaction or filling.

    valid_raw = finite x and finite y (the caller has already kept finite flux); other cadences are NaN in both axes.
    For cadence i, W(i) = [max(0, i - 200), min(N - 1, i + 200)] and f_win(i) = n_valid(W) / |W|. A valid cadence with
    f_win = 1.0 keeps the existing medfilt (zero-padded boundary mode, kernel min(401, odd <= N)); one with
    0.75 <= f_win < 1.0 subtracts nanmedian over W(i); every other cadence is NaN.
    """
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    n = len(x)
    ok = np.isfinite(x) & np.isfinite(y)
    x[~ok] = np.nan
    y[~ok] = np.nan
    x_hp = np.full(n, np.nan)
    y_hp = np.full(n, np.nan)
    k_size = min(max_kernel, (n // 2) * 2 - 1)
    if n == 0 or k_size < 3:
        return x_hp, y_hp
    h = CENTROID_HP_HALF_WINDOW
    idx = np.arange(n)
    lo = np.maximum(0, idx - h)
    hi = np.minimum(n - 1, idx + h)
    csum = np.concatenate(([0], np.cumsum(ok)))
    f_win = (csum[hi + 1] - csum[lo]) / (hi - lo + 1)
    full = ok & (f_win == 1.0)
    part = ok & (f_win >= CENTROID_HP_MIN_WINDOW_FRACTION) & (f_win < 1.0)
    if np.any(full):
        x0 = np.where(ok, x, 0.0)
        y0 = np.where(ok, y, 0.0)
        x_hp[full] = (x0 - medfilt(x0, kernel_size=k_size))[full]
        y_hp[full] = (y0 - medfilt(y0, kernel_size=k_size))[full]
    if np.any(part):
        rows = np.where(part)[0]
        for v, out in ((x, x_hp), (y, y_hp)):
            padded = np.concatenate((np.full(h, np.nan), v, np.full(h, np.nan)))
            win = np.lib.stride_tricks.sliding_window_view(padded, 2 * h + 1)[rows]
            out[rows] = v[rows] - np.nanmedian(win, axis=1)
    return x_hp, y_hp


def _centroid_local_oot_support(t: np.ndarray, in_tr: np.ndarray, out_tr: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Item 35 rule B: True for each in-transit cadence with local out-of-transit support.

    W_gate(i) = {j : |j - i| <= 200 and |t_j - t_i| <= 205 dt_med}; M_loc,out = out-of-transit cadences in W_gate,
    N_loc,out = those that are usable. Supported when M_loc,out > 0, N_loc,out >= 20 and N_loc,out / M_loc,out >= 0.50.
    """
    n = len(in_tr)
    supported = np.zeros(n, dtype=bool)
    rows = np.where(in_tr)[0]
    if len(rows) == 0:
        return supported
    t = np.asarray(t, dtype=np.float64)
    dts = np.diff(t)
    dts = dts[np.isfinite(dts)]
    dt_med = float(np.median(dts)) if len(dts) else float("nan")
    tol = CENTROID_LOCAL_OOT_TIME_HALF_WIDTH * dt_med
    h = CENTROID_HP_HALF_WINDOW
    for i in rows:
        lo, hi = max(0, i - h), min(n - 1, i + h)
        j = np.arange(lo, hi + 1)
        j = j[np.abs(t[j] - t[i]) <= tol]
        m_loc = int(np.sum(out_tr[j]))
        n_loc = int(np.sum(out_tr[j] & usable[j]))
        supported[i] = (m_loc > 0 and n_loc >= CENTROID_LOCAL_OOT_MIN_N
                        and n_loc / m_loc >= CENTROID_LOCAL_OOT_MIN_FRACTION)
    return supported


def evaluate_centroid_gate(flux: np.ndarray, dx: np.ndarray, dy: np.ndarray, in_tr: np.ndarray, out_tr: np.ndarray,
                           time: np.ndarray = None) -> dict:
    """Filter 4 inputs and coverage per ARGON_DECISIONS items 34 and 35.

    Usable cadences have finite flux, x and y. In-transit cadences without local out-of-transit support (item 35
    rule B, see _centroid_local_oot_support; time defaults to the cadence index) are dropped. The denominators are the
    full geometric masks: f_in = N_in / M_in and f_out = N_out / M_out with M_in = |in_tr| and M_out = |out_tr|.
    state is CENTROID_NOT_EVALUATED when f_in or f_out is below 0.50, N_in < 5, N_out < 20, or x or y has zero sample
    variance in either sample; otherwise EVALUATED with the Welch p-values and the arcsec shift (21 arcsec per pixel).
    """
    flux = np.asarray(flux, dtype=np.float64)
    in_tr = np.asarray(in_tr, dtype=bool)
    out_tr = np.asarray(out_tr, dtype=bool)
    nan = float("nan")
    flux_ok = np.isfinite(flux)
    m_in = int(np.sum(in_tr))
    m_out = int(np.sum(out_tr))
    res = dict(state=CENTROID_EVALUATED, reason=None, p_x=nan, p_y=nan, shift_arcsec=nan,
               m_in=m_in, n_in_usable=0, n_in=0, f_in=0.0, m_out=m_out, n_out=0, f_out=0.0)
    if dx is None or dy is None:
        res.update(state=CENTROID_NOT_EVALUATED, reason="NO_CENTROID_SERIES")
        return res
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    all_ok = flux_ok & np.isfinite(dx) & np.isfinite(dy)
    t = np.arange(len(flux), dtype=np.float64) if time is None else np.asarray(time, dtype=np.float64)
    supported = _centroid_local_oot_support(t, in_tr & all_ok, out_tr, all_ok)
    sel_in = in_tr & all_ok & supported
    sel_out = out_tr & all_ok
    n_in, n_out = int(np.sum(sel_in)), int(np.sum(sel_out))
    f_in = n_in / m_in if m_in > 0 else 0.0
    f_out = n_out / m_out if m_out > 0 else 0.0
    res.update(n_in_usable=int(np.sum(in_tr & all_ok)), n_in=n_in, f_in=float(f_in), n_out=n_out, f_out=float(f_out))
    if f_in < CENTROID_MIN_FINITE_FRACTION or n_in < CENTROID_MIN_N_IN:
        res.update(state=CENTROID_NOT_EVALUATED, reason="IN_TRANSIT_COVERAGE")
        return res
    if f_out < CENTROID_MIN_FINITE_FRACTION or n_out < CENTROID_MIN_N_OUT:
        res.update(state=CENTROID_NOT_EVALUATED, reason="OUT_OF_TRANSIT_COVERAGE")
        return res
    dx_in, dx_out, dy_in, dy_out = dx[sel_in], dx[sel_out], dy[sel_in], dy[sel_out]
    if min(np.var(dx_in, ddof=1), np.var(dx_out, ddof=1), np.var(dy_in, ddof=1), np.var(dy_out, ddof=1)) == 0.0:
        res.update(state=CENTROID_NOT_EVALUATED, reason="ZERO_VARIANCE")
        return res
    _, p_x = stats.ttest_ind(dx_in, dx_out, equal_var=False)
    _, p_y = stats.ttest_ind(dy_in, dy_out, equal_var=False)
    shift = float(np.hypot(np.mean(dx_in) - np.mean(dx_out), np.mean(dy_in) - np.mean(dy_out)) * 21.0)
    res.update(p_x=float(p_x), p_y=float(p_y), shift_arcsec=shift)
    if not (np.isfinite(p_x) and np.isfinite(p_y) and np.isfinite(shift)):
        res.update(state=CENTROID_NOT_EVALUATED, reason="NONFINITE_TEST")
    return res


def centroid_candidate_allowed(centroid_state: str, tpf_spatial_pass: bool) -> bool:
    """Item 34.1: a peak with CENTROID_NOT_EVALUATED may be CANDIDATE only if a downstream pixel-level spatial check
    evaluated it and passed. Within this detector that check is the Filter 6 TPF test (Stage 3B runs later, in the
    Antares packager, on candidates that carry centroid_state)."""
    return centroid_state != CENTROID_NOT_EVALUATED or bool(tpf_spatial_pass)


# Review caps (ARGON_DECISIONS items 34.1 and 38): a peak that passed every gate but carries an unevaluated check ends
# REVIEW, never CANDIDATE. Order is the gate order; the first cap names the peak cause and the host status.
SECONDARY_NOT_EVALUATED = "SECONDARY_NOT_EVALUATED"
ARCHIVAL_SECONDARY_NOT_EVALUATED = "ARCHIVAL_SECONDARY_NOT_EVALUATED"
HOLD_SECONDARY_NOT_EVALUATED = "HOLD_SECONDARY_NOT_EVALUATED"  # item 38.2, set at discovery
REVIEW_CAP_CAUSES = {
    SECONDARY_NOT_EVALUATED: "SECONDARY_NOT_EVALUATED",
    ARCHIVAL_SECONDARY_NOT_EVALUATED: "ARCHIVAL_SECONDARY_NOT_EVALUATED",
    CENTROID_NOT_EVALUATED: "CENTROID_NOT_EVALUATED_NO_SPATIAL_CHECK",
    "SINGLE_SECTOR_GREY_ZONE": "SINGLE_SECTOR_GREY_ZONE",  # A(b), last: it never outranks an existing cap
}
REVIEW_CAP_STATUS = {
    SECONDARY_NOT_EVALUATED: "REVIEW_SECONDARY_NOT_EVALUATED",
    ARCHIVAL_SECONDARY_NOT_EVALUATED: "REVIEW_ARCHIVAL_SECONDARY_NOT_EVALUATED",
    CENTROID_NOT_EVALUATED: "REVIEW_CENTROID_NOT_EVALUATED",
    "SINGLE_SECTOR_GREY_ZONE": "REVIEW_SINGLE_SECTOR_GREY_ZONE",
}


def review_caps(secondary_not_evaluated: bool, archival_secondary_not_evaluated: bool,
                centroid_state: str, tpf_spatial_pass: bool, single_sector_grey: bool = False) -> list:
    """Caps that keep an otherwise passing peak at REVIEW, in gate order. Item 38.1: a discovery or archival secondary
    scan NOT_EVALUATED caps the peak (an unchecked anti-EB gate cannot pass). Item 34.1: CENTROID_NOT_EVALUATED caps
    the peak unless the TPF spatial check evaluated and passed. A(b): a single-sector grey-zone peak is capped."""
    caps = []
    if secondary_not_evaluated:
        caps.append(SECONDARY_NOT_EVALUATED)
    if archival_secondary_not_evaluated:
        caps.append(ARCHIVAL_SECONDARY_NOT_EVALUATED)
    if not centroid_candidate_allowed(centroid_state, tpf_spatial_pass):
        caps.append(CENTROID_NOT_EVALUATED)
    if single_sector_grey:
        caps.append("SINGLE_SECTOR_GREY_ZONE")
    return caps


def review_cap_status(review_peaks: list):
    """Host status for capped review peaks: the earliest cap in gate order that is the cause of any review peak, or
    None when no review peak was capped."""
    for cap, cause in REVIEW_CAP_CAUSES.items():
        if any(p.get('cause') == cause for p in review_peaks):
            return REVIEW_CAP_STATUS[cap]
    return None


# ARGON_DECISIONS item 37: a successful MAST query that finds no 2-minute TPF for the discovery sector.
TPF_UNAVAILABLE_REASON = "TPF unavailable on MAST"
INCOMPLETE_TPF_UNAVAILABLE = "INCOMPLETE_TPF_UNAVAILABLE"


def extract_and_stitch_arrays(lc_collection, edge_trim_days: float = 0.10, v93_preprocess: bool = False,
                              return_sector_ids: bool = False) -> tuple:
    """
    Extracts arrays while enforcing the SPOC quality mask (quality == 0 on the v9.2 path; the V93_PREPROCESS path
    uses the default lightkurve bitmask 175 and a 0.25 d gap rule), reading CROWDSAP crowding metric,
    and trimming thermal/scattered-light ramps around spacecraft downlink gaps.
    """
    t_list, f_list, ferr_list, dx_list, dy_list, crowd_list, sec_list = [], [], [], [], [], [], []
    
    for lc_sec in lc_collection:
        c_val = lc_sec.meta.get("CROWDSAP", 1.0)
        if c_val is not None and np.isfinite(float(c_val)) and float(c_val) > 0:
            crowd_list.append(float(c_val))
        sec_val = getattr(lc_sec, "sector", None)
        if sec_val is None and hasattr(lc_sec, "meta") and isinstance(lc_sec.meta, dict):
            sec_val = lc_sec.meta.get("SECTOR")
        try:
            sec_id = int(sec_val) if sec_val is not None and np.isfinite(float(sec_val)) else -1
        except (TypeError, ValueError):
            sec_id = -1
            
        t = to_numpy(lc_sec.time)
        f = to_numpy(lc_sec.flux)
        ferr = to_numpy(lc_sec.flux_err)
        mom1 = to_numpy(lc_sec.mom_centr1)
        mom2 = to_numpy(lc_sec.mom_centr2)
        pos1 = to_numpy(lc_sec.pos_corr1)
        pos2 = to_numpy(lc_sec.pos_corr2)
        
        if hasattr(lc_sec, "quality") and lc_sec.quality is not None:
            qual = np.asarray(lc_sec.quality, dtype=int)
            q_valid = v93_pre.quality_valid(qual, v93_preprocess)
        else:
            q_valid = np.ones_like(t, dtype=bool)
            
        valid = np.isfinite(t) & np.isfinite(f) & (f > 0) & q_valid
        if np.sum(valid) < 500:
            continue
            
        t, f, ferr = t[valid], f[valid], ferr[valid]
        mom1, mom2 = mom1[valid], mom2[valid]
        pos1, pos2 = pos1[valid], pos2[valid]
        
        if edge_trim_days > 0 and len(t) > 100:
            edge_keep = v93_pre.gap_trim_mask(t, edge_trim_days=edge_trim_days,
                                              gap_days=v93_pre.ORBIT_GAP_DAYS if v93_preprocess else 0.04)
            if np.sum(edge_keep) >= 500:
                t, f, ferr = t[edge_keep], f[edge_keep], ferr[edge_keep]
                mom1, mom2 = mom1[edge_keep], mom2[edge_keep]
                pos1, pos2 = pos1[edge_keep], pos2[edge_keep]
        
        med_flux = np.nanmedian(f)
        f = f / med_flux
        ferr = np.where(np.isfinite(ferr) & (ferr > 0), ferr / med_flux, np.nanstd(f))
        
        dx = mom1 - (pos1 if np.any(np.isfinite(pos1)) else 0.0)
        dy = mom2 - (pos2 if np.any(np.isfinite(pos2)) else 0.0)
        
        # ARGON_DECISIONS items 34.2 and 35 (rule A): no sector-median or 0.0 filling and no compaction of the Filter 4
        # input. The high-pass runs on the original cadence grid with local support f_win >= 0.75, otherwise NaN;
        # unchanged where the whole window is finite.
        dx, dy = _centroid_highpass_pair(dx, dy)
            
        t_list.append(t)
        f_list.append(f)
        ferr_list.append(ferr)
        dx_list.append(dx)
        dy_list.append(dy)
        sec_list.append(np.full(len(t), sec_id, dtype=np.int64))
        
    if not t_list:
        raise ValueError("Insufficient valid cadence points after quality and gap-edge filtering.")
        
    t_all = np.concatenate(t_list)
    sort_idx = np.argsort(t_all)
    crowdsap = float(np.median(crowd_list)) if crowd_list else 1.0
    
    out = (
        t_all[sort_idx],
        np.concatenate(f_list)[sort_idx],
        np.concatenate(ferr_list)[sort_idx],
        np.concatenate(dx_list)[sort_idx],
        np.concatenate(dy_list)[sort_idx],
        crowdsap
    )
    if return_sector_ids:
        return out + (np.concatenate(sec_list)[sort_idx],)
    return out


def piecewise_savgol_detrend(t: np.ndarray, f: np.ndarray, mask: np.ndarray = None, max_win: int = 601) -> np.ndarray:
    if mask is None:
        f_work = f.copy()
    else:
        if np.sum(~mask) < 50:
            return np.ones_like(f)
        f_work = np.interp(t, t[~mask], f[~mask])
        
    trend = np.ones_like(f)
    split_indices = np.where(np.diff(t) > 0.04)[0] + 1
    segments = np.split(np.arange(len(t)), split_indices)
    
    for seg_idx in segments:
        if len(seg_idx) < 15:
            trend[seg_idx] = np.nanmedian(f_work[seg_idx]) if len(seg_idx) > 0 else 1.0
            continue
        win = min(max_win, (len(seg_idx) // 2) * 2 - 1)
        if win < 5:
            trend[seg_idx] = np.nanmedian(f_work[seg_idx])
        else:
            trend[seg_idx] = savgol_filter(f_work[seg_idx], window_length=win, polyorder=2)
            
    trend = np.where(np.isfinite(trend) & (trend > 0.1), trend, 1.0)
    return trend


V93_SEARCH_WINDOW_DAYS = 1.0  # discovery biweight window: with W >= 3 * T14 the longest trial duration is 0.333 d


def _detrend(t, f, mask, switches, duration=None):
    """The detrender of the three sites (initial search, refined trend, archival): SG-601 as in v9.2.0 or, under
    V93_BIWEIGHT, a wotan biweight with W >= 3 * T14 (duration given: smallest bank window for it; else the search window)."""
    if 'V93_BIWEIGHT' not in switches:
        return piecewise_savgol_detrend(t, f, mask=mask, max_win=601)
    w = V93_SEARCH_WINDOW_DAYS if duration is None else v93_pre.window_for_duration(duration)
    return v93_pre.biweight_trend(t, f, w, mask=mask)


def clip_upper_outliers(t: np.ndarray, f: np.ndarray, ferr: np.ndarray) -> tuple:
    med_f = np.median(f)
    mad_std = 1.4826 * np.median(np.abs(f - med_f))
    keep = f < (med_f + 3.0 * mad_std)
    return t[keep], f[keep], ferr[keep]


def get_top_distinct_bls_peaks(periods: np.ndarray, power_arr: np.ndarray, max_peaks: int = 3, min_sep_frac: float = 0.04) -> list:
    sorted_indices = np.argsort(power_arr)[::-1]
    selected_indices = []
    selected_periods = []
    
    for idx in sorted_indices:
        p_cand = float(periods[idx])
        is_duplicate = False
        for p_sel in selected_periods:
            if (
                abs(p_cand - p_sel) / p_sel < min_sep_frac
                or abs(p_cand - 2.0 * p_sel) / (2.0 * p_sel) < 0.02
                or abs(2.0 * p_cand - p_sel) / p_sel < 0.02
            ):
                is_duplicate = True
                break
        if not is_duplicate:
            selected_indices.append(int(idx))
            selected_periods.append(p_cand)
            if len(selected_indices) >= max_peaks:
                break
    return selected_indices


def verify_and_filter_tpf(tic_id: str, sector: int, p_val: float, t0_val: float, dur_val: float, known_transits: Optional[list] = None) -> tuple:
    try:
        tpf_search = lk.search_targetpixelfile(f"TIC {tic_id}", mission="TESS", author="SPOC", sector=sector, exptime=120)
        if len(tpf_search) == 0:
            return False, TPF_UNAVAILABLE_REASON, None, None  # item 37: the query succeeded, no product
            
        tpf = safe_download(tpf_search[0], tic_id, download_all=False)
        t_tpf = to_numpy(tpf.time)
        f_tpf = to_numpy(tpf.flux)
        aperture = np.asarray(tpf.pipeline_mask, dtype=bool)
        
        if not np.any(aperture):
            return False, "Empty SPOC pipeline aperture mask", None, None

        if known_transits:
            in_known_tpf = compute_known_transit_mask(t_tpf, known_transits)
            if np.any(in_known_tpf) and np.any(~in_known_tpf):
                t_tpf = t_tpf[~in_known_tpf]
                f_tpf = f_tpf[~in_known_tpf]
            
        phase = fold_phase_centered(t_tpf, t0_val, p_val, in_days=True)
        in_transit = np.abs(phase) < (0.45 * dur_val)
        out_transit = (np.abs(phase) > (0.75 * dur_val)) & (np.abs(phase) < (2.5 * dur_val))
        
        if np.sum(in_transit) < 3 or np.sum(out_transit) < 10:
            return False, "Insufficient TPF cadences in transit window", None, None
            
        diff_image = np.nanmean(f_tpf[out_transit], axis=0) - np.nanmean(f_tpf[in_transit], axis=0)
        diff_image = np.nan_to_num(diff_image, nan=0.0)
        
        max_idx = np.unravel_index(np.argmax(diff_image), diff_image.shape)
        if not aperture[max_idx]:
            return (
                False,
                f"Off-target source! Max flux drop at pixel (col={max_idx[1]}, row={max_idx[0]}) outside aperture -> BEB",
                diff_image,
                aperture
            )
            
        ap_vals = diff_image[aperture]
        max_ap = float(np.max(ap_vals))
        min_ap = float(np.min(ap_vals))
        if max_ap <= 0 or min_ap < (-0.25 * max_ap):
            return (
                False,
                f"Dipole jitter inside aperture (max={max_ap:.1f}, min={min_ap:.1f} e-/s) -> Pointing drift / Variable",
                diff_image,
                aperture
            )
            
        bg_vals = diff_image[~aperture]
        bg_std = float(np.std(bg_vals)) if len(bg_vals) > 0 else 1.0
        if max_ap < 2.8 * bg_std:
            return (
                False,
                f"Weak pixel localization (peak={max_ap:.1f} vs bg_std={bg_std:.1f} e-/s) -> Background scatter",
                diff_image,
                aperture
            )
            
        return True, "OK", diff_image, aperture
        
    except Exception as e:
        # ARGON_DECISIONS item 29.2: None means "not evaluated"; the caller ends the host ERROR instead of
        # REJECT_TPF_PIXEL, because no pixel test ran.
        return None, f"TPF read error: {str(e)[:40]}", None, None



def _read_tpf_header_float(tpf, key):
    hdu = getattr(tpf, 'hdu', None)
    val = None
    if hdu is not None and len(hdu) > 0:
        val = hdu[0].header.get(key)
    if val is None and hasattr(tpf, 'meta') and isinstance(tpf.meta, dict):
        val = tpf.meta.get(key)
    try:
        fval = float(val) if val is not None else np.nan
        return fval if np.isfinite(fval) else None
    except (TypeError, ValueError):
        return None


def _extract_tpf_target_xy(tpf, aperture, oot_image, t_tpf=None, broken_wcs_px: float = 2.0, return_diag: bool = False):
    """Return PM-propagated WCS target pixel coordinates when inside expanded aperture and <= broken_wcs_px from ap_xy."""
    diag = dict(wcs_xy=None, ap_xy=None, wcs_ap_offset_px=None, pmra=0.0, pmdec=0.0,
                sector_epoch_btjd=None, wcs_fallback_reason=None)
    try:
        ring = np.ones(oot_image.shape, bool)
        if min(oot_image.shape) > 2:
            ring[1:-1, 1:-1] = False
        bg = np.nanmedian(oot_image[ring])
        ow = np.where(aperture, np.maximum(np.nan_to_num(oot_image - bg, nan=0.), 0.), 0.)
        ap_xy = None
        if ow.sum() > 0:
            yy, xx = np.indices(oot_image.shape)
            ap_xy_arr = np.array([np.sum(xx * ow), np.sum(yy * ow)]) / ow.sum()
            ap_xy = [float(ap_xy_arr[0]), float(ap_xy_arr[1])]
            diag['ap_xy'] = ap_xy

        pmra_raw = _read_tpf_header_float(tpf, 'PMRA')
        pmdec_raw = _read_tpf_header_float(tpf, 'PMDEC')
        pmra = 0.0 if pmra_raw is None else float(pmra_raw)
        pmdec = 0.0 if pmdec_raw is None else float(pmdec_raw)
        diag['pmra'] = pmra
        diag['pmdec'] = pmdec

        sector_epoch_btjd = None
        if t_tpf is not None:
            t_arr = np.asarray(t_tpf, float)
            fin_t = t_arr[np.isfinite(t_arr)]
            if len(fin_t):
                sector_epoch_btjd = float(np.median(fin_t))
        if sector_epoch_btjd is None:
            tstart = _read_tpf_header_float(tpf, 'TSTART')
            tstop = _read_tpf_header_float(tpf, 'TSTOP')
            if tstart is not None and tstop is not None:
                sector_epoch_btjd = 0.5 * (tstart + tstop)
        diag['sector_epoch_btjd'] = sector_epoch_btjd

        wcs = getattr(tpf, 'wcs', None)
        ra, dec = getattr(tpf, 'ra', None), getattr(tpf, 'dec', None)
        if wcs is None or ra is None or dec is None or not (np.isfinite(ra) and np.isfinite(dec)):
            diag['wcs_fallback_reason'] = 'MISSING_WCS_OR_RADEC'
            return (None, diag) if return_diag else None

        dt_yr = ((sector_epoch_btjd + BTJD_OFFSET) - 2451545.0) / 365.25 if sector_epoch_btjd is not None else 0.0
        cos_dec = np.cos(np.radians(float(dec)))
        ra_prop = float(ra) + (pmra * dt_yr) / (3600.0 * 1000.0 * (cos_dec if abs(cos_dec) > 1e-4 else 1.0))
        dec_prop = float(dec) + (pmdec * dt_yr) / (3600.0 * 1000.0)

        wx, wy = [float(v) for v in wcs.world_to_pixel_values(ra_prop, dec_prop)]
        if not (np.isfinite(wx) and np.isfinite(wy)):
            diag['wcs_fallback_reason'] = 'NONFINITE_WCS_COORDS'
            return (None, diag) if return_diag else None
        diag['wcs_xy'] = [wx, wy]

        if ap_xy is not None:
            offset_px = float(np.linalg.norm(np.array([wx, wy]) - np.array(ap_xy)))
            diag['wcs_ap_offset_px'] = offset_px
        else:
            offset_px = None

        ny, nx = aperture.shape
        ix, iy = int(round(wx)), int(round(wy))
        support = v93_pixel._dilate_aperture(np.asarray(aperture, bool))
        if not (0 <= ix < nx and 0 <= iy < ny and support[iy, ix]):
            diag['wcs_fallback_reason'] = 'WCS_OUTSIDE_EXPANDED_APERTURE'
            return (None, diag) if return_diag else None

        if offset_px is not None and offset_px > float(broken_wcs_px):
            diag['wcs_fallback_reason'] = f'WCS_EXCEEDS_THRESHOLD_GT_{broken_wcs_px:.1f}PX'
            return (None, diag) if return_diag else None

        return ([wx, wy], diag) if return_diag else [wx, wy]
    except Exception as exc:
        diag['wcs_fallback_reason'] = f'WCS_ERROR:{type(exc).__name__}'
        return (None, diag) if return_diag else None


def _verify_and_filter_tpf_cp(tic_id: str, sector: int, p_val: float, t0_val: float, dur_val: float, known_transits: Optional[list] = None, *, details=None, joint_sectors=None) -> tuple:
    try:
        # Item 57.3(b): under V93_MULTISECTOR_JOINT the discovery sector is tried first and, when its TPF cannot be used,
        # the other stitched sectors nearest first; without it (or without joint_sectors) only `sector` is read.
        _order = [int(sector)]
        if joint_sectors and len(joint_sectors) >= 2 and 'V93_MULTISECTOR_JOINT' in rc2_switches():
            _order += sorted((int(s) for s in joint_sectors if int(s) != int(sector)), key=lambda s: (abs(s - int(sector)), s))
        _order = [s for s in _order if s not in PROTECTED_SECTORS]
        if not _order:
            if details is not None:
                details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='PROTECTED_SECTOR_EXCLUDED', n_valid_events=0)
            return False, TPF_UNAVAILABLE_REASON, None, None
        _first, _readable, _n_found, _kinds = None, 0, 0, set()
        _first_not_eval, _skipped_nev = None, []
        for _sec in _order:
            tpf_search = lk.search_targetpixelfile(f"TIC {tic_id}", mission="TESS", author="SPOC", sector=_sec, exptime=120)
            if len(tpf_search) == 0:
                if len(_order) == 1:
                    if details is not None:
                        details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='TPF_UNAVAILABLE_ON_MAST', n_valid_events=0)
                    return False, TPF_UNAVAILABLE_REASON, None, None  # item 37: the query succeeded, no product
                continue
            _n_found += 1
            try:
                tpf = safe_download(tpf_search[0], tic_id, download_all=False)
                t_tpf = to_numpy(tpf.time)
                f_tpf = to_numpy(tpf.flux)
                aperture = np.asarray(tpf.pipeline_mask, dtype=bool)
            except Exception as e:
                if len(_order) == 1:
                    raise
                _first = _first or (None, f"TPF read error: {str(e)[:40]}", None, None)
                continue
            _readable += 1
            if not np.any(aperture):
                if len(_order) == 1:
                    if details is not None:
                        details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='EMPTY_SPOC_APERTURE', n_valid_events=0)
                    return False, "Empty SPOC pipeline aperture mask", None, None
                _kinds.add('EMPTY_APERTURE')
                continue

            if known_transits:
                in_known_tpf = compute_known_transit_mask(t_tpf, known_transits)
                if np.any(in_known_tpf) and np.any(~in_known_tpf):
                    t_tpf = t_tpf[~in_known_tpf]
                    f_tpf = f_tpf[~in_known_tpf]

            phase = fold_phase_centered(t_tpf, t0_val, p_val, in_days=True)
            finite_ap = np.any(np.isfinite(f_tpf[:, aperture]), axis=1)
            in_transit = (np.abs(phase) < (0.45 * dur_val)) & finite_ap
            out_transit = (np.abs(phase) > (0.75 * dur_val)) & (np.abs(phase) < (2.5 * dur_val)) & finite_ap

            if np.sum(in_transit) < 3 or np.sum(out_transit) < 10:
                if len(_order) == 1:
                    if details is not None:
                        details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='INSUFFICIENT_TPF_CADENCES', n_valid_events=0)
                    return False, "Insufficient TPF cadences in transit window", None, None
                _kinds.add('INSUFFICIENT')
                continue
            # VETTING-REPLAY-01 A3 (ARGON_DECISIONS item 14): per-transit baseline, MAD sigma_pix, new test order.
            # P2C2A-R1 P3-1: with several stitched sectors a sector whose maps cannot be built is skipped like any other.
            maps = vr_tpf_maps(t_tpf, f_tpf, p_val, t0_val, dur_val)
            if maps is None:
                if len(_order) == 1:
                    if details is not None:
                        details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='INSUFFICIENT_TPF_CADENCES', n_valid_events=0)
                    return False, "Insufficient TPF cadences in transit window", None, None
                _kinds.add('INSUFFICIENT')
                continue
            # Item 63.3 (Q59.3 / CODEX-H7): evaluate vr_tpf_decide inside _order so a NOT_EVALUATED sector does not
            # preempt a later decisive sector, while preserving _first_not_eval if no later sector is decisive.
            outcome, reason, _info = vr_tpf_decide(maps['dI'], maps['sigma'], maps['z'], aperture)
            if len(_order) > 1:
                if outcome == 'NOT_EVALUATED':
                    _skipped_nev.append((int(_sec), str(reason)))
                    if _first_not_eval is None:
                        _first_not_eval = (_sec, tpf, t_tpf, f_tpf, aperture, out_transit, maps, outcome, reason, _info)
                    continue
                if details is not None:
                    details['tpf_evaluated_sector'] = int(_sec)
                    if _skipped_nev:
                        details['tpf_skipped_not_evaluated'] = _skipped_nev
            break
        else:
            if _first_not_eval is not None:
                _sec, tpf, t_tpf, f_tpf, aperture, out_transit, maps, outcome, reason, _info = _first_not_eval
                if details is not None:
                    details['tpf_evaluated_sector'] = int(_sec)
                    details['tpf_skipped_not_evaluated'] = _skipped_nev
            else:
                # No stitched sector gave a usable TPF (only reachable with more than one sector tried).
                if details is not None:
                    details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='INSUFFICIENT_TPF_CADENCES' if _readable else 'TPF_UNAVAILABLE_ON_MAST', n_valid_events=0)
                if _n_found == 0:
                    return False, TPF_UNAVAILABLE_REASON, None, None
                if _readable == 0:
                    return _first
                if _kinds == {'EMPTY_APERTURE'}:
                    # item 60 (Q56.2): every readable stitched TPF has an empty SPOC aperture; the pixel test did not run on any
                    if details is not None:
                        details['core_vs_halo'] = dict(status='NOT_EVALUATED', reason='EMPTY_SPOC_APERTURE', n_valid_events=0)
                    return True, "REVIEW_TPF_NOT_EVALUATED: EMPTY_SPOC_APERTURE", None, None
                return True, "REVIEW_TPF_NOT_EVALUATED: INSUFFICIENT_TPF_CADENCES", None, None

        diff_image = maps['dI']
        if details is not None:
            details['vr_tpf_info'] = _info
            details['vr_tpf_outcome'] = outcome
            details['vr_tpf_reason'] = reason
        if outcome == 'NOT_EVALUATED':
            reason = f'REVIEW_TPF_NOT_EVALUATED: {reason}'
        sw = rc2_switches()
        if ('V93_DIFF_IMAGE_CENTROID' in sw or 'V93_DIFF_GAUSS_CENTROID' in sw
                or 'V93_CORE_VS_HALO' in sw or RC2_RECORD_ALL_GATES):
            oot_image = np.nanmedian(f_tpf[out_transit], axis=0)
            target_xy, wcs_diag = _extract_tpf_target_xy(tpf, aperture, oot_image, t_tpf=t_tpf, broken_wcs_px=2.0, return_diag=True)
            emp_err = v93_pixel.empirical_tpf_2d_errors(t_tpf, f_tpf, p_val, t0_val, dur_val, aperture, maps['dI'], maps['sigma'])
            centroid_info = v93_pixel.difference_centroid(
                maps['dI'], maps['sigma'], oot_image, target_xy=target_xy, aperture=aperture, empirical_errors=emp_err)
            centroid_info.update(wcs_diag)
            # Also record both WCS and OOT offsets/sigmas when available for exact {1.5, 2.0} px ablation
            if centroid_info.get('gauss_xy') is not None and centroid_info.get('error_arcsec'):
                gxy = np.asarray(centroid_info['gauss_xy'], float)
                gerr = float(centroid_info['error_arcsec'])
                if wcs_diag.get('wcs_xy') is not None:
                    w_off = float(np.linalg.norm(gxy - np.asarray(wcs_diag['wcs_xy'], float)) * 21.0)
                    centroid_info['wcs_gauss_offset_arcsec'] = w_off
                    centroid_info['wcs_gauss_sigma'] = w_off / gerr
                if wcs_diag.get('ap_xy') is not None:
                    o_off = float(np.linalg.norm(gxy - np.asarray(wcs_diag['ap_xy'], float)) * 21.0)
                    centroid_info['oot_gauss_offset_arcsec'] = o_off
                    centroid_info['oot_gauss_sigma'] = o_off / gerr
            tmag = _read_tpf_header_float(tpf, 'TESSMAG')
            halo_info = v93_pixel.core_vs_halo(t_tpf, f_tpf, aperture, p_val, t0_val, dur_val, tmag=tmag)
            if details is not None:
                details['difference_centroid'] = centroid_info
                details['wcs_diag'] = wcs_diag
                details['core_vs_halo'] = halo_info
            # Keep frozen pixel decisions until the S5 trade-off is measured.
            # New localization evidence is a non-promoting review annotation.
            if ('V93_DIFF_IMAGE_CENTROID' in sw or 'V93_DIFF_GAUSS_CENTROID' in sw) and outcome == 'PASS':
                if (centroid_info['status'] == 'ASSESSED'
                        and (centroid_info.get('gauss_fit_r2') or 0.0) >= 0.60
                        and centroid_info['outcome'] == 'REVIEW'):
                    reason = 'REVIEW_DIFF_IMAGE_CENTROID'
            if 'V93_CORE_VS_HALO' in sw and outcome == 'PASS' and halo_info.get('status') == 'OK':
                if ((halo_info.get('dF_halo_to_core') or 0.0) > 0.5
                        and (halo_info.get('SNR_halo') or 0.0) > 4.0
                        and not halo_info.get('saturation_flag')):
                    reason = 'REVIEW_CORE_VS_HALO_GHOST'
        if outcome == 'REJECT':
            return False, reason, diff_image, aperture
        return True, reason, diff_image, aperture
        
    except Exception as e:
        # ARGON_DECISIONS item 29.2: None means "not evaluated"; the caller ends the host ERROR instead of
        # REJECT_TPF_PIXEL, because no pixel test ran.
        return None, f"TPF read error: {str(e)[:40]}", None, None


def _finite_number(value):
    return value is not None and np.isfinite(value)


def sigma_p_ref_combined(t, y, dy, p_ref, t0_ref, t14_ref):
    """ARGON_DECISIONS items 36.1 and 42: sigma_P,ref, the refined-period uncertainty for the SCI-74 diagnostic.

    The item 12 formula recomputed on the combined discovery and archival light curve at the refined ephemeris:
    SNR_comb is the weighted box SNR (depth / error of vr_box_stats) at (P_ref, T0_ref, T14_ref);
    sigma_T0,ref = sqrt((0.5 T14_ref / max(SNR_comb, 5))^2 + dt_grid^2 / 12 + (0.08 T14_ref)^2);
    N_cycles,comb = max(1, (max(t) - min(t)) / P_ref); sigma_P,ref = sqrt(12) sigma_T0,ref / N_cycles,comb.
    The observed transit count (distinct epochs with a cadence inside |phase| < 0.5 T14_ref, the box window) is recorded
    only; SNR_comb already counts all transits. Diagnostic only: nothing here feeds a decision, and an exception is
    recorded as NOT_DEFINED_ERROR, never raised into the archival gate."""
    try:
        return _sigma_p_ref_combined(t, y, dy, p_ref, t0_ref, t14_ref)
    except Exception as exc:
        return dict(status="NOT_DEFINED_ERROR", error=type(exc).__name__)


def _sigma_p_ref_combined(t, y, dy, p_ref, t0_ref, t14_ref):
    out = dict(status="NOT_DEFINED_INVALID_EPHEMERIS",
               p_ref_d=float(p_ref) if _finite_number(p_ref) else None,
               t0_ref_btjd=float(t0_ref) if _finite_number(t0_ref) else None,
               t14_ref_d=float(t14_ref) if _finite_number(t14_ref) else None,
               snr_comb=None, sigma_t0_ref_d=None, sigma_p_ref_d=None, baseline_comb_d=None, n_cycles_comb=None,
               n_transits_observed=None)
    if out["p_ref_d"] is None or out["p_ref_d"] <= 0 or out["t0_ref_btjd"] is None \
            or out["t14_ref_d"] is None or out["t14_ref_d"] <= 0:
        return out
    p, t0, t14 = out["p_ref_d"], out["t0_ref_btjd"], out["t14_ref_d"]
    t = np.asarray(t, float)
    depth, err, _ = vr_box_stats(t, y, dy, p, t0, t14)
    if not (_finite_number(depth) and _finite_number(err) and err > 0):
        out["status"] = "NOT_DEFINED_NO_BOX_SNR"
        return out
    snr = float(depth / err)
    sigma_t0 = float(np.sqrt((0.5 * t14 / max(snr, 5.0)) ** 2 + VR_DT_GRID ** 2 / 12.0 + (0.08 * t14) ** 2))
    baseline = float(np.max(t) - np.min(t))
    n_cyc = max(1.0, baseline / p)
    tau = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    in_tr = np.abs(tau) < 0.5 * t14
    out.update(status="DEFINED", snr_comb=snr, sigma_t0_ref_d=sigma_t0,
               sigma_p_ref_d=float(np.sqrt(12.0) * sigma_t0 / n_cyc), baseline_comb_d=baseline,
               n_cycles_comb=float(n_cyc),
               n_transits_observed=int(np.unique(np.round((t[in_tr] - t0) / p)).size))
    return out


def sci78_period_offsets(p_ref, p_bls, sigma_p_disc_d, sigma_p_ref_d, p_cat=None, sigma_p_cat_d=None, n_sigma=3.5):
    """ARGON_DECISIONS items 36.2 and 42.3 (SCI-78): refined-period offsets in units of sigma, diagnostic only.

    |P_ref - P_bls| is divided by sigma_P,disc. |P_ref - P_cat| is divided by sqrt(sigma_P,ref^2 + sigma_P,cat^2) for the
    "more than n_sigma" share, and also by sigma_P,ref and by sigma_P,disc alone. P_cat is a catalog period (M2) or an
    injected truth period; pass sigma_p_cat_d=0.0 for an exact truth. A ratio with a missing or non-positive
    denominator is None."""
    def ratio(num, den):
        return float(num / den) if _finite_number(num) and _finite_number(den) and den > 0 else None

    def above(r):
        return bool(r > n_sigma) if r is not None else None
    d_bls = abs(p_ref - p_bls) if _finite_number(p_ref) and _finite_number(p_bls) else None
    out = dict(n_sigma=float(n_sigma), bls_offset_d=d_bls, bls_offset_disc_sigma=ratio(d_bls, sigma_p_disc_d))
    out["bls_above_n_sigma"] = above(out["bls_offset_disc_sigma"])
    if p_cat is None:
        return out
    d_cat = abs(p_ref - p_cat) if _finite_number(p_ref) and _finite_number(p_cat) else None
    comb = (float(np.sqrt(sigma_p_ref_d ** 2 + sigma_p_cat_d ** 2))
            if _finite_number(sigma_p_ref_d) and _finite_number(sigma_p_cat_d) and sigma_p_cat_d >= 0 else None)
    out.update(p_cat_d=float(p_cat), sigma_p_cat_d=sigma_p_cat_d, cat_offset_d=d_cat,
               cat_offset_combined_sigma=ratio(d_cat, comb), cat_offset_ref_sigma=ratio(d_cat, sigma_p_ref_d),
               cat_offset_disc_sigma=ratio(d_cat, sigma_p_disc_d))
    out["cat_above_n_sigma"] = above(out["cat_offset_combined_sigma"])
    return out


def sci74_secondary_stability(t, f, p_ref, t0, dur, depth_ppm, sec_ref, grid_step_d, sigma_p_disc_d, p_bls,
                              grid_source=None, sigma_p_ref_info=None):
    """Item 31.4 (SCI-74) diagnostic: circular-zone secondary SNR at P_ref, at P_ref +/- one actual item 18 grid step
    and at P_ref +/- sigma_P,ref.

    sigma_p_ref_info is the result of sigma_p_ref_combined (items 36.1 and 42); it is passed only for a refined
    ephemeris. Without a DEFINED sigma_P,ref (Mode 1 projection, a refinement fallback, or no box SNR) the sigma_P,ref
    points are absent and the result is PARTIAL. The discovery Cramer-Rao period sigma projected to the archival
    baseline (the corridor sigma) keeps its own points (snr_sec_at_sigma_p_disc), as a different diagnostic. The frozen
    decision is not changed: P_ref is the value the archival gate used, and the other points are reported only."""
    finite = _finite_number
    ref_info = sigma_p_ref_info if sigma_p_ref_info is not None else dict(status="NOT_APPLICABLE_NO_REFINEMENT")
    sigma_p_ref_d = ref_info.get("sigma_p_ref_d") if ref_info.get("status") == "DEFINED" else None
    out = dict(p_ref_d=float(p_ref), t0_btjd=float(t0), grid_step_d=float(grid_step_d) if finite(grid_step_d) else None,
               grid_step_source=grid_source,
               sigma_p_ref_status=ref_info.get("status"),
               sigma_p_ref=ref_info,
               sigma_p_disc_projected_d=float(sigma_p_disc_d) if finite(sigma_p_disc_d) else None,
               z_crit_circ=float(sec_ref["z_crit_circ"]) if finite(sec_ref.get("z_crit_circ")) else None,
               refinement_offset_disc_sigma=(float((p_ref - p_bls) / sigma_p_disc_d)
                                             if finite(sigma_p_disc_d) and sigma_p_disc_d > 0 else None),
               points={})
    offsets = [("P_ref", 0.0)]
    if out["grid_step_d"] is not None and out["grid_step_d"] > 0:
        offsets += [("P_ref-step", -out["grid_step_d"]), ("P_ref+step", out["grid_step_d"])]
    if out["sigma_p_disc_projected_d"] is not None and out["sigma_p_disc_projected_d"] > 0:
        offsets += [("P_ref-disc_sigma", -out["sigma_p_disc_projected_d"]),
                    ("P_ref+disc_sigma", out["sigma_p_disc_projected_d"])]
    if finite(sigma_p_ref_d) and sigma_p_ref_d > 0:
        offsets += [("P_ref-ref_sigma", -float(sigma_p_ref_d)), ("P_ref+ref_sigma", float(sigma_p_ref_d))]
    for name, delta in offsets:
        period = float(p_ref + delta)
        if delta == 0.0:
            snr = sec_ref.get("circ_snr")
        else:
            details = {}
            try:
                _scan_full_orbit_secondary_eclipse_cp(t, f, period, t0, dur, depth_ppm, details=details)
            except Exception as exc:
                out["points"][name] = dict(period_d=period, circ_snr=None, error=type(exc).__name__)
                continue
            snr = details.get("circ_snr")
        out["points"][name] = dict(period_d=period, circ_snr=float(snr) if finite(snr) else None)
    zc = out["z_crit_circ"]

    def flip(names):
        vals = [out["points"][n]["circ_snr"] for n in names if n in out["points"]]
        if len(vals) != len(names) or any(v is None for v in vals) or zc is None:
            return None
        return bool(max(vals) >= zc and min(vals) < zc)
    step_names = ["P_ref", "P_ref-step", "P_ref+step"]
    out["step_flip"] = flip(step_names)
    out["disc_sigma_flip"] = flip(step_names + ["P_ref-disc_sigma", "P_ref+disc_sigma"])
    # Item 31.4: the flip over P_ref, the two step points and the two sigma_P,ref points.
    out["ref_sigma_flip"] = flip(step_names + ["P_ref-ref_sigma", "P_ref+ref_sigma"]) \
        if "P_ref-ref_sigma" in out["points"] else None

    def pair(minus, plus):
        if minus not in out["points"]:
            return None
        return dict(minus=out["points"][minus]["circ_snr"], plus=out["points"][plus]["circ_snr"])
    out["snr_sec_at_sigma_p_disc"] = pair("P_ref-disc_sigma", "P_ref+disc_sigma")
    out["snr_sec_at_sigma_p_ref"] = pair("P_ref-ref_sigma", "P_ref+ref_sigma")
    out["sci78"] = sci78_period_offsets(p_ref, p_bls, sigma_p_disc_d, sigma_p_ref_d)
    if out["step_flip"] is None:
        out["status"] = "NOT_AVAILABLE"
    elif out["ref_sigma_flip"] is None:
        out["status"] = "PARTIAL_SIGMA_P_REF_NOT_DEFINED"
    else:
        out["status"] = "COMPLETE"
    ref = out["points"]["P_ref"]["circ_snr"]
    out["near_threshold"] = bool(abs(ref - zc) <= 0.5) if ref is not None and zc is not None else None
    return out


# S3.3: the legacy archival gate is retired; this is the accepted Cp gate (PORT-CP-01), the only archival gate.
# v9.3 P2a (aldebaran_core): off by default, so RC2_SWITCHES (the v9.2.0 release defaults) is unchanged.
V93_SWITCH_NAMES = frozenset({'V93_PREPROCESS', 'V93_BIWEIGHT', 'V93_SEARCH_GRID', 'V93_SCALE_SDE', 'V93_ENGINE_BLS',
                              'V93_ENGINE_TLS', 'V93_ENGINE_TLS_MAD', 'V93_ENGINE_BLS_TLS', 'V93_MULTISECTOR_JOINT',
                              'V93_REDNOISE_VETTING', 'V93_TOI_RESONANCE_T0', 'V93_FULL_T14_DEPTH',
                              'V93_ZOE_2VS1', 'V93_DIFF_IMAGE_CENTROID', 'V93_GAIA_SOFT_FLAGS',
                              'V93_DIFF_GAUSS_CENTROID', 'V93_MODEL_SHIFT', 'V93_LOTO_DOMINANCE',
                              'V93_SWEET_P2', 'V93_CORE_VS_HALO', 'V93_SINGLE_SECTOR_GREY_REVIEW'})
# A(b) (V93_SINGLE_SECTOR_GREY_REVIEW, off by default): a single-sector-only CANDIDATE with 6.5 <= SDE < 7.5 ends
# REVIEW_SINGLE_SECTOR_GREY_ZONE. The 6.5 floor is the existing archival gate (below it the peak is rejected).
# Multi-sector joint hosts keep the calibrated V93_MULTISECTOR_SDE_THRESHOLD and are never touched by this switch.
SINGLE_SECTOR_GREY_LOW, SINGLE_SECTOR_GREY_HIGH = 6.5, 7.5


def single_sector_grey_zone(sde: float, archival_status: str) -> bool:
    """True for a single-sector-only archival pass whose SDE lies in the A(b) grey zone [6.5, 7.5)."""
    return (archival_status == 'Single-Sector_Only' and np.isfinite(sde)
            and SINGLE_SECTOR_GREY_LOW <= float(sde) < SINGLE_SECTOR_GREY_HIGH)


V93_GAIA_CACHE_PATH = os.environ.get("ALDEBARAN_V93_GAIA_CACHE") or None
V93_GAIA_CACHE_SHA256 = os.environ.get("ALDEBARAN_V93_GAIA_CACHE_SHA256") or None
V93_SINGLE_SDE_THRESHOLD = None  # optional override for single-sector SDE gate; defaults to 6.0 when unset
V93_MULTISECTOR_SDE_THRESHOLD = None  # no default: V93_MULTISECTOR_JOINT fails closed until the S5 calibration sets it
V93_JOINT_MAX_SECTORS, V93_JOINT_MAX_SPAN_DAYS = 10, 400.0
RC2_SWITCH_NAMES = frozenset({'A2', 'ARCHIVAL_COVERAGE', 'V_SHAPE_FLAG', 'DEPTH_UPPER', 'DEPTH_FULL_T14'}) | V93_SWITCH_NAMES
# Locked v0.9.3 Cell A production profile (matches agent_exchange/v93_p2/runs8_10/run08_cell_a/config_cell_a.json)
V93_CELL_A_SWITCHES = frozenset({
    'A2', 'ARCHIVAL_COVERAGE', 'DEPTH_UPPER', 'V_SHAPE_FLAG',
    'V93_PREPROCESS', 'V93_BIWEIGHT', 'V93_SEARCH_GRID', 'V93_SCALE_SDE',
    'V93_ENGINE_BLS', 'V93_MULTISECTOR_JOINT', 'V93_REDNOISE_VETTING',
    'V93_TOI_RESONANCE_T0', 'V93_FULL_T14_DEPTH', 'V93_ZOE_2VS1',
    'V93_DIFF_IMAGE_CENTROID', 'V93_GAIA_SOFT_FLAGS', 'V93_MODEL_SHIFT',
    'V93_LOTO_DOMINANCE',
})
V93_CELL_A_MULTISECTOR_SDE = 8.5
# v9.2 RC2 release defaults: the combination selected in ARGON_DECISIONS item 50.4 (calibrated on S5, item 51.3).
RC2_SWITCHES = frozenset({'A2', 'ARCHIVAL_COVERAGE', 'V_SHAPE_FLAG', 'DEPTH_UPPER'})
RC2_RECORD_ALL_GATES = False


def _single_sde_threshold():
    if V93_SINGLE_SDE_THRESHOLD is not None:
        return float(V93_SINGLE_SDE_THRESHOLD)
    env_val = os.environ.get('V93_SINGLE_SDE_THRESHOLD')
    return float(env_val) if env_val is not None else None


def _multisector_sde_threshold():
    if V93_MULTISECTOR_SDE_THRESHOLD is not None:
        return float(V93_MULTISECTOR_SDE_THRESHOLD)
    env_val = os.environ.get('V93_MULTISECTOR_SDE_THRESHOLD')
    return float(env_val) if env_val is not None else None


def rc2_switches():
    switches = frozenset(RC2_SWITCHES)
    unknown = switches - RC2_SWITCH_NAMES
    if unknown:
        raise ValueError(f"Unknown RC2 switches: {sorted(unknown)}")
    if len(switches & {'V93_ENGINE_BLS', 'V93_ENGINE_TLS', 'V93_ENGINE_TLS_MAD', 'V93_ENGINE_BLS_TLS'}) > 1:
        raise ValueError("V93_ENGINE_BLS, V93_ENGINE_TLS, V93_ENGINE_TLS_MAD and V93_ENGINE_BLS_TLS are mutually exclusive")
    if 'V93_MULTISECTOR_JOINT' in switches and _multisector_sde_threshold() is None:
        raise ValueError("V93_MULTISECTOR_JOINT needs V93_MULTISECTOR_SDE_THRESHOLD (calibrated, no default)")
    return switches


def apply_v93_cell_a_profile(
    *,
    gaia_cache_path: Optional[str] = None,
    gaia_cache_sha256: Optional[str] = None,
    record_all_gates: bool = True,
) -> dict:
    """Activate the locked 18-switch v0.9.3 Cell A production profile + Sector 108 hold (P1-02, R3-03)."""
    global RC2_SWITCHES, RC2_RECORD_ALL_GATES, V93_MULTISECTOR_SDE_THRESHOLD, PROTECTED_SECTORS
    global V93_GAIA_CACHE_PATH, V93_GAIA_CACHE_SHA256
    RC2_SWITCHES = frozenset(V93_CELL_A_SWITCHES)
    RC2_RECORD_ALL_GATES = bool(record_all_gates)
    V93_MULTISECTOR_SDE_THRESHOLD = float(V93_CELL_A_MULTISECTOR_SDE)
    PROTECTED_SECTORS = frozenset(PROTECTED_SECTORS) | frozenset({108})
    if gaia_cache_path is not None:
        V93_GAIA_CACHE_PATH = str(gaia_cache_path)
    if gaia_cache_sha256 is not None:
        V93_GAIA_CACHE_SHA256 = str(gaia_cache_sha256)
    sw = rc2_switches()
    return {
        "rc2_switches": sorted(sw),
        "v93_multisector_sde_threshold": float(V93_MULTISECTOR_SDE_THRESHOLD),
        "v93_single_sde_threshold": _single_sde_threshold(),
        "rc2_record_all_gates": bool(RC2_RECORD_ALL_GATES),
        "protected_sectors": sorted(PROTECTED_SECTORS),
        "v93_gaia_cache_path": V93_GAIA_CACHE_PATH,
        "v93_gaia_cache_sha256": V93_GAIA_CACHE_SHA256,
    }


# P1-02: honor ALDEBARAN_V93_PROFILE=1 at import time so CLI/PBS launchers actually run Cell A.
if os.environ.get("ALDEBARAN_V93_PROFILE", "").strip().lower() in ("1", "true", "yes"):
    apply_v93_cell_a_profile(
        gaia_cache_path=V93_GAIA_CACHE_PATH,
        gaia_cache_sha256=V93_GAIA_CACHE_SHA256,
        record_all_gates=True,
    )


def _archival_fallback_diag(sde_curr, products_failed, fallback_reason, failure_state=None, n_sectors=0,
                            sectors_str="None", sectors=None, products=None):
    """Diagnostics of an archival result that confirms nothing (C7: one builder for the four fallbacks): no refined
    ephemeris, the discovery SDE, and the sectors and products as far as they got. sectors and products are
    (requested, attempted, used) lists; failure_state, when given, is the item 31.6 host status."""
    sectors, products = sectors or ([], [], []), products or ([], [], [])
    diag = {
        "n_archival_sectors": n_sectors,
        "archival_sectors_str": sectors_str,
        "refined_p": np.nan,
        "refined_t0": np.nan,
        "archival_snr": np.nan,
        "est_multi_sde_proxy": float(sde_curr),
        "multi_sde": float(sde_curr),
        "arch_bin_centers": None,
        "arch_bin_means": None,
        "n_trials": 1,
        "snr_crit": 2.4,
        "is_projected_strict": True,
        "delta_t_arch_days": 0.0,
        "sigma_p_sec": np.nan,
        "sigma_t0_sec": np.nan,
        "archival_sectors_requested": sectors[0],
        "archival_sectors_attempted": sectors[1],
        "archival_sectors_used": sectors[2],
        "archival_products_requested": products[0],
        "archival_products_attempted": products[1],
        "archival_products_used": products[2],
        "archival_products_failed": products_failed,
        "ephemeris_source": "DISCOVERY_SINGLE_SECTOR",
        "ephemeris_status": "FALLBACK_DISCOVERY",
        "ephemeris_fallback_reason": fallback_reason,
    }
    if failure_state:
        diag["archival_failure_state"] = failure_state
    return diag


class _ArchivalProductError(Exception):
    """One archival product failed; stage names the step, the cause is the original exception."""

    def __init__(self, stage):
        super().__init__(stage)
        self.stage = stage


ARCHIVAL_EXPTIME_S, ARCHIVAL_EXPTIME_TOL_S = 120.0, 5.0


def _archival_value(value, seconds=False):
    """One concrete str or float from a product or light-curve field, or None when absent or not concrete
    (unconfigured test doubles fall through to None). One-element lists and arrays are unwrapped."""
    if seconds and isinstance(value, np.ndarray) and getattr(value, "unit", None) is not None:
        value = value.to("s").value
    if isinstance(value, (list, tuple, np.ndarray)):
        value = np.ravel(np.asarray(value, dtype=object))
        if value.size != 1:
            return None
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode("ascii", "replace")
    if isinstance(value, str):
        return None if seconds else value.strip()
    if seconds and isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        return float(value)
    return None


def _validate_archival_spoc_120s(product, lc_obj=None):
    """V93-W0-1 engineering guard: an archival product is a 120 s SPOC light curve. Raises ValueError on a concrete
    author other than SPOC or a concrete cadence outside 120 +- 5 s (exptime, t_exptime, TIMEDEL). Absent values are
    not judged; the archival query itself already asks MAST for author SPOC and exptime 120."""
    meta = getattr(lc_obj, "meta", None) if lc_obj is not None else None
    meta = meta if isinstance(meta, dict) else {}
    authors = [_archival_value(getattr(product, "author", None)), _archival_value(meta.get("AUTHOR"))]
    exptimes = [_archival_value(getattr(product, "exptime", None), seconds=True),
                _archival_value(getattr(product, "t_exptime", None), seconds=True)]
    timedel = _archival_value(meta.get("TIMEDEL"), seconds=True)
    exptimes.append(None if timedel is None else timedel * 86400.0)
    for author in authors:
        if author is not None and author.upper() != "SPOC":
            raise ValueError(f"ARCHIVAL_NON_SPOC_PRODUCT: author {author!r}")
    for exptime in exptimes:
        if exptime is not None and not abs(exptime - ARCHIVAL_EXPTIME_S) <= ARCHIVAL_EXPTIME_TOL_S:
            raise ValueError(f"ARCHIVAL_NON_120S_EXPTIME: {exptime:.3f} s")


def _validate_crowdsap_value(meta, min_crowdsap: float = 0.70) -> tuple:
    """R2-11: Unified CROWDSAP policy for both _joint_extend and _prepare_archival_product.

    Returns (ok, numeric_value_or_None, reason).
    - Missing / None CROWDSAP metadata is treated consistently as absent (ok=True, None, 'ABSENT').
    - Explicit booleans, non-numeric strings, non-finite values, < min_crowdsap, or > 1.0 are rejected.
    """
    if not isinstance(meta, dict) or "CROWDSAP" not in meta or meta.get("CROWDSAP") is None:
        return True, None, "ABSENT"
    raw = meta.get("CROWDSAP")
    if isinstance(raw, (bool, np.bool_)):
        return False, None, f"INVALID_BOOL:{raw!r}"
    try:
        val = float(raw)
    except Exception:
        return False, None, f"NON_NUMERIC:{raw!r}"
    if (not np.isfinite(val)) or val < float(min_crowdsap) or val > 1.0:
        return False, (val if np.isfinite(val) else None), f"OUT_OF_RANGE:{val!r}"
    return True, val, "OK"


def _prepare_archival_product(product, tic_id, known_transits):
    """Download, extract, clip and detrend one archival product (C7 stage of verify_multi_epoch). Returns the time,
    raw flux, normalized error and normalized flux, without the known-transit cadences. Raises _ArchivalProductError
    with the failed stage (PRODUCT_CONTRACT, DOWNLOAD, EXTRACTION, CLIPPING or DETRENDING)."""
    stage = "PRODUCT_CONTRACT"
    try:
        _validate_archival_spoc_120s(product)
        stage = "DOWNLOAD"
        lc_p = safe_download(product, tic_id, download_all=False,
                             **({'quality_bitmask': v93_pre.QUALITY_DEFAULT_BITMASK} if 'V93_PREPROCESS' in rc2_switches() else {}))
        if lc_p is None:
            raise ValueError("safe_download returned None")
        stage = "PRODUCT_CONTRACT"
        _validate_archival_spoc_120s(product, lc_p)
        _c_ok, _c_val, _c_reason = _validate_crowdsap_value(getattr(lc_p, "meta", None), min_crowdsap=0.70)
        if not _c_ok:
            raise ValueError(f"ARCHIVAL_INVALID_OR_LOW_CROWDSAP: {_c_reason}")

        stage = "EXTRACTION"
        _sw = rc2_switches()
        tp, fp, ferrp, _, _, _ = extract_and_stitch_arrays([lc_p], edge_trim_days=0.10,
                                                           **({'v93_preprocess': True} if 'V93_PREPROCESS' in _sw else {}))
        if tp is None or len(tp) == 0:
            raise ValueError("Extracted arrays empty or None")
        if np.any(~np.isfinite(tp)) or np.any(~np.isfinite(fp)) or np.any(~np.isfinite(ferrp)):
            raise ValueError("Extracted arrays contain non-finite values")

        stage = "CLIPPING"
        if 'V93_PREPROCESS' in _sw:
            tp_c, fp_c, ferrp_c = tp, fp, ferrp  # flares are clipped on the detrended residuals below
        else:
            tp_c, fp_c, ferrp_c = clip_upper_outliers(tp, fp, ferrp)
        if tp_c is None or len(tp_c) == 0:
            raise ValueError("Empty arrays after outlier clipping")

        stage = "DETRENDING"
        in_known_arch = None
        if known_transits:
            _arch_mask = compute_known_transit_mask(tp_c, known_transits)
            if np.any(_arch_mask) and np.any(~_arch_mask):
                in_known_arch = _arch_mask
                fp_for_trend = fp_c.copy()
                fp_for_trend[in_known_arch] = np.interp(
                    tp_c[in_known_arch], tp_c[~in_known_arch], fp_c[~in_known_arch]
                )
                tr_init = _detrend(tp_c, fp_for_trend, None, _sw)
            else:
                tr_init = _detrend(tp_c, fp_c, None, _sw)
        else:
            tr_init = _detrend(tp_c, fp_c, None, _sw)
        if tr_init is None or len(tr_init) != len(tp_c):
            raise ValueError("Detrending returned invalid trend")
        if np.any(~np.isfinite(tr_init)) or np.any(tr_init <= 0):
            raise ValueError("Trend contains non-finite or non-positive values")

        norm_f = fp_c / tr_init
        norm_ferr = ferrp_c / tr_init
        if 'V93_PREPROCESS' in _sw:
            _k = v93_pre.flare_keep(norm_f)
            tp_c, fp_c, ferrp_c, norm_f, norm_ferr = tp_c[_k], fp_c[_k], ferrp_c[_k], norm_f[_k], norm_ferr[_k]
            in_known_arch = in_known_arch[_k] if in_known_arch is not None else None
        if np.any(~np.isfinite(norm_f)) or np.any(~np.isfinite(norm_ferr)):
            raise ValueError("Normalized flux or error contains non-finite values")

        if in_known_arch is not None:
            keep_arch = ~in_known_arch
            return tp_c[keep_arch], fp_c[keep_arch], norm_ferr[keep_arch], norm_f[keep_arch]
        return tp_c, fp_c, norm_ferr, norm_f
    except Exception as exc:
        raise _ArchivalProductError(stage) from exc


JOINT_MIN_IN_TRANSIT_CADENCES = 3     # item 57.3(c): finite in-transit cadences a stitched sector needs to count as support
JOINT_MIN_SUPPORT_SECTORS = 2


def _joint_support_sectors(t, flat_f, sector_id, best_p, best_t0, best_dur):
    """Item 57.3(c): the stitched sectors with at least 3 finite in-transit (|phase| < 0.45 T14) cadences of the
    discovery light curve at the candidate ephemeris. sector_id is aligned with t (host.sector_id_bls)."""
    phase = fold_phase_centered(np.asarray(t, float), best_t0, best_p, in_days=True)
    hit = (np.abs(phase) < 0.45 * best_dur) & np.isfinite(flat_f)
    sec = np.asarray(sector_id)
    return sorted(int(s) for s in np.unique(sec[hit]) if int(np.sum(hit & (sec == s))) >= JOINT_MIN_IN_TRANSIT_CADENCES)


def verify_multi_epoch(
    tic_id: str,
    current_sector: int,
    t_curr: np.ndarray,
    flat_f_curr: np.ndarray,
    flat_ferr_curr: np.ndarray,
    best_p: float,
    best_t0: float,
    best_dur: float,
    depth_ppm_curr: float,
    sde_curr: float,
    known_transits: Optional[list] = None,
    exclude_sectors: frozenset = frozenset(),
    sector_id=None,
    _joint_checked: bool = False,
) -> tuple:
    """Archival multi-epoch gate (Cp). Returns (ok, status, diagnostics).

    ok is True (pass or REVIEW_ hold), False (reject) or None. None means the archival evidence could not be
    evaluated (ARGON_DECISIONS item 31.6); diagnostics["archival_failure_state"] then gives the host status:
    INCOMPLETE_ARCHIVAL_UNAVAILABLE when the query fails, when no product could be confirmed as another sector, or
    when every requested product fails to download or prepare; ERROR when the evaluation raises after the data are
    loaded. The SDE 6.5 single-sector rule applies only after a successful query that confirms zero archival sectors.
    """
    products_requested = []
    sectors_requested = []
    products_attempted = []
    sectors_attempted = []
    products_used = []
    sectors_used = []
    products_failed = []

    # Item 63.6 (Q59.6): compute local stitched support before Stage 0 so Stage-0 query failure and unreadable-sector
    # failure also preserve joint_supported_sectors in diagnostics without altering offline behavior.
    _supp = None
    if len(exclude_sectors) >= 2 and sector_id is not None:
        _supp = _joint_support_sectors(t_curr, flat_f_curr, sector_id, best_p, best_t0, best_dur)

    # Stage 0: Archival search query
    try:
        all_search = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=120)
    except Exception as exc:
        logger.warning("Archival search query failed for TIC %s (%s)", tic_id, exc)
        products_failed.append({
            "product_id": "UNAVAILABLE",
            "sector": int(current_sector),
            "stage": "QUERY",
            "reason": f"{type(exc).__name__}: {str(exc)}"[:150]
        })
        diag_info = _archival_fallback_diag(sde_curr, products_failed, f"ARCHIVAL_QUERY_FAILED: {type(exc).__name__}",
                                            "INCOMPLETE_ARCHIVAL_UNAVAILABLE")
        if _supp is not None:
            diag_info["joint_supported_sectors"] = list(_supp)
        # Item 31.6: a failed query confirms nothing, so the single-sector rule does not apply at any SDE.
        return None, f"archival query failed ({type(exc).__name__})", diag_info

    prior_indices = []
    prior_sec_nums = []
    for i, row in enumerate(all_search):
        try:
            mission_val = row.mission[0] if isinstance(row.mission, (list, tuple, np.ndarray)) else row.mission
            sec_num = int(str(mission_val).split()[-1])
        except Exception as exc:
            sec_num = -1
            # Item 29: a product whose sector cannot be read is recorded, not dropped silently.
            products_failed.append({
                "product_id": _get_stable_product_id(row, -1, i),
                "sector": -1,
                "stage": "SECTOR_PARSE",
                "reason": f"{type(exc).__name__}: {str(exc)}"[:150]
            })
        if sec_num != current_sector and sec_num > 0 and sec_num not in exclude_sectors and sec_num not in PROTECTED_SECTORS:
            prior_indices.append(i)
            prior_sec_nums.append(sec_num)

    # Item 57.3(c), item 60 (Q56.1), and item 63.6 (Q59.6): with sector ids the joint set is no longer confirmed by
    # construction. External prior_indices are an active falsification gate, so any external failure (ok_x is None)
    # stays INCOMPLETE_ARCHIVAL_UNAVAILABLE at all len(_supp) while preserving joint_supported_sectors in diag_x.
    if _supp is not None and len(prior_indices) > 0 and not _joint_checked:
        ok_x, st_x, diag_x = verify_multi_epoch(
            tic_id, current_sector, t_curr, flat_f_curr, flat_ferr_curr, best_p, best_t0, best_dur, depth_ppm_curr,
            sde_curr, known_transits=known_transits, exclude_sectors=exclude_sectors, sector_id=sector_id, _joint_checked=True)
        _ext = bool(ok_x) and str(st_x).startswith("Confirmed_in_Sectors_")
        # A borderline single-sector verdict of the external run (P3-4) is not an archival reject: the combined support decides.
        _borderline = ok_x is False and str(st_x).startswith("Single-sector only and borderline SDE")
        if ((ok_x is False and not _borderline)
                or (ok_x is None)
                or (ok_x and not _ext and not str(st_x).startswith("Single-Sector_Only"))):
            if ok_x is None and isinstance(diag_x, dict):
                diag_x = dict(diag_x, joint_supported_sectors=list(_supp))
            return ok_x, st_x, diag_x                        # an external REJECT_ARCHIVAL (M4(d)), unavailable evidence or REVIEW hold stands
        _ext_secs = {int(x) for x in st_x[len("Confirmed_in_Sectors_"):].split(",") if x} if _ext else set()
        _all = sorted(set(_supp) | _ext_secs)
        # P2C2A-ORCH-P2-1: the external archival evidence (archival_snr, refined ephemeris, products, secondary reason) is kept
        _base = dict(diag_x) if isinstance(diag_x, dict) else _archival_fallback_diag(sde_curr, products_failed, "MULTISECTOR_JOINT_SEARCH")
        if len(_all) >= JOINT_MIN_SUPPORT_SECTORS:
            _own = [s for s in _all if s != int(current_sector)] or _all[1:]
            _str = ",".join(str(x) for x in _own)
            return True, f"Confirmed_in_Sectors_{_str}", dict(
                _base, n_archival_sectors=len(_own), archival_sectors_str=_str, joint_supported_sectors=list(_supp))
        return True, "REVIEW_JOINT_SINGLE_SECTOR_SUPPORT", dict(
            _base, ephemeris_fallback_reason="JOINT_SINGLE_SECTOR_SUPPORT_ONLY", joint_supported_sectors=list(_supp))
    if _supp is not None and not prior_indices and not products_failed:
        if len(_supp) >= JOINT_MIN_SUPPORT_SECTORS:
            _own = [s for s in _supp if s != int(current_sector)]
            _str = ",".join(str(x) for x in _own)
            return True, f"Confirmed_in_Sectors_{_str}", dict(_archival_fallback_diag(
                sde_curr, products_failed, "MULTISECTOR_JOINT_SEARCH", n_sectors=len(_own), sectors_str=_str,
                sectors=(_own, _own, _own)), joint_supported_sectors=list(_supp))
        return True, "REVIEW_JOINT_SINGLE_SECTOR_SUPPORT", dict(_archival_fallback_diag(
            sde_curr, products_failed, "JOINT_SINGLE_SECTOR_SUPPORT_ONLY"), joint_supported_sectors=list(_supp))
    if _supp is None and len(exclude_sectors) >= 2:
        _joint_prior = sorted(int(s) for s in exclude_sectors if int(s) != int(current_sector))
        _joint_str = ",".join(str(s) for s in _joint_prior)
        _diag_joint = _archival_fallback_diag(sde_curr, products_failed, "MULTISECTOR_JOINT_SEARCH",
                                              n_sectors=len(_joint_prior), sectors_str=_joint_str,
                                              sectors=(_joint_prior, _joint_prior, _joint_prior))
        return True, f"Confirmed_in_Sectors_{_joint_str}", _diag_joint

    if len(prior_indices) == 0:
        if products_failed:
            # Item 31.6: a product whose sector cannot be read may be an archival sector, so zero archival sectors
            # is not confirmed and the single-sector rule does not apply.
            diag_no_prior = _archival_fallback_diag(sde_curr, products_failed, "ARCHIVAL_SECTOR_UNCONFIRMED",
                                                    "INCOMPLETE_ARCHIVAL_UNAVAILABLE")
            if _supp is not None:
                diag_no_prior["joint_supported_sectors"] = list(_supp)
            return (None, f"no archival sector confirmed; {len(products_failed)} "
                          f"product(s) with an unreadable sector", diag_no_prior)
        diag_no_prior = _archival_fallback_diag(sde_curr, products_failed, "SINGLE_SECTOR_ONLY_NO_PRIOR")
        if sde_curr < 6.5:
            return False, f"Single-sector only and borderline SDE ({sde_curr:.1f} < 6.5)", diag_no_prior
        return True, "Single-Sector_Only", diag_no_prior

    if 'V93_MULTISECTOR_JOINT' in rc2_switches():
        # SCI-66: the 3-sector cap is lifted; up to 12 sectors nearest the discovery sector (the joint set is excluded)
        _near = sorted(range(len(prior_indices)), key=lambda j: (abs(prior_sec_nums[j] - current_sector), prior_sec_nums[j]))[:12]
        chosen_idx = [prior_indices[j] for j in sorted(_near)]
    else:
        chosen_idx = prior_indices[-3:]
    chosen_secs = [prior_sec_nums[i] for i, idx in enumerate(prior_indices) if idx in chosen_idx]

    products_requested = [_get_stable_product_id(all_search[idx], sec, idx) for idx, sec in zip(chosen_idx, chosen_secs)]
    sectors_requested = sorted(list(dict.fromkeys(chosen_secs)))

    t_raw_list, f_raw_list, ferr_raw_list, f_init_list = [], [], [], []
    for idx, sec_num in zip(chosen_idx, chosen_secs):
        pid = _get_stable_product_id(all_search[idx], sec_num, idx)
        products_attempted.append(pid)
        if sec_num not in sectors_attempted:
            sectors_attempted.append(sec_num)
        try:
            tp, fp, ferrp, f_norm = _prepare_archival_product(all_search[idx], tic_id, known_transits)
        except _ArchivalProductError as err:
            exc = err.__cause__
            products_failed.append({
                "product_id": pid,
                "sector": int(sec_num),
                "stage": err.stage,
                "reason": f"{type(exc).__name__}: {str(exc)}"[:150]
            })
            continue
        t_raw_list.append(tp)
        f_raw_list.append(fp)
        ferr_raw_list.append(ferrp)
        f_init_list.append(f_norm)
        products_used.append(pid)
        sectors_used.append(sec_num)

    if not t_raw_list:
        diag_all_failed = _archival_fallback_diag(
            sde_curr, products_failed, "ARCHIVAL_DOWNLOAD_OR_PREPARATION_FAILED", "INCOMPLETE_ARCHIVAL_UNAVAILABLE",
            sectors=(sectors_requested, sorted(list(dict.fromkeys(sectors_attempted))), []),
            products=(products_requested, products_attempted, []))
        # Item 31.6: archival products exist but none could be read, at every SDE.
        return (None, f"all {len(products_attempted)} archival product(s) failed to "
                      f"download or prepare", diag_all_failed)

    unique_secs_used = sorted(list(dict.fromkeys(sectors_used)))
    n_used_secs = len(unique_secs_used)
    used_secs_str = ",".join(str(s) for s in unique_secs_used)

    # Stage 5: Combined multi-sector concatenation, detrending, refinement, and evaluation
    try:
        comb_stage = "CONCATENATION"
        t_prior = np.concatenate(t_raw_list)
        f_prior_raw = np.concatenate(f_raw_list)
        f_prior_init = np.concatenate(f_init_list)
        ferr_prior = np.concatenate(ferr_raw_list)

        t_comb = np.concatenate([t_prior, t_curr])
        f_comb = np.concatenate([f_prior_init, flat_f_curr])
        ferr_comb = np.concatenate([ferr_prior, flat_ferr_curr])
        sort_c = np.argsort(t_comb)
        t_comb, f_comb, ferr_comb = t_comb[sort_c], f_comb[sort_c], ferr_comb[sort_c]

        comb_stage = "TIMING_UNCERTAINTY"
        delta_t_arch = abs(float(np.median(t_curr) - np.median(t_prior)))
        baseline_curr = float(np.max(t_curr) - np.min(t_curr))

        # VETTING-REPLAY-01 A1 (ARGON_DECISIONS item 12): pivot epoch, interim floor, per-sector mode.
        vr_t = vr_timing(best_t0, best_p, best_dur, sde_curr, t_curr, list(zip(sectors_used, t_raw_list)))
        sigma_t0, sigma_p = vr_t['sigma_t0'], vr_t['sigma_p']
        vr_diag = dict(t0_pivot=vr_t['t0_pivot'], sigma_t0_d=sigma_t0, sigma_p_d=sigma_p,
                       sigma_pred_d={str(k): v for k, v in vr_t['sigma_pred'].items()},
                       max_sigma_pred_d=vr_t['max_sigma_pred'], mode=1 if vr_t['mode1'] else 2)

        _p3_grid_source = None  # S3.3 31.4 diagnostic: set in Mode 2 from the item 18 refiner
        if vr_t['mode1']:
            comb_stage = "PROJECTION"
            # Contiguous or near-contiguous sectors: strict zero-freedom forward projection (N_trials = 1)
            # Refined ephemeris fit not performed; unused refinement is np.nan
            refined_p = np.nan
            refined_t0 = np.nan
            n_trials = 1
            snr_crit = 2.4
            is_projected_strict = True
            ephem_src = "DISCOVERY_SINGLE_SECTOR"
            ephem_stat = "FALLBACK_DISCOVERY"
            fallback_reas = "STRICT_PROJECTION_NEARBY_SECTOR"
        else:
            comb_stage = "REFINEMENT"
            # Multi-year archival baseline: search strictly within a Cramer-Rao 3.5-sigma corridor (p_hw = 3.5 * sigma_p)
            # with Sidak-Bonferroni trial penalty (eliminates circular overfitting of noise dips)
            p_hw = 3.5 * sigma_p
            p_min = max(0.5, best_p - p_hw)
            p_max = best_p + p_hw
            delta_p_indep = (best_p * best_dur) / delta_t_arch
            n_trials = max(1, int(np.ceil((2.0 * p_hw) / max(delta_p_indep, 1e-6))))
            snr_crit = max(2.8, float(np.sqrt(2.0 * np.log(max(n_trials, 2))) + 1.2))
            is_projected_strict = False

            n_grid_pts = int(np.clip(n_trials * 4, 60, 4000))
            fine_periods = np.linspace(p_min, p_max, n_grid_pts)
            # Audit #12 + P3-01: strictly bounded unique monotonic duration grid within [0.03, 0.35] d
            _b_clamped = float(np.clip(best_dur, 0.03, 0.35))
            fine_durs = np.unique(np.clip(np.array([_b_clamped * 0.90, _b_clamped, _b_clamped * 1.10]), 0.03, 0.35))

            # VETTING-REPLAY-02 item 18 (P3): drift-based grid, two stages above 4000 points.
            _vr_ref = vr_refine_p3(t_comb, f_comb, ferr_comb, p_min, p_max, n_trials, fine_durs,
                                   vr_t['t0_pivot'], 3.0 * sigma_t0, VR_DT_GRID,
                                   max(abs(v) for v in vr_t['n_s'].values()), best_dur)
            vr_diag.update(p3_n_req=_vr_ref['n_req'], p3_n_grid=_vr_ref['n_grid'], p3_stages=_vr_ref['stages'])
            # Item 31.4 (SCI-74), diagnostic only: actual spacing of the item 18 grid that supplied the refined period.
            vr_diag['p3_grid_step_d'] = _vr_ref.get('grid_step_d')
            _p3_grid_source = _vr_ref.get('grid_source')
            cand_refined_p = _vr_ref['period']
            cand_refined_t0 = _vr_ref['t0']
            if (
                cand_refined_p is not None
                and cand_refined_t0 is not None
                and np.isfinite(cand_refined_p)
                and cand_refined_p > 0
                and np.isfinite(cand_refined_t0)
            ):
                refined_p = cand_refined_p
                refined_t0 = cand_refined_t0
                ephem_src = "REFINED_MULTI_SECTOR"
                ephem_stat = "REFINED_VALID"
                fallback_reas = "NONE"
            else:
                refined_p = np.nan
                refined_t0 = np.nan
                ephem_src = "DISCOVERY_SINGLE_SECTOR"
                ephem_stat = "FALLBACK_DISCOVERY"
                fallback_reas = "REFINED_EPHEMERIS_INVALID"

        vr_diag.update(n_trials=n_trials, snr_crit=snr_crit, refined_p=refined_p, refined_t0=refined_t0)
        comb_stage = "DETRENDING"
        eff_p = refined_p if (refined_p is not None and np.isfinite(refined_p)) else best_p
        eff_t0 = refined_t0 if (refined_t0 is not None and np.isfinite(refined_t0)) else best_t0

        phase_prior = fold_phase_centered(t_prior, eff_t0, eff_p, in_days=True)
        tr_mask_prior = np.abs(phase_prior) < (0.6 * best_dur)
        trend_prior_ref = _detrend(t_prior, f_prior_raw, tr_mask_prior, rc2_switches(), duration=best_dur)
        f_prior = f_prior_raw / trend_prior_ref

        comb_stage = "EVALUATION"
        in_tr_p = np.abs(phase_prior) < (0.45 * best_dur)
        out_tr_p = np.abs(phase_prior) > (0.65 * best_dur)

        base_diag = {
            "n_archival_sectors": n_used_secs,
            "archival_sectors_str": used_secs_str,
            "refined_p": refined_p,
            "refined_t0": refined_t0,
            "archival_snr": np.nan,
            "est_multi_sde_proxy": float(sde_curr),
            "multi_sde": float(sde_curr),
            "arch_bin_centers": None,
            "arch_bin_means": None,
            "n_trials": n_trials,
            "snr_crit": snr_crit,
            "is_projected_strict": is_projected_strict,
            "delta_t_arch_days": delta_t_arch,
            "sigma_p_sec": float(sigma_p * 86400.0),
            "sigma_t0_sec": float(sigma_t0 * 86400.0),
            "archival_sectors_requested": sectors_requested,
            "archival_sectors_attempted": sorted(list(dict.fromkeys(sectors_attempted))),
            "archival_sectors_used": unique_secs_used,
            "archival_products_requested": products_requested,
            "archival_products_attempted": products_attempted,
            "archival_products_used": products_used,
            "archival_products_failed": products_failed,
            "ephemeris_source": ephem_src,
            "ephemeris_status": ephem_stat,
            "ephemeris_fallback_reason": fallback_reas
        }

        base_diag["vr"] = vr_diag
        if not is_projected_strict and refined_p is not None and np.isfinite(refined_p):
            # VETTING-REPLAY-02 item 19 (P4): the refined ephemeris must keep the discovery-sector transits.
            _tau_c = np.abs(((t_curr - eff_t0 + 0.5 * eff_p) % eff_p) - 0.5 * eff_p)
            _in_c, _out_c = _tau_c < 0.45 * best_dur, _tau_c > 0.65 * best_dur
            _d_disc = float((np.nanmedian(flat_f_curr[_out_c]) - np.nanmean(flat_f_curr[_in_c])) * 1e6) if (np.any(_in_c) and np.any(_out_c)) else float("nan")
            vr_diag.update(p4_discovery_depth_ppm=_d_disc, p4_bls_depth_ppm=float(depth_ppm_curr))
            if not (np.isfinite(_d_disc) and _d_disc >= 0.50 * depth_ppm_curr):
                base_diag.update(refined_p=np.nan, refined_t0=np.nan, ephemeris_source="DISCOVERY_SINGLE_SECTOR",
                                 ephemeris_status="FALLBACK_DISCOVERY", ephemeris_fallback_reason="P4_REFINEMENT_LOST_DISCOVERY_TRANSIT")
                return (True, f"REVIEW_ARCHIVAL_REFINEMENT_LOST_DISCOVERY_TRANSIT: discovery-sector depth {_d_disc:.0f}ppm < 0.50 x "
                              f"{depth_ppm_curr:.0f}ppm at refined P={eff_p:.6f}", base_diag)
        if RC2_RECORD_ALL_GATES:
            base_diag['n_archival_in_transit'] = int(np.sum(in_tr_p))
        if np.sum(in_tr_p) < 5:
            if 'ARCHIVAL_COVERAGE' in rc2_switches():
                # V93-W0-1: only used 120 s SPOC products can make this host Single-Sector_Only.
                comb_stage = "PRODUCT_CONTRACT"
                for idx, sec_num in zip(chosen_idx, chosen_secs):
                    if _get_stable_product_id(all_search[idx], sec_num, idx) in products_used:
                        _validate_archival_spoc_120s(all_search[idx])
                # Item 49.4: no phase coverage supplies no archival secondary evidence.
                base_diag.update(n_archival_sectors=0, archival_sectors_str='None', vr={},
                    ephemeris_source='DISCOVERY_SINGLE_SECTOR', ephemeris_status='FALLBACK_DISCOVERY',
                    ephemeris_fallback_reason='INSUFFICIENT_ARCHIVAL_PHASE_COVERAGE',
                    refined_p=np.nan, refined_t0=np.nan, is_projected_strict=True,
                    n_archival_in_transit=int(np.sum(in_tr_p)))
                if sde_curr < 6.5:
                    return False, f"Single-sector only and borderline SDE ({sde_curr:.1f} < 6.5)", base_diag
                return True, 'Single-Sector_Only', base_diag
            return False, f"Insufficient archival in-transit points in sectors {used_secs_str}", base_diag

        base_p = float(np.nanmedian(f_prior[out_tr_p]))
        depth_prior_ppm = float((base_p - np.nanmean(f_prior[in_tr_p])) * 1e6)
        err_prior_ppm = float(np.nanstd(f_prior[out_tr_p]) / np.sqrt(np.sum(in_tr_p)) * 1e6)
        if 'V93_REDNOISE_VETTING' in rc2_switches():
            noise = v93_vet.block_noise(t_prior, f_prior, out_tr_p, best_dur, phase=phase_prior,
                orbit_num=compute_orbit_number(t_prior, eff_t0, eff_p), period=eff_p, baseline=base_p)
            n_events = len(np.unique(compute_orbit_number(t_prior[in_tr_p], eff_t0, eff_p)))
            err_prior_ppm = v93_vet.mean_error_ppm(err_prior_ppm, noise, n_events)
            base_diag['v93_block_noise'] = noise
        archival_snr = depth_prior_ppm / max(err_prior_ppm, 1.0)
        base_diag["archival_snr"] = archival_snr

        # Control Phase Null Test: measure flux deficit at 8 off-transit control phases
        ctrl_phases = [0.15, 0.20, 0.25, 0.30, 0.70, 0.75, 0.80, 0.85]
        ctrl_snrs = []
        for cp in ctrl_phases:
            # Compare on the periodic orbit: phase_prior is signed, while cp is in [0, 1).
            cp_distance = np.abs(cyclic_orbital_distance(phase_prior, cp * eff_p, period=eff_p))
            in_cp = cp_distance < (0.45 * best_dur)
            if np.sum(in_cp) >= 5:
                cp_depth = float((base_p - np.nanmean(f_prior[in_cp])) * 1e6)
                ctrl_snrs.append(cp_depth / max(err_prior_ppm, 1.0))
        max_ctrl_snr = max(ctrl_snrs) if ctrl_snrs else 0.0

        if archival_snr < snr_crit or depth_prior_ppm < 0.25 * depth_ppm_curr:
            _msg = f"Archival non-detection in sectors {used_secs_str} (Prior Depth={depth_prior_ppm:.0f}ppm, SNR={archival_snr:.1f}sigma < crit={snr_crit:.1f}sigma, N_trials={n_trials}) -> Transient artifact"
            _snr_exp = float(depth_ppm_curr / max(err_prior_ppm, 1.0))  # item 12; R_crowd = 1 (PDCSAP)
            _n_full = vr_count_full_transits(t_prior, eff_p, eff_t0, best_dur)  # D-3
            base_diag["vr"].update(snr_exp_arch=_snr_exp, n_full_archival_transits=_n_full)
            if is_projected_strict and _n_full >= 2 and _snr_exp >= 6.0:
                return (False, _msg, base_diag)
            return (True, "REVIEW_ARCHIVAL_NONDETECTION: " + _msg, base_diag)

        if not is_projected_strict and (archival_snr < max_ctrl_snr + 1.5):
            return (False, f"Archival signal failed control phase null test in sectors {used_secs_str} (Transit SNR={archival_snr:.1f}sigma vs control peak {max_ctrl_snr:.1f}sigma) -> Red noise fluctuation", base_diag)

        if depth_prior_ppm < 0.50 * depth_ppm_curr:
            return (True, f"REVIEW_ARCHIVAL_DEPTH_BAND: archival depth {depth_prior_ppm:.0f}ppm is 25 to 50% of "
                          f"{depth_ppm_curr:.0f}ppm; secondary scan skipped", base_diag)

        # Multi-sector secondary eclipse check on combined baseline
        _sec = {}
        # Item 62 (Q58.2): under V93_REDNOISE_VETTING the secondary sees the transit-masked archival detrend and the
        # leave-one-epoch-out rule; otherwise the call and its flux are the previous ones.
        _loo = 'V93_REDNOISE_VETTING' in rc2_switches()
        f_comb_sec = np.concatenate([f_prior, flat_f_curr])[sort_c] if _loo else f_comb
        is_sec_eb, sec_snr, sec_depth_ppm, sec_phi, _zc = _scan_full_orbit_secondary_eclipse_cp(
            t_comb, f_comb_sec, eff_p, eff_t0, best_dur, depth_prior_ppm, details=_sec,
            **({'archival_loo': True} if _loo else {})
        )
        # Item 31.4 (SCI-74), diagnostic only: the decision above is unchanged.
        vr_diag["sci74"] = sci74_secondary_stability(
            t_comb, f_comb_sec, eff_p, eff_t0, best_dur, depth_prior_ppm, _sec,
            vr_diag.get("p3_grid_step_d"), sigma_p, best_p, grid_source=_p3_grid_source,
            # Items 36.1 and 42: sigma_P,ref only for a refined ephemeris, at the refined (P, T0, duration).
            sigma_p_ref_info=(sigma_p_ref_combined(t_comb, f_comb, ferr_comb, eff_p, eff_t0, _vr_ref.get('duration'))
                              if ephem_stat == "REFINED_VALID" else None)
        )
        if is_sec_eb:
            return (False, f"Multi-sector secondary eclipse in sectors {used_secs_str} at phase {sec_phi:.2f} ({sec_depth_ppm:.0f}ppm, {sec_snr:.1f}sigma) -> {'Circular EB' if abs(sec_phi - 0.50) <= 0.04 else 'Eccentric EB'}, z_crit={_zc:.2f}", base_diag)
        if _sec.get('not_evaluated_reason'):
            vr_diag["secondary_not_evaluated_reason"] = _sec['not_evaluated_reason']  # SCI-04, record only
        if _loo and _sec.get('single_epoch_unconfirmed'):
            return (True, "REVIEW_ARCHIVAL_SINGLE_EPOCH_SECONDARY", base_diag)
        if _loo:
            _marg_snr = _sec.get('circ_marg_snr') if _sec.get('circ_marg_ok') else None
        else:
            _marg_snr = _sec['circ_snr'] if (_sec.get('circ_snr') is not None and 3.1 < _sec['circ_snr'] < _sec['z_crit_circ']
                                             and _sec['circ_depth'] > 100.0
                                             and _sec['circ_depth'] >= 0.10 * depth_prior_ppm) else None
        if _marg_snr is not None:
            return (True, f"REVIEW_ARCHIVAL_MARGINAL_SECONDARY: circular {_marg_snr:.2f}sigma, "
                          f"3.1 < z < z_crit_circ={_sec['z_crit_circ']:.2f}", base_diag)

        win_phase = min(0.15 * eff_p, 3.0 * best_dur)
        vis_p = np.abs(phase_prior) <= win_phase
        bins = np.linspace(-win_phase, win_phase, 41)
        arch_means, arch_edges, _ = stats.binned_statistic(phase_prior[vis_p], f_prior[vis_p], statistic="mean", bins=bins)
        arch_centers = 0.5 * (arch_edges[:-1] + arch_edges[1:])

        # Heuristic multi-sector SDE proxy (SCI-07): not a recomputed or calibrated multi-sector BLS SDE.
        proxy_sde = sde_curr * np.sqrt(1.0 + n_used_secs * 0.5)
        base_diag.update({
            "est_multi_sde_proxy": proxy_sde,
            "multi_sde": proxy_sde,
            "arch_bin_centers": arch_centers,
            "arch_bin_means": arch_means,
        })
        if not is_projected_strict:
            # Item 31.10 (SCI-08): a Mode 2 pass fits the period to the same archival data.
            base_diag["archival_confirmation_label"] = ARCHIVAL_MODE2_LABEL
        return True, f"Confirmed_in_Sectors_{used_secs_str}", base_diag

    except Exception as exc:
        logger.warning("Archival %s error for TIC %s (%s)", comb_stage.lower(), tic_id, exc)
        failed_stage = comb_stage
        products_failed.append({
            "product_id": "COMBINED_PIPELINE",
            "sector": int(current_sector),
            "stage": failed_stage,
            "reason": f"{type(exc).__name__}: {str(exc)}"[:150]
        })
        diag_refine_failed = _archival_fallback_diag(
            sde_curr, products_failed, f"ARCHIVAL_{failed_stage}_FAILED: {type(exc).__name__}", "ERROR",
            n_sectors=n_used_secs, sectors_str=used_secs_str,
            sectors=(sectors_requested, sorted(list(dict.fromkeys(sectors_attempted))), unique_secs_used),
            products=(products_requested, products_attempted, products_used))
        # Item 31.6: an exception after the archival data are loaded ends ERROR, at every SDE.
        return None, f"archival evaluation failed ({failed_stage}: {type(exc).__name__}: {str(exc)[:80]})", diag_refine_failed


def analyze_single_target(
    tic_id: str,
    sector: int,
    min_period: float = 0.8,
    max_period: float = 13.0,
    run_id: str = None,
    attempt_id: str = None,
    *,
    observer_context: Any = None,
    odd_even_method: str = "v2"
) -> AnalysisResult:
    """
    Worker entrypoint. Runs the accepted Cp policy with the all-ranks journal (S3.3; the legacy path is retired and
    odd_even_method accepts only "v2"). Guarantees the per-target FITS cache is purged on EVERY non-candidate
    exit path (early REJECT_CROWDSAP / REJECT_RUWE / ... returns previously skipped the purge,
    leaving ~65% of downloads on disk and overflowing scratch quotas on HPC nodes).
    Returns an AnalysisResult tuple (tic_id, status_code, message, cand_data) bound to current
    run_id and attempt_id, isolating archival vetting diagnostics to the current attempt.
    """
    result = None
    ledger = None
    if observer_context is not None and ObserverContext is not None and SubmissionLedger is not None:
        try:
            ctx = ObserverContext.from_any(observer_context)
            if ctx is not None:
                ledger = SubmissionLedger(ctx, tic_id, sector)
                ledger.record_submission_begin()
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.init", _obs_exc)  # C1d

    if run_id is None:
        run_id = CURRENT_RUN_ID
    if attempt_id is None:
        import uuid
        attempt_id = f"att_{str(tic_id).lstrip('0')}_s{sector}_{uuid.uuid4().hex[:8]}"

    if ledger is not None:
        try:
            ledger.bind_attempt_id(attempt_id)
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.bind_attempt_id", _obs_exc)  # C1d

    try:
        kwargs = dict(observer_context=observer_context, ledger=ledger)
        if odd_even_method != "v2":
            raise ValueError("odd_even_method must be v2; the legacy path was retired in S3.3")
        kwargs["odd_even_method"] = odd_even_method
        result = _analyze_single_target_impl(
            tic_id, sector, min_period, max_period, run_id=run_id, attempt_id=attempt_id,
            **kwargs
        )
        return result
    finally:
        if AUTO_PURGE_CACHE and (result is None or result[1] != "CANDIDATE"):
            purge_target_cache(tic_id)


def _extract_product_identity(prod) -> dict:
    info = {}
    for attr in ("target_name", "obsid", "mission", "author", "exptime", "sequence_number", "year"):
        val = None
        if hasattr(prod, attr):
            val = getattr(prod, attr)
        elif hasattr(prod, "meta") and isinstance(prod.meta, dict) and attr in prod.meta:
            val = prod.meta.get(attr)
        elif isinstance(prod, dict) and attr in prod:
            val = prod.get(attr)

        if val is not None:
            if hasattr(val, "__getitem__") and not isinstance(val, (str, bytes, dict)):
                try:
                    val = val[0]
                except Exception:
                    pass
            if hasattr(val, "item"):
                try:
                    val = val.item()
                except Exception:
                    pass
            info[attr] = val

    if not info and isinstance(prod, (str, bytes)):
        info["product_repr"] = str(prod)
    elif not info and isinstance(prod, dict):
        info = dict(prod)
    elif not info:
        info["product_type"] = type(prod).__name__
    return info


def review_event_link(stronger, period, epoch, duration, times):
    """Conservative unresolved-event association, not a planet/alias classifier.

    Require every supported event of the stronger REVIEW peak to overlap a
    distinct supported event of the lower-ranked peak. Each solution uses its
    own cadence counts and support floor: max(3, ceil(0.60 * its maximum)).
    Extra lower-peak events do not resolve the original odd/even uncertainty.
    Period ratios alone are unused. Windows are measured transit intervals,
    with no fitted timing tolerance.
    """
    times = np.asarray(times, dtype=float)
    times = np.sort(times[np.isfinite(times)])
    if not len(times):
        return None
    def events(p, t0, width):
        if not all(np.isfinite(x) for x in (p, t0, width)) or p <= 0 or width <= 0:
            return np.array([])
        cycles = np.arange(np.ceil((times[0] - t0) / p),
                           np.floor((times[-1] - t0) / p) + 1)
        centers = t0 + cycles * p
        # Match compute_odd_even_v2's in-transit cadence mask.
        half_width = 0.45 * width
        left = np.searchsorted(times, centers - half_width, side='right')
        right = np.searchsorted(times, centers + half_width, side='left')
        cadence_counts = right - left
        if not len(cadence_counts):
            return np.array([])
        support_floor = max(3, int(np.ceil(0.60 * np.max(cadence_counts))))
        return np.asarray([c for c, n in zip(centers, cadence_counts)
                           if n >= support_floor])
    a = events(stronger['period_days'], stronger['t0_btjd'], stronger['duration_days'])
    b = events(period, epoch, duration)
    if len(a) < 2 or len(b) < len(a):
        return None
    half_window = (stronger['duration_days'] + duration) / 2
    pairs = []
    j = 0
    for center in a:
        while j < len(b) and b[j] < center - half_window:
            j += 1
        if j == len(b) or abs(b[j] - center) > half_window:
            return None
        pairs.append(float(b[j] - center))
        j += 1
    return dict(stronger_peak_rank=stronger['peak_rank'],
                stronger_supported_events=len(a), lower_supported_events=len(b),
                matched_events=len(pairs), center_residual_days=pairs,
                overlap_half_window_days=float(half_window))


# C7: the Tier 1 detector is a chain of stage functions sharing one _HostScan. The source guards read this literal:
# m_harness.routing (fetch sites) and m_harness.preflight_core (host-level return gates). True marks the stages
# that run once per BLS peak, inside the rank loop.
DETECTOR_STAGES = {
    '_analyze_single_target_impl': False, '_HostScan': False, '_load_discovery_light_curve': False,
    '_mask_and_detrend': False, '_search_bls_peaks': False, '_evaluate_peak': True, '_peak_signal_gates': True,
    '_peak_shape_gates': True, '_peak_binary_gates': True, '_peak_stellar_gates': True, '_peak_pixel_gate': True,
    '_peak_archival_gate': True, '_peak_disposition': True, '_peak_candidate': True,
}
NEXT_RANK = 'NEXT_RANK'  # a rank stage ended this peak; the next BLS peak is evaluated
STOP_RANKS = 'STOP_RANKS'  # no further peak is evaluated (the SDE gate)


def _evidence_safe(value):
    if isinstance(value, dict): return {k: _evidence_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_evidence_safe(v) for v in value]
    if isinstance(value, np.generic): return _evidence_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


class _HostScan:
    """One detector call (C7): the host's light curve and BLS result, the evidence and journal lists, the rank-1
    rejection that sets the host status, and the rejection the all-gate trace defers. The rank stages read and change
    this state; nothing else is shared between them."""

    def __init__(self, tic_id, run_id, attempt_id, ledger, switches):
        self.tic_id, self.run_id, self.attempt_id, self.ledger, self.switches = tic_id, run_id, attempt_id, ledger, switches
        self.secondary_scan = _scan_full_orbit_secondary_eclipse_cp
        self.tpf_check = _verify_and_filter_tpf_cp
        self.archival_check = verify_multi_epoch
        self.attempt_diagnostics = []
        self.vetting_diagnostics = []
        self.review_peaks = []
        self.peak_evidence = None
        self.rc2_trace = None
        self.rc2_traces = []
        self.deferred_rejection = None
        self.deferred_host_end = None
        # S3.3 all-ranks journal: port of the accepted Cp-AR arm (ALIAS-D1-D3 item 27.4, no D1). One record per
        # selected rank, written when the rank leaves the loop; a closing host_end record lists evaluated and
        # unevaluated ranks.
        self.ar_journal = []
        self.ar_first_candidate = None
        self.ar_candidates = []
        self.star_info_cache = None
        self.first_reject_code = "EMPTY_LOW_SDE"
        self.joint_sectors = frozenset()  # V93_MULTISECTOR_JOINT: the sectors stitched into the discovery light curve
        self.sector_id_bls = None  # V93_MULTISECTOR_JOINT: sector of every cadence of t_bls (item 57.3(c))
        _single_thr = _single_sde_threshold()
        self.sde_min = float(_single_thr) if _single_thr is not None else 6.0  # the SDE gate; V93_MULTISECTOR_JOINT overrides for >=2 sectors
        self.first_reject_msg = "Empty"
        self.degradations = []  # AUD-12: every silent fallback that changed the inputs of this host's search

    def note_degradation(self, code, **detail):
        """AUD-12: record a fallback that degraded the search inputs (joint -> single sector, TIC -> solar star).
        Recorded once per (code, detail); it never changes a status, it makes the degradation visible."""
        rec = dict(code=code, **{k: (v if isinstance(v, (int, float, bool, type(None))) else str(v)[:200]) for k, v in detail.items()})
        if rec not in self.degradations:
            self.degradations.append(rec)

    def trace_gate(self, name, status, **metrics):
        if self.rc2_trace is not None:
            self.rc2_trace['gates'].append(dict(gate=name, status=status, metrics=_evidence_safe(metrics)))

    def note_gate(self, name, status, **metrics):
        trace_only = metrics.pop('_trace_metrics', {})
        self.trace_gate(name, status, **metrics, **trace_only)
        if name == 'RADIUS':
            metrics = {}
        if self.peak_evidence is not None:
            self.peak_evidence['gates'].append(dict(gate=name, status=status, metrics=metrics))
            if status in ('REJECT', 'MISSING_INPUT'):
                self.peak_evidence['disposition'] = 'REJECT' if status == 'REJECT' else 'INCOMPLETE'
                self.peak_evidence['cause'] = name

    def defer_rejection(self, exit_code):
        if not RC2_RECORD_ALL_GATES:
            return False
        if self.deferred_host_end is not None:
            return True
        if self.deferred_rejection is None:
            import copy
            self.deferred_rejection = (exit_code, self.first_reject_code, self.first_reject_msg, copy.deepcopy(self.peak_evidence))
        return True

    def restore_rejection(self, peak):
        code, self.first_reject_code, self.first_reject_msg, original = self.deferred_rejection
        self.vetting_diagnostics[:] = [p for p in self.vetting_diagnostics if p['peak_rank'] != peak.rank]
        self.peak_evidence = original
        if original is not None:
            self.vetting_diagnostics.append(original)
        self.ar_rank_exit(peak.rank, peak.best_p, peak.sde, code, 'continue', self.peak_evidence)

    def reject(self, peak, code, msg, defer=True, stop='continue'):
        """A gate rejected the peak. Rank 1 sets the host status unless a rejection is already deferred. True: the
        peak ends here. False: the all-gate trace deferred the rejection and the remaining gates still run."""
        if peak.rank == 1 and self.deferred_rejection is None:
            self.first_reject_code, self.first_reject_msg = code, msg
        if defer and self.defer_rejection(code):
            return False
        self.ar_rank_exit(peak.rank, peak.best_p, peak.sde, code, stop, self.peak_evidence)  # S3.3 all-ranks journal
        return True

    def downstream_unavailable(self, peak):
        """A host-terminal gate after a deferred rejection: in all-gate trace mode keep evaluating downstream
        gates and restore the deferred rejection at _peak_disposition; otherwise legacy fallback."""
        if self.deferred_rejection is None:
            return False
        self.trace_gate('DOWNSTREAM_UNAVAILABLE', 'NOT_EVALUATED', reason='Host/input terminal after earlier peak rejection')
        if RC2_RECORD_ALL_GATES:
            return False
        self.restore_rejection(peak)
        return True

    def end_host(self, peak, status, msg, *, final=False):
        """A host-level gate: defer under RC2_RECORD_ALL_GATES until downstream gates finish, else exit immediately."""
        if RC2_RECORD_ALL_GATES and not final:
            import copy
            if self.deferred_rejection is None and self.deferred_host_end is None:
                self.deferred_host_end = (status, msg, copy.deepcopy(self.peak_evidence))
            if status in ('REJECT_EVOLVED_STAR', 'REJECT_RUWE') and self.star_info_cache is not None:
                _trace_remaining_stellar_gates(self, peak, status)
            return None
        self.ar_rank_exit(peak.rank, peak.best_p, peak.sde, status, 'return', self.peak_evidence)  # S3.3 all-ranks journal
        return self.make_res(self.tic_id, status, msg, None)

    def ar_rank_exit(self, rank, period, sde_value, exit_code, stop, evidence):
        if self.rc2_trace is not None:
            names = {g['gate'] for g in self.rc2_trace['gates']}
            for name in ('SDE', 'DUTY_CYCLE', 'KNOWN_PLANET_HARMONIC', 'POINTS', 'ORBIT_GAP_ARTIFACT_DIAG',
                         'DEPTH', 'REDNOISE_MORPHOLOGY', 'MORPHOLOGY', 'V_SHAPE', 'MULTIPLICITY',
                         'ZOE_2VS1_DIAGNOSTIC', 'ODD_EVEN', 'TRANSIT_CONSISTENCY', 'LOTO_DOMINANCE',
                         'SECONDARY', 'MODEL_SHIFT', 'SWEET_P2', 'CENTROID', 'GAIA_SOFT_DIAGNOSTIC',
                         'STELLAR_INPUT', 'EVOLVED_STAR', 'RUWE', 'RADIUS', 'KEPLER_DURATION_LONG',
                         'KEPLER_DURATION_SHORT', 'VR_TPF_DECIDE', 'DIFF_IMAGE_CENTROID', 'CORE_VS_HALO',
                         'TPF', 'ARCHIVAL'):
                if name not in names:
                    self.trace_gate(name, 'NOT_EVALUATED', reason='Not reached or not applicable; see terminal and coverage metrics')
            self.rc2_trace.update(exit_code=exit_code, stop=stop, evidence=_evidence_safe(evidence))
            self.rc2_traces.append(dict(self.rc2_trace, peak_rank=rank))
            _locked_append_text(
                os.path.join(OUTPUT_DIR, 'rc2_all_gates.jsonl'),
                json.dumps(_evidence_safe(self.rc2_trace), allow_nan=False) + '\n',
            )
        rec = dict(record='rank', tic_id=str(self.tic_id), run_id=self.run_id, rank=int(rank), period_days=float(period),
                   sde=float(sde_value) if np.isfinite(float(sde_value)) else None, stop=stop, exit_code=exit_code)
        if evidence is None:
            rec.update(evidence=False, disposition='PRE_EVIDENCE_EXIT', cause=exit_code)
        else:
            rec.update(evidence=True, disposition=evidence.get('disposition'), cause=evidence.get('cause'),
                       first_reject_gate=next((g['gate'] for g in evidence.get('gates', []) if g.get('status') == 'REJECT'), None),
                       linked_candidate_rank=evidence.get('linked_candidate_rank'),
                       linked_rejected_rank=evidence.get('linked_rejected_rank'))
        self.ar_journal.append(rec)
        _locked_append_text(
            os.path.join(OUTPUT_DIR, AR_JOURNAL_FILENAME),
            json.dumps(_evidence_safe(rec), allow_nan=False) + '\n',
        )

    def make_res(self, t_id, status_val, msg_val, cand_val=None, extra_candidates=None):
        ledger = self.ledger
        if ledger is not None:
            try:
                ledger.record_target_result(
                    status_code=status_val,
                    message=msg_val,
                    has_candidate=(cand_val is not None),
                    cand_data=cand_val
                )
                ledger.record_submission_final(
                    status="COMPLETE" if status_val != "ERROR" else "ERROR"
                )
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_target_result", _obs_exc)  # C1d
        for item in self.vetting_diagnostics:
            if item['disposition'] == 'EVALUATING':
                item['disposition'] = 'ERROR' if status_val == 'ERROR' else 'INCOMPLETE'
                item['cause'] = status_val
        # Separate fail-closed evidence sink: REVIEW never enters candidate CSV.
        payload = dict(tic_id=str(t_id), run_id=self.run_id, attempt_id=self.attempt_id,
                       final_status=status_val, peaks=self.vetting_diagnostics)
        if self.degradations:  # AUD-12: present only when a fallback happened, so nominal output is unchanged
            payload['degradations'] = list(self.degradations)
        _locked_append_text(
            os.path.join(OUTPUT_DIR, 'experimental_v2_vetting.jsonl'),
            json.dumps(_evidence_safe(payload), allow_nan=False) + '\n',
        )
        rows = [dict(tic_id=str(t_id), run_id=self.run_id, attempt_id=self.attempt_id,
                     target_status=status_val, peak_rank=item['peak_rank'],
                     disposition=item['disposition'], cause=item['cause'],
                     evidence_json=json.dumps(_evidence_safe(item), allow_nan=False))
                for item in self.vetting_diagnostics]
        if rows:
            csv_path = os.path.join(OUTPUT_DIR, 'experimental_v2_vetting.csv')
            _locked_append_csv_rows(csv_path, rows)
        return AnalysisResult(
            t_id,
            status_val,
            msg_val,
            cand_val,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            archival_diagnostics=self.attempt_diagnostics,
            degradations=self.degradations,
            extra_candidates=extra_candidates,
        )

    def close(self):
        """The host status after the rank loop: the first CANDIDATE (plus any independent multi-planet candidates),
        else the review status, else the rank-1 rejection."""
        # S3.3 all-ranks journal: host_end closes it. A host without host_end ended by a host-level return or an
        # exception (an exception after a CANDIDATE ends ERROR, fail closed). The host status is the first CANDIDATE.
        _ar_seen = {x['rank'] for x in self.ar_journal}
        _locked_append_text(
            os.path.join(OUTPUT_DIR, AR_JOURNAL_FILENAME),
            json.dumps(_evidence_safe(dict(
                record='host_end', tic_id=str(self.tic_id), run_id=self.run_id, selected_ranks=len(self.top_peak_indices),
                evaluated_ranks=sorted(_ar_seen),
                not_evaluated_ranks=[k for k in range(1, len(self.top_peak_indices) + 1) if k not in _ar_seen],
                first_candidate_rank=next((x['rank'] for x in self.ar_journal if x['disposition'] == 'CANDIDATE'), None))),
                allow_nan=False) + '\n',
        )
        if self.ar_first_candidate is not None:
            extras = [c for _, c in self.ar_candidates[1:]]
            return self.make_res(self.tic_id, "CANDIDATE", *self.ar_first_candidate, extra_candidates=extras)
        if AUTO_PURGE_CACHE:
            purge_target_cache(self.tic_id)
        if self.review_peaks:
            incomplete = all(p['disposition'] == 'INCOMPLETE' for p in self.review_peaks)
            code = 'INCOMPLETE_ODD_EVEN_DOWNSTREAM' if incomplete else 'REVIEW_ODD_EVEN_INCONCLUSIVE'
            if any(p.get('cause') == 'SHARED_EVENTS_WITH_STRONGER_REJECTION' for p in self.review_peaks):
                code = 'REVIEW_ALIAS_OF_REJECTED_PEAK'
            code = review_cap_status(self.review_peaks) or code  # items 34.1 and 38
            if any(p.get('vetting_holds') for p in self.review_peaks):
                code = 'INCOMPLETE_VETTING_DOWNSTREAM' if incomplete else 'REVIEW_VETTING_HOLD'
            return self.make_res(self.tic_id, code, f'{code}: see experimental_v2_vetting.jsonl; not a CANDIDATE', None)
        return self.make_res(self.tic_id, self.first_reject_code, self.first_reject_msg, None)


class _Peak:
    """One BLS peak under evaluation (C7). Each rank stage stores on it the measurements that later stages use."""

    def __init__(self, rank, peak_idx, bls_res, sde_arr):
        self.rank, self.peak_idx = rank, peak_idx
        self.odd_even_unresolved = False
        self.vet_holds = []
        self.best_p = float(bls_res.period[peak_idx])
        self.best_t0 = float(bls_res.transit_time[peak_idx])
        self.best_dur = float(bls_res.duration[peak_idx])
        self.sde = float(sde_arr[peak_idx])



def _sector_of(row):
    mission_val = row.mission[0] if isinstance(row.mission, (list, tuple, np.ndarray)) else row.mission
    return int(str(mission_val).split()[-1])


def _note_degradation(scan, code, **detail):
    """AUD-12 helper: scans without note_degradation (test doubles) are ignored, a host scan records the fallback."""
    note = getattr(scan, 'note_degradation', None)
    if note is not None:
        note(code, **detail)


def _joint_extend(all_search, tic_id, sector, lc_collection, scan):
    """V93_MULTISECTOR_JOINT: append the other 2-min SPOC sectors of the joint set (nearest by time, span capped) to the
    discovery collection in place and set scan.joint_sectors and scan.sde_min. A host with no second usable sector stays
    a single-sector host."""
    rows = {}
    for i, row in enumerate(all_search):
        try:
            rows.setdefault(_sector_of(row), i)
        except Exception as exc:
            _note_degradation(scan, 'JOINT_SECTOR_UNREADABLE', row_index=i, error=type(exc).__name__)
            continue
    chosen = v93_ms.select_joint_sectors(rows, sector, V93_JOINT_MAX_SECTORS, V93_JOINT_MAX_SPAN_DAYS)
    used = [int(sector)]
    for sec in chosen:
        if sec == int(sector):
            continue
        if int(sec) in PROTECTED_SECTORS:
            _note_degradation(scan, 'JOINT_SECTOR_SKIPPED_PROTECTED', sector=int(sec))
            continue
        product = all_search[rows[sec]]
        try:
            _validate_archival_spoc_120s(product)
            lc_p = safe_download(product, tic_id, download_all=False,
                                 **({'quality_bitmask': v93_pre.QUALITY_DEFAULT_BITMASK} if 'V93_PREPROCESS' in scan.switches else {}))
            if lc_p is None:
                _note_degradation(scan, 'JOINT_SECTOR_SKIPPED', sector=int(sec), reason='DOWNLOAD_RETURNED_NONE')
                continue
            _validate_archival_spoc_120s(product, lc_p)
            # Audit #9 + P2-06 + R2-11: unified CROWDSAP validation before joint stitching
            _c_ok, _c_val, _c_reason = _validate_crowdsap_value(getattr(lc_p, "meta", None), min_crowdsap=0.70)
            if not _c_ok:
                _note_degradation(
                    scan, 'JOINT_SECTOR_SKIPPED_CROWDSAP',
                    sector=int(sec),
                    crowdsap=(round(_c_val, 4) if _c_val is not None else None),
                    reason=_c_reason,
                )
                continue
        except Exception as exc:
            logger.warning("Joint sector %s of TIC %s skipped (%s)", sec, tic_id, exc)
            _note_degradation(scan, 'JOINT_SECTOR_SKIPPED', sector=int(sec), reason=type(exc).__name__)
            continue
        lc_collection.append(lc_p)
        used.append(sec)
    if len(used) >= 2:
        scan.joint_sectors = frozenset(used)
        scan.sde_min = float(_multisector_sde_threshold())


def _load_discovery_light_curve(host, sector):
    """Discovery-sector SPOC light curve and the CROWDSAP gate (Filter 0). Returns the host's result if it ends here."""
    if int(sector) in PROTECTED_SECTORS:
        raise ValueError(
            f"PROTECTED_SECTOR_FORBIDDEN: discovery sector {int(sector)} is protected "
            f"(PROTECTED_SECTORS={sorted(PROTECTED_SECTORS)})"
        )
    ledger, tic_id = host.ledger, host.tic_id
    try:
        if ledger is not None:
            try:
                ledger.record_spoc_search_start(target=f"TIC {tic_id}", mission="TESS", author="SPOC", sector=sector, exptime=120)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_spoc_search_start", _obs_exc)  # C1d
        search_res = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", sector=sector, exptime=120)
    except Exception as search_exc:
        if ledger is not None:
            try:
                ledger.record_spoc_search_error(exc=search_exc)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_spoc_search_error", _obs_exc)  # C1d
        raise search_exc

    if len(search_res) == 0:
        if ledger is not None:
            try:
                ledger.record_spoc_search(num_products=0)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_spoc_search", _obs_exc)  # C1d
        return host.make_res(tic_id, "SKIP_NO_DATA", "SKIP: No SPOC data in target sector", None)

    if ledger is not None:
        try:
            prod_info = _extract_product_identity(search_res[0])
            ledger.record_spoc_search(num_products=len(search_res), selected_product_info=prod_info)
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.record_spoc_search", _obs_exc)  # C1d

    last_sector = sector
    lc_collection = [safe_download(search_res[0], tic_id, download_all=False,
                                  **({'quality_bitmask': v93_pre.QUALITY_DEFAULT_BITMASK} if 'V93_PREPROCESS' in host.switches else {}))]

    _want_sectors = bool(RC2_RECORD_ALL_GATES or 'V93_SWEET_P2' in host.switches or 'V93_MULTISECTOR_JOINT' in host.switches)
    _st_kw = {'v93_preprocess': True} if 'V93_PREPROCESS' in host.switches else {}
    if _want_sectors:
        _st_kw['return_sector_ids'] = True
    _st = extract_and_stitch_arrays(lc_collection, edge_trim_days=0.10, **_st_kw)
    if len(_st) == 7:
        t, f, ferr, dx, dy, crowdsap, sector_ids = _st
    else:
        t, f, ferr, dx, dy, crowdsap = _st
        sector_ids = np.full(len(t), int(sector), dtype=np.int64)

    # Check if CROWDSAP was defaulted or measured from metadata
    is_default_crowdsap = True
    if lc_collection and hasattr(lc_collection[0], "meta") and isinstance(lc_collection[0].meta, dict):
        c_val = lc_collection[0].meta.get("CROWDSAP")
        if c_val is not None and np.isfinite(float(c_val)) and float(c_val) > 0:
            is_default_crowdsap = False

    # Filter 0: SPOC Aperture Crowding Metric (CROWDSAP)
    if crowdsap < 0.70:
        if ledger is not None:
            try:
                ledger.record_crowding_gate(crowdsap=float(crowdsap), passed=False, is_default=is_default_crowdsap)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_crowding_gate", _obs_exc)  # C1d
        return host.make_res(tic_id, "REJECT_CROWDSAP", f"REJECT: Severe aperture crowding (CROWDSAP={crowdsap:.2f} < 0.70) -> Blended field", None)
    if ledger is not None:
        try:
            ledger.record_crowding_gate(crowdsap=float(crowdsap), passed=True, is_default=is_default_crowdsap)
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.record_crowding_gate", _obs_exc)  # C1d
    if 'V93_MULTISECTOR_JOINT' in host.switches:
        try:
            _all_joint = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=120)
        except Exception as exc:
            logger.warning("Joint sector query failed for TIC %s (%s); single-sector search", tic_id, exc)
            host.note_degradation('JOINT_QUERY_FAILED_SINGLE_SECTOR_FALLBACK', error=type(exc).__name__)
            _all_joint = ()
        _joint_extend(_all_joint, tic_id, sector, lc_collection, host)
        if len(lc_collection) >= 2:
            _st2 = extract_and_stitch_arrays(lc_collection, edge_trim_days=0.10, **_st_kw)
            if len(_st2) == 7:
                t, f, ferr, dx, dy, _, sector_ids = _st2
            else:
                t, f, ferr, dx, dy, _ = _st2
                sector_ids = np.full(len(t), int(sector), dtype=np.int64)
    host.last_sector, host.crowdsap = last_sector, crowdsap
    host.t, host.f, host.ferr, host.dx, host.dy = t, f, ferr, dx, dy
    host.sector_id = sector_ids
    # Pre-flare_keep, pre-wotan raw PDCSAP copy for sweet_p2_quadrature (AUD-07)
    host.t_raw = np.array(t, dtype=float, copy=True)
    host.f_raw = np.array(f, dtype=float, copy=True)
    host.sector_id_raw = np.array(sector_ids, dtype=np.int64, copy=True)
    host.t_untrimmed = None
    if RC2_RECORD_ALL_GATES or 'V93_LOTO_DOMINANCE' in host.switches:
        try:
            _untrim = []
            _v93p = 'V93_PREPROCESS' in host.switches
            for _lc_sec in lc_collection:
                if not hasattr(_lc_sec, 'time') or not hasattr(_lc_sec, 'flux'):
                    continue
                _ts = to_numpy(_lc_sec.time)
                _fs = to_numpy(_lc_sec.flux)
                if hasattr(_lc_sec, 'quality') and _lc_sec.quality is not None:
                    _qv = v93_pre.quality_valid(np.asarray(_lc_sec.quality, dtype=int), _v93p)
                else:
                    _qv = np.ones_like(_ts, dtype=bool)
                _vs = np.isfinite(_ts) & np.isfinite(_fs) & (_fs > 0) & _qv
                if np.sum(_vs) >= 500:
                    _untrim.append(_ts[_vs])
            if _untrim:
                host.t_untrimmed = np.sort(np.concatenate(_untrim))
        except Exception:
            host.t_untrimmed = None


def _residual_flare_clip(switches, t, f, ferr, dx, dy, trend, in_known):
    """V93_PREPROCESS: drop upper outliers of f / trend (flares), never the transits; identity when the switch is off."""
    if 'V93_PREPROCESS' not in switches:
        return t, f, ferr, dx, dy, trend, in_known
    k = v93_pre.flare_keep(f / trend)
    return t[k], f[k], ferr[k], dx[k], dy[k], trend[k], in_known[k]


def _mask_and_detrend(host):
    """Upper outlier clip, known-TOI transit mask and its size gate, detrending and the BLS input arrays."""
    tic_id = host.tic_id
    t, f, ferr, dx, dy = host.t, host.f, host.ferr, host.dx, host.dy
    med_f = np.median(f)
    mad_std = 1.4826 * np.median(np.abs(f - med_f))
    # V93_PREPROCESS: no raw-flux clip (it cuts rotation crests); flares are clipped on the detrended residuals below
    keep = np.ones(len(f), dtype=bool) if 'V93_PREPROCESS' in host.switches else f < (med_f + 3.0 * mad_std)
    t, f, ferr, dx, dy = t[keep], f[keep], ferr[keep], dx[keep], dy[keep]
    # Item 57.3(c): the sector of every cadence that reaches the search arrays, sliced like t, f, ferr, dx, dy
    _sid_raw = getattr(host, 'sector_id', None)
    if 'V93_MULTISECTOR_JOINT' in host.switches and _sid_raw is not None and len(_sid_raw) != len(keep):
        # P2C2A-R1 P3-3: a sector map that does not follow the cadences must not silently revert to confirmed-by-construction
        raise ValueError(f"V93_MULTISECTOR_JOINT: sector_id has {len(_sid_raw)} entries for {len(keep)} cadences")
    sid = np.asarray(_sid_raw)[keep] if ('V93_MULTISECTOR_JOINT' in host.switches and _sid_raw is not None) else None

    known_transits = get_known_transits_for_tic(tic_id)
    is_toi_host = len(known_transits) > 0
    in_known_transit = np.zeros(len(t), dtype=bool)

    if is_toi_host:
        for kp in known_transits:
            pk = kp["period"]
            t0k = kp["t0"]
            durk = kp["duration"]
            phk = ((t - t0k + 0.5 * pk) % pk) - 0.5 * pk
            # Expanded buffer: +- 1.0 * duration (covers ingress/egress tails and up to +-45 min TTVs)
            in_known_transit |= (np.abs(phk) <= (1.0 * durk))
        mask_frac = float(np.mean(in_known_transit))
        if mask_frac > 0.40:
            return host.make_res(tic_id, "REJECT_TOI_MASK_TOO_LARGE", f"REJECT: Known TOI transits cover > 40% of light curve ({mask_frac*100:.1f}%)", None)

    if is_toi_host and np.any(in_known_transit):
        # Goal 2: Linear interpolation across known transits BEFORE Savitzky-Golay detrending prevents filter edge ringing
        f_for_trend = f.copy()
        f_for_trend[in_known_transit] = np.interp(
            t[in_known_transit], t[~in_known_transit], f[~in_known_transit]
        )
        trend = _detrend(t, f_for_trend, None, host.switches)
        if sid is not None and 'V93_PREPROCESS' in host.switches:
            sid = sid[v93_pre.flare_keep(f / trend)]
        t, f, ferr, dx, dy, trend, in_known_transit = _residual_flare_clip(host.switches, t, f, ferr, dx, dy, trend, in_known_transit)
        flat_f_init = f / trend
        flat_ferr_init = ferr / trend

        # Create masked residual arrays for BLS periodic signal search
        keep_res = ~in_known_transit
        t_bls = t[keep_res]
        flat_f_bls = flat_f_init[keep_res]
        flat_ferr_bls = flat_ferr_init[keep_res]
        dx_bls = dx[keep_res]
        dy_bls = dy[keep_res]
    else:
        trend = _detrend(t, f, None, host.switches)
        if sid is not None and 'V93_PREPROCESS' in host.switches:
            sid = sid[v93_pre.flare_keep(f / trend)]
        t, f, ferr, dx, dy, trend, in_known_transit = _residual_flare_clip(host.switches, t, f, ferr, dx, dy, trend, in_known_transit)
        flat_f_init = f / trend
        flat_ferr_init = ferr / trend
        keep_res = np.ones(len(t), dtype=bool)
        t_bls = t
        flat_f_bls = flat_f_init
        flat_ferr_bls = flat_ferr_init
        dx_bls = dx
        dy_bls = dy

    host.t, host.f, host.ferr = t, f, ferr
    host.known_transits, host.is_toi_host, host.in_known_transit = known_transits, is_toi_host, in_known_transit
    host.keep_res, host.t_bls, host.flat_f_bls, host.flat_ferr_bls = keep_res, t_bls, flat_f_bls, flat_ferr_bls
    host.dx_bls, host.dy_bls = dx_bls, dy_bls
    host.sector_id_bls = sid[keep_res] if sid is not None else None   # aligned with t_bls; host.sector_id_raw stays raw


def _whitened_sde_window_pts(periods, switches):
    """Running-median window (points) of the SDE actually used, or None when the SDE has no such window.
    V93_ENGINE_TLS: stock TLS SDE, no running median -> None. Legacy Kovacs whitening -> 501. V93_ENGINE_TLS_MAD
    (mad_sde_from_sr, absolute ln P step), V93_ENGINE_BLS_TLS and V93_SCALE_SDE (scale_invariant_sde, signed step):
    the +-0.25 ln P window of aldebaran_core.search. The two engines differ only on a descending grid; each branch
    mirrors its engine and a test patches the engine's median_filter to prove the equality."""
    if 'V93_ENGINE_TLS' in switches:
        return None
    mad = 'V93_ENGINE_TLS_MAD' in switches
    if not (mad or switches & {'V93_ENGINE_BLS_TLS', 'V93_SCALE_SDE'}):
        return 501
    p = np.asarray(periods, float)
    n = len(p)
    step = np.diff(np.log(p)) if n > 1 else None
    dlnp = (float(np.median(np.abs(step) if mad else step)) if n > 1 else 1.0)
    win = int(max(11, 2 * round(0.25 / max(dlnp, 1e-9)) + 1))
    return min(win, (n // 2) * 2 - 1) if n > 11 else 1


def _v93_star(scan):
    """(R*, M*) in solar units for the duration grid; NaN (a solar star) when the TIC query fails or has no values."""
    if scan.star_info_cache is None:
        try:
            scan.star_info_cache = get_stellar_and_gaia_params(scan.tic_id)
        except Exception as exc:
            logger.warning("TIC parameters unavailable for the duration grid of TIC %s (%s)", scan.tic_id, exc)
            _note_degradation(scan, 'TIC_PARAMS_UNAVAILABLE_SOLAR_STAR_GRID', error=type(exc).__name__)
            return float('nan'), float('nan')
    info = scan.star_info_cache
    if info.get('tic_query_error') or not info.get('has_params'):
        _note_degradation(scan, 'TIC_PARAMS_UNAVAILABLE_SOLAR_STAR_GRID',
                          error=str(info.get('tic_query_error') or 'NO_PARAMS')[:80])
        return float('nan'), float('nan')
    return float(info['r_star']), float(info['m_star'])


def _v93_grid(scan, min_period, max_p):
    """Period grid and trial durations for the V93 search switches (aldebaran_core.search)."""
    sw, t = scan.switches, scan.t_bls
    r_star, m_star = _v93_star(scan)
    if sw & {'V93_ENGINE_BLS', 'V93_ENGINE_TLS', 'V93_ENGINE_TLS_MAD', 'V93_ENGINE_BLS_TLS', 'V93_MULTISECTOR_JOINT'}:
        periods, limited = v93_search.log_period_grid(min_period, max_p, float(t[-1] - t[0]))
        scan.v93_grid_limited = bool(limited)
    else:  # SEARCH_GRID and SCALE_SDE alone keep the v9.2.0 9000-point linear frequency grid
        periods = (1.0 / np.linspace(1.0 / max_p, 1.0 / min_period, 9000))[::-1]
    if 'V93_SEARCH_GRID' in sw:
        durations = v93_search.duration_grid(max_p, r_star, m_star, max(v93_pre.BIWEIGHT_BANK_DAYS) if 'V93_BIWEIGHT' in sw else None)
    else:
        durations = np.linspace(0.045, 0.18, 12)
    return periods, durations


def _v93_tls_threads():
    env_tls = os.environ.get('ALDEBARAN_TLS_THREADS')
    if env_tls is not None and str(env_tls).strip() != '':
        return max(1, int(env_tls))
    if os.environ.get('OMP_NUM_THREADS') == '1':
        return 1
    return max(1, int(os.environ.get('PBS_NCPUS') or 1))


def _v93_power(scan, periods, durations, min_period, max_p):
    """The V93 engines. Returns (bls_res-like with period, transit_time and duration per period, sde per period)."""
    sw = scan.switches
    t, f, dy = scan.t_bls, scan.flat_f_bls, scan.flat_ferr_bls
    r_star, m_star = _v93_star(scan)
    _bls_hook = BoxLeastSquares(t, f, dy=dy)
    threads = _v93_tls_threads()
    if 'V93_ENGINE_TLS_MAD' in sw:
        res, sde = v93_search.tls_mad_search(
            t, f, dy, min_period, max_p, r_star, m_star,
            durations=durations, max_peaks=MAX_PEAKS_PER_STAR, threads=threads,
        )
        if hasattr(BoxLeastSquares, '_sink'):
            BoxLeastSquares._sink['result'] = res
        return res, sde
    if 'V93_ENGINE_TLS' in sw:
        per, sde = v93_search.tls_search(t, f, dy, min_period, max_p, r_star, m_star, threads=threads)
        res = v93_search.engine_result(t, f, dy, per, sde, durations)
        top = v93_search.select_distinct_peaks(per, sde, max_peaks=MAX_PEAKS_PER_STAR)
        res = v93_search.fill_peaks(res, t, f, dy, top, durations)
        if hasattr(BoxLeastSquares, '_sink'):
            BoxLeastSquares._sink['result'] = res
        return res, sde
    if 'V93_ENGINE_BLS_TLS' in sw:
        res, sde = v93_search.bls_tls_hybrid_search(t, f, dy, periods, durations, min_period, max_p, r_star, m_star,
                                                    threads=threads)
        if hasattr(BoxLeastSquares, '_sink'):
            BoxLeastSquares._sink['result'] = res
        return res, sde
    if 'V93_SEARCH_GRID' in sw:
        res = v93_search.bls_capped(t, f, dy, periods, durations, r_star, m_star)
    else:
        res = _bls_hook.power(periods, durations)
    if 'V93_SCALE_SDE' in sw:
        sde, _ = v93_search.scale_invariant_sde(res.power, res.duration, periods)
    else:
        sde, _ = compute_whitened_kovacs_sde(res.power, window_pts=501)
    if hasattr(BoxLeastSquares, '_sink'):
        BoxLeastSquares._sink['result'] = res
    return res, sde


def _search_bls_peaks(host, min_period, max_period):
    """The baseline gate, the BLS search with the Kovacs whitened SDE, and the distinct peaks to evaluate."""
    ledger, tic_id = host.ledger, host.tic_id
    t_bls, flat_f_bls, flat_ferr_bls = host.t_bls, host.flat_f_bls, host.flat_ferr_bls
    max_p = min(max_period, (t_bls[-1] - t_bls[0]) * 0.48)
    if max_p <= min_period:
        if ledger is not None:
            try:
                ledger.record_baseline_gate(
                    span=float(t_bls[-1] - t_bls[0]),
                    min_period=float(min_period),
                    max_period=float(max_period),
                    max_p=float(max_p),
                    passed=False
                )
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_baseline_gate", _obs_exc)  # C1d
        return host.make_res(tic_id, "REJECT_BASELINE", "REJECT: Time baseline too short", None)
    if ledger is not None:
        try:
            ledger.record_baseline_gate(
                span=float(t_bls[-1] - t_bls[0]),
                min_period=float(min_period),
                max_period=float(max_period),
                max_p=float(max_p),
                passed=True
            )
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.record_baseline_gate", _obs_exc)  # C1d

    v93_search_on = bool(host.switches & {'V93_SEARCH_GRID', 'V93_SCALE_SDE', 'V93_ENGINE_BLS',
                                          'V93_ENGINE_TLS', 'V93_ENGINE_TLS_MAD', 'V93_ENGINE_BLS_TLS',
                                          'V93_MULTISECTOR_JOINT'})
    if v93_search_on:
        periods, durations = _v93_grid(host, min_period, max_p)
        freqs = (1.0 / periods)[::-1]
    else:
        freqs = np.linspace(1.0 / max_p, 1.0 / min_period, 9000)
        periods = (1.0 / freqs)[::-1]
        # Start durations at 0.045d (1.08h) to prevent BLS grid boundary collapse
        durations = np.linspace(0.045, 0.18, 12)

    if ledger is not None:
        try:
            ledger.record_bls_start(
                n_freq=len(freqs),
                min_freq=float(freqs[0]),
                max_freq=float(freqs[-1]),
                min_dur=float(durations[0]),
                max_dur=float(durations[-1]),
                n_dur=len(durations)
            )
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.record_bls_start", _obs_exc)  # C1d

    try:
        if v93_search_on:
            bls_res, sde_arr = _v93_power(host, periods, durations, min_period, max_p)
            periods = np.asarray(bls_res.period)
        else:
            bls_model = BoxLeastSquares(t_bls, flat_f_bls, dy=flat_ferr_bls)
            bls_res = bls_model.power(periods, durations)
            # Kovács et al. (2002) whitened linear Signal Residue SDE
            sde_arr, _ = compute_whitened_kovacs_sde(bls_res.power, window_pts=501)
        top_peak_indices = get_top_distinct_bls_peaks(periods, sde_arr, max_peaks=MAX_PEAKS_PER_STAR)
    except Exception as bls_exc:
        if ledger is not None:
            try:
                ledger.record_bls_error(exc=bls_exc)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_bls_error", _obs_exc)  # C1d
        raise bls_exc

    if ledger is not None:
        try:
            ledger.record_bls_search(
                n_freq=len(freqs),
                min_freq=float(freqs[0]),
                max_freq=float(freqs[-1]),
                min_dur=float(durations[0]),
                max_dur=float(durations[-1]),
                n_dur=len(durations),
                window_pts=_whitened_sde_window_pts(periods, host.switches),  # AUD-13: the window actually used
                top_peak_indices=[int(idx) for idx in top_peak_indices]
            )
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.record_bls_search", _obs_exc)  # C1d
    # AUD-12 / F4: search.py (frozen) already labels every TLS-MAD peak whose ephemeris fell back to a box fit.
    _eph_src = getattr(bls_res, 'peak_ephemeris_source', None)
    if isinstance(_eph_src, dict):
        for _i in top_peak_indices:
            _src = str(_eph_src.get(int(_i), ''))
            if _src.startswith('box_fallback:'):
                host.note_degradation('TLS_EPHEMERIS_BOX_FALLBACK', peak_index=int(_i),
                                      period_days=round(float(periods[int(_i)]), 6), reason=_src.split(':', 1)[1])
    host.periods, host.bls_res, host.sde_arr, host.top_peak_indices = periods, bls_res, sde_arr, top_peak_indices


def _peak_signal_gates(host, peak):
    """Filters 1 and 2: SDE, duty cycle, known-planet harmonic, in-transit points, refined detrending and depth."""
    if host.rc2_trace is not None:
        host.rc2_trace.update(peak_rank=peak.rank, period_days=peak.best_p, t0_btjd=peak.best_t0,
                              duration_days=peak.best_dur, sde=peak.sde)
    # Filter 1: Signal Detection Efficiency (SDE >= 6.0) & Duty Cycle
    host.trace_gate('SDE', 'REJECT' if peak.sde < host.sde_min else 'PASS', sde=peak.sde)
    if peak.sde < host.sde_min:
        if host.ledger is not None:
            try:
                host.ledger.record_low_sde_gate(
                    peak_idx=int(peak.peak_idx),
                    rank_idx=peak.rank,
                    sde=peak.sde,
                    passed=False
                )
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_low_sde_gate", _obs_exc)  # C1d
        host.reject(peak, "EMPTY_LOW_SDE", f"Empty (SDE={peak.sde:.1f})", defer=False, stop='break')
        return STOP_RANKS
    else:
        if host.ledger is not None:
            try:
                host.ledger.record_low_sde_gate(
                    peak_idx=int(peak.peak_idx),
                    rank_idx=peak.rank,
                    sde=peak.sde,
                    passed=True
                )
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.record_low_sde_gate", _obs_exc)  # C1d

    host.trace_gate('DUTY_CYCLE', 'REJECT' if peak.best_dur / peak.best_p > 0.095 else 'PASS', duty_cycle=peak.best_dur / peak.best_p)
    if (peak.best_dur / peak.best_p) > 0.095:
        if host.reject(peak, "REJECT_DUTY_CYCLE", f"REJECT [SDE={peak.sde:.1f}, P={peak.best_p:.3f}d]: Duty cycle too wide ({peak.best_dur/peak.best_p:.2f}) -> Sinusoidal variable", defer=True):
            return NEXT_RANK

    # Harmonic protection: reject integer/fractional period multiples of masked known TOI planets
    if host.is_toi_host:
        is_harmonic = False
        harmonic_reason = ""
        for kp in host.known_transits:
            pk = kp["period"]
            for num, den in [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (1, 4), (4, 1)]:
                exp_p = pk * (num / den)
                if abs(peak.best_p - exp_p) / exp_p < 0.015:
                    if 'V93_TOI_RESONANCE_T0' in host.switches and not v93_vet.epochs_overlap(
                            host.t, peak.best_p, peak.best_t0, peak.best_dur,
                            pk, kp['t0'], kp['duration']):
                        continue
                    is_harmonic = True
                    harmonic_reason = f"Harmonic {num}/{den} of known TOI {kp['toi']} (P={pk:.4f}d)"
                    break
            if is_harmonic:
                break
        host.trace_gate('KNOWN_PLANET_HARMONIC', 'REJECT' if is_harmonic else 'PASS', reason=harmonic_reason)
        if is_harmonic:
            if host.reject(peak, "REJECT_KNOWN_PLANET_HARMONIC", f"REJECT [SDE={peak.sde:.1f}, P={peak.best_p:.4f}d]: {harmonic_reason}", defer=True):
                return NEXT_RANK

    phase_full = fold_phase_centered(host.t, peak.best_t0, peak.best_p, in_days=True)
    peak.phase = phase_full[host.keep_res]
    transit_mask = (np.abs(phase_full) < (0.6 * peak.best_dur)) | host.in_known_transit
    peak.transit_mask = transit_mask

    host.trace_gate('POINTS', 'REJECT' if np.sum(np.abs(peak.phase) < (0.6 * peak.best_dur)) < 6 or np.sum(~transit_mask) < 100 else 'PASS',
                    n_in=int(np.sum(np.abs(peak.phase) < (0.6 * peak.best_dur))), n_out=int(np.sum(~transit_mask)))
    if np.sum(np.abs(peak.phase) < (0.6 * peak.best_dur)) < 6 or np.sum(~transit_mask) < 100:
        if host.reject(peak, "REJECT_POINTS", f"REJECT [SDE={peak.sde:.1f}, P={peak.best_p:.3f}d]: Insufficient in-transit points", defer=True):
            return NEXT_RANK

    if 'V93_SEARCH_GRID' in host.switches:  # diagnostic only: never a veto (the 13.7 d band alone never sets the flag)
        host.trace_gate('ORBIT_GAP_ARTIFACT_DIAG', 'FLAG' if (_og := v93_search.orbit_gap_artifact(host.t, peak.best_p, peak.best_t0, peak.best_dur))['flag'] else 'PASS', **_og)

    f_for_ref = host.f.copy()
    if host.is_toi_host and np.any(host.in_known_transit):
        f_for_ref[host.in_known_transit] = np.interp(
            host.t[host.in_known_transit], host.t[~host.in_known_transit], host.f[~host.in_known_transit]
        )
    trend_refined = _detrend(host.t, f_for_ref, transit_mask, host.switches, duration=peak.best_dur)
    peak.flat_f = (host.f / trend_refined)[host.keep_res]
    peak.flat_ferr = (host.ferr / trend_refined)[host.keep_res]
    peak.t_curr_eval = host.t_bls
    peak.dx_curr_eval = host.dx_bls
    peak.dy_curr_eval = host.dy_bls

    peak.in_tr = np.abs(peak.phase) < (0.45 * peak.best_dur)
    peak.out_tr = np.abs(peak.phase) > (0.65 * peak.best_dur)
    peak.baseline = float(np.nanmedian(peak.flat_f[peak.out_tr])) if np.any(peak.out_tr) else 1.0
    peak.depth_ppm = float((peak.baseline - np.nanmean(peak.flat_f[peak.in_tr])) * 1e6) if np.any(peak.in_tr) else float('nan')
    # SPOC PDCSAP light curves are already corrected for aperture crowding (CROWDSAP).
    # Do NOT divide by crowdsap again to prevent double dilution overcorrection.
    peak.true_depth_ppm = peak.depth_ppm
    full_t14_mask = np.abs(peak.phase) < (0.5 * peak.best_dur)
    full_t14_depth_ppm = float((peak.baseline - np.nanmean(peak.flat_f[full_t14_mask])) * 1e6) if np.any(full_t14_mask) else float('nan')
    if 'V93_FULL_T14_DEPTH' in host.switches:
        peak.depth_ppm = v93_vet.full_t14_depth(peak.phase, peak.flat_f, peak.best_dur, peak.baseline)
        peak.true_depth_ppm = peak.depth_ppm
    logger.info("RC2_DEPTH peak=%s core_depth_ppm=%s full_t14_depth_ppm=%s",
                peak.rank, peak.depth_ppm, full_t14_depth_ppm)

    peak.base_telemetry = f"[Peak#{peak.rank} | SDE={peak.sde:.1f} | P={peak.best_p:.4f}d | Depth={peak.depth_ppm:.0f}ppm]"

    # Filter 2: Transit depth bounds, transit-scaled baseline SNR & mean shoulder check
    depth_upper_failed = (not np.isfinite(full_t14_depth_ppm) or full_t14_depth_ppm > 33000 if 'DEPTH_FULL_T14' in host.switches else
                          peak.true_depth_ppm > (35000 if 'DEPTH_UPPER' in host.switches else 30000))
    depth_rejected = bool(depth_upper_failed or not np.isfinite(peak.depth_ppm) or peak.depth_ppm < 180)
    host.trace_gate('DEPTH', 'REJECT' if depth_rejected else 'PASS',
                    core_depth_ppm=peak.depth_ppm, full_t14_depth_ppm=full_t14_depth_ppm)
    if depth_rejected:
        host.peak_evidence = dict(
            peak_rank=int(peak.rank),
            period_days=float(peak.best_p),
            t0_btjd=float(peak.best_t0),
            duration_days=float(peak.best_dur),
            gates=[{
                'gate': 'DEPTH',
                'status': 'REJECT',
                'metrics': {
                    'depth_ppm': float(peak.depth_ppm) if np.isfinite(peak.depth_ppm) else None,
                    'true_depth_ppm': float(peak.true_depth_ppm) if np.isfinite(peak.true_depth_ppm) else None,
                },
            }],
            disposition='REJECT',
            cause='REJECT_DEPTH',
        )
        host.vetting_diagnostics.append(host.peak_evidence)
        if host.reject(peak, "REJECT_DEPTH", f"REJECT {peak.base_telemetry}: Depth out of planetary bounds (Undiluted={peak.true_depth_ppm:.0f}ppm)"):
            return NEXT_RANK


def _peak_shape_gates(host, peak):
    """Transit shape: binned morphology and shoulder bump, V shape, number of transits."""
    peak.win_phase = min(0.15 * peak.best_p, 3.0 * peak.best_dur)
    peak.vis = np.abs(peak.phase) <= peak.win_phase
    bins = np.linspace(-peak.win_phase, peak.win_phase, 41)
    if np.any(peak.vis):
        peak.bin_means, bin_edges, _ = stats.binned_statistic(peak.phase[peak.vis], peak.flat_f[peak.vis], statistic="mean", bins=bins)
        peak.bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    else:
        peak.bin_means = np.full(40, np.nan)
        peak.bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_width = (2.0 * peak.win_phase) / 40.0
    n_bins_in_tr = max(1.0, peak.best_dur / bin_width)

    oot_bins = (np.abs(peak.bin_centers) > (0.75 * peak.best_dur)) & np.isfinite(peak.bin_means)
    if np.sum(oot_bins) >= 6:
        oot_std_ppm = float(np.nanstd(peak.bin_means[oot_bins]) * 1e6)
        oot_se_transit_ppm = oot_std_ppm / np.sqrt(n_bins_in_tr)
        if 'V93_REDNOISE_VETTING' in host.switches:
            noise = v93_vet.block_noise(peak.t_curr_eval, peak.flat_f, peak.out_tr, peak.best_dur,
                phase=peak.phase, orbit_num=compute_orbit_number(peak.t_curr_eval, peak.best_t0, peak.best_p),
                period=peak.best_p, baseline=peak.baseline)
            n_events = len(np.unique(compute_orbit_number(peak.t_curr_eval[peak.in_tr], peak.best_t0, peak.best_p))) if np.any(peak.in_tr) else 0
            oot_se_transit_ppm = v93_vet.mean_error_ppm(oot_se_transit_ppm, noise, max(n_events, 1))
            host.trace_gate('REDNOISE_MORPHOLOGY', noise['status'], block_noise=noise)

        left_sh = (peak.bin_centers < -0.55 * peak.best_dur) & (peak.bin_centers > -1.50 * peak.best_dur) & np.isfinite(peak.bin_means)
        right_sh = (peak.bin_centers > 0.55 * peak.best_dur) & (peak.bin_centers < 1.50 * peak.best_dur) & np.isfinite(peak.bin_means)
        l_bump = float((np.nanmean(peak.bin_means[left_sh]) - peak.baseline) * 1e6) if np.any(left_sh) else 0.0
        r_bump = float((np.nanmean(peak.bin_means[right_sh]) - peak.baseline) * 1e6) if np.any(right_sh) else 0.0
        shoulder_bump_ppm = max(l_bump, r_bump)
        shoulder_limit_ppm = .35 * peak.depth_ppm
        if 'V93_REDNOISE_VETTING' in host.switches:
            shoulder_limit_ppm = max(shoulder_limit_ppm, 5.5 * oot_se_transit_ppm)

        morph_reject = bool(not np.isfinite(peak.depth_ppm) or peak.depth_ppm < 5.5 * oot_se_transit_ppm or shoulder_bump_ppm > shoulder_limit_ppm)
        host.trace_gate('MORPHOLOGY', 'REJECT' if morph_reject else 'PASS',
                        depth_ppm=peak.depth_ppm, oot_se_transit_ppm=oot_se_transit_ppm, shoulder_bump_ppm=shoulder_bump_ppm)
        if morph_reject:
            if host.reject(peak, "REJECT_MORPHOLOGY", f"REJECT {peak.base_telemetry}: Wavy baseline / shoulder bump (OOT_std={oot_std_ppm:.0f}ppm, Bump={shoulder_bump_ppm:.0f}ppm)"):
                return NEXT_RANK
    else:
        if 'V93_REDNOISE_VETTING' in host.switches:
            host.trace_gate('REDNOISE_MORPHOLOGY', 'NOT_EVALUATED', reason='INSUFFICIENT_OOT_BINS', n_oot_bins=int(np.sum(oot_bins)))
        host.trace_gate('MORPHOLOGY', 'NOT_EVALUATED', reason='INSUFFICIENT_OOT_BINS', n_oot_bins=int(np.sum(oot_bins)))

    peak.v_shape_warning = False
    peak.v_shape_ratio = None
    core_mask = np.abs(peak.phase) < (0.18 * peak.best_dur)
    wing_mask = (np.abs(peak.phase) > (0.24 * peak.best_dur)) & (np.abs(peak.phase) < (0.44 * peak.best_dur))
    v_applicable = bool(np.isfinite(peak.true_depth_ppm) and peak.true_depth_ppm > 4000)
    core_depth, wing_depth = None, None
    if np.sum(core_mask) >= 3 and np.sum(wing_mask) >= 3:
        core_depth = float((peak.baseline - np.nanmean(peak.flat_f[core_mask])) * 1e6)
        wing_depth = float((peak.baseline - np.nanmean(peak.flat_f[wing_mask])) * 1e6)
        if np.isfinite(core_depth) and core_depth > 0 and np.isfinite(wing_depth):
            peak.v_shape_ratio = float(wing_depth / core_depth)
    if v_applicable and peak.v_shape_ratio is not None:
        peak.v_shape_warning = bool(peak.v_shape_ratio < 0.48)
        host.trace_gate('V_SHAPE', 'WARN' if peak.v_shape_warning and 'V_SHAPE_FLAG' in host.switches else ('REJECT' if peak.v_shape_warning else 'PASS'),
                        applicable=True, core_depth_ppm=core_depth, wing_depth_ppm=wing_depth,
                        v_shape_ratio=peak.v_shape_ratio, warning=peak.v_shape_warning)
        if peak.v_shape_warning and 'V_SHAPE_FLAG' in host.switches:
            logger.info('V_SHAPE_GRAZING_WARN peak=%s wing/core=%s', peak.rank, peak.v_shape_ratio)
        if peak.v_shape_warning and 'V_SHAPE_FLAG' not in host.switches:
            if host.reject(peak, "REJECT_V_SHAPE", f"REJECT {peak.base_telemetry}: Sharp V-shaped grazing profile (wing/core={peak.v_shape_ratio:.2f}) -> Grazing EB"):
                return NEXT_RANK
    else:
        host.trace_gate('V_SHAPE', 'PASS', applicable=v_applicable, core_depth_ppm=core_depth,
                        wing_depth_ppm=wing_depth, v_shape_ratio=peak.v_shape_ratio, warning=False)

    # Filter 3: Multiplicity (>= 3 transits), Odd-Even symmetry & Phase 0.5 Secondary Eclipse Test
    peak.orbit_num = compute_orbit_number(peak.t_curr_eval, peak.best_t0, peak.best_p)
    peak.unique_transits = len(np.unique(peak.orbit_num[peak.in_tr]))
    host.trace_gate('MULTIPLICITY', 'REJECT' if peak.unique_transits < 3 else 'PASS', n_transits=int(peak.unique_transits))
    if peak.unique_transits < 3:
        if host.reject(peak, "REJECT_FEW_TRANSITS", f"REJECT {peak.base_telemetry}: Only {peak.unique_transits} transits observed (requires >= 3)"):
            return NEXT_RANK


def _peak_binary_gates(host, peak):
    """Filters 3 and 4: odd-even depth, transit consistency, secondary eclipse, centroid."""
    peak.odd_even_result = compute_odd_even_v2(
        peak.t_curr_eval, peak.flat_f, peak.phase, peak.in_tr, peak.out_tr, peak.orbit_num,
        peak.best_p, peak.best_dur, peak.baseline
    )
    logger.info("ODD_EVEN_V2_EXPERIMENTAL %s", peak.odd_even_result)
    peak.odd_even_not_testable = ('A2' in host.switches and
        peak.odd_even_result.reason == 'UNREPLICATED_PARITY_NO_VALIDATED_PRIOR' and
        (peak.odd_even_result.diagnostics.get('n_odd', 0) < 2 or peak.odd_even_result.diagnostics.get('n_even', 0) < 2))
    peak.odd_even_unresolved = peak.odd_even_result.status != "ASSESSED" and not peak.odd_even_not_testable
    def finite_or_none(value):
        return float(value) if np.isfinite(value) else None
    host.peak_evidence = dict(peak_rank=int(peak.rank), period_days=peak.best_p,
        t0_btjd=peak.best_t0, duration_days=peak.best_dur,
        odd_even_status='ODD_EVEN_NOT_TESTABLE' if peak.odd_even_not_testable else ('INCONCLUSIVE' if peak.odd_even_unresolved else ('REJECT' if peak.odd_even_result.sigma > 2.8 else 'PASS')),
        odd_even_reason=peak.odd_even_result.reason,
        odd_even_metrics={key: finite_or_none(getattr(peak.odd_even_result, key))
                          for key in ('sigma', 'odd_depth', 'even_depth', 'odd_err', 'even_err')},
        odd_even_diagnostics=peak.odd_even_result.diagnostics,
        gates=[], disposition='EVALUATING', cause=None)
    # Existing diagnostics contain nonfinite missing measurements.
    host.peak_evidence = json.loads(json.dumps(host.peak_evidence, default=lambda v: v.item()))
    def json_finite(value):
        if isinstance(value, dict): return {k: json_finite(v) for k, v in value.items()}
        if isinstance(value, list): return [json_finite(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value): return None
        return value
    host.peak_evidence = json_finite(host.peak_evidence)
    if peak.v_shape_warning and 'V_SHAPE_FLAG' in host.switches:
        host.peak_evidence['warnings'] = ['V_SHAPE_GRAZING_WARN']
    host.vetting_diagnostics.append(host.peak_evidence)
    if 'V93_ZOE_2VS1' in host.switches:
        feature = v93_vet.odd_even_2vs1(peak.t_curr_eval, peak.flat_f, peak.phase, peak.orbit_num,
                                        peak.best_dur, peak.baseline, peak.best_p)
        host.peak_evidence['v93_zoe_2vs1'] = feature
        host.note_gate('ZOE_2VS1_DIAGNOSTIC', 'FLAG' if feature.get('flag') else feature['status'], feature=feature)
    peak.odd_even_sigma = peak.odd_even_result.sigma
    if peak.odd_even_not_testable:
        host.peak_evidence['odd_even_metrics'].update(sigma=None, odd_err=None, even_err=None)
        peak.odd_even_sigma = np.nan
        host.note_gate('ODD_EVEN', 'NOT_TESTABLE', n_odd=peak.odd_even_result.diagnostics['n_odd'],
                       n_even=peak.odd_even_result.diagnostics['n_even'], reason=peak.odd_even_result.reason)
    else:
        host.note_gate('ODD_EVEN', host.peak_evidence['odd_even_status'])
    if not peak.odd_even_unresolved and peak.odd_even_sigma > 2.8:
        if host.reject(peak, "REJECT_ODD_EVEN", f"REJECT {peak.base_telemetry}: Experimental odd/even reference Z={peak.odd_even_sigma:.3f} > 2.8 (uncalibrated; possible EB / Gap Alias)"):
            return NEXT_RANK

    # Robust individual transit consistency: require >= 60% of observed transit events to show a flux deficit
    # Rejects random white/red noise clusters in faint stars (e.g. TIC 674490)
    tr_orbits = np.unique(peak.orbit_num[peak.in_tr])
    neg_transits = sum(
        1 for orb in tr_orbits
        if np.sum((peak.orbit_num == orb) & peak.in_tr) >= 2
        and np.nanmean(peak.flat_f[(peak.orbit_num == orb) & peak.in_tr]) < peak.baseline
    )
    consistency_frac = neg_transits / max(len(tr_orbits), 1)
    host.note_gate('TRANSIT_CONSISTENCY', 'REJECT' if len(tr_orbits) >= 4 and consistency_frac < 0.60 else 'PASS', fraction=float(consistency_frac))
    if len(tr_orbits) >= 4 and consistency_frac < 0.60:
        if host.reject(peak, "REJECT_INCONSISTENT_TRANSITS", f"REJECT {peak.base_telemetry}: Inconsistent individual transits ({neg_transits}/{len(tr_orbits)} show dip) -> Noise cluster"):
            return NEXT_RANK

    if RC2_RECORD_ALL_GATES or 'V93_LOTO_DOMINANCE' in host.switches:
        n_before_trim = None
        if getattr(host, 't_untrimmed', None) is not None:
            _ph_untrim = fold_phase_centered(host.t_untrimmed, peak.best_t0, peak.best_p, in_days=True)
            _orb_untrim = compute_orbit_number(host.t_untrimmed, peak.best_t0, peak.best_p)
            _in_untrim = np.abs(_ph_untrim) < (0.5 * peak.best_dur)
            n_before_trim = int(len(np.unique(_orb_untrim[_in_untrim])))
        n_after_trim = int(len(np.unique(peak.orbit_num[np.abs(peak.phase) < (0.5 * peak.best_dur)])))
        loto_info = v93_vet.loto_dominance(
            peak.t_curr_eval, peak.flat_f, peak.phase, peak.orbit_num,
            peak.best_dur, peak.best_p, peak.baseline,
            n_transits_before_edge_trim=n_before_trim,
            n_transits_after_edge_trim=n_after_trim,
        )
        if 'V93_LOTO_DOMINANCE' in host.switches:
            host.peak_evidence['v93_loto'] = loto_info
            host.note_gate('LOTO_DOMINANCE', loto_info['status'], **{k: v for k, v in loto_info.items() if k != 'status'})
        else:
            host.trace_gate('LOTO_DOMINANCE', loto_info['status'], **{k: v for k, v in loto_info.items() if k != 'status'})
        if 'V93_LOTO_DOMINANCE' in host.switches and loto_info['status'] == 'OK':
            if (loto_info['loto_snr'] is not None and loto_info['loto_snr'] < 3.0) or (
                    loto_info['max_ses_to_mes'] is not None and loto_info['max_ses_to_mes'] > 0.85):
                if host.reject(peak, "REJECT_SINGLE_EVENT_DOMINANCE",
                               f"REJECT {peak.base_telemetry}: Single-event dominance (LOTO_SNR={loto_info['loto_snr']:.2f}, max_SES/MES={loto_info['max_ses_to_mes']:.3f})"):
                    return NEXT_RANK

    # Secondary Eclipse Test (full out-of-transit scan for eccentric EBs with Sidak-Bonferroni trials correction)
    # ARGON_DECISIONS item 28.3 (SCI-79): before the secondary scan, mask transits of confirmed independent
    # signals (earlier CANDIDATE peaks) only when their periods are non-commensurate with best_p; never mask
    # commensurate periods (especially P or P/2, which could be an EB secondary).
    t_sec_eval, f_sec_eval = _mask_non_commensurate_companions(
        peak.t_curr_eval, peak.flat_f, peak.best_p, host.vetting_diagnostics, host.peak_evidence
    )
    _sec_disc = {}
    is_sec_eb, sec_snr, sec_depth_ppm, sec_phi, z_crit = host.secondary_scan(
        t_sec_eval, f_sec_eval, peak.best_p, peak.best_t0, peak.best_dur, peak.depth_ppm, details=_sec_disc
    )
    if host.rc2_trace is not None:
        # The secondary mask depends on earlier candidates. Preserve every subset (at most four).
        import itertools
        previous = host.rc2_traces
        variants = {}
        for bits in itertools.product((False, True), repeat=len(previous)):
            context = [dict(p, disposition='CANDIDATE' if use else 'REJECT')
                       for p, use in zip(previous, bits)]
            ts, fs = _mask_non_commensurate_companions(peak.t_curr_eval, peak.flat_f, peak.best_p, context, host.peak_evidence)
            details = {}
            rejected, z, dep, phi, crit = host.secondary_scan(ts, fs, peak.best_p, peak.best_t0, peak.best_dur, peak.depth_ppm, details=details)
            key = ','.join(str(p['peak_rank']) for p, use in zip(previous, bits) if use)
            variants[key] = dict(rejected=bool(rejected), snr=float(z), depth_ppm=float(dep),
                                 phase=float(phi), threshold=float(crit), details=_evidence_safe(details))
        host.rc2_trace['secondary_variants'] = variants
    # SCI-04 (C1): a scan that could not test the orbit is journaled NOT_EVALUATED, not PASS. ARGON_DECISIONS
    # item 38.2: the peak gets HOLD_SECONDARY_NOT_EVALUATED and continues through the pixel and archival gates
    # (a later reject still applies); if it passes them all, the review cap below keeps it at REVIEW.
    peak.sec_nev = _sec_disc.get('not_evaluated_reason') if not is_sec_eb else None
    if peak.sec_nev:
        host.note_gate('SECONDARY', 'NOT_EVALUATED', snr=float(sec_snr), depth_ppm=float(sec_depth_ppm), reason=peak.sec_nev)
        host.peak_evidence['evidence_holds'] = [HOLD_SECONDARY_NOT_EVALUATED]
    else:
        host.note_gate('SECONDARY', 'REJECT' if is_sec_eb else 'PASS', snr=float(sec_snr), depth_ppm=float(sec_depth_ppm))
    if is_sec_eb:
        if host.reject(peak, "REJECT_SECONDARY_ECLIPSE", (
            f"REJECT {peak.base_telemetry}: Secondary eclipse at Phase {sec_phi:.2f} "
            f"({sec_depth_ppm:.0f}ppm, {sec_snr:.1f}sigma > z_crit={z_crit:.2f}) -> {'Circular EB' if abs(sec_phi - 0.50) <= 0.04 else 'Eccentric EB'}"
        )):
            return NEXT_RANK

    if RC2_RECORD_ALL_GATES or 'V93_MODEL_SHIFT' in host.switches:
        ms_info = v93_vet.model_shift_uniqueness(
            t_sec_eval, f_sec_eval, peak.best_p, peak.best_t0, peak.best_dur, baseline=peak.baseline
        )
        if 'V93_MODEL_SHIFT' in host.switches:
            host.peak_evidence['v93_model_shift'] = ms_info
            host.note_gate('MODEL_SHIFT', ms_info['status'], **{k: v for k, v in ms_info.items() if k != 'status'})
        else:
            host.trace_gate('MODEL_SHIFT', ms_info['status'], **{k: v for k, v in ms_info.items() if k != 'status'})
        if 'V93_MODEL_SHIFT' in host.switches and ms_info['status'] == 'OK':
            if (ms_info['sec_snr'] is not None and ms_info['sec_snr'] > 4.5
                    and (ms_info.get('sec_to_pri_depth_ratio') or 0.0) >= 0.05):
                if host.reject(peak, "REJECT_SECONDARY_ECLIPSE",
                               f"REJECT {peak.base_telemetry}: Model-Shift secondary SNR={ms_info['sec_snr']:.2f} > 4.5, ratio={ms_info['sec_to_pri_depth_ratio']:.3f} >= 0.05 (phi={ms_info['sec_phi']:.2f})"):
                    return NEXT_RANK

    if RC2_RECORD_ALL_GATES or 'V93_SWEET_P2' in host.switches:
        t_raw = getattr(host, 't_raw', host.t)
        f_raw = getattr(host, 'f_raw', host.f)
        sec_raw = getattr(host, 'sector_id_raw', getattr(host, 'sector_id', np.full(len(t_raw), int(getattr(host, 'last_sector', 0)), dtype=np.int64)))
        phase_raw = fold_phase_centered(t_raw, peak.best_t0, peak.best_p, in_days=True)
        known_mask_raw = (compute_known_transit_mask(t_raw, host.known_transits)
                          if getattr(host, 'is_toi_host', False) and getattr(host, 'known_transits', None)
                          else np.zeros(len(t_raw), dtype=bool))
        transit_mask_raw = (np.abs(phase_raw) < (0.6 * peak.best_dur)) | known_mask_raw
        sweet_info = v93_vet.sweet_p2_quadrature(
            t_raw, f_raw, sec_raw, transit_mask_raw, peak.best_p, peak.best_t0, peak.best_dur, depth_ppm=peak.depth_ppm
        )
        if 'V93_SWEET_P2' in host.switches:
            host.peak_evidence['v93_sweet_p2'] = sweet_info
            host.note_gate('SWEET_P2', sweet_info['status'], **{k: v for k, v in sweet_info.items() if k != 'status'})
        else:
            host.trace_gate('SWEET_P2', sweet_info['status'], **{k: v for k, v in sweet_info.items() if k != 'status'})
        if 'V93_SWEET_P2' in host.switches and sweet_info['status'] == 'OK':
            if (sweet_info['A_quad'] is not None and sweet_info['A_quad'] > 0
                    and sweet_info['sweet_p2_snr'] is not None and sweet_info['sweet_p2_snr'] > 4.0
                    and sweet_info['A_quad'] > 2.0 * abs(sweet_info['A_sin'] or 0.0)
                    and (sweet_info['a_quad_to_depth'] or 0.0) >= 0.50):
                if host.reject(peak, "REJECT_SWEET_ELLIPSOIDAL",
                               f"REJECT {peak.base_telemetry}: Phase-locked P/2 quadrature A_quad={sweet_info['A_quad']:.0f}ppm ({sweet_info['sweet_p2_snr']:.1f}sigma)"):
                    return NEXT_RANK
            elif sweet_info['sweet_p_snr'] is not None and sweet_info['sweet_p_snr'] > 4.0:
                peak.vet_holds.append(f"REVIEW_SWEET_P_MODULATION: snr={sweet_info['sweet_p_snr']:.2f}")

    # Filter 4: Astrometric centroid stability. ARGON_DECISIONS item 34: finite cadences only; without usable
    # centroid data the gate is NOT_EVALUATED (CENTROID_NOT_EVALUATED), neither a pass nor a reject.
    centroid = evaluate_centroid_gate(peak.flat_f, peak.dx_curr_eval, peak.dy_curr_eval, peak.in_tr, peak.out_tr, time=peak.t_curr_eval)
    peak.centroid_state = centroid['state']
    peak.shift_arcsec = centroid['shift_arcsec']
    p_val_x, p_val_y = centroid['p_x'], centroid['p_y']
    _cen_cov = {k: centroid[k] for k in ('f_in', 'n_in', 'n_in_usable', 'm_in', 'f_out', 'n_out', 'm_out')}
    if peak.centroid_state == CENTROID_NOT_EVALUATED:
        host.note_gate('CENTROID', 'NOT_EVALUATED', shift_arcsec=peak.shift_arcsec, state=peak.centroid_state, reason=centroid['reason'], **_cen_cov)
    else:
        host.note_gate('CENTROID', 'REJECT' if (p_val_x < 0.001 or p_val_y < 0.001) and peak.shift_arcsec > 2.0 else 'PASS', shift_arcsec=peak.shift_arcsec, **_cen_cov)
    if peak.centroid_state != CENTROID_NOT_EVALUATED and (p_val_x < 0.001 or p_val_y < 0.001) and peak.shift_arcsec > 2.0:
        if host.reject(peak, "REJECT_CENTROID", f"REJECT {peak.base_telemetry}: Centroid offset ({peak.shift_arcsec:.2f} arcsec) -> BEB"):
            return NEXT_RANK


def _trace_remaining_stellar_gates(scan, peak, stopped_status):
    """Record downstream stellar trace metrics under RC2_RECORD_ALL_GATES after REJECT_EVOLVED_STAR / REJECT_RUWE."""
    info = scan.star_info_cache or {}
    r_star = info.get("r_star")
    m_star = info.get("m_star")
    ruwe = info.get("ruwe")
    if stopped_status == 'REJECT_EVOLVED_STAR':
        if info.get('gaia_query_error'):
            scan.trace_gate('RUWE', 'MISSING_INPUT', query_error=info['gaia_query_error'])
        else:
            scan.trace_gate('RUWE', 'REJECT' if ruwe is not None and np.isfinite(ruwe) and ruwe > 1.4 else ('MISSING_INPUT' if ruwe is None or not np.isfinite(ruwe) else 'PASS'), ruwe=ruwe)
    scan.trace_gate('RADIUS', 'REJECT' if peak.r_planet_earth > 15.0 or peak.r_planet_earth < 0.8 else 'PASS', r_planet_earth=peak.r_planet_earth)
    if r_star is not None and m_star is not None and np.isfinite(r_star) and np.isfinite(m_star):
        rp_rs = np.sqrt(max(peak.true_depth_ppm, 0.0) * 1e-6) if np.isfinite(peak.true_depth_ppm) else 0.0
        nom_max_dur_hr, min_dur_hr, max_dur_hr = compute_keplerian_duration_bounds_hours(
            peak.best_p, r_star, info.get("e_r_star", 0.0), m_star, info.get("e_m_star", 0.0), rp_rs
        )
        obs_dur_hr = days_to_hours(peak.best_dur)
        scan.trace_gate('KEPLER_DURATION_LONG', 'REJECT' if obs_dur_hr > max_dur_hr else 'PASS',
                        observed_hours=obs_dur_hr, upper_hours=max_dur_hr, nominal_hours=nom_max_dur_hr)
        scan.trace_gate('KEPLER_DURATION_SHORT', 'REJECT' if obs_dur_hr < min_dur_hr else 'PASS',
                        observed_hours=obs_dur_hr, lower_hours=min_dur_hr)


def _peak_stellar_gates(host, peak):
    """Filter 5: stellar parameters, Gaia DR3 RUWE, dilution-corrected Rp and the Keplerian duration bound."""
    if host.star_info_cache is None:
        host.star_info_cache = get_stellar_and_gaia_params(host.tic_id)
    star_info_cache = host.star_info_cache
    if 'V93_GAIA_SOFT_FLAGS' in host.switches:
        gaia_info = v93_pixel.read_gaia_cache(V93_GAIA_CACHE_PATH, V93_GAIA_CACHE_SHA256, host.tic_id)
        host.peak_evidence['v93_gaia_soft'] = gaia_info
        host.note_gate('GAIA_SOFT_DIAGNOSTIC', 'FLAG' if gaia_info['flags'] else gaia_info['status'], diagnostics=gaia_info)

    # ARGON_DECISIONS item 29.3: a failed TIC query is an incomplete evaluation (host ERROR), not a statement
    # that the catalog lacks R_star/Teff.
    if star_info_cache.get('tic_query_error'):
        if host.downstream_unavailable(peak):
            return NEXT_RANK
        host.note_gate('STELLAR_INPUT', 'MISSING_INPUT', query_error=star_info_cache['tic_query_error'])
        return host.end_host(peak, "ERROR", f"ERROR {peak.base_telemetry}: TIC stellar parameter query failed ({star_info_cache['tic_query_error']})")
    host.note_gate('STELLAR_INPUT', 'PASS' if star_info_cache['has_params'] else 'MISSING_INPUT')
    if not star_info_cache["has_params"]:
        return host.end_host(peak, "REJECT_NO_STELLAR_PARAMS", f"REJECT {peak.base_telemetry}: Missing measured R_star/Teff in TIC catalog")

    r_star = star_info_cache["r_star"]
    m_star = star_info_cache["m_star"]
    teff = star_info_cache["teff"]
    ruwe = star_info_cache["ruwe"]
    peak.r_star, peak.m_star, peak.teff, peak.ruwe = r_star, m_star, teff, ruwe

    rp_rs = np.sqrt(max(peak.true_depth_ppm, 0.0) * 1e-6) if np.isfinite(peak.true_depth_ppm) else 0.0
    peak.r_planet_earth = float(r_star * rp_rs * 109.076)
    peak.ext_telemetry = f"[Peak#{peak.rank} | SDE={peak.sde:.1f} | P={peak.best_p:.4f}d | Depth={peak.depth_ppm:.0f}ppm | Rp={peak.r_planet_earth:.1f}R_E | R*={r_star:.2f}R_Sun | RUWE={ruwe:.2f}]"

    host.note_gate('EVOLVED_STAR', 'REJECT' if r_star > 1.75 or teff > 9500 else 'PASS',
                   _trace_metrics=dict(r_star_solar=r_star, teff_kelvin=teff))
    if r_star > 1.75 or teff > 9500:
        return host.end_host(peak, "REJECT_EVOLVED_STAR", f"REJECT {peak.ext_telemetry}: Evolved giant or hot subdwarf host")

    # ARGON_DECISIONS item 29.1: a failed Gaia query ends the host ERROR after the evolved-star gate; only a
    # query that finds no Gaia source keeps the MISSING_INPUT pass below.
    if star_info_cache.get('gaia_query_error'):
        if host.downstream_unavailable(peak):
            return NEXT_RANK
        host.note_gate('RUWE', 'MISSING_INPUT', query_error=star_info_cache['gaia_query_error'])
        return host.end_host(peak, "ERROR", f"ERROR {peak.ext_telemetry}: Gaia DR3 RUWE query failed ({star_info_cache['gaia_query_error']})")
    host.note_gate('RUWE', 'REJECT' if np.isfinite(ruwe) and ruwe > 1.4 else ('MISSING_INPUT' if not np.isfinite(ruwe) else 'PASS'),
                   _trace_metrics=dict(ruwe=ruwe))
    if np.isfinite(ruwe) and ruwe > 1.4:
        return host.end_host(peak, "REJECT_RUWE", f"REJECT {peak.ext_telemetry}: Unresolved binary companion (RUWE > 1.4)")

    host.note_gate('RADIUS', 'REJECT' if peak.r_planet_earth > 15.0 or peak.r_planet_earth < 0.8 else 'PASS', r_planet_earth=peak.r_planet_earth)
    if peak.r_planet_earth > 15.0 or peak.r_planet_earth < 0.8:
        if host.reject(peak, "REJECT_RADIUS", f"REJECT {peak.ext_telemetry}: Radius out of planetary bounds ({peak.r_planet_earth:.1f} R_E > 15 R_E -> EBLM/Star)"):
            return NEXT_RANK

    # Keplerian Transit Duration vs Stellar Density Check (accounting for e <= 0.30 and 1-sigma stellar errors)
    nom_max_dur_hr, peak.min_kepler_dur_hr, peak.max_kepler_dur_hr = compute_keplerian_duration_bounds_hours(
        peak.best_p, r_star, star_info_cache["e_r_star"], m_star, star_info_cache["e_m_star"], rp_rs
    )
    peak.obs_dur_hr = days_to_hours(peak.best_dur)
    host.note_gate('KEPLER_DURATION_LONG', 'REJECT' if peak.obs_dur_hr > peak.max_kepler_dur_hr else 'PASS',
                   _trace_metrics=dict(observed_hours=peak.obs_dur_hr, upper_hours=peak.max_kepler_dur_hr))
    if peak.obs_dur_hr > peak.max_kepler_dur_hr:
        if host.reject(peak, "REJECT_KEPLER_DURATION_LONG", f"REJECT {peak.ext_telemetry}: Duration ({peak.obs_dur_hr:.2f}h) exceeds Keplerian limit ({peak.max_kepler_dur_hr:.2f}h, nom={nom_max_dur_hr:.2f}h) -> Blend/Subgiant"):
            return NEXT_RANK
    host.note_gate('KEPLER_DURATION_SHORT', 'REJECT' if peak.obs_dur_hr < peak.min_kepler_dur_hr else 'PASS',
                   _trace_metrics=dict(observed_hours=peak.obs_dur_hr, lower_hours=peak.min_kepler_dur_hr))
    if peak.obs_dur_hr < peak.min_kepler_dur_hr:
        if host.reject(peak, "REJECT_KEPLER_DURATION_SHORT", f"REJECT {peak.ext_telemetry}: Duration ({peak.obs_dur_hr:.2f}h) is unphysically short (Keplerian min={peak.min_kepler_dur_hr:.2f}h, nom={nom_max_dur_hr:.2f}h) -> Glitch/Pulsation"):
            return NEXT_RANK


def _tpf_call(scan, *args, **kw):
    """scan.tpf_check, with the stitched sectors added for the V93_MULTISECTOR_JOINT fallback (item 57.3(b)); a
    tpf_check that does not take joint_sectors (a unit-test mock) is called without it."""
    if 'V93_MULTISECTOR_JOINT' in scan.switches and len(scan.joint_sectors) >= 2:
        try:
            return scan.tpf_check(*args, joint_sectors=scan.joint_sectors, **kw)
        except TypeError:
            pass
    return scan.tpf_check(*args, **kw)


def _peak_pixel_gate(host, peak):
    """Filter 6: pixel-level TPF localization."""
    import copy
    # Filter 6: Pixel-level TPF localization & strict dipole rejection (SCI-09: carry companion known_transits mask,
    # excluding any known transit at the candidate's own period so we never mask the candidate itself)
    peak.companion_known_transits = [
        kp for kp in (host.known_transits or [])
        if not is_commensurate_period(peak.best_p, float(kp["period"]), tol=0.03, max_k=1)
    ] if (host.is_toi_host and host.known_transits) else []
    want_details = bool('V93_DIFF_IMAGE_CENTROID' in host.switches or 'V93_DIFF_GAUSS_CENTROID' in host.switches
                        or 'V93_CORE_VS_HALO' in host.switches or RC2_RECORD_ALL_GATES)
    pixel_details = {} if want_details else None
    if want_details:
        try:
            tpf_ok, tpf_reason, peak.diff_image, peak.aperture = _tpf_call(
                host, host.tic_id, host.last_sector, peak.best_p, peak.best_t0, peak.best_dur,
                known_transits=peak.companion_known_transits, details=pixel_details)
        except TypeError:
            tpf_ok, tpf_reason, peak.diff_image, peak.aperture = _tpf_call(
                host, host.tic_id, host.last_sector, peak.best_p, peak.best_t0, peak.best_dur)
        if pixel_details.get('vr_tpf_info') is not None:
            _vr_status = pixel_details['vr_tpf_info'].get('vr_tpf_status', 'OK')
            host.trace_gate('VR_TPF_DECIDE', _vr_status,
                            outcome=pixel_details.get('vr_tpf_outcome'),
                            reason=pixel_details.get('vr_tpf_reason'),
                            **pixel_details['vr_tpf_info'],
                            **(pixel_details.get('wcs_diag') or {}))
        _dc = pixel_details.get('difference_centroid') or {}
        _dc_status = _dc.get('status') or 'NOT_EVALUATED'
        if 'V93_DIFF_IMAGE_CENTROID' in host.switches or 'V93_DIFF_GAUSS_CENTROID' in host.switches:
            host.peak_evidence['v93_pixel'] = pixel_details
            host.note_gate('DIFF_IMAGE_CENTROID', _dc_status if _dc else 'NOT_EVALUATED', **pixel_details)
        else:
            host.trace_gate('DIFF_IMAGE_CENTROID', _dc_status if _dc else 'NOT_EVALUATED', **pixel_details)
        _halo = pixel_details.get('core_vs_halo') or {'status': 'NOT_EVALUATED', 'n_valid_events': 0, 'reason': 'NOT_EVALUATED'}
        if 'V93_CORE_VS_HALO' in host.switches:
            host.peak_evidence['v93_core_vs_halo'] = _halo
            host.note_gate('CORE_VS_HALO', _halo.get('status', 'NOT_EVALUATED'), **{k: v for k, v in _halo.items() if k != 'status'})
        else:
            host.trace_gate('CORE_VS_HALO', _halo.get('status', 'NOT_EVALUATED'), **{k: v for k, v in _halo.items() if k != 'status'})
    elif peak.companion_known_transits:
        try:
            tpf_ok, tpf_reason, peak.diff_image, peak.aperture = _tpf_call(
                host, host.tic_id, host.last_sector, peak.best_p, peak.best_t0, peak.best_dur, known_transits=peak.companion_known_transits
            )
        except TypeError:
            tpf_ok, tpf_reason, peak.diff_image, peak.aperture = host.tpf_check(host.tic_id, host.last_sector, peak.best_p, peak.best_t0, peak.best_dur)
    else:
        tpf_ok, tpf_reason, peak.diff_image, peak.aperture = _tpf_call(host, host.tic_id, host.last_sector, peak.best_p, peak.best_t0, peak.best_dur)
    _ext_tel = getattr(peak, 'ext_telemetry', peak.base_telemetry)
    if tpf_ok is None:
        if host.downstream_unavailable(peak):
            return NEXT_RANK
        # ARGON_DECISIONS item 29.2: the TPF could not be read, so no pixel test ran; every rank of the
        # sector reads the same file, so the host ends ERROR.
        host.note_gate('TPF', 'MISSING_INPUT', reason=str(tpf_reason))
        if RC2_RECORD_ALL_GATES:
            if host.deferred_rejection is None and host.deferred_host_end is None:
                host.deferred_host_end = ("ERROR", f"ERROR {_ext_tel}: {tpf_reason} (no pixel test ran)", copy.deepcopy(host.peak_evidence))
            return None
        return host.end_host(peak, "ERROR", f"ERROR {_ext_tel}: {tpf_reason} (no pixel test ran)")
    if tpf_ok is False and tpf_reason == TPF_UNAVAILABLE_REASON:
        if host.downstream_unavailable(peak):
            return NEXT_RANK
        # ARGON_DECISIONS item 37: the MAST query succeeded and found no 2-minute TPF for the discovery sector.
        # No pixel test ran and no other sector substitutes, so the peak is INCOMPLETE_TPF_UNAVAILABLE, not
        # REJECT_TPF_PIXEL. It takes the host status where REJECT_TPF_PIXEL did (rank 1, no valid peak);
        # it is not retryable, so the host goes to the scanned history.
        host.note_gate('TPF', 'MISSING_INPUT', reason=str(tpf_reason), state=INCOMPLETE_TPF_UNAVAILABLE)
        host.peak_evidence['cause'] = INCOMPLETE_TPF_UNAVAILABLE
        if host.reject(peak, INCOMPLETE_TPF_UNAVAILABLE, f"{INCOMPLETE_TPF_UNAVAILABLE} {_ext_tel}: {tpf_reason} for sector {host.last_sector} (no pixel test ran)", defer=True):
            return NEXT_RANK
        return None
    if tpf_ok and str(tpf_reason).startswith('REVIEW_'):
        peak.vet_holds.append(str(tpf_reason))
    peak.tpf_spatial_pass = bool(tpf_ok) and not str(tpf_reason).startswith('REVIEW_')  # item 34.1
    _tpf_gate_status = (
        'NOT_EVALUATED' if str(tpf_reason).startswith('REVIEW_TPF_NOT_EVALUATED')
        else (('HOLD' if str(tpf_reason).startswith('REVIEW_') else 'PASS') if tpf_ok else ('MISSING_INPUT' if peak.diff_image is None else 'REJECT'))
    )
    host.note_gate('TPF', _tpf_gate_status, reason=str(tpf_reason))
    if not tpf_ok:
        if host.reject(peak, "REJECT_TPF_PIXEL", f"REJECT {_ext_tel}: {tpf_reason}"):
            return NEXT_RANK


def _peak_archival_gate(host, peak):
    """Filter 7: multi-epoch archival verification and its diagnostics."""
    # Filter 7: Multi-Epoch Archival Verification across prior TESS sectors (SCI-09: carry companion known_transits mask)
    _ax = {'exclude_sectors': host.joint_sectors} if host.joint_sectors else {}
    if _ax and getattr(host, 'sector_id_bls', None) is not None:
        _ax['sector_id'] = host.sector_id_bls
    if peak.companion_known_transits:
        try:
            arch_ok, arch_status, peak.arch_info = host.archival_check(
                host.tic_id, host.last_sector, peak.t_curr_eval, peak.flat_f, peak.flat_ferr, peak.best_p, peak.best_t0, peak.best_dur, peak.depth_ppm, peak.sde,
                known_transits=peak.companion_known_transits, **_ax,
            )
        except TypeError:
            arch_ok, arch_status, peak.arch_info = host.archival_check(
                host.tic_id, host.last_sector, peak.t_curr_eval, peak.flat_f, peak.flat_ferr, peak.best_p, peak.best_t0, peak.best_dur, peak.depth_ppm, peak.sde, **_ax
            )
    else:
        arch_ok, arch_status, peak.arch_info = host.archival_check(
            host.tic_id, host.last_sector, peak.t_curr_eval, peak.flat_f, peak.flat_ferr, peak.best_p, peak.best_t0, peak.best_dur, peak.depth_ppm, peak.sde, **_ax
        )
    peak.arch_display_status = str(arch_status).replace(
        "Confirmed_in_Sectors_", "Archival_match_in_Sectors_"
    )

    # Persist bounded JSON-safe archival diagnostics for every evaluated target/peak
    from datetime import datetime, timezone
    target_diag = {
        "run_id": str(host.run_id),
        "attempt_id": str(host.attempt_id),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tic_id": str(host.tic_id),
        "sector": int(host.last_sector),
        "peak_rank": int(peak.rank),
        # S3.1 review P2-2: None (not evaluated, item 31.6) is kept, not persisted as False.
        "arch_ok": None if arch_ok is None else bool(arch_ok),
        "arch_status": str(arch_status),
        "ephemeris_source": peak.arch_info.get("ephemeris_source"),
        "ephemeris_status": peak.arch_info.get("ephemeris_status"),
        "ephemeris_fallback_reason": peak.arch_info.get("ephemeris_fallback_reason"),
        "archival_sectors_requested": peak.arch_info.get("archival_sectors_requested", []),
        "archival_sectors_attempted": peak.arch_info.get("archival_sectors_attempted", []),
        "archival_sectors_used": peak.arch_info.get("archival_sectors_used", []),
        "archival_products_requested": peak.arch_info.get("archival_products_requested", []),
        "archival_products_attempted": peak.arch_info.get("archival_products_attempted", []),
        "archival_products_used": peak.arch_info.get("archival_products_used", []),
        "archival_products_failed": peak.arch_info.get("archival_products_failed", []),
        "archival_snr": float(peak.arch_info["archival_snr"]) if (peak.arch_info.get("archival_snr") is not None and np.isfinite(peak.arch_info["archival_snr"])) else None,
        # Heuristic multi_sde proxy (SCI-07), not a recomputed multi-sector BLS SDE
        "multi_sde": float(peak.arch_info["multi_sde"]) if (peak.arch_info.get("multi_sde") is not None and np.isfinite(peak.arch_info["multi_sde"])) else None,
        "est_multi_sde_proxy": float(peak.arch_info["est_multi_sde_proxy"]) if (peak.arch_info.get("est_multi_sde_proxy") is not None and np.isfinite(peak.arch_info["est_multi_sde_proxy"])) else None,
        "archival_confirmation_label": peak.arch_info.get("archival_confirmation_label"),
    }
    if peak.arch_info.get("archival_failure_state"):
        target_diag["archival_failure_state"] = peak.arch_info["archival_failure_state"]  # item 31.6, S3.1 P2-2
    target_diag["vr"] = _evidence_safe(peak.arch_info.get("vr"))
    if 'V93_REDNOISE_VETTING' in host.switches and 'v93_block_noise' in peak.arch_info:
        target_diag['v93_block_noise'] = _evidence_safe(peak.arch_info['v93_block_noise'])
    if host.deferred_rejection is None and host.deferred_host_end is None:
        record_archival_diagnostic(target_diag)
        host.attempt_diagnostics.append(target_diag)

    if arch_ok and str(arch_status).startswith('REVIEW_'):
        peak.vet_holds.append(str(arch_status))
    if arch_ok is None:
        if host.downstream_unavailable(peak):
            return NEXT_RANK
        if host.deferred_host_end is not None:
            arch_state = peak.arch_info.get("archival_failure_state") or "ERROR"
            host.note_gate('ARCHIVAL', 'MISSING_INPUT', reason=str(arch_status), failure_state=arch_state)
            return None
        # ARGON_DECISIONS item 31.6: archival evidence not obtained (INCOMPLETE_ARCHIVAL_UNAVAILABLE) or the
        # evaluation raised (ERROR). Every rank uses the same archival query and products, so the host ends here.
        arch_state = peak.arch_info.get("archival_failure_state") or "ERROR"
        host.note_gate('ARCHIVAL', 'MISSING_INPUT', reason=str(arch_status), failure_state=arch_state)
        _ext_tel = getattr(peak, 'ext_telemetry', peak.base_telemetry)
        return host.end_host(peak, arch_state, f"{arch_state} {_ext_tel}: {arch_status}")
    host.note_gate('ARCHIVAL', ('HOLD' if str(arch_status).startswith('REVIEW_') else 'PASS') if arch_ok else 'REJECT', reason=str(arch_status))
    # ARGON_DECISIONS item 38: an archival secondary scan that ran but could not test the orbit (SCI-04 record
    # secondary_not_evaluated_reason) caps a passing peak at REVIEW, like the discovery scan.
    peak.single_grey = ('V93_SINGLE_SECTOR_GREY_REVIEW' in host.switches and bool(arch_ok)
                        and single_sector_grey_zone(peak.sde, str(arch_status)))
    if peak.single_grey:
        host.note_gate('SINGLE_SECTOR_GREY_ZONE', 'HOLD', sde=peak.sde, low=SINGLE_SECTOR_GREY_LOW, high=SINGLE_SECTOR_GREY_HIGH)
    peak.arch_sec_nev = bool(arch_ok) and bool((peak.arch_info.get("vr") or {}).get("secondary_not_evaluated_reason"))
    if peak.arch_sec_nev:
        host.peak_evidence.setdefault('evidence_holds', []).append("HOLD_ARCHIVAL_SECONDARY_NOT_EVALUATED")
    if not arch_ok:
        _ext_tel = getattr(peak, 'ext_telemetry', peak.base_telemetry)
        if host.reject(peak, "REJECT_ARCHIVAL", f"REJECT {_ext_tel}: {arch_status}"):
            return NEXT_RANK

    if host.rc2_trace is not None:
        host.rc2_trace.update(period_days=peak.best_p, t0_btjd=peak.best_t0, duration_days=peak.best_dur, sde=peak.sde,
            odd_even_status=host.peak_evidence['odd_even_status'], odd_even_reason=peak.odd_even_result.reason,
            odd_even_diagnostics=_evidence_safe(peak.odd_even_result.diagnostics),
            vetting_holds=list(peak.vet_holds),
            review_caps=review_caps(bool(peak.sec_nev), peak.arch_sec_nev, peak.centroid_state, peak.tpf_spatial_pass, peak.single_grey),
            links={str(p['peak_rank']): review_event_link(p, peak.best_p, peak.best_t0, peak.best_dur, peak.t_curr_eval)
                   for p in host.rc2_traces}, complete=True,
            archival_coverage_shortfall=bool(peak.arch_info.get('n_archival_in_transit', 5) < 5),
            archival_secondary_rejection=str(arch_status).startswith('Multi-sector secondary eclipse'))


def _peak_disposition(host, peak):
    """Disposition of a peak that passed the gates: deferred host-end, deferred rejection, holds, links and review caps."""
    if host.deferred_host_end is not None:
        status, msg, original = host.deferred_host_end
        host.vetting_diagnostics[:] = [p for p in host.vetting_diagnostics if p['peak_rank'] != peak.rank]
        host.peak_evidence = original
        if original is not None:
            host.vetting_diagnostics.append(original)
        return host.end_host(peak, status, msg, final=True)
    if host.deferred_rejection is not None:
        # Only legacy evidence enters the rank logic; downstream metrics stay in the sidecar.
        host.restore_rejection(peak)
        return NEXT_RANK
    if peak.vet_holds:
        host.peak_evidence['vetting_holds'] = list(peak.vet_holds)
        host.peak_evidence['disposition'] = 'REVIEW'
        host.peak_evidence['cause'] = 'VETTING_HOLD_DOWNSTREAM_INCONCLUSIVE' if peak.odd_even_unresolved else 'VETTING_HOLD_PASSED_DOWNSTREAM'
        if any(g['status'] == 'MISSING_INPUT' for g in host.peak_evidence['gates']):
            host.peak_evidence['disposition'] = 'INCOMPLETE'
            host.peak_evidence['cause'] = 'VETTING_HOLD_DOWNSTREAM_NOT_RUN'
        host.review_peaks.append(host.peak_evidence)
        host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
        return NEXT_RANK
    if peak.odd_even_unresolved:
        host.peak_evidence['disposition'] = 'REVIEW'
        host.peak_evidence['cause'] = 'ODD_EVEN_INCONCLUSIVE'
        if any(g['status'] == 'MISSING_INPUT' for g in host.peak_evidence['gates']):
            host.peak_evidence['disposition'] = 'INCOMPLETE'
            host.peak_evidence['cause'] = 'MISSING_DOWNSTREAM_EVIDENCE'
        host.review_peaks.append(host.peak_evidence)
        host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
        return NEXT_RANK
    # D1 insertion point: intentionally deferred until ALIAS-D1-D3
    # step 2 and its held-out PASS. No D1 rule is active here.
    # VETTING-REPLAY-02 item 17 (P1): a peak sharing all events with a stronger peak that an EB-indicating gate
    # hard-rejected goes to REVIEW and cannot become CANDIDATE (frozen review_event_link, unchanged).
    if host.peak_evidence is not None:
        _vr_alias = None
        for stronger in host.vetting_diagnostics:
            if stronger is host.peak_evidence or stronger.get('peak_rank', peak.rank) >= peak.rank or stronger.get('disposition') != 'REJECT':
                continue
            _g = next((g for g in stronger.get('gates', []) if g['status'] == 'REJECT'), None)
            if _g is None or not (_g['gate'] in ('SECONDARY', 'ODD_EVEN', 'TPF', 'RADIUS', 'DEPTH') or (_g['gate'] == 'ARCHIVAL' and str(_g['metrics'].get('reason', '')).startswith('Multi-sector secondary eclipse'))):
                continue
            _vr_alias = review_event_link(stronger, peak.best_p, peak.best_t0, peak.best_dur, peak.t_curr_eval)
            if _vr_alias is not None:
                host.peak_evidence['disposition'] = 'REVIEW'
                host.peak_evidence['cause'] = 'SHARED_EVENTS_WITH_STRONGER_REJECTION'
                host.peak_evidence['review_event_link'] = _vr_alias
                host.peak_evidence['linked_rejected_rank'] = stronger.get('peak_rank')
                host.peak_evidence['linked_rejected_gate'] = _g['gate']
                host.review_peaks.append(host.peak_evidence)
                break
        if _vr_alias is not None:
            host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
            return NEXT_RANK
    # A lower-ranked shared-event solution cannot resolve an earlier REVIEW.
    for stronger in host.review_peaks:
        if stronger.get('cause') == 'SHARED_EVENTS_WITH_STRONGER_REVIEW':
            continue
        link = review_event_link(stronger, peak.best_p, peak.best_t0, peak.best_dur, peak.t_curr_eval)
        if link is not None:
            host.peak_evidence['disposition'] = 'REVIEW'
            host.peak_evidence['cause'] = 'SHARED_EVENTS_WITH_STRONGER_REVIEW'
            host.peak_evidence['review_event_link'] = link
            host.review_peaks.append(host.peak_evidence)
            break
    else:
        link = None
    if link is not None:
        host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
        return NEXT_RANK
    # Review caps, one mechanism: item 34.1 (no usable centroid data and no passed downstream spatial check) and
    # item 38 (discovery or archival secondary scan NOT_EVALUATED). A capped peak is REVIEW, never CANDIDATE.
    _caps = review_caps(bool(peak.sec_nev), peak.arch_sec_nev, peak.centroid_state, peak.tpf_spatial_pass, peak.single_grey)
    if _caps:
        if host.peak_evidence is not None:
            host.peak_evidence['disposition'] = 'REVIEW'
            host.peak_evidence['cause'] = REVIEW_CAP_CAUSES[_caps[0]]
            host.peak_evidence['review_caps'] = list(_caps)
            host.review_peaks.append(host.peak_evidence)
        host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
        return NEXT_RANK
    if host.peak_evidence is not None:
        host.peak_evidence['disposition'] = 'CANDIDATE'
        host.peak_evidence['cause'] = 'ALL_REQUIRED_GATES_PASSED'
    # S3.3 all-ranks (Cp-AR, item 26.1) + Audit #6 multi-planet preservation: evaluation continues after the first
    # CANDIDATE. A later peak whose events link (frozen review_event_link, unmasked BLS times) to an earlier CANDIDATE
    # peak is REVIEW. A later independent (unlinked) CANDIDATE peak proceeds to _peak_candidate so multi-planet systems
    # preserve every distinct candidate record and vetting plot while keeping the first candidate as the primary tuple entry.
    _ar_link = None
    for stronger in host.vetting_diagnostics:
        if stronger is host.peak_evidence or stronger.get('peak_rank', peak.rank) >= peak.rank or stronger.get('disposition') != 'CANDIDATE':
            continue
        _ar_link = review_event_link(stronger, peak.best_p, peak.best_t0, peak.best_dur, host.t_bls)
        if _ar_link is not None:
            if host.peak_evidence is not None:
                host.peak_evidence['disposition'] = 'REVIEW'
                host.peak_evidence['cause'] = 'SHARED_EVENTS_WITH_CANDIDATE'
                host.peak_evidence['review_event_link'] = _ar_link
                host.peak_evidence['linked_candidate_rank'] = stronger.get('peak_rank')
            break
    if _ar_link is not None:
        host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
        return NEXT_RANK


def _peak_candidate(host, peak):
    """The candidate: ephemeris choice, vetting plot and candidate record."""
    # Coherent ephemeris selection: ensure (period_days, t0_btjd) come strictly from the same solution
    discovery_p = float(peak.best_p)
    discovery_t0 = float(peak.best_t0)
    refined_p_raw = peak.arch_info.get("refined_p", np.nan)
    refined_t0_raw = peak.arch_info.get("refined_t0", np.nan)
    is_strict = peak.arch_info.get("is_projected_strict", True)
    ephem_src = peak.arch_info.get("ephemeris_source", "DISCOVERY_SINGLE_SECTOR")
    ephem_stat = peak.arch_info.get("ephemeris_status", "FALLBACK_DISCOVERY")
    fallback_reas = peak.arch_info.get("ephemeris_fallback_reason", "NONE")

    has_valid_refined = (
        not is_strict
        and refined_p_raw is not None
        and refined_t0_raw is not None
        and np.isfinite(refined_p_raw)
        and np.isfinite(refined_t0_raw)
        and float(refined_p_raw) > 0
        and ephem_src == "REFINED_MULTI_SECTOR"
        and ephem_stat == "REFINED_VALID"
    )

    if has_valid_refined:
        selected_p = float(refined_p_raw)
        selected_t0 = float(refined_t0_raw)
        ephemeris_source = "REFINED_MULTI_SECTOR"
        ephemeris_status = "REFINED_VALID"
        ephemeris_fallback_reason = "NONE"
        refined_p_export = float(refined_p_raw)
        refined_t0_export = float(refined_t0_raw)
    else:
        selected_p = discovery_p
        selected_t0 = discovery_t0
        ephemeris_source = "DISCOVERY_SINGLE_SECTOR"
        ephemeris_status = "FALLBACK_DISCOVERY"
        ephemeris_fallback_reason = fallback_reas if fallback_reas != "NONE" else ("STRICT_PROJECTION_NEARBY_SECTOR" if is_strict else "REFINED_EPHEMERIS_INVALID")
        refined_p_export = np.nan
        refined_t0_export = np.nan

    arch_snr = peak.arch_info.get("archival_snr", np.nan)
    arch_secs_str = peak.arch_info.get("archival_sectors_str", "None")

    # Generate English Vetting Summary Plot
    import textwrap
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)

    toi_title_suffix = " [TOI Sibling Search]" if host.is_toi_host else ""
    fig.suptitle(
        f"TIC {host.tic_id}{toi_title_suffix} — Sector {host.last_sector} | Peak #{peak.rank}: P = {selected_p:.5f} d",
        fontsize=13,
        fontweight="bold",
    )

    axes[0, 0].plot(host.periods, host.sde_arr, color="black", lw=0.8)
    axes[0, 0].axvline(peak.best_p, color="red", linestyle="--", label=f"Peak #{peak.rank}: P = {selected_p:.5f} d")
    axes[0, 0].axhline(host.sde_min, color="gray", linestyle=":", label=f"SDE gate = {host.sde_min:g}")
    axes[0, 0].set_xlabel("Trial Period (days)")
    axes[0, 0].set_ylabel("Kovács Whitened SDE")
    axes[0, 0].set_title(
        f"BLS Whitened SDE\nSDE = {peak.sde:.1f} | N_transits = {peak.unique_transits}",
        fontsize=10.5,
        pad=8,
    )
    axes[0, 0].legend(loc="upper right", fontsize=9)

    axes[0, 1].scatter(peak.phase[peak.vis], peak.flat_f[peak.vis], s=2, color="gray", alpha=0.35, label=f"Sector {host.last_sector} (2-min)")
    axes[0, 1].plot(peak.bin_centers, peak.bin_means, color="red", lw=2, label=f"Sector {host.last_sector} Binned")
    if peak.arch_info.get("arch_bin_centers") is not None:
        arch_sec_list = [s.strip() for s in str(arch_secs_str).split(",") if s.strip()]
        arch_leg = arch_secs_str if len(arch_sec_list) <= 6 else f"{len(arch_sec_list)} sectors"
        axes[0, 1].plot(
            peak.arch_info["arch_bin_centers"],
            peak.arch_info["arch_bin_means"],
            color="dodgerblue",
            linestyle="--",
            lw=1.8,
            label=f"Archival ({arch_leg}) Binned",
        )
    axes[0, 1].set_xlim(-peak.win_phase, peak.win_phase)
    depth_frac = max(float(peak.depth_ppm) * 1e-6, 2e-4) if np.isfinite(peak.depth_ppm) else 1e-3
    bin_vals = [float(v) for v in np.asarray(peak.bin_means, dtype=float) if np.isfinite(v)]
    if peak.arch_info.get("arch_bin_means") is not None:
        bin_vals.extend(float(v) for v in np.asarray(peak.arch_info["arch_bin_means"], dtype=float) if np.isfinite(v))
    if bin_vals:
        y_lo = min(1.0 - 2.2 * depth_frac, min(bin_vals) - 0.6 * depth_frac)
        y_hi = max(1.0 + 1.4 * depth_frac, max(bin_vals) + 0.6 * depth_frac)
        axes[0, 1].set_ylim(y_lo, y_hi)
    axes[0, 1].set_xlabel("Phase (days from mid-transit)")
    axes[0, 1].set_ylabel("Normalized Flux")
    arch_status_wrapped = textwrap.fill(
        str(peak.arch_display_status or "").replace("_", " ").replace(",", ", "),
        width=66,
        break_long_words=True,
        break_on_hyphens=False,
        max_lines=2,
        placeholder="...",
    )
    axes[0, 1].set_title(
        f"Phase-Folded Transit: Rp = {peak.r_planet_earth:.2f} R_Earth | Depth = {peak.depth_ppm:.0f} ppm\n{arch_status_wrapped}",
        fontsize=10.5,
        pad=8,
    )
    axes[0, 1].legend(loc="lower right", fontsize=9)

    axes[1, 0].scatter(peak.phase[peak.vis], peak.dx_curr_eval[peak.vis] * 21.0, s=2, alpha=0.35, label="dX (arcsec)")
    axes[1, 0].scatter(peak.phase[peak.vis], peak.dy_curr_eval[peak.vis] * 21.0, s=2, alpha=0.35, label="dY (arcsec)")
    axes[1, 0].axvspan(-0.5 * peak.best_dur, 0.5 * peak.best_dur, color="red", alpha=0.15, label="Transit Window")
    axes[1, 0].set_xlim(-peak.win_phase, peak.win_phase)
    axes[1, 0].set_ylim(-5, 5)
    axes[1, 0].set_xlabel("Phase (days)")
    axes[1, 0].set_ylabel("Centroid Offset (arcsec)")
    if peak.odd_even_not_testable:
        oe_line = "Odd/Even = NOT_TESTABLE (n_odd={}, n_even={})".format(
            peak.odd_even_result.diagnostics['n_odd'], peak.odd_even_result.diagnostics['n_even']
        )
    else:
        oe_line = f"Odd/Even = {peak.odd_even_sigma:.2f} reference Z (experimental, uncalibrated)"
    axes[1, 0].set_title(
        f"Centroid Stability: Shift = {peak.shift_arcsec:.3f} arcsec | RUWE = {peak.ruwe:.2f}\n{oe_line}",
        fontsize=10.5,
        pad=8,
    )
    axes[1, 0].legend(loc="upper right", fontsize=9)

    if peak.diff_image is None or peak.aperture is None:      # REVIEW_TPF_NOT_EVALUATED (item 57.3): no pixel map exists
        axes[1, 1].text(0.5, 0.5, "TPF not evaluated", ha="center", va="center", transform=axes[1, 1].transAxes)
    else:
        im = axes[1, 1].imshow(peak.diff_image, origin="lower", cmap="viridis")
        plt.colorbar(im, ax=axes[1, 1], label="Flux Deficit (e-/s)")
        for i in range(peak.aperture.shape[0]):
            for j in range(peak.aperture.shape[1]):
                if peak.aperture[i, j]:
                    rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=1.5)
                    axes[1, 1].add_patch(rect)
    axes[1, 1].set_xlabel("Pixel Column")
    axes[1, 1].set_ylabel("Pixel Row")
    axes[1, 1].set_title(
        f"Difference Image Localization (Sector {host.last_sector}, CROWDSAP = {host.crowdsap:.2f})\n"
        f"(diagnostic, not independent verification)",
        fontsize=10.5,
        pad=8,
    )

    run_suffix = f"_{CURRENT_RUN_ID}" if CURRENT_RUN_ID else ""
    rank_suffix = f"_p{peak.rank}" if host.ar_first_candidate is not None else ""
    plot_filename = f"candidate_TIC_{host.tic_id}_s{host.last_sector}{rank_suffix}{run_suffix}.png"
    plot_path = os.path.join(OUTPUT_DIR, plot_filename)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    cand_data = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "run_id": str(host.run_id),
        "tic_id": str(host.tic_id),
        "sector": int(host.last_sector),
        "is_toi_host": bool(host.is_toi_host),
        "known_toi_context": ",".join(f"{kp['toi']}(P={kp['period']:.3f}d)" for kp in host.known_transits) if host.is_toi_host else "None",
        "known_transit_masks_json": json.dumps(
            [{"toi": kp.get("toi"), "period": float(kp["period"]), "t0": float(kp["t0"]), "duration": float(kp["duration"])} for kp in peak.companion_known_transits]
        ) if peak.companion_known_transits else "[]",
        "known_signal_cache_state": KNOWN_SIGNAL_CACHE_STATUS["state"],
        "candidate_type": "TOI_SIBLING_COMPANION" if host.is_toi_host else "NOVEL_DISCOVERY",
        "ephemeris_source": ephemeris_source,
        "ephemeris_status": ephemeris_status,
        "ephemeris_fallback_reason": ephemeris_fallback_reason,
        "time_system": "BTJD",
        "time_standard": "TDB",
        "epoch_offset_btjd": float(BTJD_OFFSET),
        "period_units": "days",
        "duration_units": "hours",
        "depth_units": "ppm",
        "transit_measurement_source": "DISCOVERY_SINGLE_SECTOR",
        "timing_uncertainty_source": "CARTER_2008_DISCOVERY_HEURISTIC",
        "period_days": float(selected_p),
        "t0_btjd": float(selected_t0),
        "discovery_period_days": float(discovery_p),
        "discovery_t0_btjd": float(discovery_t0),
        "refined_period_days": float(refined_p_export) if np.isfinite(refined_p_export) else np.nan,
        "refined_t0_btjd": float(refined_t0_export) if np.isfinite(refined_t0_export) else np.nan,
        "duration_hours": float(peak.obs_dur_hr),
        "min_kepler_dur_hours": float(peak.min_kepler_dur_hr),
        "max_kepler_dur_hours": float(peak.max_kepler_dur_hr),
        "n_transits": int(peak.unique_transits),
        "depth_ppm": float(peak.depth_ppm),
        "crowdsap": float(host.crowdsap),
        "sde": float(peak.sde),
        "r_planet_earth": float(peak.r_planet_earth),
        "r_star_sun": float(peak.r_star),
        "m_star_sun": float(peak.m_star),
        "teff_k": float(peak.teff),
        "gaia_ruwe": float(peak.ruwe) if np.isfinite(peak.ruwe) else np.nan,
        "odd_even_sigma": float(peak.odd_even_sigma),
        "centroid_shift_arcsec": float(peak.shift_arcsec),
        "archival_sectors": arch_secs_str,
        "n_archival_sectors": int(peak.arch_info.get("n_archival_sectors", 0)),
        "archival_sectors_requested": _serialize_metadata_list(peak.arch_info.get("archival_sectors_requested", [])),
        "archival_sectors_attempted": _serialize_metadata_list(peak.arch_info.get("archival_sectors_attempted", [])),
        "archival_sectors_used": _serialize_metadata_list(peak.arch_info.get("archival_sectors_used", [])),
        "archival_products_requested": _serialize_metadata_list(peak.arch_info.get("archival_products_requested", [])),
        "archival_products_attempted": _serialize_metadata_list(peak.arch_info.get("archival_products_attempted", [])),
        "archival_products_used": _serialize_metadata_list(peak.arch_info.get("archival_products_used", [])),
        "archival_products_failed": _serialize_metadata_list(peak.arch_info.get("archival_products_failed", [])),
        "archival_snr_sigma": float(arch_snr) if np.isfinite(arch_snr) else np.nan,
        "archival_trials": int(peak.arch_info.get("n_trials", 1)),
        "archival_snr_crit": float(peak.arch_info.get("snr_crit", 2.4)),
        # Heuristic multi_sde proxy (SCI-07), not a recomputed multi-sector BLS SDE
        "est_multi_sde_proxy": float(peak.arch_info.get("est_multi_sde_proxy", peak.sde)),
        "multi_sde": float(peak.arch_info.get("multi_sde", peak.sde)),
        "cramer_rao_sigma_p_sec": float(peak.arch_info.get("sigma_p_sec", np.nan)) if np.isfinite(peak.arch_info.get("sigma_p_sec", np.nan)) else np.nan,
        "cramer_rao_sigma_t0_sec": float(peak.arch_info.get("sigma_t0_sec", np.nan)) if np.isfinite(peak.arch_info.get("sigma_t0_sec", np.nan)) else np.nan,
        "covariance_p_t0": np.nan,
        "plot_path": plot_filename,
        "exofop_url": f"https://exofop.ipac.caltech.edu/tess/target.php?id={host.tic_id}"
    }

    cand_data["odd_even_method"] = "ODD_EVEN_V2_EXPERIMENTAL"
    # ARGON_DECISIONS item 34.1: the Filter 4 state travels with the candidate (EVALUATED or CENTROID_NOT_EVALUATED).
    cand_data["centroid_state"] = peak.centroid_state
    # Item 34.1, for the S3.13 Stage 3B cap: Filter 6 ran and its spatial check passed (True), or it ran
    # and ended a REVIEW_ hold (False). A candidate always reached Filter 6, so the value is never None here.
    cand_data["tpf_spatial_pass"] = bool(peak.tpf_spatial_pass)
    # Item 31.10 (SCI-08): Mode 2 passes are conditional on the archival period search; other passes carry NONE.
    cand_data["archival_confirmation_label"] = peak.arch_info.get("archival_confirmation_label") or "NONE"
    if peak.v_shape_warning and 'V_SHAPE_FLAG' in host.switches:
        cand_data['v_shape_warning'] = 'V_SHAPE_GRAZING_WARN'
    cand_data["odd_even_status"] = 'ODD_EVEN_NOT_TESTABLE' if peak.odd_even_not_testable else peak.odd_even_result.status
    details = {k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
               for k, v in peak.odd_even_result.diagnostics.items()}
    if peak.odd_even_not_testable:
        details['reason'] = peak.odd_even_result.reason
    cand_data["odd_even_diagnostics_json"] = json.dumps(details, allow_nan=False)

    cand_tag = f"TOI SIBLING (Host of {host.known_transits[0]['toi']})" if host.is_toi_host else "CANDIDATE"
    trials_str = f"Trials={peak.arch_info.get('n_trials', 1)}, Crit={peak.arch_info.get('snr_crit', 2.4):.1f}s"
    msg = (
        f"{cand_tag} FOUND (Peak #{peak.rank})! P={selected_p:.5f} d | N={peak.unique_transits} | Depth={peak.depth_ppm:.0f} ppm | "
        f"Rp={peak.r_planet_earth:.2f} R_E | SDE={peak.sde:.1f} | Archival={peak.arch_display_status} ({trials_str})"
    )
    host.ar_candidates.append((msg, cand_data))
    if host.ar_first_candidate is None:
        host.ar_first_candidate = (msg, cand_data)
    host.ar_rank_exit(peak.rank, peak.best_p, peak.sde, None, 'continue', host.peak_evidence)  # S3.3 all-ranks journal
    return NEXT_RANK


_PEAK_STAGES = (_peak_shape_gates, _peak_binary_gates, _peak_stellar_gates, _peak_pixel_gate, _peak_archival_gate,
                _peak_disposition)


def _evaluate_peak(host, rank_idx, peak_idx):
    """The gate cascade on one BLS peak. Returns NEXT_RANK, STOP_RANKS or the host's final AnalysisResult."""
    host.peak_evidence = None
    host.deferred_rejection = None
    host.deferred_host_end = None
    host.rc2_trace = (dict(rank=rank_idx, switches=sorted(host.switches), gates=[],
                           run_id=host.run_id, attempt_id=host.attempt_id, tic_id=str(host.tic_id))
                      if RC2_RECORD_ALL_GATES else None)
    peak = _Peak(rank_idx, peak_idx, host.bls_res, host.sde_arr)
    exit_ = _peak_signal_gates(host, peak)
    if exit_ is not None:
        return exit_
    try:
        for stage in _PEAK_STAGES:
            exit_ = stage(host, peak)
            if exit_ is not None:
                return exit_
        return _peak_candidate(host, peak)
    except Exception as shadow_exc:
        # After a rejection the all-gate trace deferred, an exception ends only this peak; otherwise the host ends ERROR.
        if host.deferred_rejection is None:
            raise
        host.trace_gate('DOWNSTREAM_UNAVAILABLE', 'NOT_EVALUATED', reason=str(shadow_exc))
        host.restore_rejection(peak)
        return NEXT_RANK



def _analyze_single_target_impl(
    tic_id: str,
    sector: int,
    min_period: float = 0.8,
    max_period: float = 13.0,
    run_id: str = None,
    attempt_id: str = None,
    *,
    observer_context: Any = None,
    ledger: Any = None,
    odd_even_method: str = "v2"
) -> AnalysisResult:
    if ledger is None and observer_context is not None and ObserverContext is not None and SubmissionLedger is not None:
        try:
            ctx = ObserverContext.from_any(observer_context)
            if ctx is not None:
                ledger = SubmissionLedger(ctx, tic_id, sector)
                ledger.record_submission_begin()
                if attempt_id is not None:
                    ledger.bind_attempt_id(attempt_id)
        except Exception as _obs_exc:
            record_suppressed_failure("ledger.init", _obs_exc)  # C1d

    if run_id is None:
        run_id = CURRENT_RUN_ID
    if attempt_id is None:
        import uuid
        attempt_id = f"att_{str(tic_id).lstrip('0')}_s{sector}_{uuid.uuid4().hex[:8]}"
        if ledger is not None and getattr(ledger, "attempt_id", None) is None:
            try:
                ledger.bind_attempt_id(attempt_id)
            except Exception as _obs_exc:
                record_suppressed_failure("ledger.bind_attempt_id", _obs_exc)  # C1d

    # S3.3: Cp is the only detector policy; the legacy path is retired.
    if odd_even_method != "v2":
        raise ValueError("odd_even_method must be v2; the legacy path was retired in S3.3")
    host = _HostScan(tic_id, run_id, attempt_id, ledger, rc2_switches())
    try:
        # Each pre-loop stage returns None, or the host's final result when a host-level gate ends it.
        result = (_load_discovery_light_curve(host, sector) or _mask_and_detrend(host)
                  or _search_bls_peaks(host, min_period, max_period))
        if result is not None:
            return result
        for rank_idx, peak_idx in enumerate(host.top_peak_indices, 1):
            outcome = _evaluate_peak(host, rank_idx, peak_idx)
            if outcome is STOP_RANKS:
                break
            if outcome is not NEXT_RANK:
                return outcome
        return host.close()
    except Exception as e:
        if AUTO_PURGE_CACHE:
            purge_target_cache(tic_id)
        return host.make_res(tic_id, "ERROR", f"ERROR: {e}", None)


def _merge_candidate_records(existing_candidates: list, new_candidates: list, period_tol: float = 0.02) -> list:
    """Merge new candidate dicts into existing list using the shared signal-identity predicate (R3-07).

    Delegates directly to `candidate_membership.is_same_signal_ephemeris` so Tier-1 merge and
    downstream membership/deduplication share one symmetric period + duration + epoch rule.
    """
    import candidate_membership as _cm

    merged = list(existing_candidates)
    for new_c in new_candidates:
        if not isinstance(new_c, dict):
            continue
        new_tid = str(new_c.get("tic_id", "")).strip().lstrip("0")
        kept = []
        for old_c in merged:
            old_tid = str(old_c.get("tic_id", "")).strip().lstrip("0")
            if old_tid != new_tid:
                kept.append(old_c)
                continue
            if _cm.is_same_signal_ephemeris(
                old_c,
                new_c,
                period_cols=("period_days",),
                t0_cols=("t0_btjd",),
                dur_cols=("duration_hours",),
                rel_period_tol=period_tol,
            ):
                continue  # same planet on same TIC -> replace with newer record
            kept.append(old_c)
        kept.append(new_c)
        merged = kept
    return merged


def save_candidates_to_report(report_path: str, candidate_records: list):
    """
    Saves candidate records to report_path using atomic replacement to prevent file corruption.
    """
    if any(r.get('disposition') in ('REVIEW', 'INCOMPLETE', 'REJECT') for r in candidate_records):
        raise ValueError('Non-candidate disposition cannot enter candidate report')
    columns = list(CANDIDATE_COLUMNS)
    if any(r.get("odd_even_method") == "ODD_EVEN_V2_EXPERIMENTAL" for r in candidate_records):
        columns += ["odd_even_method", "odd_even_status", "odd_even_diagnostics_json"]
    if any("archival_confirmation_label" in r for r in candidate_records):
        columns += ["archival_confirmation_label"]
    if any("known_transit_masks_json" in r for r in candidate_records):
        columns += ["known_transit_masks_json"]
    if any("known_signal_cache_state" in r for r in candidate_records):
        columns += ["known_signal_cache_state"]
    if any("centroid_state" in r for r in candidate_records):
        columns += ["centroid_state"]
    if any("tpf_spatial_pass" in r for r in candidate_records):
        columns += ["tpf_spatial_pass"]
    df_out = pd.DataFrame(candidate_records, columns=columns)
    ri.atomic_write_csv(report_path, df_out, index=False)


def finish_sector_run(active_sector, completed: int, total: int, interrupted: bool, n_candidates: int) -> int:
    """Closing lines of a sector run (OPS-11, C1d). Returns the process exit code: 0 complete, 3 incomplete.

    A sector is reported complete only when every queued target finished and the run was not interrupted. Failures
    counted by record_suppressed_failure for this run are listed before the closing line.
    """
    suppressed = count_suppressed_failures(OUTPUT_DIR, CURRENT_RUN_ID)
    if suppressed:
        suppressed_str = " | ".join(f"{k}: {v}" for k, v in sorted(suppressed.items()))
        write_log(f"Suppressed observability failures (see {SUPPRESSED_FAILURES_FILENAME}): {suppressed_str}")
        write_event(f"Suppressed observability failures: {suppressed_str}")
    if interrupted or completed < total:
        write_event(f"INCOMPLETE Sector {active_sector}: {completed}/{total} targets processed"
                    f"{' (interrupted)' if interrupted else ''}. Total candidates: {n_candidates}.")
        return 3
    write_event(f"Completed Sector {active_sector}. Total candidates: {n_candidates}.")
    return 0


def init_aldebaran_bound_run(
    output_dir: str,
    run_id: str,
    active_sector,
    targets: list,
    *,
    has_prior_outputs: bool = False,
) -> ri.BoundRun:
    """Initialize or verify bound resume identity for the Aldebaran Tier-1 main loop."""
    here_dir = os.path.dirname(os.path.abspath(__file__))
    explicit_files = ri.resolve_code_files(
        here_dir,
        (
            "aldebaran.py",
            "lightcurve_helpers.py",
            "stellar_metrics.py",
            "known_signals.py",
            "ephemeris_contract.py",
            "depth_contract.py",
            "vps_contract.py",
            "decision_ledger.py",
        ),
    )
    discovered_files = ri.discover_local_code_dependencies(here_dir, ["aldebaran.py"])
    code_files = sorted(set(explicit_files) | set(discovered_files))
    record_path = os.path.join(output_dir, f"run_identity_{run_id}.json")
    return ri.BoundRun.open_or_resume(
        record_path,
        run_id=str(run_id),
        runner="aldebaran",
        code_files=code_files,
        config={
            "pipeline_version": PIPELINE_VERSION,
            "max_workers": int(MAX_WORKERS),
            "max_targets": int(MAX_TARGETS),
            "preferred_sectors": list(PREFERRED_SECTORS),
            "rc2_switches": sorted(RC2_SWITCHES),
            "rc2_record_all_gates": bool(RC2_RECORD_ALL_GATES),
            "v93_gaia_cache_path": V93_GAIA_CACHE_PATH,
            "v93_gaia_cache_sha256": V93_GAIA_CACHE_SHA256,
            "v93_single_sde_threshold": V93_SINGLE_SDE_THRESHOLD,
            "v93_multisector_sde_threshold": V93_MULTISECTOR_SDE_THRESHOLD,
            "v93_joint_max_sectors": int(V93_JOINT_MAX_SECTORS),
            "v93_joint_max_span_days": float(V93_JOINT_MAX_SPAN_DAYS),
            "v93_search_window_days": float(V93_SEARCH_WINDOW_DAYS),
        },
        input_spec={
            "active_sector": active_sector,
            "priority_tics": list(PRIORITY_TICS),
            "max_targets": int(MAX_TARGETS),
            "n_targets": int(len(targets)),
            "target_list_sha256": hashlib.sha256(
                "\n".join(sorted({str(t).strip().lstrip("0") for t in targets if str(t).strip().lstrip("0")})).encode("utf-8")
            ).hexdigest(),
        },
        repo_dir=here_dir,
        resume=True,
        require_existing=bool(has_prior_outputs),
        resume_reason="aldebaran_sector_resume",
    )


def sync_aldebaran_mast_products(bound_run: ri.BoundRun, output_dir: str, run_id: str) -> None:
    """Merge worker-recorded MAST product SHA256s into the bound run record and verify."""
    prod_dir = os.path.join(output_dir, "mast_products")
    if not os.path.isdir(prod_dir):
        return
    changed = False
    for fname in sorted(os.listdir(prod_dir)):
        if not (fname.startswith("mast_") and fname.endswith(".json")):
            continue
        rec = ri.load_verified_json(os.path.join(prod_dir, fname), required_keys=("run_id", "path", "sha256"))
        if str(rec.get("run_id")) != str(run_id):
            continue
        p = rec["path"]
        if not os.path.isfile(p) and not AUTO_PURGE_CACHE:
            raise ri.RunIdentityError(
                f"MAST_PRODUCT_MISSING: MAST product '{p}' referenced in '{fname}' is missing"
            )
        bound_run.record_mast_product(
            p,
            tic_id=rec.get("tic_id"),
            product_type="MAST_FITS",
            expected_sha256=rec["sha256"],
            size_bytes=rec.get("size_bytes"),
            allow_purged=bool(AUTO_PURGE_CACHE),
            save=False,
        )
        changed = True
    if changed:
        bound_run.save()


if __name__ == "__main__":
    import signal
    _MAIN_PID = os.getpid()

    def _handle_sigterm(signum, frame):
        # PBS sends SIGTERM on walltime / qdel: reuse the Ctrl+C path so the Run Summary is still written.
        if os.getpid() == _MAIN_PID:
            raise KeyboardInterrupt
        os._exit(143)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    start_banner = f"=== ALDEBARAN PIPELINE {PIPELINE_VERSION} STARTED (Workers={MAX_WORKERS}, Batch={MAX_TARGETS}) ==="
    write_log("=" * 70, print_to_console=False)
    write_log(start_banner)
    write_event(start_banner)

    # Initialize observer run ledger if configured before report/catalog/queue preflight
    obs_dir = os.environ.get("ALDEBARAN_OBSERVER_DIR")
    run_ledger = None
    if obs_dir and obs_dir.strip():
        try:
            from decision_ledger import RunLedger
            run_ledger = RunLedger(observer_dir=obs_dir.strip(), legacy_run_id=CURRENT_RUN_ID)
        except Exception as exc:
            record_suppressed_failure("run_ledger.init", exc)  # C1d
            write_log(f"Warning: Failed to initialize observer RunLedger ({exc}); continuing with observer disabled.")

    # Validate existing candidate report early before remote sector/target selection
    candidates = []
    try:
        if os.path.exists(REPORT_FILE):
            if os.path.getsize(REPORT_FILE) == 0:
                candidates = []
            else:
                try:
                    df_existing = pd.read_csv(REPORT_FILE)
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to read existing candidate CSV '{REPORT_FILE}' ({type(exc).__name__}: {exc}). "
                        f"Refusing to proceed to prevent corrupting historical artifacts."
                    ) from exc

                if list(df_existing.columns) != CANDIDATE_COLUMNS:
                    raise RuntimeError(
                        f"Incompatible candidate CSV schema in '{REPORT_FILE}'. "
                        f"Existing header has {len(df_existing.columns)} columns, expected {len(CANDIDATE_COLUMNS)} columns "
                        f"for schema {CANDIDATE_SCHEMA_VERSION}. Refusing to proceed to prevent corrupting historical artifacts."
                    )
                candidates = df_existing.to_dict("records")

        history_path = os.path.join(OUTPUT_DIR, os.path.basename(HISTORY_FILE))
        has_prior_outputs = bool(candidates) or (
            os.path.isfile(history_path) and os.path.getsize(history_path) > 0
        )
        target_queue_file = os.environ.get("ALDEBARAN_TARGET_LIST_FILE", "").strip()
        if target_queue_file:
            q_payload = json.loads(open(target_queue_file, "r", encoding="utf-8").read())
            active_sector = int(q_payload["sector"])
            if active_sector in PROTECTED_SECTORS:
                raise ValueError(
                    f"PROTECTED_SECTOR_FORBIDDEN: bound target queue sector {active_sector} is protected "
                    f"(PROTECTED_SECTORS={sorted(PROTECTED_SECTORS)})"
                )
            targets = [str(t).strip().lstrip("0") for t in (q_payload.get("targets") or []) if str(t).strip()]
            expected_sha = q_payload.get("target_list_sha256")
            if expected_sha:
                got_sha = hashlib.sha256("\n".join(sorted(set(targets))).encode("utf-8")).hexdigest()
                if got_sha != expected_sha:
                    raise ValueError(f"TARGET_QUEUE_HASH_MISMATCH: expected {expected_sha}, got {got_sha}")
            write_log(f"[Queue] Loaded bound target queue ({len(targets)} targets, Sector {active_sector}) from '{target_queue_file}'.")
        else:
            active_sector, targets = select_latest_sector_and_targets(sector_list=PREFERRED_SECTORS, limit=MAX_TARGETS)
        bound_run = init_aldebaran_bound_run(
            OUTPUT_DIR,
            CURRENT_RUN_ID,
            active_sector,
            targets,
            has_prior_outputs=has_prior_outputs,
        )
        sync_aldebaran_mast_products(bound_run, OUTPUT_DIR, CURRENT_RUN_ID)
    except Exception as prequeue_exc:
        if run_ledger is not None:
            try:
                run_ledger.record_prequeue_failure(str(prequeue_exc))
                run_ledger.finalize_run(completed_count=0, error_count=1, candidate_count=0, status="ERROR")
            except Exception as _obs_exc:
                record_suppressed_failure("run_ledger.record_prequeue_failure", _obs_exc)  # C1d
        raise

    write_log(f"Launching parallel pipeline on {MAX_WORKERS} CPU workers for Sector {active_sector}...\n")

    completed = 0
    total = len(targets)
    stats_counter = {}

    interrupted = False
    executor = ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=apply_run_config, initargs=(run_config(),))
    try:
        if run_ledger is not None:
            future_to_meta = {}
            for tic in targets:
                ctx = None
                sub_id = None
                try:
                    ctx = run_ledger.create_submission_context(tic, active_sector)
                    sub_id = ctx.submission_id
                except Exception as _obs_exc:
                    record_suppressed_failure("run_ledger.create_submission_context", _obs_exc)  # C1d
                    ctx = None
                    sub_id = None
                fut = executor.submit(analyze_single_target, tic, active_sector, observer_context=ctx)
                future_to_meta[fut] = (tic, sub_id)
        else:
            future_to_tic = {
                executor.submit(analyze_single_target, tic, active_sector): tic
                for tic in targets
            }

        iter_futures = future_to_meta if run_ledger is not None else future_to_tic
        for future in as_completed(iter_futures):
            completed += 1
            if run_ledger is not None:
                tic_id, sub_id = future_to_meta[future]
                try:
                    res_tuple = future.result()
                except Exception as worker_exc:
                    if sub_id is not None:
                        try:
                            run_ledger.record_submission_outcome(sub_id, exc=worker_exc)
                        except Exception as _obs_exc:
                            record_suppressed_failure("run_ledger.record_submission_outcome", _obs_exc)  # C1d
                    raise worker_exc

                if sub_id is not None:
                    try:
                        run_ledger.record_submission_outcome(sub_id, future_result=res_tuple)
                    except Exception as _obs_exc:
                        record_suppressed_failure("run_ledger.record_submission_outcome", _obs_exc)  # C1d
                tic_id, code, status_msg, cand_dict = res_tuple
            else:
                tic_id = future_to_tic[future]
                res_tuple = future.result()
                tic_id, code, status_msg, cand_dict = res_tuple
            stats_counter[code] = stats_counter.get(code, 0) + 1

            if not record_target_history(tic_id, code):
                write_event(f"{code} [{completed}/{total}] [TIC {tic_id}]: {status_msg}")

            if cand_dict is not None:
                all_cands = [cand_dict] + list(getattr(res_tuple, "extra_candidates", []) or [])
                write_log(f"\n>>> [{completed}/{total}] [TIC {tic_id}] {status_msg}"
                          + (f" (+{len(all_cands) - 1} additional independent planet(s))" if len(all_cands) > 1 else "")
                          + " <<<\n")
                write_event(f"CANDIDATE FOUND [{completed}/{total}] [TIC {tic_id}]: {status_msg}")
                candidates = _merge_candidate_records(candidates, all_cands)
                save_candidates_to_report(REPORT_FILE, candidates)
            else:
                write_log(f"[{completed}/{total}] [TIC {tic_id}] {status_msg}")
                if code == "REJECT_ARCHIVAL":
                    res_obj = future.result()
                    arch_diag = getattr(res_obj, "archival_diagnostic", None)
                    if arch_diag is None:
                        res_att = getattr(res_obj, "attempt_id", None)
                        if res_att:
                            arch_diag = get_latest_archival_diagnostic(
                                tic_id, active_sector, output_dir=OUTPUT_DIR, run_id=CURRENT_RUN_ID, attempt_id=res_att
                            )
                    if arch_diag and arch_diag.get("archival_products_failed"):
                        write_log(f"    Archival diagnostics: attempted={arch_diag.get('archival_products_attempted')}, failed={arch_diag.get('archival_products_failed')}")

            if completed % 500 == 0:
                cand_cnt = len(candidates)
                err_cnt = stats_counter.get("ERROR", 0)
                pct = (completed / total) * 100
                write_event(f"Progress Checkpoint: [{completed}/{total}] ({pct:.1f}%) | Candidates: {cand_cnt} | Errors: {err_cnt}")
                
    except KeyboardInterrupt:
        interrupted = True
        write_log("\n[!] Run interrupted by user (Ctrl+C). Shutting down worker pool...")
        write_event("Execution interrupted by user (Ctrl+C).")
        bound_run.record_interruption("KeyboardInterrupt", completed_count=completed)
        executor.shutdown(wait=False, cancel_futures=True)
    else:
        executor.shutdown(wait=True)

    sync_aldebaran_mast_products(bound_run, OUTPUT_DIR, CURRENT_RUN_ID)
    bound_run.record_completion(
        status="INCOMPLETE" if (interrupted or completed < total) else "COMPLETE",
        extra={
            "active_sector": active_sector,
            "completed": completed,
            "total": total,
            "n_candidates": len(candidates),
            "stats_counter": stats_counter,
        },
    )

    if run_ledger is not None:
        try:
            cand_cnt = len(candidates)
            err_cnt = stats_counter.get("ERROR", 0)
            run_ledger.finalize_run(completed_count=completed, error_count=err_cnt, candidate_count=cand_cnt)
        except Exception as _obs_exc:
            record_suppressed_failure("run_ledger.finalize_run", _obs_exc)  # C1d
        
    summary_str = " | ".join(f"{k}: {v}" for k, v in sorted(stats_counter.items()))
    final_summary = f"Run Summary (Sector {active_sector}, {completed}/{total} processed): {summary_str}"
    write_log(f"\n{final_summary}")
    write_log(f"Total candidates saved: {len(candidates)}. Output folder: '{OUTPUT_DIR}'.")
    write_event(final_summary)
    _exit_code = finish_sector_run(active_sector, completed, total, interrupted, len(candidates))
    if _exit_code:
        raise SystemExit(_exit_code)
