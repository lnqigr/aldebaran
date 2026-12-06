import os
import candidate_membership as cm
from depth_contract import fit_depth_fields, number
import io
import sys
import ssl
import json
import urllib.parse
import urllib.request
import logging
import warnings
import numpy as np
import pandas as pd
import certifi
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from vps_contract import (
    compute_vps_ledger,
    VPS_SCHEMA_VERSION,
    VPS_PRODUCER_NAME,
    PLEIADES_CLEAN_VPS_THRESHOLD
)

# SCI-32 / SCI-33: label stating all conditions joined by AND in is_clean
PLEIADES_CLEAN_GATE_LABEL = (
    f"Pleiades Clean Criterion < {PLEIADES_CLEAN_VPS_THRESHOLD:.1f} "
    "AND b < 0.82 AND sec_snr <= sec_snr_threshold AND not is_sec_eb "
    "AND not is_tess_eb AND not is_gaia_nss "
    "AND 0.35 <= dur_ratio <= 1.38 AND primary_snr >= 5.5"
)
from ephemeris_contract import (
    BTJD_OFFSET,
    fold_phase_0to1,
    fold_phase_centered,
    cyclic_orbital_distance,
    compute_orbit_number,
    days_to_hours,
    hours_to_days
)
from scipy.optimize import curve_fit
from scipy.ndimage import median_filter
from astropy.timeseries import BoxLeastSquares
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier
import lightkurve as lk
from astroquery.mast import Catalogs
from lightcurve_helpers import (  # C9: shared copies, see lightcurve_helpers.py
    to_numpy, calc_max_keplerian_duration_hours, compute_keplerian_duration_bounds_hours)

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


os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore", category=UserWarning)

PIPELINE_VERSION = "v2.5"
_ACTIVE_BOUND_RUN = None


def _record_pleiades_mast_product(lc_obj, tic_id: str, vet_dir: str) -> None:
    """Record SHA256 of downloaded Pleiades SPOC lightcurve products (OPS-33)."""
    import run_identity as ri
    paths = ri.extract_mast_product_paths(lc_obj)
    if not paths:
        return
    prod_dir = os.path.join(vet_dir, "mast_products")
    os.makedirs(prod_dir, exist_ok=True)
    for p in paths:
        digest = ri.sha256_file(p)
        key = ri.sha256_bytes(f"pleiades:{p}".encode("utf-8"))[:24]
        rec_path = os.path.join(prod_dir, f"mast_{key}.json")
        if os.path.exists(rec_path):
            existing = ri.load_verified_json(rec_path, required_keys=("path", "sha256"))
            if existing.get("sha256") != digest:
                raise ri.RunIdentityError(
                    f"STALE_MAST_PRODUCT: Pleiades MAST product '{p}' changed "
                    f"(recorded {existing.get('sha256')}, got {digest})"
                )
        else:
            ri.atomic_write_json(
                rec_path,
                {
                    "tic_id": str(tic_id),
                    "path": p,
                    "sha256": digest,
                    "size_bytes": os.path.getsize(p),
                },
            )
        if _ACTIVE_BOUND_RUN is not None:
            _ACTIVE_BOUND_RUN.record_mast_product(
                p,
                tic_id=tic_id,
                product_type="MAST_SPOC_LC",
                expected_sha256=digest,
                save=True,
            )


def sync_pleiades_mast_products(bound_run, vet_dir: str) -> None:
    """Verify and merge Pleiades MAST product sidecar SHA256s into bound_run."""
    import run_identity as ri
    prod_dir = os.path.join(vet_dir, "mast_products")
    if not os.path.isdir(prod_dir):
        return
    changed = False
    for fname in sorted(os.listdir(prod_dir)):
        if not (fname.startswith("mast_") and fname.endswith(".json")):
            continue
        rec = ri.load_verified_json(os.path.join(prod_dir, fname), required_keys=("path", "sha256"))
        bound_run.record_mast_product(
            rec["path"],
            tic_id=rec.get("tic_id"),
            product_type="MAST_SPOC_LC",
            expected_sha256=rec["sha256"],
            save=False,
        )
        changed = True
    if changed:
        bound_run.save()
if os.environ.get("LIGHTKURVE_CACHE_DIR"):
    os.makedirs(os.environ["LIGHTKURVE_CACHE_DIR"], exist_ok=True)
    lk.conf.cache_dir = os.environ["LIGHTKURVE_CACHE_DIR"]
INPUT_CSV = os.path.join("tess_results", "candidates_report.csv")
VET_DIR = os.path.join("tess_results", "deep_vetting")


def safe_float(val, default: float) -> float:
    """Safely parses float values from pandas rows, handling NaN, None, and 'N/A' strings."""
    try:
        if pd.isna(val) or str(val).strip().upper() in ("", "N/A", "NAN", "NONE"):
            return default
        f_val = float(val)
        return f_val if np.isfinite(f_val) else default
    except Exception:
        return default


def fetch_csv_no_ssl(url: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = safe_http_get(url, headers=headers, timeout=45)
    return pd.read_csv(io.StringIO(resp.text), comment="#", on_bad_lines="skip")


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
    
    n_indep_win = max(5, int((1.0 - 2.0 * min_phi) / max(dur_phase, 0.005)))
    z_crit = float(stats.norm.isf(0.001 / n_indep_win))
    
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
    
    max_snr = 0.0
    max_depth_ppm = 0.0
    best_phi = 0.5
    
    for phi_c, l_i, r_i in zip(trial_phases, left_idx, right_idx):
        n_pts = r_i - l_i
        if n_pts < 5:
            continue
        dip_ppm = float((oot_baseline - np.nanmean(f_sorted[l_i:r_i])) * 1e6)
        err_ppm = (oot_noise * 1e6) / np.sqrt(n_pts)
        snr = dip_ppm / max(err_ppm, 1.0)
        if snr > max_snr:
            max_snr = snr
            max_depth_ppm = dip_ppm
            best_phi = float(phi_c)
            
    is_eb = (max_snr > z_crit) and (max_depth_ppm > 220.0) and (max_depth_ppm >= 0.12 * primary_depth_ppm)
    return is_eb, max_snr, max_depth_ppm, best_phi, z_crit


# C8 / SCI-69, ARGON_DECISIONS item 31.1: the accepted Cp full-orbit rule is the only Pleiades
# EB decision. scan_full_orbit_secondary_eclipse above is kept as a diagnostic (raw depth,
# d_sec/d_prim, SNR, phase); its flag decides nothing.
SEC_EB_DECISION_RULE = "cp_full_orbit_item_31.1"
CP_DISCOVERY_PATH_MARKER = "ODD_EVEN_V2_EXPERIMENTAL"  # aldebaran.py candidate rows from the v2 (Cp) path
MAX_PLEIADES_SECTORS = max(1, int(os.environ.get("PLEIADES_MAX_SECTORS", "10")))
PLEIADES_QUALITY_BITMASK = 175  # SPOC default bitmask synced with Tier 1 v0.9.3 (aldebaran_core.preprocess)


def pleiades_signal_tag(tic_id: str, period_days=None, t0_btjd=None, multi_signal: bool = False) -> str:
    """Return filesystem-safe stem for Pleiades per-signal record/dossier artifacts.

    Single-signal TICs keep legacy 'TIC_<id>' names; multi-planet hosts include period (and T0 if needed)
    so distinct signals on the same host never collide or overwrite each other's dossiers.
    """
    base = f"TIC_{tic_id}"
    if not multi_signal:
        return base
    p_val = safe_float(period_days, float("nan"))
    t0_val = safe_float(t0_btjd, float("nan"))
    p_part = f"P{p_val:.4f}" if np.isfinite(p_val) else "Pna"
    if np.isfinite(t0_val):
        return f"{base}_{p_part}_T{t0_val:.3f}"
    return f"{base}_{p_part}"
SEC_DIAGNOSTIC_FIELDS = (
    "sec_eb_decision_rule", "sec_cp_is_eb", "sec_cp_snr_sigma", "sec_cp_depth_ppm", "sec_cp_phase",
    "sec_cp_z_crit", "sec_raw_snr_sigma", "sec_raw_phase", "sec_raw_depth_ppm", "sec_raw_depth_ratio", "sec_raw_rule_is_eb",
    "sec_discovery_is_eb", "sec_discovery_decision_source", "sec_stage_disagreement",
)


def cp_secondary_scan():
    """Return the detector's Cp scan, so both stages run one copy of the rule.

    Imported on first use: importing pleiades must not run aldebaran's import-time setup.
    """
    from aldebaran import _scan_full_orbit_secondary_eclipse_cp
    return _scan_full_orbit_secondary_eclipse_cp


def _parse_bool_field(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def discovery_secondary_decision(cand_row: dict) -> tuple:
    """Discovery-stage Cp secondary EB decision for sec_stage_disagreement, with its source.

    Returns (True/False, source) only when the row proves a Cp decision:
    - an explicit boolean `discovery_sec_cp_eb` is used as given;
    - a Tier-1 report row with odd_even_method ODD_EVEN_V2_EXPERIMENTAL was vetted on the
      detector's Cp path (that path, and only it, uses the Cp secondary scan), and a positive
      secondary decision ends the peak before any candidate is written, so it is not EB.
    Otherwise (legacy or unproven provenance) the discovery Cp decision is unknown: (None, source).
    Passing the legacy secondary gate does not prove passing the Cp rule.
    """
    explicit = _parse_bool_field(cand_row.get("discovery_sec_cp_eb"))
    if explicit is not None:
        return explicit, "row_field_discovery_sec_cp_eb"
    if str(cand_row.get("odd_even_method", "")).strip() == CP_DISCOVERY_PATH_MARKER:
        return False, "cp_path_report_candidate"
    return None, "unknown_discovery_cp_decision"


def check_binary_catalogs(ra: float, dec: float) -> dict:
    """
    Cross-matches target against VizieR TESS Eclipsing Binary Catalogue (Prša et al. 2022)
    and Gaia DR3 Non-Single Star (NSS) Two-Body Orbit Table.

    C1f (item 29): a query that raised is listed in "catalog_check_failures" as not evaluated;
    its flag keeps the default only as a placeholder and must not be read as "no match".
    """
    res = {
        "is_tess_eb": False,
        "tess_eb_tic": None,
        "tess_eb_period": None,
        "is_gaia_nss": False,
        "gaia_nss_type": None,
        "gaia_nss_period": None,
        "catalog_check_failures": [],
    }
    # 1. VizieR TESS Eclipsing Binary Catalogue (Prša et al. 2022, ApJS, 258, 16)
    try:
        v = Vizier(columns=["TIC", "Per", "Morph"], row_limit=1)
        coord = SkyCoord(ra, dec, unit="deg", frame="icrs")
        v_res = v.query_region(coord, radius=8.0 * u.arcsec, catalog="J/ApJS/258/16/tess-ebs")
        if len(v_res) > 0 and len(v_res[0]) > 0:
            res["is_tess_eb"] = True
            res["tess_eb_tic"] = str(v_res[0]["TIC"][0])
            res["tess_eb_period"] = safe_float(v_res[0]["Per"][0], None)
    except Exception as exc:
        res["catalog_check_failures"].append(_catalog_failure("TESS_EB_QUERY", exc))

    # 2. Gaia DR3 Non-Single Star (NSS) Two-Body Orbit Table
    try:
        adql_nss = (
            f"SELECT TOP 1 n.nss_solution_type, n.period FROM gaiadr3.nss_two_body_orbit AS n "
            f"JOIN gaiadr3.gaia_source AS g ON n.source_id=g.source_id "
            f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, 0.001))"
        )
        url_nss = (
            "https://gea.esac.esa.int/tap-server/tap/sync?REQUEST=doQuery"
            f"&LANG=ADQL&FORMAT=csv&QUERY={urllib.parse.quote(adql_nss)}"
        )
        df_nss = fetch_csv_no_ssl(url_nss)
        if len(df_nss) > 0 and "nss_solution_type" in df_nss.columns:
            sol = str(df_nss["nss_solution_type"].iloc[0]).strip()
            if sol and sol.upper() != "NAN":
                res["is_gaia_nss"] = True
                res["gaia_nss_type"] = sol
                res["gaia_nss_period"] = safe_float(df_nss["period"].iloc[0], None)
    except (requests.exceptions.SSLError, ssl.SSLError):
        raise
    except Exception as exc:
        res["catalog_check_failures"].append(_catalog_failure("GAIA_NSS_QUERY", exc))
    return res


def _catalog_failure(check: str, exc: BaseException) -> str:
    """One not-evaluated catalog check, as recorded in the vetting record (C1f)."""
    return f"{check}: {type(exc).__name__}: {str(exc)}"[:200]


def tukey_biweight_detrend(t: np.ndarray, f: np.ndarray, window_days: float = 0.75, mask: np.ndarray = None) -> np.ndarray:
    """Wotan-style Tukey's biweight time-windowed slider."""
    if mask is None:
        mask = np.zeros_like(t, dtype=bool)
    t_unmasked = t[~mask]
    f_unmasked = f[~mask]
    
    half_win = 0.5 * window_days
    c = 6.0
    
    step = max(1, len(t) // 400)
    t_grid = t[::step]
    trend_grid = np.ones_like(t_grid)
    
    idx_left = np.searchsorted(t_unmasked, t_grid - half_win, side="left")
    idx_right = np.searchsorted(t_unmasked, t_grid + half_win, side="right")
    
    for i, (l_idx, r_idx) in enumerate(zip(idx_left, idx_right)):
        if r_idx - l_idx < 5:
            trend_grid[i] = np.nanmedian(f_unmasked)
            continue
        seg = f_unmasked[l_idx:r_idx]
        med = np.median(seg)
        mad = np.median(np.abs(seg - med))
        if mad < 1e-12:
            trend_grid[i] = med
            continue
        for _ in range(2):
            u = (seg - med) / (c * mad)
            valid_u = np.abs(u) < 1.0
            if not np.any(valid_u):
                break
            w = (1.0 - u[valid_u] ** 2) ** 2
            med = np.sum(w * seg[valid_u]) / np.sum(w)
        trend_grid[i] = med
        
    trend = np.interp(t, t_grid, trend_grid)
    return f / trend


# Pre-computed 5-point Gauss-Legendre quadrature on [-0.5, +0.5] for 300-ring sub-sampling
_GL5_NODES, _GL5_WEIGHTS = np.polynomial.legendre.leggauss(5)
_GL5_NODES = 0.5 * _GL5_NODES
_GL5_WEIGHTS = 0.5 * _GL5_WEIGHTS


def exact_annulus_transit_model(phase: np.ndarray, rp_rs: float, b: float, dur_total: float, u1: float, u2: float) -> np.ndarray:
    """
    High-precision Mandel-Agol transit model using 300-ring radial annulus integration
    with 5-point Gauss-Legendre radial sub-quadrature (< 3.1 ppm max error vs Mandel & Agol 2002).
    """
    rp_rs = float(np.clip(rp_rs, 0.001, 0.35))
    b = float(np.clip(b, 0.0, 0.999))
    dur_total = max(float(dur_total), 0.005)

    n_rings = 300
    r_edges = np.linspace(0.0, 1.0, n_rings + 1)
    dr = 1.0 / n_rings
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])

    r_sub = (r_mid[:, None] + _GL5_NODES[None, :] * dr).ravel()
    w_sub = (2.0 * np.pi * r_sub * dr) * np.tile(_GL5_WEIGHTS, n_rings)
    mu = np.sqrt(np.clip(1.0 - r_sub ** 2, 0.0, 1.0))
    intensity = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
    sub_flux = w_sub * intensity
    total_stellar_flux = np.sum(sub_flux)

    half_chord = np.sqrt(max(1e-6, (1.0 + rp_rs) ** 2 - b ** 2))
    x_proj = (phase / (0.5 * dur_total)) * half_chord
    z = np.hypot(b, x_proj)

    flux = np.ones_like(phase, dtype=np.float64)
    in_disk = z < (1.0 + rp_rs)
    if not np.any(in_disk):
        return flux

    z_in = z[in_disk][:, None]
    r_c = r_sub[None, :]

    blocked_frac = np.zeros((z_in.shape[0], len(r_sub)), dtype=np.float64)
    full_cov = (z_in + r_c) <= rp_rs
    blocked_frac[full_cov] = 1.0

    part_cov = (~full_cov) & (np.abs(z_in - r_c) < rp_rs) & (z_in > 0)
    if np.any(part_cov):
        z_p = np.broadcast_to(z_in, blocked_frac.shape)[part_cov]
        r_p = np.broadcast_to(r_c, blocked_frac.shape)[part_cov]
        cos_alpha = (z_p ** 2 + r_p ** 2 - rp_rs ** 2) / (2.0 * z_p * r_p)
        alpha = np.arccos(np.clip(cos_alpha, -1.0, 1.0))
        blocked_frac[part_cov] = alpha / np.pi

    occulted_flux = np.sum(blocked_frac * sub_flux[None, :], axis=1) / total_stellar_flux
    flux[in_disk] = 1.0 - occulted_flux
    return flux


def query_gaia_contamination(tic_id: str, depth_ppm: float) -> dict:
    info = {
        "n_neighbors": 0, "contamination_ratio": 0.0, "neb_capable_stars": 0, "target_gmag": np.nan, "ruwe": np.nan,
        "is_tess_eb": False, "tess_eb_tic": None, "tess_eb_period": None,
        "is_gaia_nss": False, "gaia_nss_type": None, "gaia_nss_period": None,
        "catalog_check_failures": [],
    }
    # C1f (item 29): an exception is recorded as a not-evaluated check, never read as a clean result.
    # A query that succeeds with no row keeps the defaults, as before.
    stage = "TIC_QUERY"
    try:
        tic_data = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
        if len(tic_data) == 0:
            return info
        row = tic_data[0]
        ra = float(to_numpy(row["ra"]))
        dec = float(to_numpy(row["dec"]))

        # Cross-match against VizieR TESS EB & Gaia DR3 NSS binary tables
        bin_cats = check_binary_catalogs(ra, dec)
        bin_failures = bin_cats.pop("catalog_check_failures", [])
        info.update(bin_cats)
        info["catalog_check_failures"].extend(bin_failures)
        stage = "GAIA_NEIGHBOUR_QUERY"

        adql = (
            f"SELECT TOP 100 ra, dec, phot_g_mean_mag, ruwe, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec}))*3600.0 AS sep_arcsec "
            f"FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.03333)) "
            f"ORDER BY sep_arcsec ASC"
        )
        gaia_url = (
            "https://gea.esac.esa.int/tap-server/tap/sync?REQUEST=doQuery"
            f"&LANG=ADQL&FORMAT=csv&QUERY={urllib.parse.quote(adql)}"
        )
        df_g = fetch_csv_no_ssl(gaia_url)
        if len(df_g) == 0:
            return info
            
        target_row = df_g.iloc[0]
        g_target = float(target_row["phot_g_mean_mag"])
        info["target_gmag"] = g_target
        info["ruwe"] = safe_float(target_row.get("ruwe"), np.nan)
        
        if len(df_g) == 1:
            return info
            
        neighbors = df_g.iloc[1:].dropna(subset=["phot_g_mean_mag", "sep_arcsec"])
        info["n_neighbors"] = len(neighbors)
        
        sigma_psf = 21.0
        rel_flux_total = 0.0
        neb_capable = 0
        obs_frac_depth = depth_ppm * 1e-6
        
        for _, nrow in neighbors.iterrows():
            dg = float(nrow["phot_g_mean_mag"]) - g_target
            sep = float(nrow["sep_arcsec"])
            flux_ratio = (10.0 ** (-0.4 * dg)) * np.exp(-0.5 * (sep / sigma_psf) ** 2)
            rel_flux_total += flux_ratio
            if 0.50 * (flux_ratio / (1.0 + flux_ratio)) >= obs_frac_depth:
                neb_capable += 1
                
        info["contamination_ratio"] = rel_flux_total
        info["neb_capable_stars"] = neb_capable
    except (requests.exceptions.SSLError, ssl.SSLError):
        raise
    except Exception as exc:
        skipped = (" (TESS EB, Gaia NSS and Gaia neighbour checks not run)"
                   if stage == "TIC_QUERY" else "")
        info["catalog_check_failures"].append(_catalog_failure(stage, exc) + skipped)
    return info


def _parse_known_transit_masks(cand_row: dict) -> list:
    """SCI-09: extract known-transit mask list from cand_row ('known_transits' or 'known_transit_masks_json')."""
    raw = cand_row.get("known_transits")
    if isinstance(raw, list):
        return raw
    raw_json = cand_row.get("known_transit_masks_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def _is_commensurate_period(p1: float, p2: float, tol: float = 0.02) -> bool:
    """ARGON_DECISIONS item 28.3: return True if p1 and p2 are commensurate (k:1 or 1:k for any integer k >= 1)."""
    if not (np.isfinite(p1) and np.isfinite(p2) and p1 > 0 and p2 > 0):
        return True
    ratio = max(float(p1), float(p2)) / min(float(p1), float(p2))
    k = int(round(ratio))
    return k >= 1 and abs(ratio - k) / k <= tol


def _compute_known_transit_mask(
    times: np.ndarray,
    known_transits: list,
    candidate_period: float = None,
) -> np.ndarray:
    """SCI-09 & item 28.3: compute boolean mask (|phase| <= 1.0 * duration) for non-commensurate known transits."""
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
        if candidate_period is not None and _is_commensurate_period(float(candidate_period), pk):
            continue
        phk = ((t_arr - t0k + 0.5 * pk) % pk) - 0.5 * pk
        mask |= (np.abs(phk) <= (1.0 * durk))
    return mask


def _clip_flux_preserving_transits(t: np.ndarray, f: np.ndarray, t0: float, period: float, dur_days: float):
    """Pre-clip >4-sigma stellar flares everywhere and extreme (<-8 sigma) downward glitches only outside the
    candidate transit window |phase| <= 0.65 * duration (the tr_mask window), so a deep transit is never removed
    (V93-P0-DELTA). Non-finite flux is dropped as before."""
    med_raw = float(np.nanmedian(f))
    mad_raw = float(1.4826 * np.nanmedian(np.abs(f - med_raw)) + 1e-12)
    in_transit = np.abs(fold_phase_centered(t, t0, period, in_days=True)) <= (0.65 * dur_days)
    keep = (f < (med_raw + 4.0 * mad_raw)) & (in_transit | (f > (med_raw - 8.0 * mad_raw)))
    return t[keep], f[keep]


def deep_vet_target(cand_row: dict, vet_dir: str = None, signal_tag: str = None) -> dict | None:
    if vet_dir is None:
        vet_dir = VET_DIR
    reason = cm.non_candidate_reason(cand_row)
    if reason is not None:
        tic_raw = cand_row.get("tic_id", "UNKNOWN")
        raise ValueError(f"Refusing to deep-vet non-candidate/REVIEW row for TIC {tic_raw}: {reason}")
    tic_id = str(int(cand_row["tic_id"]))
    p_init = safe_float(cand_row.get("period_days"), 5.0)
    t0_init = safe_float(cand_row.get("t0_btjd"), 3500.0)
    dur_init = hours_to_days(safe_float(cand_row.get("duration_hours"), 2.5))
    r_star = safe_float(cand_row.get("r_star_sun"), 1.0)
    m_star = safe_float(cand_row.get("m_star_sun"), r_star ** 1.1)
    teff = safe_float(cand_row.get("teff_k"), 5500.0)
    depth_init_ppm = number(cand_row.get("depth_ppm"))
    if not depth_init_ppm > 0:
        raise ValueError("Missing positive Tier-1 photometric depth; no 1000ppm default")
    
    print(f"\n======================================================================")
    print(f"PLEIADES DEEP SCIENTIFIC VETTING {PIPELINE_VERSION}: TIC {tic_id} (Initial P = {p_init:.5f} d)")
    print(f"======================================================================")
    
    search_res = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS", author="SPOC", exptime=120)
    if len(search_res) == 0:
        print(f"[!] No SPOC lightcurves found for TIC {tic_id}")
        return None
        
    use_search = search_res[-MAX_PLEIADES_SECTORS:]
    sectors_used = [int(str(s).split()[-1]) for s in use_search.mission]
    print(f"[1/4] Downloading & stitching Sectors {sectors_used} with Tukey Biweight detrender...")
    
    known_transits = [
        kp for kp in _parse_known_transit_masks(cand_row)
        if kp.get("period") is not None and not _is_commensurate_period(p_init, float(kp["period"]))
    ]
    detrend_win_days = max(0.75, 3.0 * dur_init)
    t_all, f_all = [], []
    for s_item in use_search:
        lc = s_item.download()
        _record_pleiades_mast_product(lc, tic_id, vet_dir)
        t_sec = to_numpy(lc.time)
        f_sec = to_numpy(lc.flux)
        qual = np.asarray(lc.quality, dtype=int) if (hasattr(lc, "quality") and lc.quality is not None) else np.zeros_like(t_sec, dtype=int)
        valid = np.isfinite(t_sec) & np.isfinite(f_sec) & (f_sec > 0) & ((qual & PLEIADES_QUALITY_BITMASK) == 0)
        t_sec, f_sec = t_sec[valid], f_sec[valid]
        f_sec = f_sec / np.nanmedian(f_sec)
        
        phase_sec = fold_phase_centered(t_sec, t0_init, p_init, in_days=True)
        in_known_sec = _compute_known_transit_mask(t_sec, known_transits, candidate_period=p_init)
        tr_mask = (np.abs(phase_sec) < (0.65 * dur_init)) | in_known_sec
        f_flat = tukey_biweight_detrend(t_sec, f_sec, window_days=detrend_win_days, mask=tr_mask)

        if np.any(in_known_sec) and np.any(~in_known_sec):
            t_sec = t_sec[~in_known_sec]
            f_flat = f_flat[~in_known_sec]
        
        t_all.append(t_sec)
        f_all.append(f_flat)
        
    t = np.concatenate(t_all)
    f = np.concatenate(f_all)
    sort_idx = np.argsort(t)
    t, f = t[sort_idx], f[sort_idx]
    
    t, f = _clip_flux_preserving_transits(t, f, t0_init, p_init, dur_init)

    fine_p_grid = np.linspace(p_init * 0.995, p_init * 1.005, 6000)
    bls = BoxLeastSquares(t, f)
    dur_clamped = float(np.clip(dur_init, 0.025, 0.35))
    dur_lo = max(0.025, min(0.345, dur_clamped * 0.7))
    dur_hi = min(0.35, max(dur_lo + 0.005, dur_clamped * 1.3))
    bls_res = bls.power(fine_p_grid, np.linspace(dur_lo, dur_hi, 10))
    best_idx = int(np.nanargmax(bls_res.power))
    p_ref = float(bls_res.period[best_idx])
    t0_ref = float(bls_res.transit_time[best_idx])
    dur_ref = float(bls_res.duration[best_idx])
    
    phase = fold_phase_centered(t, t0_ref, p_ref, in_days=True)
    
    print(f"[2/4] Fitting 300-Ring Annular Limb-Darkened Transit Model (Teff={teff:.0f} K, R*={r_star:.2f} R_Sun)...")
    u1_est = float(np.clip(0.45 - 0.00008 * (teff - 5500.0), 0.15, 0.70))
    u2_est = float(np.clip(0.25 + 0.00003 * (teff - 5500.0), 0.05, 0.45))
    
    fit_win = np.abs(phase) <= (2.5 * dur_ref)
    ph_fit = phase[fit_win]
    f_fit = f[fit_win]
    
    rp_rs_guess = float(np.sqrt(max(1e-5, depth_init_ppm * 1e-6)))
    e_r_star = safe_float(cand_row.get("e_r_star_sun"), 0.10 * r_star)
    e_m_star = safe_float(cand_row.get("e_m_star_sun"), 0.12 * m_star)
    nom_max_dur_hr, min_kepler_dur_hr, max_kepler_dur_hr = compute_keplerian_duration_bounds_hours(
        p_ref, r_star, e_r_star, m_star, e_m_star, rp_rs_guess
    )
    upper_dur_bound = max(dur_ref * 0.7, min(dur_ref * 1.6, hours_to_days(max_kepler_dur_hr)))
    lower_dur_bound = max(0.005, min(dur_ref * 0.5, hours_to_days(min_kepler_dur_hr)))
    
    def model_to_fit(ph, rp_rs, b, dur_t):
        return exact_annulus_transit_model(ph, rp_rs, b, dur_t, u1_est, u2_est)
        
    fit_converged, fit_error = False, ""
    try:
        p0_dur = np.clip(dur_ref, lower_dur_bound * 1.05, upper_dur_bound * 0.98)
        popt, _ = curve_fit(
            model_to_fit,
            ph_fit,
            f_fit,
            p0=[rp_rs_guess, 0.3, p0_dur],
            bounds=([0.002, 0.0, lower_dur_bound], [0.30, 0.98, upper_dur_bound]),
            maxfev=6000
        )
        rp_rs_fit, b_fit, dur_fit = float(popt[0]), float(popt[1]), float(popt[2])
        if not np.all(np.isfinite(popt)) or rp_rs_fit <= 0 or dur_fit <= 0:
            raise ValueError("Nonfinite or nonphysical fitted parameters")
        fit_converged = True
    except Exception as exc:
        fit_error = type(exc).__name__ + ": " + str(exc)
        rp_rs_fit, b_fit, dur_fit = rp_rs_guess, 0.5, dur_ref
    # Legacy fallback is retained for diagnostics/unchanged vetting, never labelled a fit.
    depth_fields = fit_depth_fields(
        rp_rs_fit, model_to_fit(np.array([0.0]), rp_rs_fit, b_fit, dur_fit)[0],
        depth_init_ppm, fit_converged, fit_error)
    depth_fields["stellar_parameter_provenance"] = (
        "input_host_parameters" if all(number(cand_row.get(k)) > 0
        for k in ("r_star_sun", "m_star_sun", "teff_k")) else "initial_model_assumptions_present")
        
    true_rp_earth = r_star * rp_rs_fit * 109.076
    dur_ratio_kepler = (days_to_hours(dur_fit)) / max(nom_max_dur_hr, 0.1)
    
    print(f"[3/4] Scanning Full-Orbit Secondary Eclipse across all out-of-transit phases...")
    # Decision: Cp rule only (item 31.1 + Audit #8). Cp SNR/phase also feed VPS and is_clean so the
    # raw single-maximum scan truly decides nothing.
    cp_details = {}
    cp_is_eb, cp_sec_snr, cp_sec_depth_ppm, cp_sec_phi, cp_z_crit = cp_secondary_scan()(
        t, f, p_ref, t0_ref, dur_fit, depth_init_ppm, details=cp_details
    )
    is_sec_eb = bool(cp_is_eb)
    # Item 63.4 (CODEX-H4): a scan that could not test the orbit decided nothing; "not EB" is then unknown.
    sec_not_eval_reason = cp_details.get("not_evaluated_reason") if not cp_is_eb else None
    cp_eb_show = f"{NOT_EVALUATED} ({sec_not_eval_reason})" if sec_not_eval_reason is not None else str(is_sec_eb)
    sec_snr = float(cp_sec_snr) if np.isfinite(cp_sec_snr) else 0.0
    sec_center_phi = float(cp_sec_phi) if np.isfinite(cp_sec_phi) else 0.5
    sec_depth_ppm = float(cp_sec_depth_ppm) if np.isfinite(cp_sec_depth_ppm) else 0.0
    # Diagnostic only: raw single-maximum scan is persisted in sec_raw_* fields and never feeds VPS or gates.
    raw_sec_is_eb, raw_sec_snr, raw_sec_depth_ppm, raw_sec_phi, z_crit = scan_full_orbit_secondary_eclipse(
        t, f, p_ref, t0_ref, dur_fit, depth_init_ppm
    )
    discovery_sec_is_eb, discovery_sec_source = discovery_secondary_decision(cand_row)
    # Unknown discovery Cp decision -> unknown disagreement, never a definite flag.
    sec_stage_disagreement = (None if discovery_sec_is_eb is None or sec_not_eval_reason is not None
                              else bool(is_sec_eb != discovery_sec_is_eb))
    
    print(f"[4/4] Querying Gaia DR3 neighborhood, NSS two-body & VizieR TESS EB catalogs...")
    gaia_contam = query_gaia_contamination(tic_id, depth_init_ppm)
    
    # Enforce stitched-primary SNR gate to reduce marginal white-noise candidates.
    in_tr_mask = np.abs(ph_fit) < (0.45 * dur_fit)
    oot_mask_local = (np.abs(ph_fit) > (0.65 * dur_fit)) & (np.abs(ph_fit) <= (2.2 * dur_fit))
    oot_std_pt = float(1.4826 * np.nanmedian(np.abs(f_fit[oot_mask_local] - 1.0)) + 1e-12)
    n_in = int(np.sum(in_tr_mask))
    stitched_primary_snr = float((1.0 - np.nanmean(f_fit[in_tr_mask])) / (oot_std_pt / np.sqrt(max(1, n_in)))) if n_in >= 3 else 0.0

    # Versioned Vetting Penalty Score (VPS) Ledger and Score Calculation (ALD-012 / SCI-16)
    ledger = compute_vps_ledger(
        b_fit=b_fit,
        sec_center_phi=sec_center_phi,
        sec_snr=sec_snr,
        is_sec_eb=is_sec_eb,
        is_tess_eb=bool(gaia_contam.get("is_tess_eb", False)),
        is_gaia_nss=bool(gaia_contam.get("is_gaia_nss", False)),
        neb_capable_stars=gaia_contam["neb_capable_stars"],
        contamination_ratio=gaia_contam["contamination_ratio"],
        dur_ratio_kepler=dur_ratio_kepler,
        ruwe=gaia_contam["ruwe"],
        stitched_primary_snr=stitched_primary_snr
    )
    vps_score = ledger["final_score"]
    vps_unclipped_total = ledger["unclipped_total"]
    vps_ledger_json = json.dumps(ledger)
    sec_snr_threshold = ledger["secondary_metadata"]["threshold"]
    vps_score_clipped_raw = ledger["clipped_score"]

    is_clean = (
        vps_score_clipped_raw < PLEIADES_CLEAN_VPS_THRESHOLD
        and b_fit < 0.82
        and sec_snr <= sec_snr_threshold
        and not is_sec_eb
        and not gaia_contam.get("is_tess_eb")
        and not gaia_contam.get("is_gaia_nss")
        and 0.35 <= dur_ratio_kepler <= 1.38
        and stitched_primary_snr >= 5.5
    )
    if gaia_contam.get("is_tess_eb"):
        disposition = tess_eb_disposition(gaia_contam)
    elif is_sec_eb:
        disposition = secondary_disposition(cp_sec_phi, cp_sec_snr)
    elif gaia_contam.get("is_gaia_nss"):
        disposition = nss_disposition(gaia_contam)
    elif dur_ratio_kepler < 0.35:
        disposition = "SUSPECT / UNPHYSICALLY NARROW TRANSIT"
    elif dur_ratio_kepler > 1.38:
        disposition = "SUSPECT / UNPHYSICALLY LONG TRANSIT (Subgiant/Blend)"
    elif not is_clean:
        disposition = "SUSPECT / GRAZING OR CONTAMINATED"
    elif sec_not_eval_reason is not None:
        disposition = REVIEW_SECONDARY_NOT_EVALUATED     # item 63.4: never a pass on an untested secondary
    else:
        disposition = "TIER-2 HEURISTIC SCREEN PASS (candidate; no calibrated FP-risk estimate)"

    # S3.10 (item 39.1, 39.2): a failed fit is not an operational error. Nothing built on the
    # initial guesses is published; only a negative flag that does not need the fit is kept.
    if not fit_converged:
        depth_fields["fit_status"] = FIT_STATUS_FAILED
        disposition = fit_failed_disposition(gaia_contam, is_sec_eb, cp_sec_phi, cp_sec_snr)
    # C1f (item 29, item 39.3): a catalog query that did not run ends operational_status ERROR with no
    # disposition and no VPS score; the VPS contract and merge_shards refuse it until it is rerun.
    catalog_failures = list(gaia_contam.get("catalog_check_failures", []))
    error_message = ""
    if catalog_failures:
        error_message = "NOT_EVALUATED: " + "; ".join(catalog_failures)
        disposition = "ERROR (" + error_message + ")"
    # S3.9 round 2: the console and the dossier show the same evaluated / not-evaluated state as the record.
    not_shown = catalog_failures + ([f"TRANSIT_FIT: {fit_error}"[:200]] if not fit_converged else [])
    ne = not_evaluated_checks(not_shown)
    show = display_fields(gaia_contam, ne, vps_score, rp_rs_fit, true_rp_earth, b_fit)

    print(f"      -> Radius (fit={fit_converged}, fallback explicitly flagged): Rp = {show['rp_console']} (Rp/R* = {show['rp_rs']})")
    print(f"      -> Impact Parameter: b = {show['b']} | Duration / Nom_Kepler = {dur_ratio_kepler:.2f}")
    print(f"      -> Secondary Eclipse: Depth = {sec_depth_ppm:.0f} ppm at Phase {sec_center_phi:.2f} (SNR = {sec_snr:.2f} sigma)")
    print(f"      -> Cp EB decision: {cp_eb_show} (Phase {cp_sec_phi:.2f}, {cp_sec_snr:.2f} sigma, z_crit {cp_z_crit:.2f}); "
          f"discovery {discovery_sec_is_eb} ({discovery_sec_source}); stage disagreement {sec_stage_disagreement}")
    print(f"      -> Gaia DR3 Neighbors (120\"): {show['neighbours_console']}")
    if ne["tess_eb"]:
        print("      -> [!] VizieR TESS EB check: NOT_EVALUATED")
    if ne["gaia_nss"]:
        print("      -> [!] Gaia NSS check: NOT_EVALUATED")
    if gaia_contam.get("is_tess_eb"):
        print(f"      -> [!] VizieR TESS EB Match: TIC {gaia_contam.get('tess_eb_tic')} (P={gaia_contam.get('tess_eb_period')} d)")
    if gaia_contam.get("is_gaia_nss"):
        print(f"      -> [!] Gaia NSS Two-Body Orbit: {gaia_contam.get('gaia_nss_type')} (P={gaia_contam.get('gaia_nss_period')} d)")
    print(f"      -> Vetting Penalty Score (VPS): {show['vps']} ({PLEIADES_CLEAN_GATE_LABEL}; heuristic points, not a probability) -> {disposition}")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    ph_grid = np.linspace(-2.2 * dur_fit, 2.2 * dur_fit, 500)
    axes[0, 0].scatter(days_to_hours(ph_fit), f_fit, s=3, color="silver", alpha=0.35, label="Tukey Biweight Cadences")
    bins = np.linspace(-2.2 * dur_fit, 2.2 * dur_fit, 35)
    b_means, b_edges, _ = stats.binned_statistic(ph_fit, f_fit, statistic="mean", bins=bins)
    b_std, _, _ = stats.binned_statistic(ph_fit, f_fit, statistic="std", bins=bins)
    b_cnt, _, _ = stats.binned_statistic(ph_fit, f_fit, statistic="count", bins=bins)
    b_centers = 0.5 * (b_edges[:-1] + b_edges[1:])
    valid_b = b_cnt >= 3
    b_err = b_std[valid_b] / np.sqrt(b_cnt[valid_b])
    axes[0, 0].errorbar(
        days_to_hours(b_centers[valid_b]),
        b_means[valid_b],
        yerr=b_err,
        fmt="o",
        color="black",
        ms=5,
        capsize=2.5,
        elinewidth=1.2,
        zorder=4,
        label="Binned Photometry (±1σ)"
    )
    axes[0, 0].plot(
        days_to_hours(ph_grid),
        model_to_fit(ph_grid, rp_rs_fit, b_fit, dur_fit),
        color="crimson",
        lw=2.5,
        zorder=5,
        label=f"300-Ring Model (fit={fit_converged}, {show['legend_fit']})"
    )
    # Focused Y-axis zoom on the transit feature to prevent noisy outliers from squishing the curve
    transit_depth = rp_rs_fit ** 2
    y_min_target = 1.0 - max(0.003, 3.5 * transit_depth)
    y_max_target = 1.0 + max(0.002, 2.0 * transit_depth)
    if np.sum(valid_b) > 0:
        y_min = min(y_min_target, np.nanmin(b_means[valid_b] - b_err) - 0.0005)
        y_max = max(y_max_target, np.nanmax(b_means[valid_b] + b_err) + 0.0005)
    else:
        y_min, y_max = y_min_target, y_max_target
    axes[0, 0].set_ylim(y_min, y_max)
    axes[0, 0].set_xlabel("Time from Mid-Transit (hours)")
    axes[0, 0].set_ylabel("Relative Flux")
    axes[0, 0].set_title(f"TIC {tic_id}: Annular Limb-Darkened Transit Model (Sectors {sectors_used})")
    axes[0, 0].legend(loc="lower right")
    
    phase_0to1 = fold_phase_0to1(t, t0_ref, p_ref)
    sec_phase_diff = cyclic_orbital_distance(phase_0to1, sec_center_phi)
    sec_win = np.abs(sec_phase_diff) <= min(0.12, 3.0 * dur_fit / p_ref)
    ph_sec_hrs = days_to_hours(sec_phase_diff[sec_win] * p_ref)
    axes[0, 1].scatter(ph_sec_hrs, f[sec_win], s=3, color="silver", alpha=0.4)
    if len(ph_sec_hrs) > 20:
        s_bins = np.linspace(np.min(ph_sec_hrs), np.max(ph_sec_hrs), 25)
        s_means, s_edges, _ = stats.binned_statistic(ph_sec_hrs, f[sec_win], statistic="mean", bins=s_bins)
        s_centers = 0.5 * (s_edges[:-1] + s_edges[1:])
        axes[0, 1].plot(s_centers, s_means, color="royalblue", lw=2, label=f"Phase {sec_center_phi:.2f} Binned (SNR={sec_snr:.1f} sigma)")
    axes[0, 1].axhline(1.0, color="black", linestyle="--", alpha=0.6)
    axes[0, 1].set_xlabel(f"Time from Secondary Phase {sec_center_phi:.2f} (hours)")
    axes[0, 1].set_ylabel("Relative Flux")
    axes[0, 1].set_title(f"Secondary Eclipse Scan (Max Dip at Phase {sec_center_phi:.2f}: {sec_depth_ppm:.0f} ppm)")
    axes[0, 1].legend(loc="lower right")
    
    orbit_nums = compute_orbit_number(t, t0_ref, p_ref)
    in_tr_orbits = np.unique(orbit_nums[np.abs(phase) < (0.4 * dur_fit)])
    show_orbits = in_tr_orbits[:8]
    offset_step = max(0.003, 2.2 * (rp_rs_fit ** 2))
    for k, orb in enumerate(show_orbits):
        m_orb = (orbit_nums == orb) & (np.abs(phase) < (1.8 * dur_fit))
        if np.sum(m_orb) > 4:
            axes[1, 0].plot(days_to_hours(phase[m_orb]), f[m_orb] - k * offset_step, "o-", ms=2.5, lw=1, alpha=0.8, label=f"Epoch #{orb}")
    axes[1, 0].axvline(0.0, color="red", linestyle=":", alpha=0.6)
    axes[1, 0].set_xlabel("Time from Mid-Transit (hours)")
    axes[1, 0].set_ylabel("Flux + Vertical Offset")
    axes[1, 0].set_title(f"Individual Transit Consistency ({len(in_tr_orbits)} Total Transits)")
    
    axes[1, 1].axis("off")
    summary_text = (
        f"SCIENTIFIC VETTING DOSSIER: TIC {tic_id}\n"
        f"{'-'*48}\n"
        f"Disposition:       {disposition}\n"
        f"Vetting Score VPS: {show['vps']} / 100 (uncalibrated heuristic)\n"
        f"  Clean Gate:      Pleiades Clean Criterion < {PLEIADES_CLEAN_VPS_THRESHOLD:.1f}\n"
        f"                   AND b < 0.82 AND sec_snr <= sec_snr_threshold AND not is_sec_eb\n"
        f"                   AND not is_tess_eb AND not is_gaia_nss\n"
        f"                   AND 0.35 <= dur_ratio <= 1.38 AND primary_snr >= 5.5\n\n"
        f"ORBITAL & PHYSICAL PARAMETERS (300-Ring Fit):\n"
        f"  Refined Period:  {p_ref:.6f} days\n"
        f"  Mid-Transit T0:  {t0_ref:.5f} BTJD\n"
        f"  Transit Dur:     {days_to_hours(dur_fit):.2f} h (Kepler Bounds: {min_kepler_dur_hr:.2f}h - {max_kepler_dur_hr:.2f}h)\n"
        f"  Radius Ratio:    Rp/R* = {show['rp_rs']}\n"
        f"  Fit converged:   {fit_converged} ({depth_fields['fit_status']})\n"
        f"  Planet Radius:   Rp = {show['rp_dossier']}\n"
        f"  Impact Param:    b = {show['b']} (0=central, >0.82=grazing)\n"
        f"  Limb Darkening:  u1 = {u1_est:.2f}, u2 = {u2_est:.2f} (Teff={teff:.0f} K)\n\n"
        f"FALSE POSITIVE FALSIFICATION TESTS:\n"
        f"  Secondary Ecl:   {sec_depth_ppm:.0f} ppm ({sec_snr:.2f} sigma at Phase {sec_center_phi:.2f})\n"
        f"  Cp EB Decision:  {cp_eb_show} (stage disagreement: {sec_stage_disagreement})\n"
        f"  TESS EB Match:   {show['eb_match']}\n"
        f"  Gaia NSS Orbit:  {show['nss_match']}\n"
        f"  Odd/Even Diff:   {cand_row.get('odd_even_sigma', 'N/A')} sigma\n"
        f"  Centroid Shift:  {cand_row.get('centroid_shift_arcsec', 'N/A')} arcsec\n"
        f"  Gaia DR3 RUWE:   {show['ruwe']}\n"
        f"  Gaia Neighbors:  {show['neighbours_dossier']}\n"
        f"  NEB-Capable:     {show['neb']}"
    )
    axes[1, 1].text(0.03, 0.95, summary_text, transform=axes[1, 1].transAxes, fontsize=10.2,
                    verticalalignment="top", fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4f6f9", edgecolor="gray"))
    
    plt.tight_layout()
    os.makedirs(vet_dir, exist_ok=True)
    dossier_stem = signal_tag if signal_tag else f"TIC_{tic_id}"
    out_img = os.path.join(vet_dir, f"dossier_{dossier_stem}.png")
    plt.savefig(out_img, dpi=160)
    plt.close(fig)
    
    record = {
        "tic_id": tic_id,
        "operational_status": "SUCCESS",
        **depth_fields,
        "disposition": disposition,
        "vps_version": VPS_SCHEMA_VERSION,
        "vps_producer": VPS_PRODUCER_NAME,
        "vps_score": round(vps_score, 1),
        "fp_risk_percent": round(vps_score, 1),  # Legacy compatibility alias for heuristic VPS points, not a probability.
        "vps_unclipped_total": float(vps_unclipped_total),
        "vps_ledger_json": vps_ledger_json,
        "sec_eclipse_zone": ledger["secondary_metadata"]["zone"],
        "sec_snr_threshold": ledger["secondary_metadata"]["threshold"],
        "sec_penalty_applied": ledger["secondary_metadata"]["penalty_applied"],
        "vps_clean_criterion": ledger["clean_criterion"],
        "input_period_days": float(cand_row.get("period_days", float("nan"))),
        "input_t0_btjd": float(cand_row.get("t0_btjd", float("nan"))),
        "input_depth_ppm": float(cand_row.get("depth_ppm", float("nan"))),
        "input_duration_hours": float(cand_row.get("duration_hours", float("nan"))),
        "refined_period_days": round(p_ref, 6),
        "refined_t0_btjd": round(t0_ref, 5),
        "fitted_depth_ppm": round((rp_rs_fit ** 2) * 1e6, 1),
        "fitted_duration_hours": round(days_to_hours(dur_fit), 2),
        "fitted_rp_earth": round(true_rp_earth, 2),
        "impact_param_b": round(b_fit, 3),
        "dur_to_kepler_max": round(dur_ratio_kepler, 2),
        "stitched_primary_snr": round(stitched_primary_snr, 2),
        "secondary_snr_sigma": round(sec_snr, 2),
        "sec_eclipse_phase": round(sec_center_phi, 3),
        "sec_eb_decision_rule": SEC_EB_DECISION_RULE,
        "sec_cp_is_eb": is_sec_eb,
        "sec_cp_snr_sigma": round(float(cp_sec_snr), 2),
        "sec_cp_depth_ppm": round(float(cp_sec_depth_ppm), 1),
        "sec_cp_phase": round(float(cp_sec_phi), 3),
        "sec_cp_z_crit": round(float(cp_z_crit), 3),
        "sec_raw_snr_sigma": round(float(raw_sec_snr), 2),
        "sec_raw_phase": round(float(raw_sec_phi) if np.isfinite(raw_sec_phi) else 0.5, 3),
        "sec_raw_depth_ppm": round(float(raw_sec_depth_ppm), 1),
        "sec_raw_depth_ratio": round(float(raw_sec_depth_ppm) / depth_init_ppm, 4),
        "sec_raw_rule_is_eb": bool(raw_sec_is_eb),
        "sec_discovery_is_eb": discovery_sec_is_eb,
        "sec_discovery_decision_source": discovery_sec_source,
        "sec_stage_disagreement": sec_stage_disagreement,
        "secondary_not_evaluated_reason": sec_not_eval_reason or "",
        "is_known_tess_eb": gaia_contam.get("is_tess_eb", False),
        "gaia_nss_type": gaia_contam.get("gaia_nss_type"),
        "flux_contam_percent": round(gaia_contam["contamination_ratio"] * 100, 2),
        "neb_capable_neighbors": gaia_contam["neb_capable_stars"],
        "sectors_stitched": ",".join(str(s) for s in sectors_used),
        "error_message": ""
    }
    if not fit_converged:
        mark_record_fit_failed(record)
    if catalog_failures:
        mark_record_not_evaluated(record, catalog_failures, error_message)
    return record


FIT_STATUS_FAILED = "FAILED"
INCOMPLETE_FIT_FAILED = "INCOMPLETE_FIT_FAILED"
# Item 63.4: converged fit, every flag clean, but the Cp secondary scan could not test the orbit. Never set on a
# failed fit (fit_failed_disposition is unchanged): Antares Stage 3A would read any non-INCOMPLETE label there as REJECT.
REVIEW_SECONDARY_NOT_EVALUATED = "REVIEW_SECONDARY_NOT_EVALUATED"
# Columns computed from the transit fit; after a failed fit they would hold the initial guesses.
FIT_DERIVED_FIELDS = ("fitted_depth_ppm", "fitted_duration_hours", "fitted_rp_earth",
                      "impact_param_b", "dur_to_kepler_max")
# ARGON_DECISIONS item 41 (option A), owner approved 2026-11-13: a VizieR TESS EB or Gaia NSS match
# found by an answered query does not depend on the fit, so it stays the rejecting disposition after a
# failed fit, in the order of the converged branch. False would keep the match only in
# is_known_tess_eb / gaia_nss_type.
FIT_FAILED_KEEPS_CATALOG_FLAGS = True


def tess_eb_disposition(gaia_contam: dict) -> str:
    return f"CATALOG MATCH: TESS EB (possible false-positive flag; TIC {gaia_contam.get('tess_eb_tic')})"


def secondary_disposition(cp_sec_phi: float, cp_sec_snr: float) -> str:
    cp_zone = "circular" if abs(cp_sec_phi - 0.50) <= 0.04 else "eccentric"
    return f"SECONDARY-ECLIPSE FLAG: possible {cp_zone} EB (Phase {cp_sec_phi:.2f}, {cp_sec_snr:.1f} sigma)"


def nss_disposition(gaia_contam: dict) -> str:
    return f"GAIA NSS MATCH / DUAL-STAR SYSTEM FLAG ({gaia_contam.get('gaia_nss_type')})"


def fit_failed_disposition(gaia_contam: dict, is_sec_eb: bool, cp_sec_phi: float, cp_sec_snr: float,
                           keep_catalog_flags: bool = None) -> str:
    """Disposition after a failed transit fit (item 39.1, 39.2), in the order of the converged branch.

    The Cp secondary-eclipse flag stays the rejecting disposition. The duration flags, SUSPECT / GRAZING
    and the heuristic pass are built on the initial guesses and are never published.
    """
    if keep_catalog_flags is None:
        keep_catalog_flags = FIT_FAILED_KEEPS_CATALOG_FLAGS
    if keep_catalog_flags and gaia_contam.get("is_tess_eb"):
        return tess_eb_disposition(gaia_contam)
    if is_sec_eb:
        return secondary_disposition(cp_sec_phi, cp_sec_snr)
    if keep_catalog_flags and gaia_contam.get("is_gaia_nss"):
        return nss_disposition(gaia_contam)
    return INCOMPLETE_FIT_FAILED


def mark_record_fit_failed(record: dict) -> None:
    """Failed fit (item 39.1): no VPS score and no guess-based fit column; fit_status FAILED is kept."""
    record.update({
        "vps_version": "", "vps_score": None, "fp_risk_percent": None,
        "vps_unclipped_total": None, "vps_ledger_json": "", "vps_clean_criterion": "",
    })
    for key in FIT_DERIVED_FIELDS:
        record[key] = float("nan")


def mark_record_not_evaluated(record: dict, not_evaluated: list, error_message: str) -> None:
    """Turn a vetting record whose checks did not all run into an explicit ERROR record (C1f, SCI-14).

    No disposition and no VPS score are published, as for the CLI ERROR record. Fields whose check
    did not run are blanked; measured fields (ephemeris, secondary scan, fit diagnostics) are kept.
    """
    record["operational_status"] = "ERROR"
    record["disposition"] = None
    record["error_message"] = error_message
    record.update({
        "vps_version": "", "vps_score": float("nan"), "fp_risk_percent": float("nan"),
        "vps_unclipped_total": float("nan"), "vps_ledger_json": "", "vps_clean_criterion": "",
    })
    ne = not_evaluated_checks(not_evaluated)
    if ne["tess_eb"]:
        record["is_known_tess_eb"] = None
    if ne["gaia_nss"]:
        record["gaia_nss_type"] = None
    if ne["neighbours"]:
        record["flux_contam_percent"] = float("nan")
        record["neb_capable_neighbors"] = float("nan")


NOT_EVALUATED = "NOT_EVALUATED"


def not_evaluated_checks(not_evaluated: list) -> dict:
    """Which Pleiades checks did not run, from the NOT_EVALUATED list (a failed TIC query skips all three)."""
    names = {item.split(":", 1)[0] for item in not_evaluated}
    tic = "TIC_QUERY" in names
    return {
        "any": bool(names),
        "tess_eb": tic or "TESS_EB_QUERY" in names,
        "gaia_nss": tic or "GAIA_NSS_QUERY" in names,
        "neighbours": tic or "GAIA_NEIGHBOUR_QUERY" in names,
        "fit": "TRANSIT_FIT" in names,
    }


def display_fields(gaia_contam: dict, ne: dict, vps_score, rp_rs_fit, true_rp_earth, b_fit) -> dict:
    """Console and dossier text of the score, catalog and fit fields (S3.9 round 2).

    A check that ran shows its value exactly as before; a check that did not run, and the VPS score of
    a record with any not-evaluated check, show NOT_EVALUATED. Fit fields of a failed fit name the guess.
    """
    show = {"vps": NOT_EVALUATED if ne["any"] else f"{vps_score:.1f}"}
    if ne["tess_eb"]:
        show["eb_match"] = NOT_EVALUATED
    elif gaia_contam.get("is_tess_eb"):
        show["eb_match"] = f"TIC {gaia_contam.get('tess_eb_tic')} (P={gaia_contam.get('tess_eb_period', 'N/A')}d)"
    else:
        show["eb_match"] = "None"
    if ne["gaia_nss"]:
        show["nss_match"] = NOT_EVALUATED
    elif gaia_contam.get("is_gaia_nss"):
        show["nss_match"] = f"{gaia_contam.get('gaia_nss_type')} (P={gaia_contam.get('gaia_nss_period', 'N/A')}d)"
    else:
        show["nss_match"] = "None"
    if ne["neighbours"]:
        for key in ("ruwe", "neighbours_console", "neighbours_dossier", "neb"):
            show[key] = NOT_EVALUATED
    else:
        show["ruwe"] = f"{gaia_contam['ruwe']:.3f}" if np.isfinite(gaia_contam["ruwe"]) else "N/A"
        show["neighbours_console"] = (f"{gaia_contam['n_neighbors']} stars | "
                                      f"Contamination = {gaia_contam['contamination_ratio']*100:.2f}%")
        show["neighbours_dossier"] = (f"{gaia_contam['n_neighbors']} within 120\" "
                                      f"(Contam: {gaia_contam['contamination_ratio']*100:.2f}%)")
        show["neb"] = f"{gaia_contam['neb_capable_stars']} nearby stars"
    if ne["fit"]:
        show["rp_rs"] = f"{NOT_EVALUATED} (initial guess {rp_rs_fit:.4f})"
        show["rp_console"] = f"{NOT_EVALUATED} (initial guess {true_rp_earth:.2f} R_Earth)"
        show["rp_dossier"] = show["rp_console"]
        show["b"] = f"{NOT_EVALUATED} (initial guess {b_fit:.3f})"
        show["legend_fit"] = f"initial guess b={b_fit:.2f}, Rp={true_rp_earth:.2f} R_E, {NOT_EVALUATED}"
    else:
        show["rp_rs"] = f"{rp_rs_fit:.4f}"
        show["rp_console"] = f"{true_rp_earth:.2f} R_Earth"
        show["rp_dossier"] = f"{true_rp_earth:.2f} R_Earth"
        show["b"] = f"{b_fit:.3f}"
        show["legend_fit"] = f"b={b_fit:.2f}, Rp={true_rp_earth:.2f} R_E"
    return show


# S2.5 (IMPROVE-QUICK 002): every scientific_dossier_summary.csv row and the empty file share one header,
# in the column order of the record that deep_vet_target returns.
DEPTH_RECORD_FIELDS = (*fit_depth_fields(1.0, 1.0, 1.0, True), "stellar_parameter_provenance")
PLEIADES_SUMMARY_COLS = (
    "tic_id", "operational_status", *DEPTH_RECORD_FIELDS, "disposition",
    "vps_version", "vps_producer", "vps_score", "fp_risk_percent",
    "vps_unclipped_total", "vps_ledger_json", "sec_eclipse_zone",
    "sec_snr_threshold", "sec_penalty_applied", "vps_clean_criterion",
    "input_period_days", "input_t0_btjd", "input_depth_ppm", "input_duration_hours",
    "refined_period_days", "refined_t0_btjd", "fitted_depth_ppm",
    "fitted_duration_hours", "fitted_rp_earth", "impact_param_b",
    "dur_to_kepler_max", "stitched_primary_snr", "secondary_snr_sigma",
    "sec_eclipse_phase", *SEC_DIAGNOSTIC_FIELDS, "secondary_not_evaluated_reason",  # item 63.4; "" on a CLI failure row
    "is_known_tess_eb", "gaia_nss_type",
    "flux_contam_percent", "neb_capable_neighbors", "sectors_stitched",
    "error_message",
)


def cli_failure_record(row, tic_val: str, operational_status: str, error_message: str) -> dict:
    """NO_LIGHTCURVE or ERROR summary row of the CLI: every summary column, nothing evaluated.

    Values are those the CLI wrote before S2.5. The depth-contract columns are blank, as pandas already
    wrote them for such a row in a batch that also held a SUCCESS row; no fit value is filled in.
    """
    record = dict.fromkeys(PLEIADES_SUMMARY_COLS)
    record.update({
        "tic_id": tic_val,
        "operational_status": operational_status,
        "disposition": None,
        "vps_version": "",
        "vps_producer": VPS_PRODUCER_NAME,
        "vps_score": float("nan"),
        "fp_risk_percent": float("nan"),
        "vps_unclipped_total": float("nan"),
        "vps_ledger_json": "",
        "sec_eclipse_zone": "",
        "sec_snr_threshold": float("nan"),
        "sec_penalty_applied": None,
        "vps_clean_criterion": "",
        "secondary_not_evaluated_reason": "",
        "input_period_days": float(row.get("period_days", float("nan"))),
        "input_t0_btjd": float(row.get("t0_btjd", float("nan"))),
        "input_depth_ppm": float(row.get("depth_ppm", float("nan"))),
        "input_duration_hours": float(row.get("duration_hours", float("nan"))),
        "refined_period_days": float("nan"),
        "refined_t0_btjd": float("nan"),
        "fitted_depth_ppm": float("nan"),
        "fitted_duration_hours": float("nan"),
        "fitted_rp_earth": float("nan"),
        "impact_param_b": float("nan"),
        "dur_to_kepler_max": float("nan"),
        "stitched_primary_snr": float("nan"),
        "secondary_snr_sigma": float("nan"),
        "sec_eclipse_phase": float("nan"),
        "is_known_tess_eb": None,
        "gaia_nss_type": None,
        "flux_contam_percent": float("nan"),
        "neb_capable_neighbors": float("nan"),
        "sectors_stitched": "",
        "error_message": error_message,
    })
    return record


if __name__ == "__main__":
    import argparse
    import run_identity as ri
    from vps_contract import VPS_PRODUCER_NAME
    # the CLI block must run in an isolated namespace (test_merge_shards C1)
    import pleiades as _pleiades_mod
    from candidate_membership import filter_valid_candidates
    from pleiades import PLEIADES_SUMMARY_COLS, cli_failure_record, pleiades_signal_tag, sync_pleiades_mast_products
    parser = argparse.ArgumentParser(description=f"Pleiades Tier-2 Deep Vetting {PIPELINE_VERSION}")
    parser.add_argument("--input-csv", type=str, default=INPUT_CSV, help="Input candidates CSV report")
    parser.add_argument("--output-dir", type=str, default=VET_DIR, help="Output directory for vetting dossiers")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted Pleiades run only when identity matches")
    parser.add_argument("--allow-uncalibrated-legacy", action="store_true", help="Explicitly opt into deprecated uncalibrated legacy Tier-2 execution (CD-V93-04)")
    args = parser.parse_args()
    if not args.allow_uncalibrated_legacy and os.environ.get("ALDEBARAN_ALLOW_UNCALIBRATED_LEGACY") != "1":
        sys.stderr.write(
            "[DEPRECATED / UNCALIBRATED LEGACY — CD-V93-04] pleiades.py is excluded from v0.9.3 scientific workflows "
            "(unrouted in m_harness; uncalibrated VPS & fit uncertainties). Use Tier 1 + tools/generate_dossier.py, "
            "or pass --allow-uncalibrated-legacy (or ALDEBARAN_ALLOW_UNCALIBRATED_LEGACY=1) for historical reproduction.\n"
        )
        sys.exit(2)
    sys.stderr.write("[WARNING — DEPRECATED / UNCALIBRATED LEGACY — CD-V93-04] Running legacy pleiades.py for historical reproduction only; no v0.9.3 scientific guarantees apply.\n")

    input_csv = args.input_csv
    vet_dir = args.output_dir

    if not os.path.exists(input_csv):
        print(f"File '{input_csv}' not found. Run aldebaran.py first.")
        sys.exit(1)
    else:
        os.makedirs(vet_dir, exist_ok=True)
        here_dir = os.path.dirname(os.path.abspath(ri.__file__))
        has_prior_outputs = any(
            fn.startswith("pleiades_record_TIC_") or fn == "scientific_dossier_summary.csv"
            for fn in os.listdir(vet_dir)
        )
        bound_run = ri.BoundRun.open_or_resume(
            os.path.join(vet_dir, "run_identity_pleiades.json"),
            run_id="pleiades_cli",
            runner="pleiades",
            code_files=ri.discover_local_code_dependencies(here_dir, ("pleiades.py",)),
            config={"pipeline_version": PIPELINE_VERSION},
            input_paths=[input_csv],
            repo_dir=here_dir,
            resume=bool(args.resume),
            require_existing=bool(args.resume or has_prior_outputs),
            resume_reason="pleiades_resume" if args.resume else "fresh_start",
        )
        sync_pleiades_mast_products(bound_run, vet_dir)
        df_cands = pd.read_csv(input_csv, dtype={"tic_id": str})
        print(f"Loaded {len(df_cands)} candidates from '{input_csv}' for Pleiades Tier-2 Deep Vetting {PIPELINE_VERSION}.")
        df_cands, df_skipped_non_cand = filter_valid_candidates(df_cands)
        if len(df_skipped_non_cand) > 0:
            skipped_tics = [
                str(r.get("tic_id", "")).split(".")[0].strip()
                for _, r in df_skipped_non_cand.iterrows()
            ]
            print(
                f"[!] Filtered out {len(df_skipped_non_cand)} REVIEW/non-candidate row(s) before Pleiades vetting: "
                f"{', '.join(skipped_tics)}"
            )
        vet_results = []
        _pleiades_mod._ACTIVE_BOUND_RUN = bound_run
        tic_norm_series = df_cands["tic_id"].apply(
            lambda v: str(v).split(".")[0].strip() if pd.notna(v) else ""
        ) if "tic_id" in df_cands.columns else pd.Series(dtype=str)
        tic_counts = tic_norm_series.value_counts().to_dict()
        seen_tags: set[str] = set()
        try:
            for row_idx, row in df_cands.iterrows():
                tic_val = str(row["tic_id"]).split(".")[0].strip() if pd.notna(row.get("tic_id")) else ""
                is_multi = tic_counts.get(tic_val, 0) > 1
                sig_tag = pleiades_signal_tag(
                    tic_val,
                    period_days=row.get("period_days"),
                    t0_btjd=row.get("t0_btjd"),
                    multi_signal=is_multi,
                )
                if sig_tag in seen_tags:
                    sig_tag = f"{sig_tag}_r{row_idx}"
                seen_tags.add(sig_tag)
                item_path = os.path.join(vet_dir, f"pleiades_record_{sig_tag}.json")
                if args.resume and tic_val and os.path.exists(item_path):
                    saved_item = bound_run.load_verified_item_record(
                        item_path,
                        required_keys=("run_id", "identity", "tic_id", "record", "has_dossier"),
                    )
                    rec_obj = saved_item.get("record")
                    has_dossier = saved_item.get("has_dossier")
                    if (
                        str(saved_item.get("tic_id")) != tic_val
                        or not isinstance(rec_obj, dict)
                        or not isinstance(has_dossier, bool)
                        or rec_obj.get("operational_status") not in ("SUCCESS", "NO_LIGHTCURVE", "ERROR")
                        or any(col not in rec_obj for col in PLEIADES_SUMMARY_COLS)
                    ):
                        raise ri.RunIdentityError(
                            f"PARTIAL_OR_CORRUPT_RECORD: Pleiades record '{item_path}' is incomplete"
                        )
                    if rec_obj.get("operational_status") == "SUCCESS":
                        if not has_dossier:
                            raise ri.RunIdentityError(
                                f"PARTIAL_OR_CORRUPT_RECORD: Pleiades SUCCESS record '{item_path}' is missing dossier metadata"
                            )
                        dossier_path = saved_item.get("dossier_path")
                        dossier_sha = saved_item.get("dossier_sha256")
                        if (
                            not isinstance(dossier_path, str)
                            or not dossier_path.strip()
                            or not isinstance(dossier_sha, str)
                            or not dossier_sha.strip()
                            or not os.path.isfile(dossier_path)
                            or ri.sha256_file(dossier_path) != dossier_sha
                        ):
                            raise ri.RunIdentityError(
                                f"PARTIAL_OR_CORRUPT_RECORD: Pleiades dossier missing or SHA256 mismatch for '{item_path}'"
                            )
                    vet_results.append(rec_obj)
                    continue
                res = None
                try:
                    if is_multi:
                        res = deep_vet_target(row.to_dict(), vet_dir=vet_dir, signal_tag=sig_tag)
                    else:
                        res = deep_vet_target(row.to_dict(), vet_dir=vet_dir)
                    if res is not None:
                        vet_results.append(res)
                    else:
                        vet_results.append(cli_failure_record(row, tic_val, "NO_LIGHTCURVE", "No light curve found"))
                except Exception as e:
                    print(f"[!] Error vetting TIC {tic_val}: {e}")
                    vet_results.append(cli_failure_record(row, tic_val, "ERROR", str(e)))
                if tic_val:
                    item_payload = {"tic_id": tic_val, "signal_tag": sig_tag, "record": vet_results[-1], "has_dossier": False}
                    if vet_results[-1].get("operational_status") == "SUCCESS":
                        dossier_path = os.path.abspath(os.path.join(vet_dir, f"dossier_{sig_tag}.png"))
                        if os.path.isfile(dossier_path):
                            item_payload["has_dossier"] = True
                            item_payload["dossier_path"] = dossier_path
                            item_payload["dossier_sha256"] = ri.sha256_file(dossier_path)
                    bound_run.save_item_record(item_path, item_payload)
        except KeyboardInterrupt:
            bound_run.record_interruption("KeyboardInterrupt", completed_count=len(vet_results))
            raise
        finally:
            _pleiades_mod._ACTIVE_BOUND_RUN = None
        sync_pleiades_mast_products(bound_run, vet_dir)
        out_csv = os.path.join(vet_dir, "scientific_dossier_summary.csv")
        if vet_results:
            ri.atomic_write_csv(out_csv, pd.DataFrame(vet_results), index=False)
            print(f"\nPleiades deep vetting complete! Dossiers saved to '{vet_dir}'.")
        else:
            ri.atomic_write_csv(out_csv, pd.DataFrame(columns=list(PLEIADES_SUMMARY_COLS)), index=False)
            print(f"\nPleiades deep vetting complete (0 survivors). Empty summary saved to '{out_csv}'.")
        bound_run.record_completion("COMPLETE", extra={"n_results": len(vet_results)})