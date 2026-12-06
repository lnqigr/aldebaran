"""Non-promoting L2-logistic ranker for REVIEW_* items (V93-P2c, preregistered in
agent_exchange/v93_p2/p2c/PREREGISTRATION_P2C_RANKER.md).

STATUS (P2c-1b): the v1 model (review_ranker_v93.json) is REJECTED_P1_INVERTED_WEIGHTS and is not used by the dossier or
any production path; Ranker v2 comes after P2c-2 under a new preregistration. The module stays for that work.

Boundary: the ranker only orders REVIEW_* items for the human dossier queue. Nothing here reads or writes a host
status, and score_item / rank_review_items raise on any status that is not REVIEW_*. A CANDIDATE is never scored,
and no score can promote an item.

Scoring needs only numpy and the frozen JSON model. Fitting (fit_nested_cv, fit_final) needs scikit-learn.
"""
import hashlib
import json
import math

import numpy as np

CROWDSAP_PIXEL_MIN = 0.98          # M1 pixel features are dropped below this (inject_tpf has no out-of-aperture wings)
C_GRID = tuple(float(c) for c in np.logspace(-3, 1, 9))
FEATURES_NONPIXEL = ("sde", "log1p_n_transits", "n_sectors", "loto_snr", "max_ses_to_mes", "sec_snr",
                     "uniqueness_margin", "v_shape_ratio", "sweet_p_snr", "sweet_p2_snr", "centroid_shift_arcsec",
                     "cvh_snr_core", "cvh_snr_halo", "gaia_ipd_frac_multi_peak", "gaia_nbr_flux_ratio_21",
                     "gaia_n_flags")
FEATURES_PIXEL = ("gauss_fit_r2", "gauss_sigma", "log1p_gauss_offset_arcsec", "z_off_peak", "z_diff_peak",
                  "dipole_ratio_min", "off_peak_is_border")
FEATURES = FEATURES_NONPIXEL + FEATURES_PIXEL
GAUSS_OFFSET_CLIP_ARCSEC = 60.0


def _num(x):
    """Finite float or NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _metrics(trace, gate):
    for g in trace.get("gates", []):
        if g.get("gate") == gate:
            return g.get("metrics") or {}
    return {}


def _n_sectors(trace, is_multi_sector):
    reason = str(_metrics(trace, "ARCHIVAL").get("reason", ""))
    if reason.startswith("Confirmed_in_Sectors_"):
        listed = [s for s in reason[len("Confirmed_in_Sectors_"):].split(",") if s.strip().isdigit()]
        return float(len(listed) + 1)          # the listed sectors exclude the discovery sector
    if reason.startswith("Single-Sector_Only"):
        return 1.0
    return 1.0 if is_multi_sector is False else math.nan


def extract_features(trace, is_multi_sector=None):
    """Feature dict (every name in FEATURES, NaN when absent) from one per-rank all-gate trace entry."""
    sde_gate = _metrics(trace, "SDE")
    dic = (_metrics(trace, "DIFF_IMAGE_CENTROID").get("difference_centroid") or {})
    vr = _metrics(trace, "VR_TPF_DECIDE")
    gaia = ((_metrics(trace, "GAIA_SOFT_DIAGNOSTIC").get("diagnostics") or {}))
    gaia_d = gaia.get("diagnostics") or {}
    ses, ms, sw = _metrics(trace, "LOTO_DOMINANCE"), _metrics(trace, "MODEL_SHIFT"), _metrics(trace, "SWEET_P2")
    cvh = _metrics(trace, "CORE_VS_HALO")
    off = _num(dic.get("gauss_offset_arcsec"))
    n_tr = _num(_metrics(trace, "MULTIPLICITY").get("n_transits"))
    flags = gaia.get("flags")
    out = {
        "sde": _num(sde_gate.get("sde", trace.get("sde"))),
        "log1p_n_transits": math.log1p(n_tr) if math.isfinite(n_tr) and n_tr >= 0 else math.nan,
        "n_sectors": _n_sectors(trace, is_multi_sector),
        "loto_snr": _num(ses.get("loto_snr")), "max_ses_to_mes": _num(ses.get("max_ses_to_mes")),
        "sec_snr": _num(ms.get("sec_snr")), "uniqueness_margin": _num(ms.get("uniqueness_margin")),
        "v_shape_ratio": _num(_metrics(trace, "V_SHAPE").get("v_shape_ratio")),
        "sweet_p_snr": _num(sw.get("sweet_p_snr")), "sweet_p2_snr": _num(sw.get("sweet_p2_snr")),
        "centroid_shift_arcsec": _num(_metrics(trace, "CENTROID").get("shift_arcsec")),
        "cvh_snr_core": _num(cvh.get("SNR_core")), "cvh_snr_halo": _num(cvh.get("SNR_halo")),
        "gaia_ipd_frac_multi_peak": _num(gaia_d.get("ipd_frac_multi_peak")),
        "gaia_nbr_flux_ratio_21": _num(gaia_d.get("neighbour_flux_ratio_21arcsec")),
        "gaia_n_flags": float(len(flags)) if isinstance(flags, (list, tuple)) else math.nan,
        "gauss_fit_r2": _num(dic.get("gauss_fit_r2")), "gauss_sigma": _num(dic.get("gauss_sigma")),
        "log1p_gauss_offset_arcsec": (math.log1p(min(max(off, 0.0), GAUSS_OFFSET_CLIP_ARCSEC))
                                      if math.isfinite(off) else math.nan),
        "z_off_peak": _num(vr.get("z_off_peak")), "z_diff_peak": _num(vr.get("z_diff_peak")),
        "dipole_ratio_min": _num(vr.get("dipole_ratio_min")),
        "off_peak_is_border": (math.nan if vr.get("off_peak_is_border") is None else float(bool(vr["off_peak_is_border"]))),
    }
    return out


def mask_pixel_features(features, crowdsap, injected):
    """Drop (set to NaN) the pixel group for an injected (M1) item with CROWDSAP < 0.98; other items are untouched."""
    f = dict(features)
    c = _num(crowdsap)
    if injected and not (math.isfinite(c) and c >= CROWDSAP_PIXEL_MIN):
        for k in FEATURES_PIXEL:
            f[k] = math.nan
    return f


def to_row(features, names=FEATURES):
    return [features.get(k, math.nan) for k in names]


# ------------------------------------------------------------------------------------------------ scoring
def _require_review(status):
    if not str(status).startswith("REVIEW_"):
        raise ValueError(f"REVIEW_RANKER_NON_REVIEW_STATUS: {status!r}; the ranker scores REVIEW_* items only "
                         f"and never touches a CANDIDATE")


def _logit_score(model, features):
    names = model["features"]
    x = np.array([features.get(k, math.nan) for k in names], float)
    med, mean, scale, coef = (np.array(model[k], float) for k in ("median", "mean", "scale", "coef"))
    x = np.where(np.isfinite(x), x, med)
    z = float(model["intercept"] + np.sum(coef * (x - mean) / scale))
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def score_item(status, features, model):
    """Score in [0, 1] for one REVIEW_* item. Raises on any other status. The returned float is the only output."""
    _require_review(status)
    return _logit_score(model, features)


def rank_review_items(items, model):
    """items: list of (item_id, status, features). Returns item ids best first, ties by input order. The status is
    read only to refuse a non-REVIEW item; it is never changed or returned."""
    scored = []
    for i, (item_id, status, features) in enumerate(items):
        _require_review(status)
        scored.append((-_logit_score(model, features), i, item_id))
    return [x[2] for x in sorted(scored)]


# ------------------------------------------------------------------------------------------------ fitting
def _pipeline(C):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("sc", StandardScaler()),
                     ("lr", LogisticRegression(C=float(C), solver="lbfgs", class_weight="balanced",   # default penalty is L2
                                               max_iter=2000))])


def assert_group_disjoint(groups, train_idx, val_idx):
    """No TIC group may appear in both the training and the validation part of a fold."""
    both = set(np.asarray(groups)[train_idx]) & set(np.asarray(groups)[val_idx])
    if both:
        raise AssertionError(f"TIC_GROUP_LEAKAGE: {sorted(both)[:5]} in both train and validation")


def select_C(X, y, groups, seed, n_splits=3, grid=C_GRID):
    """C by inner grouped CV, metric mean negative log-loss, ties to the smaller C."""
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, groups))
    best, best_loss = None, math.inf
    for C in sorted(grid):
        losses = []
        for tr, va in folds:
            assert_group_disjoint(groups, tr, va)
            if len(set(y[tr])) < 2:
                continue
            p = _pipeline(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
            losses.append(log_loss(y[va], p, labels=[0, 1]))
        loss = float(np.mean(losses)) if losses else math.inf
        if loss < best_loss - 1e-12:
            best, best_loss = C, loss
    return best if best is not None else sorted(grid)[0]


def oof_predictions(X, y, groups, seed, n_splits=5, grid=C_GRID):
    """One repeat of the outer grouped CV: out-of-fold scores and the C picked in each outer fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    oof = np.full(len(y), math.nan)
    chosen = []
    for k, (tr, va) in enumerate(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y, groups)):
        assert_group_disjoint(groups, tr, va)
        C = select_C(X[tr], y[tr], groups[tr], seed=seed * 100 + k, grid=grid)
        oof[va] = _pipeline(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        chosen.append(C)
    return oof, chosen


def fit_final(X, y, groups, names=FEATURES, seed=0, grid=C_GRID):
    """Frozen model: C by inner 5-fold grouped CV on all items, one fit. Returns a JSON-ready dict with its SHA256."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    C = select_C(X, y, groups, seed=seed, n_splits=5, grid=grid)
    pipe = _pipeline(C).fit(X, y)
    imp, sc, lr = pipe.named_steps["imp"], pipe.named_steps["sc"], pipe.named_steps["lr"]
    model = dict(schema="review_ranker_v93", features=list(names), C=float(C), penalty="l2", class_weight="balanced",
                 median=[float(v) for v in imp.statistics_], mean=[float(v) for v in sc.mean_],
                 scale=[float(v) for v in sc.scale_], coef=[float(v) for v in lr.coef_[0]],
                 intercept=float(lr.intercept_[0]), n_items=int(len(y)), n_positive=int(y.sum()))
    model["sha256"] = model_sha256(model)
    return model


MODEL_CORE_KEYS = ("schema", "features", "C", "penalty", "class_weight", "median", "mean", "scale", "coef",
                   "intercept", "n_items", "n_positive")


def model_sha256(model):
    """SHA256 of the scoring fields only; provenance fields added to the saved JSON (preregistration hash, item table
    hash) sit outside it, so adding them cannot change or break the model identity."""
    body = {k: model[k] for k in MODEL_CORE_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Retired models, by canonical SHA256 (P2c-1b, review P2C1-R1-P1-1). The files stay as historical evidence; scoring code
# refuses them. Reason: frozen weights invert astrophysics (gauss_fit_r2 -0.79, sweet_p_snr +0.50) because of
# simulator domain shift, collider bias from conditioning on REVIEW, and EPV below 1 (22 negatives, 23 features).
REJECTED_MODELS = {
    "64eccd9b6f46d042a7ab71b2b5dfddacedefa8b6133b6aa6011c9ca094b05a4c": "REJECTED_P1_INVERTED_WEIGHTS",
}


def load_model(path, allow_rejected=False):
    """Load and hash-check a frozen model. A retired model raises unless allow_rejected=True (historical reading only)."""
    with open(path, encoding="utf-8") as fh:
        model = json.load(fh)
    if model.get("sha256") != model_sha256(model):
        raise ValueError("REVIEW_RANKER_MODEL_HASH_MISMATCH")
    if model["sha256"] in REJECTED_MODELS and not allow_rejected:
        raise ValueError(f"REVIEW_RANKER_MODEL_REJECTED: {REJECTED_MODELS[model['sha256']]}")
    return model
