# wnbaanalytics/model.py
import sys
import pickle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrices, dmatrix

from .config import TARGET, BASE_FEATS, LATE_FEATS

# ================= helpers =================

def _rhs(formula: str) -> str:
    """Return RHS part of a patsy formula 'y ~ x1 + x2' -> 'x1 + x2'."""
    return formula.split("~", 1)[1].strip()

# Known numeric RHS features used by your formulas.
# Keep this in sync with BASE_FEATS/LATE_FEATS if you add/remove terms.
NUMERIC_RHS = [
    "home", "minutes", "pra_avg_5", "rest_days", "b2b",
    "opp_pra_allowed_avg5", "min_avg_5", "late_luteal_any",
]

def _coerce_numeric_rhs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Force RHS terms to numeric; create missing columns as 0.0.
    Prevents Patsy from treating single-row inputs as categoricals and
    trying to build contrast matrices (which can cause negative dims).
    """
    out = df.copy()
    for c in NUMERIC_RHS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
        else:
            out[c] = 0.0
    # Best-effort: convert any remaining object columns to numeric if possible.
    for c in out.columns:
        if out[c].dtype == "object":
            try:
                out[c] = pd.to_numeric(out[c], errors="ignore")
            except Exception:
                pass
    return out

# ================= api =================

def build_formula(use_late: bool, cols: set) -> str:
    feats = BASE_FEATS.copy()
    if use_late and "late_luteal_any" in cols:
        feats += LATE_FEATS
    return f"{TARGET} ~ " + " + ".join(feats)


def fit_mixed(train_df: pd.DataFrame, formula: str, group_col: str = "athlete_id"):
    """
    Primary: MixedLM with multiple optimizers.
    Fallback A: GLM Poisson with log link (non-negative mean by construction).
    Fallback B: player fixed-effects OLS (dummies) if GLM also misbehaves.

    Returns (result_like, xcols) where result_like exposes .fe_params.
    Meta is not returned here; it's added by the caller (cli/gui) if needed.
    """
    if group_col not in train_df.columns:
        print(f"Missing grouping column '{group_col}'", file=sys.stderr)
        sys.exit(1)

    # Build y, X with patsy (consistently handles intercept/encoding)
    y, X = dmatrices(formula, train_df, return_type="dataframe")

    # -------- Try MixedLM --------
    groups = train_df[group_col].astype("category")
    def _try_mixed(method: str, reml: bool, maxiter: int):
        model = sm.MixedLM(endog=y, exog=X, groups=groups)
        return model.fit(method=method, reml=reml, maxiter=maxiter, disp=False)

    try:
        res = _try_mixed(method="lbfgs", reml=True, maxiter=200)
        if getattr(res, "converged", True):
            return res, X.columns.tolist()
    except Exception:
        pass

    for method, reml in (("bfgs", True), ("lbfgs", False), ("cg", True), ("powell", False)):
        try:
            res = _try_mixed(method=method, reml=reml, maxiter=500)
            if getattr(res, "converged", True):
                return res, X.columns.tolist()
        except Exception:
            continue

    # -------- Fallback A: GLM Poisson (log link) --------
    # PRA is non-negative; Poisson with log link ensures non-negative predictions.
    try:
        # Guard: y must be >= 0 for Poisson; coerce if any tiny negatives slipped in
        y_pos = y.clip(lower=0)
        glm = sm.GLM(y_pos, X, family=sm.families.Poisson())
        glm_res = glm.fit()
        # Wrap with adapter exposing fe_params
        class _GLMWrap:
            fe_params = glm_res.params
            params = glm_res.params
            bse = glm_res.bse
            fittedvalues = glm_res.fittedvalues
            aic = getattr(glm_res, "aic", None)
            summary = glm_res.summary
            # tag so predict can apply inverse link
            link = "log"
            family = "poisson"
        return _GLMWrap(), X.columns.tolist()
    except Exception:
        pass

    # -------- Fallback B: player fixed-effects OLS with dummies (drop_first) --------
    X_fe = X.join(pd.get_dummies(groups, prefix="ath", drop_first=True))
    ols = sm.OLS(y, X_fe).fit()

    class _FEWrap:
        fe_params = ols.params
        params = ols.params
        bse = ols.bse
        fittedvalues = ols.fittedvalues
        rsquared = getattr(ols, "rsquared", None)
        summary = ols.summary
        link = None
        family = None

    return _FEWrap(), X_fe.columns.tolist()


def predict_fixed(payload: dict, df: pd.DataFrame) -> np.ndarray:
    """
    Build RHS design for df and multiply by fixed-effect betas saved in payload.
    If payload indicates a GLM log-link, apply exp() to the linear predictor
    so outputs are non-negative by construction.
    """
    rhs_formula = payload.get("fixed_formula") or payload.get("formula")
    df_num = _coerce_numeric_rhs(df)

    # Design for RHS only
    X = dmatrix(_rhs(rhs_formula), df_num, return_type="dataframe")

    # Align columns exactly to training design
    X = X.reindex(columns=payload["xcols"], fill_value=0.0)
    beta = payload["fe_params"].reindex(X.columns).fillna(0.0)

    eta = np.asarray(X @ beta.values)

    # Inverse link if needed (GLM log-link)
    meta = payload.get("meta", {}) or {}
    link = meta.get("link") or getattr(payload, "link", None)  # try both places
    if link == "log":
        mu = np.exp(eta)
        return mu

    # Otherwise, plain linear predictor (floor at 0 as a last-resort guard)
    return np.clip(eta, 0.0, None)


def save_model(path: str, res, formula: str, xcols, meta: dict):
    # attach link/family hints if available on result wrapper
    if getattr(res, "link", None):
        meta = dict(meta or {})
        meta.setdefault("link", getattr(res, "link"))
        if getattr(res, "family", None):
            meta.setdefault("family", getattr(res, "family"))

    with open(path, "wb") as f:
        pickle.dump(
            {
                "fe_params": res.fe_params,   # fixed-effects coefficients
                "formula": formula,           # full formula; we slice RHS for prediction
                "xcols": list(xcols),         # training design columns (order matters)
                "meta": meta,
            },
            f,
        )


def load_model(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
