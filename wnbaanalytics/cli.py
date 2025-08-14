#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import warnings
import pandas as pd
import numpy as np

from .config import TARGET
from .data_io import read_table, normalize_cols, attach_names
from .features import ensure_minutes
from .model import (
    build_formula, fit_mixed, predict_fixed, save_model, load_model
)

# ---------- paths resolved relative to this file ----------
HERE = Path(__file__).resolve().parent
def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (HERE / p)
# ----------------------------------------------------------

# ---------- helpers: filtering, correlation, scaling ----------

NUM_COLS_DEFAULT = ["minutes","pra_avg_5","rest_days","opp_pra_allowed_avg5","min_avg_5"]

def filter_small_groups(df: pd.DataFrame, group_col: str = "athlete_id", min_obs: int = 3) -> pd.DataFrame:
    counts = df[group_col].value_counts()
    keep_ids = counts[counts >= min_obs].index
    dropped = int((counts < min_obs).sum())
    if dropped:
        print(f"Filtered out {dropped} athletes with <{min_obs} observations.")
    return df[df[group_col].isin(keep_ids)].copy()

def drop_high_corr(df: pd.DataFrame, candidates: list[str], threshold: float = 0.97) -> list[str]:
    """Return a list of columns to DROP to reduce collinearity among `candidates`."""
    cols = [c for c in candidates if c in df.columns]
    if len(cols) < 2:
        return []
    corr = df[cols].corr().abs()
    to_drop: set[str] = set()
    # Simple greedy: if corr>thr, drop the second column in the pair
    for i, ci in enumerate(cols):
        if ci in to_drop: 
            continue
        for cj in cols[i+1:]:
            if cj in to_drop:
                continue
            if corr.loc[ci, cj] > threshold:
                # prefer to keep minutes/pra_avg_5 if possible; drop the "less critical"
                if cj in ("min_avg_5",):
                    to_drop.add(cj)
                elif ci in ("minutes","pra_avg_5"):
                    to_drop.add(cj)
                else:
                    to_drop.add(cj)
    return list(to_drop)

def fit_scaler(df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    scaler = {}
    for c in cols:
        if c in df.columns:
            m = float(df[c].mean())
            s = float(df[c].std(ddof=0))
            if not np.isfinite(s) or s == 0.0:
                s = 1.0
            scaler[c] = (m, s)
    return scaler

def apply_scaler(df: pd.DataFrame, scaler: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    for c, (m, s) in scaler.items():
        if c in df.columns:
            df[c] = (df[c] - m) / s
    return df

# ---------------------------------------------------------------

def cmd_train(args):
    df = normalize_cols(read_table(_resolve(args.train_path)))

    need = [TARGET, "athlete_id", "home", "minutes",
            "pra_avg_5", "rest_days", "b2b",
            "opp_pra_allowed_avg5", "min_avg_5"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        print(f"Training data missing: {miss}", file=sys.stderr)
        sys.exit(1)

    # use previous season unless overridden
    if not args.use_all_history and "season" in df.columns:
        max_season = int(df["season"].max())
        train_df = df[df["season"] == max_season - 1].copy()
    else:
        train_df = df.copy()

    used = [TARGET, "athlete_id", "home", "minutes",
            "pra_avg_5", "rest_days", "b2b",
            "opp_pra_allowed_avg5", "min_avg_5"]
    if args.use_late and "late_luteal_any" in train_df.columns:
        used += ["late_luteal_any"]

    train_df = train_df.dropna(subset=[c for c in used if c in train_df.columns])

    # 1) filter out tiny groups
    train_df = filter_small_groups(train_df, group_col="athlete_id", min_obs=args.min_obs_per_player)

    # 2) drop highly correlated features (from the numeric set)
    num_candidates = [c for c in NUM_COLS_DEFAULT if c in train_df.columns]
    to_drop = drop_high_corr(train_df, num_candidates, threshold=args.corr_threshold)
    if to_drop:
        print(f"Dropping highly correlated features (>{args.corr_threshold:.2f}): {to_drop}")
        train_df = train_df.drop(columns=to_drop)

    # 3) scale numeric predictors (fit scaler on TRAIN only)
    scale_cols = [c for c in NUM_COLS_DEFAULT if (c in train_df.columns and c not in to_drop)]
    scaler = fit_scaler(train_df, scale_cols)
    train_df = apply_scaler(train_df, scaler)

    # build formula AFTER feature pruning
    formula = build_formula(args.use_late, set(train_df.columns))

    # fit with warnings softened (we log but don't spam)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*covariance matrix is singular.*")
        warnings.filterwarnings("ignore", message=".*covariance is singular.*")
        warnings.filterwarnings("ignore", message=".*Hessian matrix.*not positive definite.*")
        warnings.filterwarnings("ignore", message=".*on the boundary of the parameter space.*")
        res, xcols = fit_mixed(train_df, formula)


    # Summary can be long—try printing; if it fails, keep going
    try:
        print(res.summary())
    except Exception:
        print("Model fit complete.")

    meta = {
        "use_late": args.use_late and ("late_luteal_any" in train_df.columns),
        "seasons": sorted(train_df["season"].unique().tolist()) if "season" in train_df.columns else [],
        "features": formula,
        "dropped_features": to_drop,
        "scaler": scaler,  # {col: (mean,std)} used to scale at predict time
    }

    model_path = _resolve(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(model_path, res, formula, xcols, meta)
    print(f"Saved -> {model_path}")

def cmd_predict(args):
    payload = load_model(_resolve(args.model_in))
    df = normalize_cols(read_table(_resolve(args.future_csv)))

    # minutes handling (may impute from historical file)
    try:
        df = ensure_minutes(df, _resolve(args.impute_minutes_from))
    except Exception as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)

    # Drop any features that were removed during training
    dropped = (payload.get("meta", {}) or {}).get("dropped_features", [])
    if dropped:
        df = df.drop(columns=[c for c in dropped if c in df.columns], errors="ignore")

    # Apply the same scaling as training (if present)
    scaler = (payload.get("meta", {}) or {}).get("scaler", {})
    if scaler:
        df = apply_scaler(df, scaler)

    preds = predict_fixed(payload, df)
    out = df.copy()
    out["pred_pra"] = preds

    keep = [c for c in [
        "game_id", "gamedate", "athlete_id", "team_id",
        "opponent_team_id", "home", "minutes", "pred_pra"
    ] if c in out.columns]
    out = out[keep] if keep else out

    if args.attach_names:
        out = attach_names(
            out,
            _resolve(args.players_map),
            _resolve(args.teams_map),
        )

    out_path = _resolve(args.preds_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote -> {out_path}")

def build_parser():
    p = argparse.ArgumentParser(
        prog="wnbaanalytics",
        description="PRA mixed-effects predictor (fixed-effects inference)."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # train
    pt = sub.add_parser("train")
    pt.add_argument("--train-path", default="wnba_lateL_features_train.parquet")
    pt.add_argument("--model-out", default="pra_mixed.pkl")
    pt.add_argument("--use-all-history", action="store_true")
    pt.add_argument("--use-late", action="store_true")
    pt.add_argument("--min-obs-per-player", type=int, default=3,
                    help="Minimum rows per athlete to keep in training (default: 3).")
    pt.add_argument("--corr-threshold", type=float, default=0.97,
                    help="Drop numeric features that exceed this absolute correlation (default: 0.97).")
    pt.set_defaults(func=cmd_train)

    # predict
    pp = sub.add_parser("predict")
    pp.add_argument("--model-in", default="pra_mixed.pkl")
    pp.add_argument("--future-csv", default="wnba_lateL_features_future_template.csv")
    pp.add_argument("--preds-out", default="preds_future.csv")
    pp.add_argument("--impute-minutes-from", default="wnba_lateL_features_train.parquet")
    pp.add_argument("--attach-names", action="store_true")
    pp.add_argument("--players-map", default="wnba_lateL_players_map.csv")
    pp.add_argument("--teams-map",   default="wnba_lateL_teams_map.csv")
    pp.set_defaults(func=cmd_predict)

    return p

def main():
    args = build_parser().parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
