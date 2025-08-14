import numpy as np
import pandas as pd
from .data_io import read_table, normalize_cols

def ensure_minutes(df_future: pd.DataFrame, history_path: str | None) -> pd.DataFrame:
    df = df_future.copy()
    if "minutes" not in df.columns and "minutes_proj" in df.columns:
        df["minutes"] = df["minutes_proj"]

    if "minutes" in df.columns and df["minutes"].notna().any():
        return df

    if not history_path:
        raise ValueError("No minutes in future template; pass a history file to impute.")

    hist = normalize_cols(read_table(history_path))
    lg = float(hist["minutes"].median(skipna=True)) if "minutes" in hist.columns else 28.0
    pm = (hist.dropna(subset=["athlete_id","minutes"])
              .groupby("athlete_id")["minutes"].median().astype(float))
    tm = (hist.dropna(subset=["team_id","minutes"])
              .groupby("team_id")["minutes"].median().astype(float))

    df["minutes"] = np.nan
    if "min_avg_5" in df.columns:
        df["minutes"] = df["min_avg_5"]

    if "athlete_id" in df.columns:
        df["minutes"] = df.apply(lambda r: pm.get(str(r["athlete_id"]), r["minutes"]), axis=1)
    if "team_id" in df.columns:
        df["minutes"] = df.apply(lambda r: r["minutes"] if pd.notna(r["minutes"]) else tm.get(str(r["team_id"]), np.nan), axis=1)

    df["minutes"] = df["minutes"].fillna(lg)

    if "b2b" in df.columns:
        df["b2b"] = pd.to_numeric(df["b2b"], errors="coerce").fillna(0)
        df["minutes"] = df["minutes"] * (1 - 0.05 * df["b2b"])
    if "home" in df.columns:
        df["home"] = pd.to_numeric(df["home"], errors="coerce").fillna(0)
        df["minutes"] = df["minutes"] + df["home"] * 1.0

    return df.assign(minutes=df["minutes"].clip(8, 42))
