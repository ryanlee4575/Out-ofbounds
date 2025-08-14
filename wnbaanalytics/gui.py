import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import pandas as pd
import numpy as np
import re
import logging, traceback

from .model import load_model, predict_fixed
from .data_io import normalize_cols, read_table
from .features import ensure_minutes

HERE = Path(__file__).resolve().parent

# ---------- logging ----------
LOG_PATH = HERE / "gui_debug.log"
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(message)s",
)
logging.info("GUI starting up...")

def log_exc(prefix: str, exc: Exception):
    logging.error("%s: %s\n%s", prefix, exc, traceback.format_exc())
# --------------------------------

# ---- paths ----
MODEL_PATH        = HERE / "pra_mixed.pkl"
TRAIN_PARQUET     = HERE / "wnba_lateL_features_train.parquet"
FUTURE_TEMPLATE   = HERE / "wnba_lateL_features_future_template.csv"
FUTURE_MATCHES    = HERE / "future_matches.csv"
PLAYERS_MAP       = HERE / "wnba_lateL_players_map.csv"
TEAMS_MAP         = HERE / "wnba_lateL_teams_map.csv"

# =============== helpers ===============
def _safe_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        raise RuntimeError(f"Failed to read {path.name}: {e}")

def norm_team_name(s: str) -> str:
    if s is None:
        return ""
    x = str(s).lower()
    x = re.sub(r"[^\w\s]", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    aliases = {
        "las vegas aces": "aces", "new york liberty": "liberty", "seattle storm": "storm",
        "minnesota lynx": "lynx", "chicago sky": "sky", "indiana fever": "fever",
        "connecticut sun": "sun", "phoenix mercury": "mercury", "dallas wings": "wings",
        "washington mystics": "mystics", "los angeles sparks": "sparks",
        "atlanta dream": "dream", "golden state valkyries": "valkyries",
    }
    return aliases.get(x, x)

def load_future_matches() -> pd.DataFrame:
    df = _safe_read_csv(FUTURE_MATCHES, dtype=str)
    need = {"game_id","gamedate","team_id","team_name","opponent_team_id","opponent_team_name","home"}
    miss = need - set(df.columns)
    if miss:
        raise RuntimeError(f"future_matches.csv missing columns: {sorted(miss)}")
    df["team_name_norm"] = df["team_name"].map(norm_team_name)
    df["opp_name_norm"]  = df["opponent_team_name"].map(norm_team_name)
    def label(r):
        ha = "H" if str(r.get("home","0")).lower() in {"1","true"} else "A"
        return f"{r['gamedate']} – {r['team_name']} vs {r['opponent_team_name']} ({ha})"
    df["label"] = df.apply(label, axis=1)
    return df

def build_roster_map() -> pd.DataFrame:
    train = read_table(TRAIN_PARQUET)
    if "athlete_id" not in train.columns or "team_id" not in train.columns:
        raise RuntimeError("Training parquet missing athlete_id/team_id.")
    train["athlete_id"] = train["athlete_id"].astype(str)
    train["team_id"] = train["team_id"].astype(str)
    if "season" in train.columns:
        season = int(train["season"].max()); train = train[train["season"] == season].copy()
    if "gamedate" in train.columns:
        train = train.sort_values("gamedate")

    last_team = (
        train.dropna(subset=["athlete_id","team_id"])
             .groupby("athlete_id", as_index=False)
             .tail(1)
    )
    roster = last_team[["athlete_id","team_id"]].drop_duplicates().copy()

    # player names
    try:
        pmap = _safe_read_csv(PLAYERS_MAP, dtype=str).rename(columns={"athlete_display_name":"name"})
        roster = roster.merge(pmap[["athlete_id","name"]], on="athlete_id", how="left")
    except Exception:
        roster["name"] = roster["athlete_id"]

    # team names via teams_map
    try:
        tmap = _safe_read_csv(TEAMS_MAP, dtype=str)[["team_id","team_name"]]
        roster = roster.merge(tmap, on="team_id", how="left")
    except Exception:
        roster["team_name"] = ""

    roster["name"] = roster["name"].fillna(roster["athlete_id"])
    roster["team_name"] = roster["team_name"].fillna("")

    # === NEW: backfill team_name from future_matches if missing ===
    try:
        fm = _safe_read_csv(HERE / "future_matches.csv", dtype=str)
        fm_lu = pd.concat([
            fm[["team_id","team_name"]],
            fm.rename(columns={"opponent_team_id":"team_id","opponent_team_name":"team_name"})[["team_id","team_name"]],
        ], ignore_index=True).dropna().drop_duplicates()
        fm_lu["team_id"] = fm_lu["team_id"].astype(str).str.strip()
        fm_lu["team_name"] = fm_lu["team_name"].astype(str)
        mask_blank = (roster["team_name"].astype(str).str.strip() == "")
        if mask_blank.any():
            filled = (
                roster.loc[mask_blank, ["athlete_id","team_id","name"]]
                      .merge(fm_lu, on="team_id", how="left")
            )
            roster.loc[mask_blank, "team_name"] = filled["team_name"].fillna("")
    except Exception as e:
        logging.warning("Could not backfill team names from future_matches: %s", e)

    roster["team_name_norm"] = roster["team_name"].map(norm_team_name)
    roster = roster[roster["team_name_norm"] != ""].copy()
    return roster

def build_future_row(athlete_id: str, game_id: str) -> pd.DataFrame:
    fut = _safe_read_csv(FUTURE_TEMPLATE, dtype=str)
    if "athlete_id" not in fut.columns:
        raise RuntimeError("Future template missing 'athlete_id'.")
    fut["athlete_id"] = fut["athlete_id"].astype(str)
    if "game_id" in fut.columns:
        fut["game_id"] = fut["game_id"].astype(str)
        sub = fut[(fut["athlete_id"] == str(athlete_id)) & (fut["game_id"] == str(game_id))]
    else:
        sub = fut[(fut["athlete_id"] == str(athlete_id))]
    if sub.empty:
        raise RuntimeError("No row in future template for that player & game. Regenerate the template.")
    return sub.iloc[[0]].copy()

def apply_training_meta(df: pd.DataFrame, payload: dict) -> pd.DataFrame:
    meta = payload.get("meta", {}) or {}
    dropped = meta.get("dropped_features", []) or []
    if dropped:
        df = df.drop(columns=[c for c in dropped if c in df.columns], errors="ignore")
    scaler = meta.get("scaler", {}) or {}
    if scaler:
        df = df.copy()
        for c, (m, s) in scaler.items():
            if c in df.columns:
                x = pd.to_numeric(df[c], errors="coerce")
                s = float(s) if float(s) != 0 else 1.0
                df[c] = (x - float(m)) / s
    return df

# =============== load once ===============
MATCHES = load_future_matches()
ROSTER  = build_roster_map()
PAYLOAD = load_model(MODEL_PATH)

# =============== GUI (dynamic layout) ===============
root = tk.Tk()
root.title("WNBA PRA Predictor")
root.minsize(720, 520)

def _report_callback_exception(exc, val, tb):
    msg = "".join(traceback.format_exception(exc, val, tb))
    logging.error("Tk callback exception:\n%s", msg)
tk.Tk.report_callback_exception = staticmethod(_report_callback_exception)

# top controls
top = ttk.Frame(root, padding=(8,8,8,4))
top.grid(row=0, column=0, sticky="ew")
top.columnconfigure(1, weight=1)

ttk.Label(top, text="Future Match:").grid(row=0, column=0, sticky="w", padx=(0,6))
match_cb = ttk.Combobox(top, state="readonly", values=MATCHES["label"].tolist())
match_cb.grid(row=0, column=1, sticky="ew")
if len(MATCHES):
    match_cb.current(0)

ttk.Label(top, text="Show players from:").grid(row=1, column=0, sticky="w", pady=(6,0), padx=(0,6))
team_filter_var = tk.StringVar(value="Home team")
team_filter = ttk.Combobox(top, state="readonly", values=["Home team","Away team","Both"],
                           textvariable=team_filter_var, width=18)
team_filter.grid(row=1, column=1, sticky="w", pady=(6,0))

ttk.Label(top, text="Search Player:").grid(row=2, column=0, sticky="w", pady=(6,0), padx=(0,6))
qvar = tk.StringVar()
entry = ttk.Entry(top, textvariable=qvar)
entry.grid(row=2, column=1, sticky="ew", pady=(6,0))

# ---- middle area (no paned window) ----
mid = ttk.Frame(root, padding=0)
mid.grid(row=1, column=0, sticky="nsew")
root.rowconfigure(1, weight=1)
root.columnconfigure(0, weight=1)

# Two rows: players (row 0) and output (row 1)
mid.rowconfigure(0, weight=1, minsize=150)
mid.rowconfigure(1, weight=1, minsize=150)
mid.columnconfigure(0, weight=1)

# Top: players list + scrollbar
pane_players = ttk.Frame(mid, padding=8)
pane_players.grid(row=0, column=0, sticky="nsew")
pane_players.columnconfigure(0, weight=1)
pane_players.rowconfigure(0, weight=1)

lb_scroll = ttk.Scrollbar(pane_players, orient="vertical")
listbox  = tk.Listbox(pane_players, exportselection=False, yscrollcommand=lb_scroll.set)
lb_scroll.config(command=listbox.yview)
listbox.grid(row=0, column=0, sticky="nsew")
lb_scroll.grid(row=0, column=1, sticky="ns")

# Bottom: output text + scrollbar
pane_out = ttk.Frame(mid, padding=8)
pane_out.grid(row=1, column=0, sticky="nsew")
pane_out.columnconfigure(0, weight=1)
pane_out.rowconfigure(0, weight=1)

txt_scroll = ttk.Scrollbar(pane_out, orient="vertical")
out_text  = tk.Text(pane_out, wrap="word", yscrollcommand=txt_scroll.set)
txt_scroll.config(command=out_text.yview)
out_text.grid(row=0, column=0, sticky="nsew")
txt_scroll.grid(row=0, column=1, sticky="ns")


# bottom buttons
btns = ttk.Frame(root, padding=(8,4,8,8))
btns.grid(row=2, column=0, sticky="ew")
btns.columnconfigure(0, weight=1)
predict_btn = ttk.Button(btns, text="Predict")
predict_btn.grid(row=0, column=0, sticky="e")

# -------- functions --------
def _log_widget_size(widget, name):
    def _on_cfg(_evt=None):
        try:
            w = widget.winfo_width(); h = widget.winfo_height()
            logging.debug("size %s: %sx%s", name, w, h)
        except Exception as e:
            log_exc(f"size-log {name}", e)
    widget.bind("<Configure>", _on_cfg)

for w, n in [(root,"root"),
             (pane_players,"pane_players"),
             (pane_out,"pane_out"),
             (listbox,"listbox"),
             (out_text,"out_text")]:
    w.bind("<Configure>", lambda e, n=n: logging.debug(f"size {n}: {e.width}x{e.height}"))


def log(msg: str, clear: bool=False):
    if clear: out_text.delete("1.0", tk.END)
    out_text.insert(tk.END, msg + "\n"); out_text.see(tk.END)

def _current_match_row():
    label = match_cb.get()
    if not label: return None
    sub = MATCHES[MATCHES["label"] == label]
    return sub.iloc[0] if not sub.empty else None

def _team_names_for_match(mrow: pd.Series):
    home = norm_team_name(mrow.get("team_name", ""))
    away = norm_team_name(mrow.get("opponent_team_name", ""))
    return home, away

def _allowed_team_ids(mrow, which: str):
    # always filter by IDs, not names
    home_id = str(mrow["team_id"]).strip()
    away_id = str(mrow["opponent_team_id"]).strip()
    is_home_row = str(mrow["home"]).lower() in {"1","true"}
    if which == "Both":
        return {home_id, away_id}
    if which == "Home team":
        return {home_id} if is_home_row else {away_id}
    # Away team
    return {away_id} if is_home_row else {home_id}

def refresh_players(*_):
    logging.info("refresh_players; match=%s teamfilter=%s query=%s",
                 match_cb.get(), team_filter_var.get(), qvar.get())
    listbox.delete(0, tk.END)
    mrow = _current_match_row()
    if mrow is None:
        return

    # --- NEW: ID-based filter (reliable) ---
    allowed_ids = _allowed_team_ids(mrow, team_filter_var.get())
    logging.info("allowed team_ids: %s", list(allowed_ids))

    # ROSTER was built from training parquet; ensure string type
    roster = ROSTER.copy()
    roster["team_id"] = roster["team_id"].astype(str).str.strip()
    subset = roster[roster["team_id"].isin(allowed_ids)].copy()

    if subset.empty:
        # fallback (rare): log and show all so UI isn’t empty
        log("Warning: No roster matched by team_id. Showing all players. Check teams_map & training IDs.", clear=True)
        subset = roster.copy()
    else:
        out_text.delete("1.0", tk.END)

    q = qvar.get().lower().strip()
    if q:
        subset = subset[subset["name"].str.lower().str.contains(q, na=False)]

    subset = subset.sort_values("name", key=lambda s: s.str.lower())
    logging.info("refresh_players subset size=%d", len(subset))
    for _, row in subset.iterrows():
        listbox.insert(tk.END, f"{row['name']}  [id:{row['athlete_id']}]")


def parse_selected_player():
    sel = listbox.curselection()
    if not sel: raise ValueError("Pick a player from the list.")
    label = listbox.get(sel[0])
    if "[id:" not in label: raise ValueError("Could not parse athlete_id from selection.")
    athlete_id = label.split("[id:",1)[1].split("]",1)[0].strip()
    name = label.split("  [id:",1)[0]
    return athlete_id, name

def on_predict():
    log("", clear=True)
    try:
        mrow = _current_match_row()
        if mrow is None: raise ValueError("Select a future match first.")
        game_id = str(mrow["game_id"])
        athlete_id, name = parse_selected_player()
        logging.info("predict for athlete_id=%s game_id=%s", athlete_id, game_id)

        log(f"Player: {name} (id {athlete_id})")
        log(f"Match:  {mrow['gamedate']} – {mrow['team_name']} vs {mrow['opponent_team_name']} (home={mrow['home']})")

        payload = PAYLOAD
        row = build_future_row(athlete_id, game_id)
        row = ensure_minutes(row, TRAIN_PARQUET)
        row = normalize_cols(row)
        row = apply_training_meta(row, payload)

        yhat = predict_fixed(payload, row)[0]
        log(f"\nPredicted PRA: {yhat:.2f}")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# events & initial fill
match_cb.bind("<<ComboboxSelected>>", refresh_players)
team_filter.bind("<<ComboboxSelected>>", refresh_players)
qvar.trace_add("write", lambda *_: refresh_players())
predict_btn.configure(command=on_predict)
refresh_players()
root.mainloop()
