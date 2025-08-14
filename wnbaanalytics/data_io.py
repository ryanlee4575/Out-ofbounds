from pathlib import Path
import pandas as pd
import sys

def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        print(f"File not found: {path}", file=sys.stderr); sys.exit(1)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)

def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["home","b2b","minutes","minutes_proj","pra_avg_5","rest_days","opp_pra_allowed_avg5","min_avg_5","pra"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ["athlete_id","team_id","opponent_team_id"]:
        if c in out.columns:
            out[c] = out[c].astype(str)
    return out

def attach_names(df, players_map=None, teams_map=None):
    out = df.copy()
    if players_map:
        pmap = pd.read_csv(players_map, dtype={"athlete_id": str}).drop_duplicates("athlete_id", keep="last")
        out = out.merge(pmap[["athlete_id","athlete_display_name"]], on="athlete_id", how="left")
    if teams_map:
        tmap = pd.read_csv(teams_map, dtype={"team_id": str}).drop_duplicates("team_id", keep="last")
        tmin = tmap[["team_id","team_display","team_abbreviation","team_name"]]
        out = out.merge(tmin.add_suffix("_team"), left_on="team_id", right_on="team_id_team", how="left")
        out = out.merge(tmin.add_suffix("_opp"),  left_on="opponent_team_id", right_on="team_id_opp", how="left")
        out = out.rename(columns={
            "team_display_team":"team_name_out",
            "team_display_opp":"opp_name_out",
            "team_abbreviation_team":"team_abbr",
            "team_abbreviation_opp":"opponent_abbr"
        })
        for c in ["team_id_team","team_id_opp","team_name_team","team_name_opp"]:
            if c in out.columns: out.drop(columns=c, inplace=True)
    return out
