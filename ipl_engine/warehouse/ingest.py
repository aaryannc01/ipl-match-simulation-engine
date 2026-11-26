"""Download Cricsheet IPL JSON and load it into the DuckDB warehouse."""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from ipl_engine import config

SQL_DIR = Path(__file__).resolve().parent

TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

VENUE_ALIASES = {
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium",
}

NON_DISMISSALS = {"retired hurt", "retired not out"}


def normalise_team(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def normalise_venue(name: str) -> str:
    base = name.split(",")[0]
    base = re.sub(r"\.", " ", base)
    base = re.sub(r"\s+", " ", base).strip()
    return VENUE_ALIASES.get(base, base)


def download(force: bool = False) -> Path:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    zpath = config.RAW_DIR / "ipl_json.zip"
    if force or not zpath.exists():
        print(f"Downloading {config.CRICSHEET_URL}")
        urllib.request.urlretrieve(config.CRICSHEET_URL, zpath)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(config.RAW_JSON_DIR)
    return config.RAW_JSON_DIR


def parse_match(path: Path) -> dict:
    """Parse a Cricsheet JSON file into row dictionaries for each warehouse table."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    info = doc["info"]
    match_id = int(path.stem)
    registry = info.get("registry", {}).get("people", {})

    def pid(name: str | None) -> str | None:
        if name is None:
            return None
        return registry.get(name, f"name:{name}")

    teams = [normalise_team(t) for t in info["teams"]]
    outcome = info.get("outcome", {})
    if "winner" in outcome:
        result, winner = "normal", normalise_team(outcome["winner"])
    else:
        result, winner = outcome.get("result", "no result"), None

    event = info.get("event", {})
    match = {
        "match_id": match_id,
        "season": int(info["dates"][0][:4]),
        "match_date": info["dates"][0],
        "venue": normalise_venue(info.get("venue", "Unknown")),
        "city": info.get("city"),
        "team1": teams[0],
        "team2": teams[1],
        "toss_winner": normalise_team(info["toss"]["winner"]) if "toss" in info else None,
        "toss_decision": info.get("toss", {}).get("decision"),
        "winner": winner,
        "result": result,
        "method": outcome.get("method"),
        "overs_limit": info.get("overs", 20),
        "stage": event.get("stage", str(event.get("match_number", ""))),
    }

    players = {name: pid(name) for name in registry}
    squad = []
    for team, names in info.get("players", {}).items():
        for order, name in enumerate(names):
            squad.append({"match_id": match_id, "team": normalise_team(team),
                          "player_id": pid(name), "squad_order": order})

    innings_rows, deliveries = [], []
    inn_no = 0
    for inn in doc.get("innings", []):
        if inn.get("super_over"):
            continue
        inn_no += 1
        bat = normalise_team(inn["team"])
        bowl = teams[1] if bat == teams[0] else teams[0]
        target = inn.get("target", {})
        innings_rows.append({"match_id": match_id, "innings_no": inn_no, "batting_team": bat,
                             "bowling_team": bowl, "target_runs": target.get("runs"),
                             "target_overs": target.get("overs")})
        seq = 0
        for over in inn.get("overs", []):
            for dl in over["deliveries"]:
                seq += 1
                ex = dl.get("extras", {})
                wk = [w for w in dl.get("wickets", []) if w.get("kind") not in NON_DISMISSALS]
                deliveries.append({
                    "match_id": match_id, "innings_no": inn_no, "seq": seq,
                    "over_no": over["over"],
                    "batter_id": pid(dl["batter"]), "non_striker_id": pid(dl["non_striker"]),
                    "bowler_id": pid(dl["bowler"]),
                    "runs_batter": dl["runs"]["batter"], "runs_extras": dl["runs"]["extras"],
                    "runs_total": dl["runs"]["total"],
                    "wides": ex.get("wides", 0), "noballs": ex.get("noballs", 0),
                    "byes": ex.get("byes", 0), "legbyes": ex.get("legbyes", 0),
                    "penalty": ex.get("penalty", 0),
                    "is_wicket": bool(wk),
                    "player_out_id": pid(wk[0]["player_out"]) if wk else None,
                    "wicket_kind": wk[0]["kind"] if wk else None,
                })
    return {"match": match, "players": players, "squad": squad,
            "innings": innings_rows, "deliveries": deliveries}


def build_warehouse(json_dir: Path | None = None, db_path: Path | None = None) -> Path:
    json_dir = Path(json_dir or config.RAW_JSON_DIR)
    db_path = Path(db_path or config.WAREHOUSE_PATH)
    files = sorted(json_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No Cricsheet JSON files in {json_dir}; run download first")

    matches, players, squads, innings, deliveries = [], {}, [], [], []
    for f in files:
        parsed = parse_match(f)
        matches.append(parsed["match"])
        players.update({v: k for k, v in parsed["players"].items()})
        squads += parsed["squad"]
        innings += parsed["innings"]
        deliveries += parsed["deliveries"]

    m = pd.DataFrame(matches)
    teams = sorted(set(m.team1) | set(m.team2))
    team_df = pd.DataFrame({"team_id": range(1, len(teams) + 1), "team_name": teams})
    tid = dict(zip(team_df.team_name, team_df.team_id))
    venues = m.groupby("venue")["city"].agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else None)
    venue_df = pd.DataFrame({"venue_id": range(1, len(venues) + 1),
                             "venue_name": venues.index, "city": venues.values})
    vid = dict(zip(venue_df.venue_name, venue_df.venue_id))

    dim_match = pd.DataFrame({
        "match_id": m.match_id, "season": m.season, "match_date": pd.to_datetime(m.match_date),
        "venue_id": m.venue.map(vid), "team1_id": m.team1.map(tid), "team2_id": m.team2.map(tid),
        "toss_winner_id": m.toss_winner.map(tid), "toss_decision": m.toss_decision,
        "winner_id": m.winner.map(tid), "result": m.result, "method": m.method,
        "overs_limit": m.overs_limit, "stage": m.stage,
    })
    dim_player = pd.DataFrame({"player_id": list(players), "player_name": list(players.values())})
    sq = pd.DataFrame(squads)
    match_player = pd.DataFrame({"match_id": sq.match_id, "team_id": sq.team.map(tid),
                                 "player_id": sq.player_id, "squad_order": sq.squad_order})
    inn = pd.DataFrame(innings)
    innings_df = pd.DataFrame({
        "match_id": inn.match_id, "innings_no": inn.innings_no,
        "batting_team_id": inn.batting_team.map(tid), "bowling_team_id": inn.bowling_team.map(tid),
        "target_runs": inn.target_runs.astype("Int64"), "target_overs": inn.target_overs,
    })
    fact = pd.DataFrame(deliveries)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute((SQL_DIR / "schema.sql").read_text())
    for table, df in [("dim_team", team_df), ("dim_venue", venue_df), ("dim_player", dim_player),
                      ("dim_match", dim_match), ("match_player", match_player),
                      ("innings", innings_df), ("fact_delivery", fact)]:
        con.register("df_view", df)
        cols = ", ".join(df.columns)
        con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM df_view")
        con.unregister("df_view")
    con.execute((SQL_DIR / "features.sql").read_text())
    stats = con.execute(
        "SELECT COUNT(DISTINCT season), COUNT(*), (SELECT COUNT(*) FROM fact_delivery) FROM dim_match"
    ).fetchone()
    con.close()
    print(f"Warehouse built at {db_path}: {stats[0]} seasons, {stats[1]} matches, {stats[2]} deliveries")
    return db_path


def connect(read_only: bool = True, db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path or config.WAREHOUSE_PATH), read_only=read_only)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        download(force=args.force_download)
    build_warehouse()


if __name__ == "__main__":
    main()
