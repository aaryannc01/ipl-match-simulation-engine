"""Test fixtures: a tiny synthetic Cricsheet dataset -> warehouse -> trained model.

Tests never touch the network or the real data, so they run in CI in seconds.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEAMS = ["Alpha Kings", "Beta Royals"]


def _fake_match(match_id: int, season: int, rng: random.Random) -> dict:
    squads = {t: [f"{t[:1]}{i}" for i in range(11)] for t in TEAMS}
    registry = {n: f"id_{n}" for s in squads.values() for n in s}
    order = TEAMS if rng.random() < 0.5 else TEAMS[::-1]
    innings, totals = [], []
    for k, bat in enumerate(order):
        bowl = order[1 - k]
        bowlers = squads[bowl][6:11]
        batters = list(squads[bat])
        striker, non, nxt = 0, 1, 2
        runs = wk = 0
        overs = []
        target = totals[0] + 1 if k == 1 else None
        for ov in range(20):
            dels, legal = [], 0
            bowler = bowlers[ov % 5]
            while legal < 6 and wk < 10 and not (target and runs >= target):
                r = rng.random()
                d = {"batter": batters[striker], "bowler": bowler, "non_striker": batters[non]}
                if r < 0.04:
                    d["runs"] = {"batter": 0, "extras": 1, "total": 1}
                    d["extras"] = {"wides": 1}
                    runs += 1
                elif r < 0.09:
                    d["runs"] = {"batter": 0, "extras": 0, "total": 0}
                    d["wickets"] = [{"player_out": batters[striker], "kind": "bowled"}]
                    wk += 1
                    legal += 1
                    striker = nxt
                    nxt += 1
                else:
                    x = rng.choice([0, 0, 0, 1, 1, 1, 2, 4, 4, 6])
                    d["runs"] = {"batter": x, "extras": 0, "total": x}
                    runs += x
                    legal += 1
                    if x % 2:
                        striker, non = non, striker
                dels.append(d)
            overs.append({"over": ov, "deliveries": dels})
            striker, non = non, striker
            if wk >= 10 or (target and runs >= target):
                break
        totals.append(runs)
        inn = {"team": bat, "overs": overs}
        if target:
            inn["target"] = {"runs": target, "overs": 20}
        innings.append(inn)
    winner = order[0] if totals[0] > totals[1] else order[1]
    return {
        "meta": {"data_version": "1.1.0"},
        "info": {
            "dates": [f"{season}-04-{(match_id % 27) + 1:02d}"], "season": str(season),
            "teams": TEAMS, "venue": "Test Ground, Somewhere", "city": "Somewhere",
            "toss": {"winner": order[1], "decision": "field"}, "overs": 20,
            "outcome": {"winner": winner, "by": {"runs": 1}} if totals[0] != totals[1] else {"result": "tie"},
            "players": squads, "registry": {"people": registry},
            "event": {"name": "Test League", "match_number": match_id},
        },
        "innings": innings,
    }


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    base = tmp_path_factory.mktemp("ipl")
    json_dir = base / "json"
    json_dir.mkdir()
    rng = random.Random(0)
    mid = 1000
    for season in (2022, 2023, 2024, 2025):
        for _ in range(6):
            mid += 1
            (json_dir / f"{mid}.json").write_text(json.dumps(_fake_match(mid, season, rng)))

    from ipl_engine import config
    config.WAREHOUSE_PATH = base / "ipl.duckdb"
    config.ARTIFACT_DIR = base / "artifacts"
    config.REPORTS_DIR = base / "reports"
    config.MLFLOW_URI = f"sqlite:///{(base / 'mlflow.db').as_posix()}"
    config.TRAIN_SEASONS, config.VAL_SEASONS, config.TEST_SEASONS = (2022, 2023), (2024, 2024), (2025, 2025)

    from ipl_engine.warehouse.ingest import build_warehouse
    build_warehouse(json_dir, config.WAREHOUSE_PATH)
    return {"base": base, "config": config}


@pytest.fixture(scope="session")
def trained(env):
    from ipl_engine.model import train
    argv = sys.argv
    sys.argv = ["train", "--quick", "--min-count", "5"]
    try:
        train.main()
    finally:
        sys.argv = argv
    return env
