import numpy as np
import pytest


def test_warehouse_tables(env):
    from ipl_engine.warehouse.ingest import connect
    con = connect()
    assert con.execute("SELECT COUNT(*) FROM dim_match").fetchone()[0] == 24
    assert con.execute("SELECT COUNT(DISTINCT season) FROM dim_match").fetchone()[0] == 4
    n_fact = con.execute("SELECT COUNT(*) FROM fact_delivery").fetchone()[0]
    n_view = con.execute("SELECT COUNT(*) FROM v_delivery_state").fetchone()[0]
    assert n_fact == n_view > 0
    con.close()


def test_match_state_features_are_pre_ball(env):
    """runs_before on each ball == cumulative runs of all previous balls in the innings."""
    from ipl_engine.warehouse.ingest import connect
    con = connect()
    df = con.execute("SELECT * FROM v_delivery_state WHERE match_id = 1001 ORDER BY innings_no, seq").df()
    for _, g in df.groupby("innings_no"):
        expected = g.runs_total.cumsum().shift(fill_value=0).to_numpy()
        assert np.array_equal(g.runs_before.to_numpy(), expected)
        assert g.legal_balls_before.iloc[0] == 0
        assert (g.wickets_before.diff().fillna(0) >= 0).all()
    assert set(df.outcome.unique()) <= set(range(8))
    con.close()


def test_numeric_features_shape():
    from ipl_engine.model.features import N_NUMERIC, numeric_features
    n = 5
    z = np.zeros(n)
    x = numeric_features(np.array([1, 1, 2, 2, 2]), np.array([0, 30, 60, 100, 119]), z, z + 50,
                         z + 180, z, z, z, z, z, z + 2026)
    assert x.shape == (n, N_NUMERIC) and x.dtype == np.float32
    assert np.isfinite(x).all()


def test_training_artifacts(trained):
    cfg = trained["config"]
    import json
    m = json.loads((cfg.ARTIFACT_DIR / "model_metrics.json").read_text())
    assert (cfg.ARTIFACT_DIR / "model.pt").exists()
    assert m["temperature"] > 0
    assert m["test_log_loss"] < 2.5


@pytest.fixture(scope="module")
def engine_store(trained):
    from ipl_engine.sim.engine import SimulationEngine
    from ipl_engine.sim.history import HistoryStore
    from ipl_engine.warehouse.ingest import connect
    return SimulationEngine(), HistoryStore(connect())


def test_simulation_outputs(engine_store):
    eng, store = engine_store
    mid = int(store.list_matches(2025).match_id.iloc[0])
    ctx = store.context_at(mid, 1, 0)
    a = eng.simulate(ctx, n_sims=300, seed=1)
    b = eng.simulate(ctx, n_sims=300, seed=1)
    assert a["win_prob_batting"] == b["win_prob_batting"]          # reproducible with seed
    assert 0 <= a["win_prob_batting"] <= 1
    lo, hi = a["first_innings"]["interval"]
    assert 0 <= lo <= a["first_innings"]["projected_mean"] <= hi


def test_chase_already_won_is_certain(engine_store):
    eng, store = engine_store
    mid = int(store.list_matches(2025).match_id.iloc[0])
    ctx = store.context_at(mid, 2, 5)
    ctx.state.runs = ctx.state.target            # chase complete
    assert eng.simulate(ctx, n_sims=200, seed=0)["win_prob_batting"] == 1.0


def test_strategy_ranking(engine_store):
    from ipl_engine.strategy.bowling import plan_over
    eng, store = engine_store
    mid = int(store.list_matches(2025).match_id.iloc[0])
    ctx = store.context_at(mid, 2, 10)
    res = plan_over(eng, ctx, n_sims=200, seed=0)
    wps = [o["win_prob_bowling"] for o in res["options"]]
    assert wps == sorted(wps, reverse=True)
    assert ctx.state.last_over_bowler not in [o["bowler_id"] for o in res["options"]]
    assert all(ctx.state.bowler_balls.get(o["bowler_id"], 0) < 24 for o in res["options"])


def test_api(trained):
    from fastapi.testclient import TestClient

    from ipl_engine.api.main import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        matches = client.get("/matches", params={"season": 2025}).json()
        mid = matches[0]["match_id"]
        r = client.post("/simulate", json={"match_id": mid, "innings": 2, "over": 4, "n_sims": 200, "seed": 0})
        assert r.status_code == 200 and 0 <= r.json()["win_prob_batting"] <= 1
        r = client.post("/strategy/bowling", json={"match_id": mid, "innings": 2, "over": 12, "n_sims": 100})
        assert r.status_code == 200 and r.json()["options"]
        custom = {
            "context": {
                "venue_id": 1, "season": 2025,
                "batting_first": {"team": "A", "batting_order": [f"A{i}" for i in range(11)],
                                  "bowlers": [f"A{i}" for i in range(6, 11)]},
                "batting_second": {"team": "B", "batting_order": [f"B{i}" for i in range(11)],
                                   "bowlers": [f"B{i}" for i in range(6, 11)]},
                "state": {"innings_no": 2, "runs": 120, "wickets": 4, "legal_balls": 90, "target": 170},
            },
            "n_sims": 200,
        }
        r = client.post("/simulate", json=custom)
        assert r.status_code == 200, r.text
        assert client.post("/simulate", json={"n_sims": 200}).status_code == 422


def test_new_fixture_from_recent_lineups(trained):
    """Build an unplayed fixture from each team's latest XI and simulate it pre-match and live."""
    from fastapi.testclient import TestClient

    from ipl_engine.api.main import app
    with TestClient(app) as client:
        teams = client.get("/teams").json()
        venues = client.get("/venues").json()
        assert len(teams) >= 2 and venues
        assert client.get("/players", params={"team": teams[0]}).json()
        sheets = []
        for t in teams[:2]:
            lu = client.get(f"/teams/{t}/lineup").json()
            assert len(lu["batting_order"]) >= 2 and lu["bowlers"]
            sheets.append({"team": t, "batting_order": [p["id"] for p in lu["batting_order"]],
                           "bowlers": [p["id"] for p in lu["bowlers"]]})
        assert client.get("/teams/No Such Team/lineup").status_code == 404
        ctx = {"venue_id": venues[0]["venue_id"], "season": 2027, "batting_first": sheets[0],
               "batting_second": sheets[1], "state": {"innings_no": 1}}
        r = client.post("/simulate", json={"context": ctx, "n_sims": 200, "seed": 0})
        assert r.status_code == 200, r.text
        assert r.json()["state"]["overs"] == "0.0"
        bat2 = sheets[1]["batting_order"]
        ctx["state"] = {"innings_no": 2, "runs": 100, "wickets": 2, "legal_balls": 72, "target": 170,
                        "striker": bat2[2], "non_striker": bat2[3], "dismissed": bat2[:2],
                        "last_over_bowler": sheets[0]["bowlers"][0]}
        r = client.post("/strategy/bowling", json={"context": ctx, "n_sims": 100, "seed": 0})
        assert r.status_code == 200, r.text
        assert sheets[0]["bowlers"][0] not in [o["bowler_id"] for o in r.json()["options"]]
