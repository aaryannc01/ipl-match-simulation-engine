"""FastAPI service exposing the simulator and the bowling strategy module."""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from ipl_engine import __version__, config
from ipl_engine.sim.engine import SimulationEngine
from ipl_engine.sim.history import HistoryStore
from ipl_engine.sim.state import InningsState, MatchContext, TeamSheet
from ipl_engine.strategy.bowling import plan_over
from ipl_engine.warehouse.ingest import connect

_state: dict = {}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["engine"] = SimulationEngine()
    _state["by_name"] = {v: k for k, v in _state["engine"].names.items()}
    if config.WAREHOUSE_PATH.exists():
        _state["store"] = HistoryStore(connect())
    metrics = config.ARTIFACT_DIR / "model_metrics.json"
    _state["metrics"] = json.loads(metrics.read_text()) if metrics.exists() else {}
    yield
    if "store" in _state:
        _state["store"].con.close()


app = FastAPI(title="IPL Match Simulation & Strategy Engine", version=__version__, lifespan=lifespan)


# ----------------------------------------------------------------------------- schemas
class TeamIn(BaseModel):
    team: str
    batting_order: list[str] = Field(..., description="Player names (or Cricsheet ids) in batting order")
    bowlers: list[str] = Field(default_factory=list)


class StateIn(BaseModel):
    innings_no: int = Field(1, ge=1, le=2)
    runs: int = 0
    wickets: int = Field(0, ge=0, le=10)
    legal_balls: int = Field(0, ge=0, le=120)
    target: int | None = None
    striker: str | None = None
    non_striker: str | None = None
    dismissed: list[str] = Field(default_factory=list)
    batter_runs: dict[str, int] = Field(default_factory=dict)
    batter_balls: dict[str, int] = Field(default_factory=dict)
    partnership_runs: int = 0
    bowler_balls: dict[str, int] = Field(default_factory=dict)
    bowler_runs: dict[str, int] = Field(default_factory=dict)
    current_bowler: str | None = None
    last_over_bowler: str | None = None


class ContextIn(BaseModel):
    venue_id: int = 0
    season: int = 2026
    batting_first: TeamIn
    batting_second: TeamIn
    state: StateIn = Field(default_factory=StateIn)


class QueryIn(BaseModel):
    """Either replay a historical match at (innings, over) or pass a custom live context."""
    match_id: int | None = None
    innings: int = Field(1, ge=1, le=2)
    over: int = Field(0, ge=0, le=19, description="0-based over; state is taken at its start")
    context: ContextIn | None = None
    n_sims: int = Field(10_000, ge=100, le=50_000)
    ci_level: float = Field(0.90, gt=0.5, lt=1.0)
    seed: int | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if (self.match_id is None) == (self.context is None):
            raise ValueError("Provide exactly one of match_id or context")
        return self


class StrategyIn(QueryIn):
    n_sims: int = Field(2000, ge=100, le=20_000)
    candidates: list[str] | None = None


# ----------------------------------------------------------------------------- helpers
def _pid(x: str | None) -> str | None:
    if x is None:
        return None
    if x in _state["engine"].names:
        return x
    return _state["by_name"].get(x, f"name:{x}")


def _context_from_input(c: ContextIn) -> MatchContext:
    def sheet(t: TeamIn) -> TeamSheet:
        return TeamSheet(team=t.team, batting_order=[_pid(p) for p in t.batting_order],
                         bowlers=[_pid(p) for p in t.bowlers])

    s = c.state
    if s.innings_no == 2 and s.target is None:
        raise HTTPException(422, "target is required for the second innings")
    st = InningsState(
        innings_no=s.innings_no, runs=s.runs, wickets=s.wickets, legal_balls=s.legal_balls,
        target=s.target, striker=_pid(s.striker), non_striker=_pid(s.non_striker),
        dismissed=[_pid(p) for p in s.dismissed],
        batter_runs={_pid(k): v for k, v in s.batter_runs.items()},
        batter_balls={_pid(k): v for k, v in s.batter_balls.items()},
        partnership_runs=s.partnership_runs,
        bowler_balls={_pid(k): v for k, v in s.bowler_balls.items()},
        bowler_runs={_pid(k): v for k, v in s.bowler_runs.items()},
        current_bowler=_pid(s.current_bowler), last_over_bowler=_pid(s.last_over_bowler),
    )
    return MatchContext(venue_id=c.venue_id, season=c.season, batting_first=sheet(c.batting_first),
                        batting_second=sheet(c.batting_second), state=st)


def _store() -> HistoryStore:
    if "store" not in _state:
        raise HTTPException(503, "Warehouse not available; build it with `make warehouse`")
    return _state["store"]


def _resolve(q: QueryIn) -> MatchContext:
    if q.context is not None:
        return _context_from_input(q.context)
    with _lock:
        try:
            return _store().context_at(q.match_id, q.innings, q.over)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e


def _describe(ctx: MatchContext) -> dict:
    eng = _state["engine"]
    st = ctx.state
    return {
        "innings": st.innings_no, "overs": st.overs, "runs": st.runs, "wickets": st.wickets,
        "target": st.target, "batting_team": ctx.batting.team, "bowling_team": ctx.bowling.team,
        "striker": eng.name(st.striker), "non_striker": eng.name(st.non_striker),
        "last_over_bowler": eng.name(st.last_over_bowler) if st.last_over_bowler else None,
    }


# ----------------------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "warehouse": "store" in _state}


@app.get("/model/info")
def model_info() -> dict:
    meta = _state["engine"].meta
    return {"outcomes": meta["outcomes"], "params": meta["best_params"],
            "temperature": meta["temperature"], "metrics": _state["metrics"],
            "n_batter_embeddings": len(meta["batter_vocab"]) + 1,
            "n_bowler_embeddings": len(meta["bowler_vocab"]) + 1}


@app.get("/matches")
def matches(season: int | None = Query(None, ge=2008, le=2030)) -> list[dict]:
    with _lock:
        df = _store().list_matches(season)
    df["match_date"] = df["match_date"].astype(str).str[:10]
    return json.loads(df.to_json(orient="records"))


@app.get("/teams")
def teams() -> list[str]:
    """Franchises active in the latest season (for building a new fixture)."""
    with _lock:
        return _store().teams()


@app.get("/venues")
def venues() -> list[dict]:
    """Grounds used in the last three seasons, most-used first."""
    with _lock:
        df = _store().venues()
    return json.loads(df.to_json(orient="records"))


@app.get("/players")
def players(team: str | None = None) -> list[dict]:
    """Players active since the previous season, optionally for one team (regulars first)."""
    with _lock:
        df = _store().players(team)
    return json.loads(df.to_json(orient="records"))


@app.get("/teams/{team}/lineup")
def lineup(team: str) -> dict:
    """The batting order and bowlers a team used in its most recent match (player ids and names)."""
    eng = _state["engine"]
    with _lock:
        try:
            sheet = _store().recent_lineup(team)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
    return {"team": team,
            "batting_order": [{"id": p, "name": eng.name(p)} for p in sheet.batting_order],
            "bowlers": [{"id": p, "name": eng.name(p)} for p in sheet.bowlers]}


@app.get("/matches/{match_id}/state")
def match_state(match_id: int, innings: int = Query(1, ge=1, le=2), over: int = Query(0, ge=0, le=19)) -> dict:
    with _lock:
        try:
            ctx = _store().context_at(match_id, innings, over)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
    return {"summary": _describe(ctx), "context": ctx.to_dict()}


@app.post("/simulate")
def simulate(q: QueryIn) -> dict:
    ctx = _resolve(q)
    res = _state["engine"].simulate(ctx, n_sims=q.n_sims, seed=q.seed, ci_level=q.ci_level)
    res["state"] = _describe(ctx)
    return res


@app.post("/strategy/bowling")
def strategy(q: StrategyIn) -> dict:
    ctx = _resolve(q)
    try:
        cands = [_pid(c) for c in q.candidates] if q.candidates else None
        res = plan_over(_state["engine"], ctx, n_sims=q.n_sims, seed=q.seed, candidates=cands)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    res["state"] = _describe(ctx)
    return res


@app.get("/matches/{match_id}/win-probability")
def win_curve(match_id: int, n_sims: int = Query(2000, ge=100, le=20_000)) -> list[dict]:
    """Pre-over win probability for the team batting first across both innings."""
    eng = _state["engine"]
    out = []
    for inn in (1, 2):
        for ov in range(20):
            with _lock:
                if _store().actual_over(match_id, inn, ov) is None:
                    continue
                ctx = _store().context_at(match_id, inn, ov)
            r = eng.simulate(ctx, n_sims=n_sims, seed=ov)
            p_first = r["win_prob_batting"] if inn == 1 else r["win_prob_bowling"]
            out.append({"innings": inn, "over": ov, "runs": ctx.state.runs,
                        "wickets": ctx.state.wickets, "p_batting_first_win": p_first})
    if not out:
        raise HTTPException(404, f"match {match_id} not found")
    return out
