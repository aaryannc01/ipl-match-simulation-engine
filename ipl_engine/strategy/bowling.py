"""Bowling strategy: rank the options for the next over by simulated win-probability impact."""
from __future__ import annotations

from ipl_engine.sim.engine import SimulationEngine
from ipl_engine.sim.state import MatchContext


def plan_over(engine: SimulationEngine, ctx: MatchContext, n_sims: int = 2000,
              seed: int | None = None, candidates: list[str] | None = None) -> dict:
    """For every eligible bowler, fix them for the next over, simulate the rest of the match
    ``n_sims`` times (common random numbers across options) and rank by the bowling side's
    win probability. Returns the ranking plus a one-line recommendation."""
    res = engine.rank_bowlers(ctx, n_sims=n_sims, seed=seed, candidates=candidates)
    opts = res["options"]
    best = opts[0]
    if len(opts) > 1:
        gap = best["win_prob_bowling"] - opts[1]["win_prob_bowling"]
        res["recommendation"] = (
            f"Bowl {best['bowler']} in over {res['over']}: win probability "
            f"{best['win_prob_bowling']:.1%} (+{gap:.1%} vs next best {opts[1]['bowler']}), "
            f"expected {best['exp_runs_over']:.1f} runs and {best['wicket_prob_over']:.0%} wicket chance."
        )
    else:
        res["recommendation"] = f"Only eligible option: {best['bowler']}."
    return res
