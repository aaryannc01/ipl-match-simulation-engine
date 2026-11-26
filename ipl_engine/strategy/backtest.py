"""Validate the bowling strategy module against historical captaincy decisions.

For every over in the chosen window of held-out (test-season) matches, the match state at the
start of the over is rebuilt from the warehouse, every bowler who was eligible (bowled in that
match, had overs left, did not bowl the previous over) is simulated, and the model's ranking
is compared with what the captain actually did and what then happened.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ipl_engine import config
from ipl_engine.sim.engine import SimulationEngine
from ipl_engine.sim.history import HistoryStore
from ipl_engine.strategy.bowling import plan_over
from ipl_engine.warehouse.ingest import connect


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def run_backtest(engine: SimulationEngine, store: HistoryStore, seasons=config.TEST_SEASONS,
                 innings: tuple[int, ...] = (2,), overs: range = range(10, 20),
                 n_sims: int = 1000, limit: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    matches = pd.concat([store.list_matches(s) for s in range(seasons[0], seasons[1] + 1)])
    rows = []
    t0 = time.time()
    for mid in matches.match_id:
        mid = int(mid)
        for inn in innings:
            for ov in overs:
                actual = store.actual_over(mid, inn, ov)
                if actual is None:
                    continue
                ctx = store.context_at(mid, inn, ov)
                cands = engine.eligible_bowlers(ctx)
                if len(cands) < 2 or actual["bowler_id"] not in cands:
                    continue
                res = plan_over(engine, ctx, n_sims=n_sims, seed=seed, candidates=cands)
                opts = {o["bowler_id"]: o for o in res["options"]}
                chosen = opts[actual["bowler_id"]]
                top = res["options"][0]
                rows.append({
                    "match_id": mid, "innings": inn, "over": ov + 1, "n_options": len(cands),
                    "runs_before": ctx.state.runs, "wickets_before": ctx.state.wickets,
                    "actual_bowler": chosen["bowler"], "model_top": top["bowler"],
                    "actual_rank": chosen["rank"], "agree_top1": chosen["rank"] == 1,
                    "agree_top2": chosen["rank"] <= 2,
                    "wp_actual": chosen["win_prob_bowling"], "wp_best": top["win_prob_bowling"],
                    "wp_worst": res["options"][-1]["win_prob_bowling"],
                    "pred_runs_actual": chosen["exp_runs_over"], "actual_runs": actual["runs"],
                    "pred_wkt_prob_actual": chosen["wicket_prob_over"],
                    "actual_wicket": actual["wickets"] > 0,
                })
                if limit and len(rows) >= limit:
                    break
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
    df = pd.DataFrame(rows)
    gap = df.wp_best - df.wp_actual
    summary = {
        "n_decisions": int(len(df)),
        "n_matches": int(df.match_id.nunique()),
        "seasons": list(seasons),
        "innings": list(innings),
        "overs": [overs.start + 1, overs.stop],
        "n_sims_per_option": n_sims,
        "mean_options_per_decision": float(df.n_options.mean()),
        "top1_agreement": float(df.agree_top1.mean()),
        "top1_random_baseline": float((1 / df.n_options).mean()),
        "top2_agreement": float(df.agree_top2.mean()),
        "top2_random_baseline": float(np.minimum(2 / df.n_options, 1).mean()),
        "mean_wp_gap_actual_vs_best": float(gap.mean()),
        "mean_wp_spread_best_vs_worst": float((df.wp_best - df.wp_worst).mean()),
        "decisions_with_gap_over_2pct": int((gap > 0.02).sum()),
        "mean_pred_runs_chosen": float(df.pred_runs_actual.mean()),
        "mean_actual_runs_chosen": float(df.actual_runs.mean()),
        "spearman_pred_vs_actual_runs": _spearman(df.pred_runs_actual.to_numpy(), df.actual_runs.to_numpy()),
        "mean_pred_wicket_prob": float(df.pred_wkt_prob_actual.mean()),
        "actual_wicket_rate": float(df.actual_wicket.mean()),
        "runtime_seconds": time.time() - t0,
    }
    return df, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sims", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--innings", type=int, nargs="+", default=[2])
    ap.add_argument("--first-over", type=int, default=11, help="1-based first over")
    ap.add_argument("--last-over", type=int, default=20)
    args = ap.parse_args()
    con = connect()
    engine, store = SimulationEngine(), HistoryStore(con)
    df, summary = run_backtest(engine, store, innings=tuple(args.innings),
                               overs=range(args.first_over - 1, args.last_over),
                               n_sims=args.n_sims, limit=args.limit)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "strategy_backtest_decisions.csv", index=False)
    (config.REPORTS_DIR / "strategy_backtest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
