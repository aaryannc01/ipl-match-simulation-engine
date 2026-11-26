"""Evaluate the Monte Carlo engine on held-out seasons.

* Win probability: Brier score / log loss / accuracy at fixed checkpoints vs. naive baselines.
* Projected first-innings score: MAE and empirical coverage of the stated interval.
* Throughput: wall-clock latency of a full-match query.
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
from ipl_engine.warehouse.ingest import connect

CHECKPOINTS = [(1, 0), (1, 6), (1, 10), (1, 15), (2, 0), (2, 6), (2, 10), (2, 15)]


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p), 1e-4, 1 - 1e-4)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(engine: SimulationEngine, store: HistoryStore, n_sims: int, ci_level: float,
             limit: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    seasons = config.TEST_SEASONS
    matches = pd.concat([store.list_matches(s) for s in range(seasons[0], seasons[1] + 1)])
    matches = matches[matches.result == "normal"]          # exclude ties / no result for win labels
    if limit:
        matches = matches.head(limit)
    rows = []
    for m in matches.itertuples():
        first_won = int(m.winner == m.team_first)
        for inn, ov in CHECKPOINTS:
            if store.actual_over(int(m.match_id), inn, ov) is None:
                continue
            ctx = store.context_at(int(m.match_id), inn, ov)
            res = engine.simulate(ctx, n_sims=n_sims, seed=seed, ci_level=ci_level)
            p_first = res["win_prob_batting"] if inn == 1 else res["win_prob_bowling"]
            lo, hi = res["first_innings"]["interval"]
            rows.append({
                "match_id": m.match_id, "innings": inn, "over": ov, "first_won": first_won,
                "p_first_win": p_first, "first_total": m.first_total,
                "proj_first_mean": res["first_innings"]["projected_mean"],
                "ci_lo": lo, "ci_hi": hi,
                "covered": lo <= m.first_total <= hi,
                "runs_now": ctx.state.runs, "wickets_now": ctx.state.wickets,
            })
    df = pd.DataFrame(rows)

    per_cp = {}
    for (inn, ov), g in df.groupby(["innings", "over"]):
        key = f"inn{inn}_over{ov}"
        per_cp[key] = {
            "n": int(len(g)),
            "brier": brier(g.p_first_win, g.first_won),
            "log_loss": logloss(g.p_first_win, g.first_won),
            "accuracy": float(((g.p_first_win > 0.5) == g.first_won).mean()),
            "brier_coinflip": 0.25,
        }
        if inn == 1:
            per_cp[key].update({
                "score_mae": float((g.proj_first_mean - g.first_total).abs().mean()),
                "interval_coverage": float(g.covered.mean()),
                "mean_interval_width": float((g.ci_hi - g.ci_lo).mean()),
            })
    first_inn = df[df.innings == 1]
    # In-play baseline: logistic-free heuristic using base rate of batting-first wins in training
    summary = {
        "n_matches": int(df.match_id.nunique()),
        "n_predictions": int(len(df)),
        "n_sims_per_query": n_sims,
        "ci_level": ci_level,
        "overall_brier": brier(df.p_first_win, df.first_won),
        "overall_log_loss": logloss(df.p_first_win, df.first_won),
        "overall_accuracy": float(((df.p_first_win > 0.5) == df.first_won).mean()),
        "in_play_brier_excl_prematch": brier(df[(df.innings == 2) | (df.over > 0)].p_first_win,
                                             df[(df.innings == 2) | (df.over > 0)].first_won),
        "first_innings_interval_coverage": float(first_inn[first_inn.over > 0].covered.mean()),
        "first_innings_interval_coverage_all": float(first_inn.covered.mean()),
        "checkpoints": per_cp,
    }
    # Reliability table
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(df.p_first_win, bins) - 1, 0, 9)
    summary["reliability"] = [
        {"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int((idx == b).sum()),
         "mean_pred": float(df.p_first_win[idx == b].mean()), "observed": float(df.first_won[idx == b].mean())}
        for b in range(10) if (idx == b).any()
    ]
    return df, summary


def benchmark(engine: SimulationEngine, store: HistoryStore, n_sims: int, repeats: int = 3) -> dict:
    mid = int(store.list_matches(config.TEST_SEASONS[1]).match_id.iloc[0])
    ctx = store.context_at(mid, 1, 0)
    engine.simulate(ctx, n_sims=1000, seed=0)  # warm-up
    times = []
    for r in range(repeats):
        t = time.perf_counter()
        engine.simulate(ctx, n_sims=n_sims, seed=r)
        times.append(time.perf_counter() - t)
    ctx2 = store.context_at(mid, 2, 10)
    t = time.perf_counter()
    engine.simulate(ctx2, n_sims=n_sims, seed=0)
    mid_chase = time.perf_counter() - t
    return {"n_sims": n_sims, "full_match_seconds_median": float(np.median(times)),
            "full_match_sims_per_second": float(n_sims / np.median(times)),
            "mid_chase_seconds": mid_chase}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sims", type=int, default=2000)
    ap.add_argument("--ci-level", type=float, default=0.90)
    ap.add_argument("--bench-sims", type=int, default=10_000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    con = connect()
    engine, store = SimulationEngine(), HistoryStore(con)
    bench = benchmark(engine, store, args.bench_sims)
    print("benchmark", bench)
    df, summary = evaluate(engine, store, args.n_sims, args.ci_level, args.limit)
    summary["benchmark"] = bench
    config.REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "simulation_eval_predictions.csv", index=False)
    (config.REPORTS_DIR / "simulation_eval.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("checkpoints", "reliability")}, indent=2))


if __name__ == "__main__":
    main()
