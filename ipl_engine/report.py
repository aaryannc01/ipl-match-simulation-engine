"""Collect every measured metric into reports/RESULTS.md (and the filled-in project summary)."""
from __future__ import annotations

import json

from ipl_engine import config
from ipl_engine.warehouse.ingest import connect


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def collect() -> dict:
    con = connect()
    seasons, matches, deliveries = con.execute(
        "SELECT COUNT(DISTINCT season), COUNT(*), (SELECT COUNT(*) FROM fact_delivery) FROM dim_match").fetchone()
    first, last = con.execute("SELECT MIN(season), MAX(season) FROM dim_match").fetchone()
    con.close()
    return {
        "warehouse": {"seasons": seasons, "matches": matches, "deliveries": deliveries,
                      "first_season": first, "last_season": last},
        "model": _load(config.ARTIFACT_DIR / "model_metrics.json"),
        "simulation": _load(config.REPORTS_DIR / "simulation_eval.json"),
        "strategy": _load(config.REPORTS_DIR / "strategy_backtest.json"),
    }


def render(r: dict) -> str:
    w, m, s, b = r["warehouse"], r["model"], r["simulation"], r["strategy"]
    sims_k = s["benchmark"]["n_sims"] // 1000
    ci = int(s["ci_level"] * 100)
    lines = [
        "# Results",
        "",
        "All numbers below are measured on held-out seasons "
        f"({config.TEST_SEASONS[0]}–{config.TEST_SEASONS[1]}); the model never saw them during training "
        f"(train {config.TRAIN_SEASONS[0]}–{config.TRAIN_SEASONS[1]}, validation/calibration {config.VAL_SEASONS[0]}).",
        "",
        "## Project summary (filled in)",
        "",
        "**IPL Match Simulation & Strategy Engine** | Python, PyTorch, SQL, MLflow, FastAPI, Docker",
        "",
        f"- Designed a SQL warehouse of IPL ball-by-ball deliveries ({w['seasons']} seasons) with match-state features",
        "- Built a PyTorch neural network with learned player embeddings to predict delivery outcomes (8 classes), "
        f"reaching **{m['test_log_loss']:.2f}** log loss vs a **{m['test_log_loss_baseline_frequency']:.2f}** baseline, "
        "calibrated via temperature scaling",
        f"- Developed a Monte Carlo engine running **{sims_k}K** match simulations per query to estimate live win "
        f"probability and projected scores with **{ci}%** confidence intervals",
        "- Built a strategy module that ranks bowling options for each over by simulated win-probability impact, "
        f"validated against **{b['n_decisions']:,}** historical match decisions",
        "- Tracked experiments with MLflow and served models via a FastAPI REST API and Streamlit dashboard, "
        "containerized with Docker and deployed with GitHub Actions CI/CD",
        "",
        "## SQL warehouse",
        "",
        f"- {w['seasons']} seasons ({w['first_season']}–{w['last_season']}), {w['matches']:,} matches, "
        f"{w['deliveries']:,} deliveries",
        "",
        "## Delivery-outcome model (8 classes)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Test log loss (calibrated) | {m['test_log_loss']:.4f} |",
        f"| Test log loss (before temperature scaling) | {m['test_log_loss_uncalibrated']:.4f} |",
        f"| Baseline: class frequencies | {m['test_log_loss_baseline_frequency']:.4f} |",
        f"| Baseline: innings × phase × wickets table | {m['test_log_loss_baseline_context']:.4f} |",
        f"| Improvement vs frequency baseline | {m['improvement_vs_frequency_pct']:.1f}% |",
        f"| Fitted temperature | {m['temperature']:.3f} |",
        f"| Classwise ECE before → after calibration | {m['test_ece_uncalibrated']:.4f} → {m['test_ece_calibrated']:.4f} |",
        f"| Train / val / test deliveries | {m['n_train']:,} / {m['n_val']:,} / {m['n_test']:,} |",
        "",
        "## Monte Carlo engine",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Simulations per query | {s['benchmark']['n_sims']:,} |",
        f"| Full-match query latency (CPU) | {s['benchmark']['full_match_seconds_median']:.2f} s |",
        f"| Mid-chase query latency (CPU) | {s['benchmark']['mid_chase_seconds']:.2f} s |",
        f"| Held-out matches / predictions | {s['n_matches']} / {s['n_predictions']} |",
        f"| Win-probability Brier score (all checkpoints) | {s['overall_brier']:.3f} (coin flip 0.250) |",
        f"| Win-probability accuracy | {s['overall_accuracy']:.1%} |",
        f"| {ci}% interval coverage, first-innings total (in play) | {s['first_innings_interval_coverage']:.1%} |",
        "",
        "| Checkpoint | Brier | Accuracy | Score MAE | Interval coverage |",
        "|---|---|---|---|---|",
    ]
    def _fmt(x, spec):
        return "–" if x is None or x != x else format(x, spec)

    for k, v in s["checkpoints"].items():
        lines.append(f"| {k} | {v['brier']:.3f} | {v['accuracy']:.1%} | "
                     f"{_fmt(v.get('score_mae'), '.1f')} | {_fmt(v.get('interval_coverage'), '.1%')} |")
    inn = ", ".join(map(str, b["innings"])) if isinstance(b["innings"], list) else b["innings"]
    lines += [
        "",
        "## Bowling strategy backtest",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Historical decisions evaluated | {b['n_decisions']:,} (in {b['n_matches']} matches) |",
        f"| Window | innings {inn}, overs {b['overs'][0]}–{b['overs'][1]} |",
        f"| Mean eligible options per decision | {b['mean_options_per_decision']:.2f} |",
        f"| Top-1 agreement with captain | {b['top1_agreement']:.1%} (random {b['top1_random_baseline']:.1%}) |",
        f"| Top-2 agreement with captain | {b['top2_agreement']:.1%} (random {b['top2_random_baseline']:.1%}) |",
        f"| Mean win-prob gap, captain's choice vs model's best | {b['mean_wp_gap_actual_vs_best']:.2%} |",
        f"| Decisions where model's pick was worth > 2 pp | {b['decisions_with_gap_over_2pct']} |",
        f"| Pred. vs actual runs in over (chosen) | {b['mean_pred_runs_chosen']:.2f} vs {b['mean_actual_runs_chosen']:.2f} |",
        f"| Predicted vs actual wicket rate in over | {b['mean_pred_wicket_prob']:.1%} vs {b['actual_wicket_rate']:.1%} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    r = collect()
    missing = [k for k, v in r.items() if v is None]
    if missing:
        raise SystemExit(f"Missing results for {missing}; run make train evaluate backtest first")
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "RESULTS.md").write_text(render(r), encoding="utf-8")
    (config.REPORTS_DIR / "results.json").write_text(json.dumps(r, indent=2))
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(render(r))


if __name__ == "__main__":
    main()
