# Results

All numbers below are measured on held-out seasons (2025–2026); the model never saw them during training (train 2008–2023, validation/calibration 2024).

## Project summary (filled in)

**IPL Match Simulation & Strategy Engine** | Python, PyTorch, SQL, MLflow, FastAPI, Docker

- Designed a SQL warehouse of IPL ball-by-ball deliveries (19 seasons) with match-state features
- Built a PyTorch neural network with learned player embeddings to predict delivery outcomes (8 classes), reaching **1.61** log loss vs a **1.66** baseline, calibrated via temperature scaling
- Developed a Monte Carlo engine running **10K** match simulations per query to estimate live win probability and projected scores with **90%** confidence intervals
- Built a strategy module that ranks bowling options for each over by simulated win-probability impact, validated against **1,203** historical match decisions
- Tracked experiments with MLflow and served models via a FastAPI REST API and Streamlit dashboard, containerized with Docker and deployed with GitHub Actions CI/CD

## SQL warehouse

- 19 seasons (2008–2026), 1,243 matches, 295,557 deliveries

## Delivery-outcome model (8 classes)

| Metric | Value |
|---|---|
| Test log loss (calibrated) | 1.6077 |
| Test log loss (before temperature scaling) | 1.6093 |
| Baseline: class frequencies | 1.6629 |
| Baseline: innings × phase × wickets table | 1.6387 |
| Improvement vs frequency baseline | 3.3% |
| Fitted temperature | 1.075 |
| Classwise ECE before → after calibration | 0.0095 → 0.0089 |
| Train / val / test deliveries | 239,443 / 17,001 / 34,166 |

## Monte Carlo engine

| Metric | Value |
|---|---|
| Simulations per query | 10,000 |
| Full-match query latency (CPU) | 3.95 s |
| Mid-chase query latency (CPU) | 0.77 s |
| Held-out matches / predictions | 138 / 1093 |
| Win-probability Brier score (all checkpoints) | 0.195 (coin flip 0.250) |
| Win-probability accuracy | 69.3% |
| 90% interval coverage, first-innings total (in play) | 89.6% |

| Checkpoint | Brier | Accuracy | Score MAE | Interval coverage |
|---|---|---|---|---|
| inn1_over0 | 0.253 | 55.1% | 32.3 | 81.2% |
| inn1_over6 | 0.247 | 57.2% | 21.2 | 89.1% |
| inn1_over10 | 0.248 | 60.9% | 16.7 | 87.0% |
| inn1_over15 | 0.235 | 65.0% | 10.1 | 92.7% |
| inn2_over0 | 0.209 | 69.6% | – | – |
| inn2_over6 | 0.142 | 80.4% | – | – |
| inn2_over10 | 0.124 | 81.6% | – | – |
| inn2_over15 | 0.093 | 85.4% | – | – |

## Bowling strategy backtest

| Metric | Value |
|---|---|
| Historical decisions evaluated | 1,203 (in 138 matches) |
| Window | innings 2, overs 11–20 |
| Mean eligible options per decision | 4.55 |
| Top-1 agreement with captain | 24.8% (random 23.5%) |
| Top-2 agreement with captain | 47.4% (random 47.0%) |
| Mean win-prob gap, captain's choice vs model's best | 0.77% |
| Decisions where model's pick was worth > 2 pp | 132 |
| Pred. vs actual runs in over (chosen) | 9.98 vs 9.67 |
| Predicted vs actual wicket rate in over | 35.2% vs 31.3% |
