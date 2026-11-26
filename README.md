# IPL Match Simulation & Strategy Engine

**Python · PyTorch · SQL (DuckDB) · MLflow · FastAPI · Streamlit · Docker · GitHub Actions**

The engine simulates IPL matches ball by ball and uses those simulations to make strategy decisions. A neural network trained on every IPL delivery since 2008 predicts what happens next. A vectorised Monte Carlo engine plays the match out thousands of times from any live state. A strategy module uses the simulations to rank which bowler should bowl the next over.

Measured results are in [reports/RESULTS.md](reports/RESULTS.md), which `make report` generates.

---

## Architecture

```
Cricsheet JSON (1,243 matches, 2008–2026)
        │  ipl_engine/warehouse/ingest.py
        ▼
DuckDB warehouse ── schema.sql   (dim_match, dim_player, dim_team, dim_venue, innings, match_player, fact_delivery)
        │           features.sql (v_delivery_state: pre-ball match state via SQL window functions,
        │                         v_innings_summary, v_over_bowler)
        ▼
PyTorch DeliveryNet ── batter / bowler / venue embeddings + 19 match-state features → 8 outcome classes
        │              temporal split, MLflow sweep, temperature scaling on the validation season
        ▼
Monte Carlo engine ── N simulations advanced in lock-step: one batched forward pass per ball,
        │             strike rotation, wickets, extras, bowler quotas and selection
        ▼
Strategy module ── for each eligible bowler: force them for the next over, simulate the rest
        │          (common random numbers), rank by the bowling side's win probability
        ▼
FastAPI  (/simulate, /strategy/bowling, /matches/...)  ←→  Streamlit dashboard
        │
Docker image → GitHub Actions (ruff, pytest, build, smoke test, push to GHCR)
```

### Delivery outcomes (8 classes)
`dot · 1 · 2 · 3 · 4 · 6 · wicket · extra (wide / no-ball)`. Runs scored on extras are sampled from their empirical distribution.

### Match-state features (computed in SQL)
These are innings, balls bowled, ball in over, wickets, runs, current run rate, balls remaining, target, runs needed, required run rate, the batter's balls and runs so far, partnership runs, the bowler's balls and runs so far, season, and phase (powerplay, middle or death). The same feature function runs during training and inside the simulator, so the network sees identical inputs in both.

### Evaluation protocol
* **Model:** trained on 2008–2023, early-stopped and temperature-calibrated on 2024, and reported on 2025–2026. It is compared against a class-frequency baseline and an innings × phase × wickets lookup-table baseline.
* **Simulator:** win-probability Brier score and accuracy at 8 in-play checkpoints on every held-out match, plus empirical coverage of the projected-score interval.
* **Strategy:** every death and middle over (overs 11–20) of held-out chases where the captain had at least 2 legal options. The model's ranking is compared with the captain's actual choice and with the realised runs and wickets.

---

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
$env:PYTHONPATH = "."
python -m ipl_engine.warehouse.ingest          # download + build warehouse (~10 s)
python -m ipl_engine.model.train               # train + calibrate, logs to MLflow (~3 min CPU)
python -m ipl_engine.evaluation                # simulator evaluation on 2025–2026
python -m ipl_engine.strategy.backtest         # bowling-strategy backtest
python -m ipl_engine.report                    # writes reports/RESULTS.md
```

On Linux/macOS, `make all` runs the same pipeline.

### Serve
```powershell
uvicorn ipl_engine.api.main:app --port 8000     # http://localhost:8000/docs
streamlit run dashboard/app.py                  # http://localhost:8501
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Docker
```powershell
docker compose up --build                       # API :8000 + dashboard :8501
docker compose --profile tracking up mlflow     # MLflow UI :5000
```

---

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/model/info` | hyper-parameters, calibration temperature, test metrics |
| GET | `/matches?season=2026` | fixtures in the warehouse |
| GET | `/matches/{id}/state?innings=2&over=15` | reconstructed match state at the start of an over |
| POST | `/simulate` | win probability, projected scores and intervals |
| POST | `/strategy/bowling` | ranked bowling options for the next over |
| GET | `/matches/{id}/win-probability` | over-by-over win-probability worm |
| GET | `/teams` | franchises active in the latest season |
| GET | `/venues` | grounds used in the last three seasons |
| GET | `/players?team=...` | players active since last season (a team's regulars first) |
| GET | `/teams/{team}/lineup` | batting order and bowlers from the team's most recent match |

### Predicting a match that hasn't been played
In the dashboard, the **Predict a new match** tab sets up any fixture. Pick the two teams, the venue and the season; each XI is pre-filled from the team's latest match and can be edited. Then choose:
* **Before the match:** win probability, projected totals and who should bowl the first over.
* **Live: match in progress:** enter the score, wickets, overs, target, the batters at the crease, bowling figures and who bowled the last over. You get live win probability, the projected score range and the ranked bowling options for the next over.

Keep the data current by re-running `python -m ipl_engine.warehouse.ingest` (Cricsheet adds new matches within a day or two), and retrain once a season.

Replay a historical state:
```json
POST /simulate
{"match_id": 1535465, "innings": 2, "over": 15, "n_sims": 10000, "ci_level": 0.9}
```

Or send a custom live state, using player names as they appear on Cricsheet:
```json
POST /strategy/bowling
{
  "context": {
    "venue_id": 22, "season": 2026,
    "batting_first":  {"team": "Gujarat Titans", "batting_order": ["B Sai Sudharsan", "Shubman Gill", "..."],
                        "bowlers": ["Rashid Khan", "K Rabada", "M Prasidh Krishna", "JO Holder", "..."]},
    "batting_second": {"team": "Royal Challengers Bengaluru", "batting_order": ["V Kohli", "..."], "bowlers": ["..."]},
    "state": {"innings_no": 2, "runs": 145, "wickets": 5, "legal_balls": 96, "target": 156,
              "striker": "...", "non_striker": "...", "last_over_bowler": "K Rabada",
              "bowler_balls": {"Rashid Khan": 18, "K Rabada": 18}}
  },
  "n_sims": 2000
}
```

---

## Repository layout

```
ipl_engine/
  config.py                 paths, outcome classes, season splits
  warehouse/                schema.sql, features.sql, ingest.py
  model/                    features.py, data.py, net.py, calibration.py, train.py
  sim/                      state.py, engine.py (Monte Carlo), history.py (state reconstruction)
  strategy/                 bowling.py (ranking), backtest.py (historical validation)
  evaluation.py             simulator evaluation + latency benchmark
  report.py                 RESULTS.md generator
  api/main.py               FastAPI service
dashboard/app.py            Streamlit dashboard
artifacts/                  trained model.pt, meta.json (vocabularies, temperature), model_metrics.json
reports/                    evaluation and backtest outputs
tests/                      synthetic end-to-end tests (no network)
.github/workflows/ci.yml    lint → test → docker build → smoke test → push to GHCR
```

Data: [Cricsheet](https://cricsheet.org/), ball-by-ball IPL data, licensed under ODC-By 1.0.
