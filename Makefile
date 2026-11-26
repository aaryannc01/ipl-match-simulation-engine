PY ?= python
export PYTHONPATH := .
export MLFLOW_DISABLE_AGENT_HINT := 1

.PHONY: setup warehouse train evaluate backtest report all test lint api dashboard mlflow-ui docker up

setup:
	$(PY) -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements-dev.txt

warehouse:            ## download Cricsheet IPL data and build the DuckDB warehouse
	$(PY) -m ipl_engine.warehouse.ingest

train:                ## train + calibrate the delivery model (logs to MLflow)
	$(PY) -m ipl_engine.model.train

evaluate:             ## held-out win-probability / score-interval evaluation + latency benchmark
	$(PY) -m ipl_engine.evaluation --n-sims 2000

backtest:             ## validate bowling strategy against historical decisions
	$(PY) -m ipl_engine.strategy.backtest --n-sims 1000

report:               ## write reports/RESULTS.md from the metric files
	$(PY) -m ipl_engine.report

all: warehouse train evaluate backtest report

test:
	$(PY) -m pytest

lint:
	ruff check .

api:
	uvicorn ipl_engine.api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/app.py

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker:
	docker build -t ipl-engine:local .

up:
	docker compose up --build
