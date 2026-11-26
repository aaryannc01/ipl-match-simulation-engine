# One image serves both the FastAPI service (default) and the Streamlit dashboard.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ipl_engine ipl_engine
COPY dashboard dashboard
COPY artifacts artifacts
COPY reports reports

# Build the SQL warehouse from the public Cricsheet IPL archive at image build time.
RUN python -m ipl_engine.warehouse.ingest && rm -rf data/raw

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "ipl_engine.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
