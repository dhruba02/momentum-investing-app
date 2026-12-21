# ---------------------------------------------------------------------------
# Momentum pipeline -- container image (Phase B)
# Image: <registry>.azurecr.io/momentum-pipeline:<tag>
#
# Build context = one folder holding THIS file, .dockerignore,
# requirements-docker.txt and the 7 pipeline scripts listed below.
# Runs the daily chain once (python run_all.py) and exits.
# ---------------------------------------------------------------------------
FROM python:3.11.15-slim

# Plain, unbuffered UTF-8 logs (Azure sends stdout to Log Analytics);
# no .pyc files; no pip cache; headless charts.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# 1. Packages first (this layer is reused when only the code changes)
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2. The 7 scripts of the daily run -- copied by name, nothing else
COPY run_all.py \
     eod_fetch.py \
     corporate_actions_fetch.py \
     corp_action_adjusted_price_data.py \
     momentum_pipeline.py \
     regime_check_daily.py \
     generate_report.py \
     ./

# 3. Run as a normal (non-root) user; it may write only to /app/results
#    (logs, report PDF, Excel -- temporary, gone when the job ends)
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /app/results \
 && chown -R appuser:appuser /app/results
USER appuser

CMD ["python", "run_all.py"]
