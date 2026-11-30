# ==============================================================================
# Stage 1: Builder — compile/install Python dependencies into an isolated venv
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==============================================================================
# Stage 2: Runtime — minimal non-root production image for cloud deployment
# ==============================================================================
FROM python:3.11-slim AS runtime

# libgomp1 is required at runtime by LightGBM OpenMP multi-threading
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for container security compliance (Cloud Run, ECS, AKS, Render)
RUN groupadd --system appuser && \
    useradd --system --gid appuser --create-home --home-dir /home/appuser appuser

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app:/app/src" \
    HOME="/home/appuser" \
    MPLCONFIGDIR="/tmp/matplotlib" \
    PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_THEME_BASE=dark

WORKDIR /app

# Copy application runtime files and pre-trained artifacts
COPY --chown=appuser:appuser app.py ./app.py
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser views/ ./views/
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser reports/ ./reports/

# Ensure runtime data/figure directories exist and are writable by appuser
RUN mkdir -p /app/data/raw /app/data/interim /app/data/processed /app/reports/figures && \
    chown -R appuser:appuser /app/data /app/reports

USER appuser

EXPOSE 8501

# Dependency-free healthcheck using Python stdlib; respects dynamic cloud $PORT
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://127.0.0.1:{p}/_stcore/health', timeout=3)" || exit 1

# Use exec so PID 1 receives SIGTERM gracefully; binds to 0.0.0.0:$PORT for Render/Cloud Run/Railway/Fly
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true --browser.gatherUsageStats=false"]
