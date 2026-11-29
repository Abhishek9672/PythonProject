# Stage 1: Build the 4-workspace React + TypeScript + Vite frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.12 + uv + FastAPI + DuckDB/Parquet runtime
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Kolkata

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv \
    && useradd --create-home --shell /bin/bash niftybot

WORKDIR /app
COPY pyproject.toml README.md nifty50_bot.py ./
COPY niftybot/ ./niftybot/
COPY config/ ./config/
COPY web/ ./web/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN uv pip install --system --no-cache . \
    && mkdir -p /app/data /app/docs \
    && chown -R niftybot:niftybot /app

USER niftybot
EXPOSE 8050

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8050/health || exit 1

CMD ["python", "-m", "niftybot.api_server", "--host", "0.0.0.0", "--port", "8050", "--no-browser", "--no-worker"]

# Stage 3: Portable Linux/macOS Docker test runner (`docker build --target test` / `./scripts/run_tests.sh --docker`)
FROM runtime AS test
USER root
COPY tests/ ./tests/
COPY scripts/ ./scripts/
RUN uv pip install --system --no-cache ".[dev]" && chown -R niftybot:niftybot /app
USER niftybot
HEALTHCHECK NONE
CMD ["bash", "./scripts/run_tests.sh", "--backend"]
