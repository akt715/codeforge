# Build from the codeforge/ directory:
#   docker build -f deploy/Dockerfile -t codeforge .

# --- stage 1: UI ---------------------------------------------------------
FROM node:20-alpine AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# --- stage 2: runtime ----------------------------------------------------
FROM python:3.12-slim
# git: cloning/syncing indexed repos and workflow workspaces
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY codeforge/ ./codeforge/
RUN pip install --no-cache-dir .

# served automatically by the API when present (frontend/dist next to codeforge/)
COPY --from=ui /ui/dist ./frontend/dist

ENV CODEFORGE_DATA_DIR=/data \
    CODEFORGE_API_HOST=0.0.0.0 \
    CODEFORGE_API_PORT=8100
VOLUME /data
EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import httpx; httpx.get('http://127.0.0.1:8100/api/health').raise_for_status()"

CMD ["codeforge-server"]
