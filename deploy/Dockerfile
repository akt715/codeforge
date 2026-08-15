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

# Extras to install. Defaults to the set that makes a knowledge deployment
# actually work: `rag` (sqlite-vec ANN + real token counting) and `docs` (PDF,
# Word, Excel, PowerPoint parsers). Without `docs` a folder of .docx indexes to
# nothing but a named skip — correct behaviour, and a confusing first
# impression on a server nobody is watching the logs of.
# Build a minimal image with:  --build-arg CODEFORGE_EXTRAS=""
ARG CODEFORGE_EXTRAS="rag,docs"
RUN if [ -n "$CODEFORGE_EXTRAS" ]; then \
        pip install --no-cache-dir ".[$CODEFORGE_EXTRAS]"; \
    else \
        pip install --no-cache-dir .; \
    fi

# served automatically by the API when present (frontend/dist next to codeforge/)
COPY --from=ui /ui/dist ./frontend/dist
COPY deploy/entrypoint.sh /usr/local/bin/codeforge-entrypoint
RUN chmod +x /usr/local/bin/codeforge-entrypoint

ENV CODEFORGE_DATA_DIR=/data \
    CODEFORGE_API_HOST=0.0.0.0 \
    CODEFORGE_API_PORT=8100
VOLUME /data
EXPOSE 8100

# Reads the port from the env rather than hard-coding 8100: on a platform that
# injects $PORT the entrypoint rebinds, and a health check still pointed at
# 8100 would fail a container that is serving perfectly well.
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import os,httpx; httpx.get(f\"http://127.0.0.1:{os.environ.get('CODEFORGE_API_PORT','8100')}/api/health\").raise_for_status()"

ENTRYPOINT ["/usr/local/bin/codeforge-entrypoint"]
