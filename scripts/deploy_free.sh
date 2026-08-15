#!/usr/bin/env bash
# Deploy CodeForge to a free cloud platform.
#
# Free tiers differ in one way that matters more than all the others put
# together: whether the filesystem survives a restart. Everything CodeForge
# knows — the knowledge base, the vectors, the jobs, the audit trail — is SQLite
# under the data dir. A platform with an ephemeral disk does not host a smaller
# CodeForge; it hosts one that forgets everything it indexed, on a schedule.
#
# So the targets below split along that line, and the script says which is which
# rather than letting you find out after ingesting a Drive.
#
#   ./scripts/deploy_free.sh check              what is installed, what is missing
#   ./scripts/deploy_free.sh secrets            generate the credentials block
#   ./scripts/deploy_free.sh local              build + run locally (rehearsal)
#   ./scripts/deploy_free.sh vm user@host       persistent  — any VM, incl. Oracle
#   ./scripts/deploy_free.sh render             ephemeral   — writes render.yaml
#   ./scripts/deploy_free.sh hfspace [dir]      ephemeral   — writes a HF Space
#
# See docs/DEPLOY-FREE-CLOUD.md for what each platform actually gives you.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

IMAGE="${CODEFORGE_IMAGE:-codeforge}"
CONTAINER="${CODEFORGE_CONTAINER:-codeforge}"
VOLUME="${CODEFORGE_VOLUME:-codeforge-data}"
PORT="${CODEFORGE_PORT:-8100}"

bold()  { printf '\033[1m%s\033[0m\n' "$*"; }
ok()    { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn()  { printf '  \033[33m!\033[0m %s\n' "$*"; }
bad()   { printf '  \033[31m✗\033[0m %s\n' "$*"; }
die()   { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have()  { command -v "$1" >/dev/null 2>&1; }

# A token is 32 random bytes. Generated here rather than left to the operator
# because "choose a strong token" reliably produces a weak one, and this is the
# only thing standing between a public URL and an anonymous admin.
gen_token() {
    if have openssl; then openssl rand -hex 32
    elif have python3; then python3 -c 'import secrets; print(secrets.token_hex(32))'
    else die "need openssl or python3 to generate a token"
    fi
}

# ---------------------------------------------------------------- check

cmd_check() {
    bold "Toolchain"
    have docker  && ok "docker $(docker --version | awk '{print $3}' | tr -d ,)" \
                 || warn "docker missing — needed for every target except 'vm' (which installs it remotely)"
    have python3 && ok "python3 $(python3 --version | awk '{print $2}')" || bad "python3 missing"
    have node    && ok "node $(node --version)" || warn "node missing — only needed to build the UI outside Docker"
    have git     && ok "git $(git --version | awk '{print $3}')" || bad "git missing"
    have ssh     && ok "ssh" || warn "ssh missing — needed for the 'vm' target"

    echo
    bold "Repository"
    [ -f pyproject.toml ] && ok "pyproject.toml" || bad "not a CodeForge checkout"
    [ -f deploy/Dockerfile ] && ok "deploy/Dockerfile" || bad "deploy/Dockerfile missing"
    [ -f deploy/entrypoint.sh ] && ok "deploy/entrypoint.sh" || bad "deploy/entrypoint.sh missing"
    if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
        warn "working tree is dirty — the image builds from what is on disk, not from HEAD"
    else
        ok "working tree clean"
    fi

    echo
    bold "What this deployment will do by default"
    echo "  LLM provider     mock      — set CODEFORGE_ANTHROPIC_API_KEY for real answers"
    echo "  Embeddings       local     — lexical hashing; matches words, not meaning"
    echo "  Vector backend   sqlite    — set CODEFORGE_VECTOR_BACKEND=sqlite-hybrid for BM25+ANN"
    echo "  Local folders    denied    — set CODEFORGE_KNOWLEDGE_LOCAL_ROOTS to index any"
    echo "  API auth         OPEN      — set CODEFORGE_AUTH_TOKEN or nothing will start"
    echo
    echo "None of these block a deploy except the last, which is refused at boot."
}

# ---------------------------------------------------------------- secrets

cmd_secrets() {
    local token; token="$(gen_token)"
    bold "Credentials — store these in your platform's secret manager, not in git"
    echo
    echo "CODEFORGE_AUTH_TOKEN=$token"
    echo
    echo "# Optional, but the deployment does little without the first two:"
    echo "CODEFORGE_LLM_PROVIDER=anthropic"
    echo "CODEFORGE_ANTHROPIC_API_KEY=sk-ant-..."
    echo "CODEFORGE_LLM_MODEL=claude-sonnet-5"
    echo
    echo "# Accurate retrieval (see README → Accurate retrieval):"
    echo "CODEFORGE_VECTOR_BACKEND=sqlite-hybrid"
    echo "CODEFORGE_EMBEDDING_PROVIDER=openai"
    echo "CODEFORGE_OPENAI_API_KEY=sk-..."
    echo
    echo "# Google Drive sources (scope drive.readonly):"
    echo "CODEFORGE_GOOGLE_DRIVE_CLIENT_ID="
    echo "CODEFORGE_GOOGLE_DRIVE_CLIENT_SECRET="
    echo "CODEFORGE_GOOGLE_DRIVE_REFRESH_TOKEN="
    echo
    echo "# Local folder sources — default-deny, so name the directories explicitly:"
    echo "CODEFORGE_KNOWLEDGE_LOCAL_ROOTS=/data/corpus"
    echo
    warn "Call the API as:  curl -H \"Authorization: Bearer $token\" https://<host>/api/health"
}

# ---------------------------------------------------------------- local

cmd_local() {
    have docker || die "docker is required for the 'local' target"
    local token="${CODEFORGE_AUTH_TOKEN:-}"
    if [ -z "$token" ]; then
        token="$(gen_token)"
        warn "no CODEFORGE_AUTH_TOKEN set — generated one for this run:"
        echo "      $token"
    fi

    bold "Building $IMAGE (multi-stage: UI then runtime)"
    docker build -f deploy/Dockerfile -t "$IMAGE" .

    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker volume create "$VOLUME" >/dev/null

    bold "Starting $CONTAINER on :$PORT"
    docker run -d --name "$CONTAINER" \
        -p "$PORT:$PORT" \
        -e PORT="$PORT" \
        -e CODEFORGE_AUTH_TOKEN="$token" \
        -e CODEFORGE_LLM_PROVIDER="${CODEFORGE_LLM_PROVIDER:-mock}" \
        -e CODEFORGE_ANTHROPIC_API_KEY="${CODEFORGE_ANTHROPIC_API_KEY:-}" \
        -e CODEFORGE_VECTOR_BACKEND="${CODEFORGE_VECTOR_BACKEND:-sqlite-hybrid}" \
        -v "$VOLUME:/data" \
        --restart unless-stopped \
        "$IMAGE"

    printf 'waiting for health'
    for _ in $(seq 1 30); do
        if curl -fsS -H "Authorization: Bearer $token" \
                "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
            echo; ok "healthy — http://127.0.0.1:$PORT"
            echo "  token: $token"
            return 0
        fi
        printf '.'; sleep 2
    done
    echo
    bad "did not become healthy in 60s — logs follow"
    docker logs --tail 40 "$CONTAINER"
    return 1
}

# ---------------------------------------------------------------- vm

# The only target that gives you a CodeForge that remembers anything. Works on
# any Ubuntu/Debian host you can ssh into; Oracle Cloud's Always Free ARM
# instance is the one that is free indefinitely rather than free for a trial.
cmd_vm() {
    local target="${1:-}"
    [ -n "$target" ] || die "usage: deploy_free.sh vm user@host"
    have ssh || die "ssh is required for the 'vm' target"

    local token="${CODEFORGE_AUTH_TOKEN:-}"
    [ -n "$token" ] || { token="$(gen_token)"; warn "generated CODEFORGE_AUTH_TOKEN: $token"; }

    bold "Checking $target"
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$target" "uname -sm" \
        || die "cannot ssh to $target (key auth required — BatchMode is on)"

    bold "Installing Docker if absent"
    ssh "$target" 'command -v docker >/dev/null 2>&1 || {
        curl -fsSL https://get.docker.com | sudo sh
        sudo usermod -aG docker "$USER"
    }'

    bold "Copying the source tree"
    # rsync over scp for the incremental case: redeploying a one-line change
    # should not re-upload node_modules-sized directories. Excludes mirror
    # .dockerignore's intent — the build only needs sources.
    if have rsync; then
        rsync -az --delete \
            --exclude '.git' --exclude '.venv' --exclude 'data' \
            --exclude 'node_modules' --exclude 'frontend/dist' \
            --exclude '__pycache__' --exclude '*.pyc' \
            ./ "$target:~/codeforge/"
    else
        warn "rsync not found — falling back to a full tar copy"
        tar --exclude='.git' --exclude='.venv' --exclude='data' \
            --exclude='node_modules' --exclude='frontend/dist' \
            --exclude='__pycache__' -czf - . \
            | ssh "$target" 'mkdir -p ~/codeforge && tar xzf - -C ~/codeforge'
    fi

    bold "Building and starting the container"
    # Env goes in a 0600 file rather than on the docker command line: anything
    # in argv is visible to every user on the box via `ps`, and the token is a
    # live admin credential.
    ssh "$target" "cat > ~/codeforge/.env.deploy <<'ENVEOF'
CODEFORGE_AUTH_TOKEN=$token
CODEFORGE_LLM_PROVIDER=${CODEFORGE_LLM_PROVIDER:-mock}
CODEFORGE_ANTHROPIC_API_KEY=${CODEFORGE_ANTHROPIC_API_KEY:-}
CODEFORGE_OPENAI_API_KEY=${CODEFORGE_OPENAI_API_KEY:-}
CODEFORGE_VECTOR_BACKEND=${CODEFORGE_VECTOR_BACKEND:-sqlite-hybrid}
CODEFORGE_EMBEDDING_PROVIDER=${CODEFORGE_EMBEDDING_PROVIDER:-local}
CODEFORGE_KNOWLEDGE_LOCAL_ROOTS=${CODEFORGE_KNOWLEDGE_LOCAL_ROOTS:-}
CODEFORGE_PUBLIC_BASE_URL=${CODEFORGE_PUBLIC_BASE_URL:-}
ENVEOF
chmod 600 ~/codeforge/.env.deploy
cd ~/codeforge
sudo docker build -f deploy/Dockerfile -t $IMAGE .
sudo docker rm -f $CONTAINER >/dev/null 2>&1 || true
sudo docker volume create $VOLUME >/dev/null
sudo docker run -d --name $CONTAINER \
    -p 80:8100 \
    --env-file ~/codeforge/.env.deploy \
    -v $VOLUME:/data \
    --restart unless-stopped \
    $IMAGE"

    echo
    ok "deployed to $target"
    echo "  health : curl -H 'Authorization: Bearer $token' http://<host>/api/health"
    echo "  logs   : ssh $target 'sudo docker logs -f $CONTAINER'"
    echo "  data   : docker volume '$VOLUME' — survives restarts and redeploys"
    echo
    warn "Port 80 is HTTP. The token travels in a header, so put TLS in front"
    warn "before this is more than a test — see docs/DEPLOY-FREE-CLOUD.md (Caddy)."
    warn "On Oracle Cloud you must also open the port in the VCN security list;"
    warn "the host firewall alone is not enough and the symptom is a silent hang."
}

# ---------------------------------------------------------------- render

cmd_render() {
    cat > render.yaml <<'EOF'
# Render blueprint for CodeForge. Commit this, then:
#   Render dashboard → New → Blueprint → pick this repository.
#
# READ THIS FIRST: Render's free plan has no persistent disk. The filesystem is
# wiped on every redeploy, restart and spin-down — and free services spin down
# after 15 minutes without traffic. Everything CodeForge indexes lives in SQLite
# under /data, so on this plan the knowledge base is a cache, not a store.
#
# That makes free Render a fine place for a demo you re-seed on boot, and the
# wrong place for anything somebody depends on. For a persistent instance use a
# VM (`deploy_free.sh vm`) or attach a Render disk on a paid plan.
services:
  - type: web
    name: codeforge
    runtime: docker
    plan: free
    dockerfilePath: ./deploy/Dockerfile
    dockerContext: .
    healthCheckPath: /api/health
    envVars:
      # Generated once by Render and kept across deploys. Without it the
      # entrypoint refuses to start rather than serve an anonymous admin API.
      - key: CODEFORGE_AUTH_TOKEN
        generateValue: true
      # Acknowledges the disk situation above; turns the warning into a log line
      # instead of a surprise.
      - key: CODEFORGE_EPHEMERAL
        value: "1"
      - key: CODEFORGE_DATA_DIR
        value: /data
      - key: CODEFORGE_VECTOR_BACKEND
        value: sqlite-hybrid
      # Set these in the dashboard, not here — sync:false keeps them out of git.
      - key: CODEFORGE_LLM_PROVIDER
        value: mock
      - key: CODEFORGE_ANTHROPIC_API_KEY
        sync: false
      - key: CODEFORGE_OPENAI_API_KEY
        sync: false
      - key: CODEFORGE_GOOGLE_DRIVE_CLIENT_ID
        sync: false
      - key: CODEFORGE_GOOGLE_DRIVE_CLIENT_SECRET
        sync: false
      - key: CODEFORGE_GOOGLE_DRIVE_REFRESH_TOKEN
        sync: false
EOF
    ok "wrote render.yaml"
    echo
    bold "Next"
    echo "  1. git add render.yaml && git commit && git push"
    echo "  2. Render → New → Blueprint → select this repo"
    echo "  3. Read CODEFORGE_AUTH_TOKEN from the service's Environment tab"
    echo
    warn "Free plan: no disk, spins down after 15 min idle, ~1 min cold start."
    warn "Indexed knowledge does not survive a spin-down. Demo only."
}

# ---------------------------------------------------------------- hf space

cmd_hfspace() {
    local dir="${1:-hf-space}"
    mkdir -p "$dir"

    # HF Spaces run the container as UID 1000 and route to port 7860 by
    # default. Both are conventions of the platform rather than of Docker, and
    # getting either wrong produces a Space that builds and then never answers.
    cat > "$dir/Dockerfile" <<'EOF'
# CodeForge on Hugging Face Spaces (Docker SDK).
#
# Build context is this directory, so the repository is cloned in. Pin the ref
# for a reproducible Space; `main` redeploys whatever is current at build time.
FROM python:3.12-slim

ARG CODEFORGE_REF=main
ARG CODEFORGE_REPO=https://github.com/akt715/codeforge.git

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates curl gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Spaces run as UID 1000; /data is not writable by it unless we make it so.
RUN useradd -m -u 1000 user
WORKDIR /app
RUN git clone --depth 1 --branch "$CODEFORGE_REF" "$CODEFORGE_REPO" . \
    && pip install --no-cache-dir ".[rag,docs]" \
    && (cd frontend && npm install && npm run build) \
    && chown -R user:user /app

RUN mkdir -p /data && chown -R user:user /data
USER user

ENV CODEFORGE_DATA_DIR=/data \
    CODEFORGE_API_HOST=0.0.0.0 \
    PORT=7860 \
    CODEFORGE_EPHEMERAL=1 \
    CODEFORGE_VECTOR_BACKEND=sqlite-hybrid
EXPOSE 7860

ENTRYPOINT ["/app/deploy/entrypoint.sh"]
EOF

    cat > "$dir/README.md" <<'EOF'
---
title: CodeForge
emoji: 🛠️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# CodeForge

Embeddable coding-agent platform with retrieval over websites, Google Drive and
local folders.

## Before this Space works

Set these under **Settings → Variables and secrets**:

| Secret | Why |
|---|---|
| `CODEFORGE_AUTH_TOKEN` | **Required.** Without it the container refuses to start, because a Space is a public URL and CodeForge leaves its API open to anonymous admins when no credentials exist. |
| `CODEFORGE_ANTHROPIC_API_KEY` | Real answers. Without it the LLM provider is `mock`. |
| `CODEFORGE_OPENAI_API_KEY` | Semantic embeddings. Without it retrieval is lexical only. |

## Storage

A free Space has **50 GB of ephemeral disk that resets on restart or pause**.
Everything CodeForge indexes is SQLite under `/data`, so the knowledge base does
not survive a restart. Treat this as a demo. Persistent storage is a paid
add-on; for a free instance that remembers things, run it on a VM instead —
see `docs/DEPLOY-FREE-CLOUD.md`.
EOF

    ok "wrote $dir/Dockerfile and $dir/README.md"
    echo
    bold "Next"
    echo "  1. Create a Space: huggingface.co/new-space → SDK: Docker → Blank"
    echo "  2. Copy both files into it and push"
    echo "  3. Settings → Variables and secrets → add CODEFORGE_AUTH_TOKEN"
    echo
    warn "Edit CODEFORGE_REPO in the Dockerfile if your fork lives elsewhere."
    warn "Free Space storage is ephemeral — indexed knowledge is lost on restart."
}

# ---------------------------------------------------------------- main

case "${1:-}" in
    check)   cmd_check ;;
    secrets) cmd_secrets ;;
    local)   cmd_local ;;
    vm)      shift; cmd_vm "$@" ;;
    render)  cmd_render ;;
    hfspace) shift; cmd_hfspace "$@" ;;
    *)
        sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
        exit 1 ;;
esac
