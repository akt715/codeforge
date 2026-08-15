#!/usr/bin/env sh
# Container entrypoint: reconcile the platform's conventions with CodeForge's,
# then refuse to start in a configuration that would be unsafe on a public URL.
#
# This lives in the deployment layer rather than in the app on purpose. Running
# with no credentials is *correct* for local single-user development — it is why
# `codeforge-server` works with zero configuration — and putting the guard in
# `create_app()` would break that. What is unsafe is that same configuration
# bound to 0.0.0.0 on a host the internet can reach, and only the thing doing
# the deploying knows that is what is happening.

set -eu

# --- the platform's port ---------------------------------------------------
# Render, Cloud Run, Hugging Face Spaces and Heroku-likes all inject $PORT and
# expect the process to bind it. CodeForge reads CODEFORGE_API_PORT (pydantic
# env_prefix), so without this shim the container listens on 8100, the platform
# health-checks the port it assigned, gets nothing, and reports a deploy failure
# with no error in the log — the most confusing possible outcome.
if [ -n "${PORT:-}" ]; then
    CODEFORGE_API_PORT="$PORT"
    export CODEFORGE_API_PORT
fi

: "${CODEFORGE_API_HOST:=0.0.0.0}"
: "${CODEFORGE_API_PORT:=8100}"
: "${CODEFORGE_DATA_DIR:=/data}"
export CODEFORGE_API_HOST CODEFORGE_API_PORT CODEFORGE_DATA_DIR

# --- the open-admin guard --------------------------------------------------
# With no auth_token and no API keys, `auth()` in codeforge/api/app.py assigns
# every caller actor="anonymous", role="admin". On a public URL that is not a
# weak password — it is no password, with admin rights, including the routes
# that read and write settings and API keys.
#
# Checked against the *database* as well as the env var, because creating the
# first API key through the UI is the other way to turn enforcement on, and a
# deployment that did that should not be told to set a token it does not need.
if [ -z "${CODEFORGE_AUTH_TOKEN:-}" ] && [ "${CODEFORGE_ALLOW_OPEN:-0}" != "1" ]; then
    keys=$(python - <<'PY' 2>/dev/null || echo 0
import os, sqlite3
db = os.path.join(os.environ.get("CODEFORGE_DATA_DIR", "/data"), "codeforge.db")
try:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    print(con.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0])
except Exception:
    print(0)
PY
)
    if [ "$keys" = "0" ]; then
        cat >&2 <<'EOF'
================================================================================
REFUSING TO START: this deployment would be open to anonymous admins.

CodeForge leaves its API unauthenticated when no credentials are configured —
correct for local development, unsafe on a public URL. As deployed right now,
anyone who finds this host could read every knowledge scope, change settings,
and mint API keys.

Fix (pick one):

  1. Set a token — the usual answer:
         CODEFORGE_AUTH_TOKEN=$(openssl rand -hex 32)
     Then call the API with:  Authorization: Bearer <token>

  2. Create an API key first, then redeploy. Enforcement turns on as soon as
     one key exists, and keys carry roles (viewer < operator < admin).

  3. Genuinely want it open — a throwaway demo on a URL nobody has, with no
     real data in it:
         CODEFORGE_ALLOW_OPEN=1
================================================================================
EOF
        exit 1
    fi
fi

# --- ephemeral-disk warning ------------------------------------------------
# Not fatal: a stateless demo that re-seeds on boot is a legitimate way to run
# this. But everything CodeForge knows lives under the data dir in SQLite, so
# on a platform with no persistent disk the knowledge base is gone at the next
# restart — and discovering that after ingesting a Drive is a bad afternoon.
if [ "${CODEFORGE_EPHEMERAL:-0}" = "1" ]; then
    echo "note: CODEFORGE_EPHEMERAL=1 — $CODEFORGE_DATA_DIR is not persistent." >&2
    echo "      Indexed knowledge will be lost on restart, redeploy or spin-down." >&2
fi

mkdir -p "$CODEFORGE_DATA_DIR"

echo "CodeForge starting on ${CODEFORGE_API_HOST}:${CODEFORGE_API_PORT} (data: ${CODEFORGE_DATA_DIR})"
exec codeforge-server
