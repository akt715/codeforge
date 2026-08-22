#!/usr/bin/env sh
# Cloud Run entrypoint: restore SQLite from GCS, then run the server under
# Litestream so every subsequent write is replicated back.
#
# Why this exists as a separate entrypoint rather than a flag on the normal
# one: on a VM the data dir IS the durable store and Litestream would be dead
# weight. On Cloud Run the local disk is scratch space that disappears without
# warning, so the durable store is the GCS replica and the local file is a
# cache of it. Those are different deployments, not one deployment with a
# toggle, and conflating them is how you end up with a VM that silently
# depends on a bucket.
#
# The open-admin guard and the $PORT shim are NOT duplicated here — this
# execs the normal entrypoint, which still owns both.

set -eu

: "${CODEFORGE_DATA_DIR:=/data}"
export CODEFORGE_DATA_DIR
mkdir -p "$CODEFORGE_DATA_DIR"

if [ -z "${CODEFORGE_LITESTREAM_BUCKET:-}" ]; then
    cat >&2 <<'MSG'
================================================================================
REFUSING TO START: CODEFORGE_LITESTREAM_BUCKET is not set.

This image is built for Cloud Run, where the container filesystem is scratch
space. Without a replica bucket, everything CodeForge indexes is lost at the
next restart, redeploy or scale-down — and you would find out later, not now.

Fix:
    gcloud storage buckets create gs://YOUR-BUCKET --location=YOUR-REGION
    gcloud run deploy ... --set-env-vars CODEFORGE_LITESTREAM_BUCKET=YOUR-BUCKET

If you genuinely want a throwaway instance with no persistence, use the normal
image (deploy/Dockerfile) with CODEFORGE_EPHEMERAL=1 instead.
================================================================================
MSG
    exit 1
fi

# --- restore ---------------------------------------------------------------
# -if-db-not-exists : a warm instance that still has the file keeps it.
# -if-replica-exists: the very first deploy has no replica yet; that is a
#                     clean start, not an error to crash the container over.
#
# Restoring both databases before the server binds its port matters: Cloud Run's
# startup probe is watching that port, and a half-restored database served to a
# user is worse than a slow boot.
for db in codeforge.db embedding_cache.db; do
    if [ ! -f "$CODEFORGE_DATA_DIR/$db" ]; then
        echo "litestream: restoring $db from gs://$CODEFORGE_LITESTREAM_BUCKET/$db"
        litestream restore \
            -config /etc/litestream.yml \
            -if-db-not-exists -if-replica-exists \
            "$CODEFORGE_DATA_DIR/$db" \
            || { echo "litestream: restore of $db failed" >&2; exit 1; }
    fi
done

# --- state that Litestream does NOT cover ----------------------------------
# Only SQLite is replicated. The data dir also holds, or would hold:
#
#   approval.secret          HMAC key for one-click approval links. Regenerated
#                            on every cold start unless CODEFORGE_APPROVAL_SECRET
#                            is set, which silently invalidates every link
#                            already sent. Set it.
#   secrets.json             connector credentials saved through the UI.
#   settings.overrides.json  settings changed through the UI.
#   repos/, workspaces/      git clones — genuinely re-derivable, treated as cache.
#
# The first three are configuration, so on Cloud Run they belong in Secret
# Manager as env vars, not in a file on a disk that evaporates.
if [ -z "${CODEFORGE_APPROVAL_SECRET:-}" ]; then
    echo "warning: CODEFORGE_APPROVAL_SECRET unset — approval links will break" >&2
    echo "         on every cold start. Generate one and set it via Secret Manager." >&2
fi

# --- replicate + serve -----------------------------------------------------
# `-exec` makes Litestream the parent: it forwards SIGTERM to the server and
# performs a final sync before exiting. That final sync is what turns Cloud
# Run's shutdown signal into a clean handoff instead of up to a second of lost
# writes — give it room with `--timeout` on the service (see the deploy doc).
exec litestream replicate -config /etc/litestream.yml \
    -exec /usr/local/bin/codeforge-entrypoint
