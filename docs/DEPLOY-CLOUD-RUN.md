# Deploying CodeForge on Google Cloud Run

*Companion to [DEPLOY-FREE-CLOUD.md](DEPLOY-FREE-CLOUD.md), which lists Cloud Run
as "not a drop-in for SQLite." This document is how you make it one.*

## The problem, precisely

CodeForge keeps everything in SQLite under `data_dir` — knowledge, vectors,
jobs, audit trail, API keys. Cloud Run gives you a container filesystem that is
**scratch space**: it is wiped on every restart, redeploy and scale-down, and
there is no persistent disk to attach.

So a naive Cloud Run deployment is not a smaller CodeForge. It is one that
forgets everything it indexed, on a schedule you do not control.

The fix is to invert which copy is authoritative. **GCS holds the durable
database; the local file is a working copy of it.** [Litestream](https://litestream.io)
tails each database's write-ahead log and ships frames to a bucket about once a
second; on boot, the container restores from that bucket before the server
binds its port. SQLite gets the local disk it needs for correct locking, and
the durability lives somewhere Cloud Run cannot delete.

This works because CodeForge already opens every connection with
`PRAGMA journal_mode=WAL` ([codeforge/db.py:513](../codeforge/db.py#L513),
[codeforge/vector/embeddings.py:83](../codeforge/vector/embeddings.py#L83)),
which is Litestream's hard requirement.

## The constraint that follows: exactly one instance

Litestream assumes a single writer. Two Cloud Run instances replicating to the
same bucket path will corrupt the replica, and two instances writing to
*different* local copies of the same database will silently diverge — each one
serving answers from a knowledge base the other has never seen.

That means `--min-instances=1 --max-instances=1`, and it means you are not
using Cloud Run as an autoscaler. Size the single instance to your real load.

## What is and isn't replicated

| In the data dir | Handled how |
|---|---|
| `codeforge.db` | Replicated to GCS by Litestream |
| `embedding_cache.db` | Replicated — cheaper than re-paying your embedding provider |
| `approval.secret` | **Move to `CODEFORGE_APPROVAL_SECRET`** — see below |
| `secrets.json` | Connector credentials set through the UI — move to env/Secret Manager |
| `settings.overrides.json` | Settings changed through the UI — move to env |
| `repos/`, `workspaces/` | Git clones. Genuinely re-derivable; treated as cache |

The three configuration files are the trap. They are written to the data dir on
first use and are *not* SQLite, so Litestream does not see them.
`approval.secret` is the one that bites: it is auto-generated per boot when
unset ([codeforge/approvals.py:40](../codeforge/approvals.py#L40)), so without
an explicit value **every one-click approval link you have already sent stops
verifying after the next cold start**. Set it once, from Secret Manager.

## Sizing: the in-memory filesystem

Cloud Run's container filesystem is in-memory, so **every byte of your SQLite
database counts against the instance's memory limit.** This is the sizing
mistake that produces a service which boots fine, ingests for twenty minutes,
and then dies with a memory error.

Your current dev data dir is 479 MB (`codeforge.db`) + 73 MB
(`embedding_cache.db`). Budget the database, the WAL, the Python process, and
ingest headroom — start at `--memory 4Gi --cpu 2` and watch the metric.

Also note `--no-cpu-throttling` is required, not optional: the `FlowScheduler`
started at [codeforge/container.py:347](../codeforge/container.py#L347) and the
background crawl/ingest jobs run between requests. With CPU throttled to
request-handling only, scheduled syncs quietly never fire and Litestream cannot
replicate while idle.

---

## Setup

### 1. Project, bucket, registry

```bash
PROJECT=your-project
REGION=us-central1
BUCKET=${PROJECT}-codeforge-state

gcloud config set project $PROJECT
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com

# Versioning is the undo button for a bad ingest or an accidental delete.
gcloud storage buckets create gs://$BUCKET --location=$REGION --uniform-bucket-level-access
gcloud storage buckets update gs://$BUCKET --versioning

gcloud artifacts repositories create codeforge \
    --repository-format=docker --location=$REGION
```

### 2. A service account with only what it needs

```bash
gcloud iam service-accounts create codeforge-run \
    --display-name="CodeForge Cloud Run"

SA=codeforge-run@${PROJECT}.iam.gserviceaccount.com

# Litestream needs to read and write its own replica, and nothing else.
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
    --member="serviceAccount:$SA" --role=roles/storage.objectAdmin
```

Litestream's GCS replica uses Application Default Credentials, which on Cloud
Run is this service account. No key file, no `CODEFORGE_GCP_SERVICE_ACCOUNT_JSON`.

### 3. Secrets

The API is open to anonymous admins when no credentials are configured — the
entrypoint refuses to boot rather than let that reach a public URL, so you need
at least the first of these.

```bash
printf '%s' "$(openssl rand -hex 32)" | \
    gcloud secrets create codeforge-auth-token --data-file=-
printf '%s' "$(openssl rand -hex 32)" | \
    gcloud secrets create codeforge-approval-secret --data-file=-
printf '%s' "sk-ant-..." | \
    gcloud secrets create codeforge-anthropic-key --data-file=-

for s in codeforge-auth-token codeforge-approval-secret codeforge-anthropic-key; do
    gcloud secrets add-iam-policy-binding $s \
        --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor
done
```

### 4. Build

```bash
gcloud builds submit --config deploy/cloudbuild.yaml \
    --substitutions _REGION=$REGION,_REPO=codeforge
```

### 5. Deploy

```bash
gcloud run deploy codeforge \
  --image=$REGION-docker.pkg.dev/$PROJECT/codeforge/codeforge:latest \
  --region=$REGION \
  --service-account=$SA \
  --execution-environment=gen2 \
  --min-instances=1 --max-instances=1 \
  --no-cpu-throttling \
  --cpu=2 --memory=4Gi \
  --concurrency=40 \
  --timeout=3600 \
  --port=8080 \
  --set-env-vars=CODEFORGE_LITESTREAM_BUCKET=$BUCKET \
  --set-env-vars=CODEFORGE_DATA_DIR=/data \
  --set-env-vars=CODEFORGE_VECTOR_BACKEND=sqlite-hybrid \
  --set-env-vars=CODEFORGE_LLM_PROVIDER=anthropic \
  --set-env-vars=CODEFORGE_LLM_MODEL=claude-sonnet-5 \
  --set-secrets=CODEFORGE_AUTH_TOKEN=codeforge-auth-token:latest \
  --set-secrets=CODEFORGE_APPROVAL_SECRET=codeforge-approval-secret:latest \
  --set-secrets=CODEFORGE_ANTHROPIC_API_KEY=codeforge-anthropic-key:latest \
  --no-allow-unauthenticated
```

Then set the public URL so share links and notifications resolve:

```bash
URL=$(gcloud run services describe codeforge --region=$REGION --format='value(status.url)')
gcloud run services update codeforge --region=$REGION \
    --set-env-vars=CODEFORGE_PUBLIC_BASE_URL=$URL
```

Flags worth understanding rather than pasting:

- **`--timeout=3600`** — the request timeout, and CodeForge's ndjson streams
  ([codeforge/api/app.py:1959](../codeforge/api/app.py#L1959)) are long-lived.
  The default 5 minutes cuts a long ingest stream off mid-job.
- **`--concurrency=40`** — one instance serves all traffic, so this is your
  real concurrency ceiling, not a per-instance hint.
- **`--no-allow-unauthenticated`** — puts IAM in front of the service. Belt and
  braces with `CODEFORGE_AUTH_TOKEN`; drop it only if you need the widget or a
  share link reachable from a browser without a Google identity.

---

## Redeploying without corrupting the replica

**This is the sharp edge of the whole design.** Cloud Run overlaps revisions
during a rollout: the new instance starts before the old one drains. For a
stateless service that is the point. Here it means two Litestream processes
briefly replicating to the same bucket path.

For a single-instance service, take the few seconds of downtime instead:

```bash
# 1. Stop the writer, and wait for it to actually be gone.
gcloud run services update codeforge --region=$REGION --min-instances=0
gcloud run services update-traffic codeforge --region=$REGION --to-latest
sleep 60

# 2. Deploy, then bring the single instance back.
gcloud run deploy codeforge --region=$REGION \
    --image=$REGION-docker.pkg.dev/$PROJECT/codeforge/codeforge:latest
gcloud run services update codeforge --region=$REGION --min-instances=1
```

Litestream performs a final sync on `SIGTERM` — that is why the entrypoint runs
the server via `litestream replicate -exec` rather than backgrounding it. Give
that sync room with a shutdown grace period, and never `--force` a revision
deletion while an instance is live.

## Verifying

```bash
TOKEN=$(gcloud secrets versions access latest --secret=codeforge-auth-token)
URL=$(gcloud run services describe codeforge --region=$REGION --format='value(status.url)')

curl -fsS -H "Authorization: Bearer $TOKEN" $URL/api/health
curl -fsS -H "Authorization: Bearer $TOKEN" $URL/api/knowledge/retrieval
curl -fsS -o /dev/null -w '%{http_code}\n' $URL/api/settings   # expect 401
gcloud storage ls -r gs://$BUCKET          # generations should appear within ~a minute
```

Probe `/api/settings` rather than `/api/health` for that last one: health is
deliberately unauthenticated so platform probes can reach it, so a 200 there is
correct and tells you nothing. `/api/settings`, `/api/keys` and
`/api/knowledge/retrieval` all return 401 without a token on a correctly
configured deployment.

Then verify the thing that actually matters — that state survives:

```bash
# ingest something, then force a cold start and confirm it is still there
gcloud run services update codeforge --region=$REGION --min-instances=0
sleep 90
gcloud run services update codeforge --region=$REGION --min-instances=1
curl -fsS -H "Authorization: Bearer $TOKEN" $URL/api/knowledge/retrieval
```

Do this once, deliberately, before you index anything you care about. A
replication setup that was never tested by an actual restart is a backup that
was never tested by an actual restore.

## Restoring by hand

```bash
litestream restore -o ./codeforge.db gs://$BUCKET/codeforge.db
litestream restore -o ./rollback.db -timestamp 2026-08-22T09:00:00Z \
    gs://$BUCKET/codeforge.db
```

The second form is the point of `retention: 24h` in
[deploy/litestream.yml](../deploy/litestream.yml): point-in-time recovery to
before a bad ingest, not just the latest state.

## Two things not to do

**Do not mount the database on a GCS FUSE volume.** Cloud Run supports Cloud
Storage volume mounts, and it looks like exactly the answer. It is not: gcsfuse
does not implement the byte-range locking SQLite relies on, so the failure mode
is a corrupted database rather than an error at mount time. A FUSE mount is
fine for artifacts and seed corpora — not for a live SQLite file.

**Filestore works but is priced for a different problem.** An NFS volume mount
gives real POSIX semantics, but Filestore's minimum instance is ~1 TiB, which is
a few hundred dollars a month to hold a 500 MB database. If you get there,
compare against a Compute Engine VM with a persistent disk.

## What this costs

One `--cpu=2 --memory=4Gi` instance pinned on with CPU always allocated is a
24/7 billed instance, not a scale-to-zero service — the free tier's request
allowance does not apply to it. Price it against a comparable always-on VM
before committing, and cut to `--cpu=1 --memory=2Gi` if your database is well
under the 552 MB this one is.

## What has been verified

The image and the persistence design were exercised locally on 2026-08-22
(arm64, Litestream v0.3.13, a `file` replica standing in for GCS):

- The image builds, and the UI is served at `/` — this required fixing where
  the bundle is copied, since `create_app()` resolves it inside the *installed*
  package and the build-directory copy was never found.
- Litestream restored both databases at boot, replicated writes, and performed
  its final sync on `SIGTERM`.
- A conversation created through the API survived `docker stop` + `docker rm`
  (destroying the container filesystem entirely) and came back byte-identical
  in a fresh container that had only the replica to work from.
- Every real API route returns 401 without a token; `/api/health` and
  `/metrics` are unauthenticated by design.
- The no-bucket guard exits 1 with an explanatory message.

Not yet exercised against real GCP: the GCS replica type, Cloud Build, and the
`gcloud run deploy` flags. Restore ordering is worth knowing before you debug a
failed boot — the entrypoint restores *before* the auth guard runs, because
that guard consults the restored database for existing API keys. So a bad
bucket or a missing IAM binding surfaces as a restore error, not an auth error.
