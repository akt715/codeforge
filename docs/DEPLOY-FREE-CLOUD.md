# Deploying CodeForge on a free cloud platform

*Verified August 2026. Free tiers change often and several changed this year —
re-check the pricing pages before relying on any number here.*

## The one thing that decides everything

CodeForge keeps **all** of its state in SQLite under `data_dir`: the knowledge
base, the vectors, the crawl and sync manifests, the jobs, the audit trail, the
API keys. There is no external database to point at.

So the only question that matters when picking a free platform is **does the
filesystem survive a restart?** A platform with an ephemeral disk does not host
a smaller CodeForge. It hosts one that forgets everything it indexed, on a
schedule you do not control.

That splits the options into two genuinely different deployments, and it is
worth deciding which you are doing *before* you spend an hour ingesting a Drive.

## What is actually free, August 2026

| Platform | Free now? | Persistent disk | Verdict for CodeForge |
|---|---|---|---|
| **Oracle Cloud Always Free** | Yes, indefinitely | **Yes** — 200 GB block storage | **The only genuinely free option that remembers anything.** 2 OCPU / 12 GB ARM. |
| **Render** | Yes — 750 instance-hours/mo | No — ephemeral | Demo only. Spins down after 15 min idle; ~1 min cold start. |
| **Hugging Face Spaces** | Yes | No — 50 GB ephemeral, resets on restart | Demo only. Persistent storage is a paid add-on from $5/mo. |
| **Google Cloud Run** | Yes — 2M req, 180k vCPU-s, 360k GiB-s/mo | No — stateless containers | Not free in practice for CodeForge: needs a pinned always-on instance. Workable with SQLite replicated to GCS — see [DEPLOY-CLOUD-RUN.md](DEPLOY-CLOUD-RUN.md). |
| **Fly.io** | **No** | n/a | Free tier ended. New orgs get a 2 VM-hour / 7-day trial. Legacy accounts keep old allowances. |
| **Koyeb** | **No, for new users** | n/a | Free Starter tier closed to signups after the Mistral acquisition (Feb 2026). |

Two things to note, because they changed recently and older guides get them
wrong: **Oracle halved the Always Free ARM allowance on 15 June 2026**, from
4 OCPU / 24 GB to 2 OCPU / 12 GB — still ample for CodeForge — and **Fly.io no
longer has a free tier at all**, which is what most "free Docker hosting" posts
still recommend.

## Recommendation

- **You want a CodeForge that remembers what it indexed** → Oracle Cloud Always
  Free, or any VM you can SSH into. Use `deploy_free.sh vm`.
- **You want a public demo and will re-seed it** → Render or a HF Space. Use
  `deploy_free.sh render` / `hfspace`.

---

## Before anything: the API is open by default

This is the part to get right, and it is not obvious from the outside.

`auth()` in [`codeforge/api/app.py`](../codeforge/api/app.py) resolves a caller
like this: a valid `auth_token` or API key gets its role; **and if no
credentials are configured at all, the caller becomes `actor="anonymous",
role="admin"`.** That is deliberate and correct for local single-user
development — it is why `codeforge-server` works with zero configuration — and
it is catastrophic on a public URL. An anonymous admin can read every knowledge
scope, change settings, and mint API keys.

`deploy/entrypoint.sh` therefore **refuses to start** unless one of these is
true:

1. `CODEFORGE_AUTH_TOKEN` is set (the usual answer), **or**
2. at least one API key already exists in the database, **or**
3. `CODEFORGE_ALLOW_OPEN=1` is set, an explicit "yes, I mean it".

The guard lives in the deployment layer, not in `create_app()`, on purpose:
running open is legitimate locally, and moving the check into the app would
break that. What is unsafe is that same configuration bound to `0.0.0.0` on a
host the internet can reach — and only the thing doing the deploying knows that
is what is happening.

```bash
./scripts/deploy_free.sh secrets     # generates a token + the full env block
```

Related, and worth knowing before you index anything sensitive: **shared chat
links are unauthenticated by design** (ADR 0007), and **retrieval is not
permission-aware** — anything indexed is readable by everyone who can reach its
scope. Google Drive's own sharing rules do not survive ingestion.

---

## Path A — Oracle Cloud Always Free (persistent)

### 1. Create the instance

1. Sign up at [cloud.oracle.com](https://cloud.oracle.com). A card is required
   for identity verification; Always Free resources are not charged to it.
   Pick your home region carefully — **it cannot be changed later**, and ARM
   capacity varies by region.
2. **Compute → Instances → Create instance.**
   - Image: **Ubuntu 24.04**
   - Shape: **VM.Standard.A1.Flex**, 2 OCPU / 12 GB (the current Always Free
     ceiling)
   - Add your SSH public key.
3. If you get *"Out of host capacity"* — common for ARM — try another
   availability domain or region, or retry later. It is a real capacity limit,
   not an account problem.

### 2. Open the port

Oracle blocks inbound traffic in **two** places, and forgetting the second is
the single most common way this deployment appears to hang with no error:

```bash
# On the instance — Oracle's Ubuntu images ship with restrictive iptables
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

Then in the console: **Networking → Virtual Cloud Networks → your VCN →
Security Lists → Default → Add Ingress Rule**, source `0.0.0.0/0`, TCP,
destination ports 80 and 443.

### 3. Deploy

```bash
export CODEFORGE_AUTH_TOKEN=$(openssl rand -hex 32)
export CODEFORGE_ANTHROPIC_API_KEY=sk-ant-...        # optional but recommended
export CODEFORGE_VECTOR_BACKEND=sqlite-hybrid

./scripts/deploy_free.sh vm ubuntu@<your-instance-ip>
```

The script installs Docker if missing, rsyncs the tree (excluding `.git`,
`.venv`, `data`, `node_modules`), builds the image, and runs it with a named
volume and `--restart unless-stopped`. Credentials go into a `0600` env file
rather than onto the `docker run` command line — anything in argv is visible to
every user on the box via `ps`, and the token is a live admin credential.

Redeploying is the same command; rsync makes it incremental.

### 4. Add TLS

Port 80 is plain HTTP and the token travels in a header, so do this before the
deployment is more than a test:

```bash
# On the instance, with a DNS A record already pointing at it
sudo docker run -d --name caddy --restart unless-stopped \
  --network host \
  -v caddy-data:/data \
  caddy:2 caddy reverse-proxy --from codeforge.example.com --to 127.0.0.1:80
```

Caddy obtains and renews a Let's Encrypt certificate automatically. Then set
`CODEFORGE_PUBLIC_BASE_URL=https://codeforge.example.com` so share links and
notifications point at the right host.

---

## Path B — Render (ephemeral demo)

```bash
./scripts/deploy_free.sh render     # writes render.yaml
git add render.yaml && git commit -m "Add Render blueprint" && git push
```

Then **Render → New → Blueprint → select the repository**. The blueprint sets
`generateValue: true` for `CODEFORGE_AUTH_TOKEN`, so Render mints one and keeps
it across deploys; read it from the service's Environment tab. Keys marked
`sync: false` are set in the dashboard and stay out of git.

What you are getting on the free plan:

- **No persistent disk.** The filesystem is wiped on every redeploy, restart
  and spin-down.
- **Spins down after 15 minutes without traffic**, with roughly a one-minute
  cold start on the next request.
- 750 instance-hours per month.

The blueprint sets `CODEFORGE_EPHEMERAL=1`, which turns that into a log line at
boot instead of a surprise later.

If you need the demo to have content, add a seed step — ingest from a URL or a
committed corpus at startup — rather than expecting an ingest to survive.

---

## Path C — Hugging Face Spaces (ephemeral demo)

```bash
./scripts/deploy_free.sh hfspace ./hf-space
```

Creates a Docker-SDK Space that clones the repo, installs `.[rag,docs]`, builds
the UI, and runs the same entrypoint. Two platform conventions are handled that
otherwise produce a Space which builds and then never answers: it listens on
**port 7860**, and it runs as **UID 1000**, which is why `/data` is `chown`ed.

Create a Space (SDK: Docker, Blank), push both files, then set
`CODEFORGE_AUTH_TOKEN` under **Settings → Variables and secrets**. Without it
the container refuses to start — a Space is a public URL.

Free Spaces get 50 GB of ephemeral disk that resets on restart or pause.

---

## Configuration reference

| Variable | Default | Why you would set it |
|---|---|---|
| `CODEFORGE_AUTH_TOKEN` | *(empty)* | **Required to boot in a container.** Without it the API is open to anonymous admins. |
| `PORT` | — | Injected by Render / Cloud Run / Spaces. The entrypoint maps it to `CODEFORGE_API_PORT`. |
| `CODEFORGE_API_HOST` | `127.0.0.1` | Must be `0.0.0.0` in a container. The image sets it. |
| `CODEFORGE_DATA_DIR` | `/data` | Everything lives here. Mount a volume at this path. |
| `CODEFORGE_LLM_PROVIDER` | `mock` | `anthropic` for real answers. Boots fine as `mock` — it just does nothing useful. |
| `CODEFORGE_ANTHROPIC_API_KEY` | *(empty)* | Required by the `anthropic` provider. |
| `CODEFORGE_VECTOR_BACKEND` | `sqlite` | `sqlite-hybrid` adds BM25 + ANN. Recommended; no extra service. |
| `CODEFORGE_EMBEDDING_PROVIDER` | `local` | `local` is lexical hashing — it cannot match a paraphrase. See README → Accurate retrieval. |
| `CODEFORGE_KNOWLEDGE_LOCAL_ROOTS` | *(empty)* | **Default-deny.** No local folder is indexable until listed. See ADR 0011. |
| `CODEFORGE_PUBLIC_BASE_URL` | *(empty)* | External URL used in share links and notifications. |
| `CODEFORGE_EPHEMERAL` | `0` | `1` logs a startup warning that the data dir is not persistent. |
| `CODEFORGE_ALLOW_OPEN` | `0` | `1` bypasses the auth guard. Throwaway demos only. |

Build-time: `--build-arg CODEFORGE_EXTRAS=""` produces a minimal image. The
default is `rag,docs` — without `docs`, a folder of `.docx` indexes to nothing
but a named skip, which is correct behaviour and a confusing first impression on
a server nobody is tailing.

## Resource notes

The base image with `rag,docs` is roughly 700 MB–1 GB and idles well under
512 MB of RAM with the local embedder. Two things push memory up sharply and are
worth knowing before you pick a 512 MB instance:

- **Real embedding providers batch.** Ingesting a large corpus with
  `openai`/`gemini` holds batches in memory.
- **`chroma`** pulls in a much heavier dependency tree. `sqlite-hybrid` is the
  recommended backend and needs no extra service.

A first ingest is the memory high-water mark, not steady-state serving. On a
512 MB free instance, ingest a large corpus locally and ship the data dir, or
raise `max_items` cautiously.

## Verifying a deployment

```bash
TOKEN=<your token>
HOST=https://your-host

curl -fsS -H "Authorization: Bearer $TOKEN" $HOST/api/health
curl -fsS -H "Authorization: Bearer $TOKEN" $HOST/api/knowledge/retrieval   # what actually built
curl -fsS -o /dev/null -w '%{http_code}\n' $HOST/api/settings              # expect 401
```

The third call is the one worth running. **A 200 there means the deployment is
open** — the guard was bypassed, or a token was set and later removed.

Note that it probes `/api/settings`, not `/api/health`. Health is deliberately
unauthenticated ([`codeforge/api/app.py`](../codeforge/api/app.py) registers it
without `dependencies=dep`) because load balancers and container platforms probe
it before they have any credentials to probe with — so an unauthenticated 200
there is correct behaviour and proves nothing either way. `/metrics` is
unauthenticated for the same reason. Test a route that actually guards
something.

`/api/knowledge/retrieval` reports what the server actually constructed, which
can differ from what you configured: every layer degrades rather than fails (no
`sqlite-vec` → brute-force scan, no FTS5 → dense only, mock LLM → no reranking).
Silent degradation is good for uptime and bad for debugging, so it is always
reported — check it rather than assuming your env vars took effect.

## Backups

On a persistent deployment the whole state is one directory:

```bash
ssh user@host 'sudo docker run --rm -v codeforge-data:/data -v /tmp:/out \
    alpine tar czf /out/codeforge-$(date +%F).tgz -C /data .'
```

SQLite is in WAL mode, so a tar of a live database can catch a partial
checkpoint. For a consistent snapshot, stop the container first, or use
`sqlite3 codeforge.db ".backup"` per database file.
