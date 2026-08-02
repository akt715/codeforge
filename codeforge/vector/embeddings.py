"""Built-in embedding providers.

- **local**: deterministic feature-hashing embedder. Zero dependencies, zero
  network. Keeps the offline dev stack working, but it is *lexical* — it cannot
  match a paraphrase, so it is not a serious retrieval option.
- **openai**: `text-embedding-3-large` (3072-dim) by default, `-3-small`
  (1536-dim) when you want cheaper. REST only, no vendor SDK.
- **ollama**: any embedding model served by a local Ollama (`nomic-embed-text` by
  default). Free, offline, unmetered, no API key — and nothing leaves the
  machine, which matters when the corpus is somebody's source code. The best
  option whenever Ollama is already running.
- **gemini**: `gemini-embedding-001` (3072-dim). Has a genuinely free tier, so
  it is the zero-cost route to accurate retrieval without running anything
  locally — at the price of a fairly low tokens-per-minute ceiling, which
  `RateLimiter` paces against rather than hammering into a wall of 429s.

Everything an accurate ingest needs sits in the shared `BatchedEmbedder` base:
request batching, token-aware truncation, retry with backoff on 429/5xx, and a
content-hash cache so re-ingesting an unchanged corpus costs nothing.

Add providers with @register_embedder("name").
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import sqlite3
import struct
import threading
import time
from pathlib import Path

import httpx

from codeforge.vector.base import EmbeddingModel, register_embedder

log = logging.getLogger("codeforge.embeddings")

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+")


def _subtokens(token: str) -> list[str]:
    """Split identifiers: snake_case, camelCase, PascalCase → words."""
    parts = token.split("_")
    out = []
    for p in parts:
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
    return [w.lower() for w in out if w]


# ---------------------------------------------------------------------------
# persistent embedding cache
# ---------------------------------------------------------------------------
class EmbeddingCache:
    """SQLite cache keyed by (model, sha256(text)).

    Re-ingestion is the common case — a lesson edited, a repo re-synced — and
    without a cache every unchanged chunk is paid for again in latency and API
    spend. Keyed by model name so switching models never serves stale vectors
    of the wrong dimension.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        conn = self._conn()
        conn.execute("""CREATE TABLE IF NOT EXISTS embedding_cache (
            model TEXT NOT NULL, hash TEXT NOT NULL, dim INTEGER NOT NULL,
            vector BLOB NOT NULL, created_at REAL NOT NULL,
            PRIMARY KEY (model, hash))""")
        conn.commit()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn = conn
        return conn

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()

    def get_many(self, model: str, keys: list[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        out: dict[str, list[float]] = {}
        conn = self._conn()
        for i in range(0, len(keys), 500):      # stay under SQLite's param cap
            batch = keys[i:i + 500]
            ph = ",".join("?" * len(batch))
            for h, dim, blob in conn.execute(
                    f"SELECT hash, dim, vector FROM embedding_cache "
                    f"WHERE model=? AND hash IN ({ph})", (model, *batch)):
                out[h] = list(struct.unpack(f"{dim}f", blob))
        return out

    def put_many(self, model: str, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        conn = self._conn()
        now = time.time()
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (model, hash, dim, vector, created_at) "
                "VALUES (?,?,?,?,?)",
                [(model, h, len(v), struct.pack(f"{len(v)}f", *v), now) for h, v in items])
            conn.commit()
        except sqlite3.Error:
            # Still raised, as before — but never with the transaction left
            # open. `sqlite3` BEGINs before DML, so without this rollback one
            # contended write (ingest threads share this file) strands the
            # thread-local connection inside a transaction, and every later
            # write on it then fails instantly with SQLITE_BUSY_SNAPSHOT: one
            # lost cache write becomes an ingest that can never succeed again.
            # See `codeforge.db.Database._write` for the mechanism.
            conn.rollback()
            raise

    def clear(self, model: str = "") -> int:
        conn = self._conn()
        cur = (conn.execute("DELETE FROM embedding_cache WHERE model=?", (model,))
               if model else conn.execute("DELETE FROM embedding_cache"))
        conn.commit()
        return cur.rowcount


# ---------------------------------------------------------------------------
# rate limiting
# ---------------------------------------------------------------------------
class RateLimiter:
    """Dual token bucket over requests-per-minute and tokens-per-minute.

    Free embedding tiers are usually capped on *tokens* per minute, not requests,
    and the cap is low enough that a naive loop spends its life being rejected:
    every 429 costs a round trip plus a backoff sleep, and enough consecutive
    failures abort the ingest with a half-built index. Pacing proactively is
    strictly faster than reacting to rejections, and it is the difference between
    "free tier works" and "free tier technically exists".

    Buckets refill continuously (`limit/60` per second) rather than resetting on
    a wall-clock minute boundary, which avoids the thundering-herd stall you get
    from fixed windows.
    """

    def __init__(self, rpm: int = 0, tpm: int = 0):
        self.rpm = max(0, int(rpm or 0))
        self.tpm = max(0, int(tpm or 0))
        self._req = float(self.rpm)
        self._tok = float(self.tpm)
        self._last = time.monotonic()
        self._lock = threading.Lock()
        self.waited_seconds = 0.0        # observability: how much we throttled

    @property
    def enabled(self) -> bool:
        return bool(self.rpm or self.tpm)

    def acquire(self, tokens: int = 0) -> float:
        """Block until one request of `tokens` tokens fits. Returns seconds slept.

        A single request larger than the whole per-minute token budget can never
        fit, so it is allowed through rather than deadlocking — the server will
        reject it and the caller's retry/backoff handles it from there.
        """
        if not self.enabled:
            return 0.0
        slept = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._last = now
                if self.rpm:
                    self._req = min(float(self.rpm), self._req + elapsed * self.rpm / 60.0)
                if self.tpm:
                    self._tok = min(float(self.tpm), self._tok + elapsed * self.tpm / 60.0)

                need_tok = min(tokens, self.tpm) if self.tpm else 0
                ok_req = (not self.rpm) or self._req >= 1.0
                ok_tok = (not self.tpm) or self._tok >= need_tok
                if ok_req and ok_tok:
                    if self.rpm:
                        self._req -= 1.0
                    if self.tpm:
                        self._tok -= need_tok
                    return slept

                waits = []
                if not ok_req:
                    waits.append((1.0 - self._req) * 60.0 / self.rpm)
                if not ok_tok:
                    waits.append((need_tok - self._tok) * 60.0 / self.tpm)
                wait = max(0.01, min(60.0, max(waits)))
            time.sleep(wait)
            slept += wait
            self.waited_seconds += wait


# ---------------------------------------------------------------------------
# batching / caching base
# ---------------------------------------------------------------------------
class BatchedEmbedder(EmbeddingModel):
    """Shared plumbing for API-backed embedders.

    Subclasses implement `_embed_batch` for a single request. This class owns
    deduplication, cache lookup, batching, and retries — so a provider adapter
    stays ~15 lines and every provider gets the same reliability.
    """

    batch_size: int = 96
    max_input_tokens: int = 8000
    max_retries: int = 5
    cache: EmbeddingCache | None = None
    limiter: RateLimiter | None = None
    timeout: float = 60.0
    #: Whether to honour proxy environment variables. False for providers that
    #: talk to a local server: routing a localhost call through a corporate
    #: SOCKS/HTTP proxy is always wrong, and merely *having* `ALL_PROXY` set is
    #: enough to make client construction fail when `httpx[socks]` is absent.
    trust_env: bool = True
    _client_instance: "httpx.Client | None" = None
    #: True when the provider distinguishes query from document embeddings, so
    #: the cache must key them separately and `embed_query` must not reuse
    #: document vectors.
    asymmetric: bool = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, kind="document")

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, kind="query")

    def _embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        if not texts:
            return []
        # Deduplicate first: chunk overlap and boilerplate mean a real corpus
        # contains repeats, and identical text has an identical vector.
        prepared = [self._prepare(t) for t in texts]
        order: dict[str, int] = {}
        uniq: list[str] = []
        for t in prepared:
            if t not in order:
                order[t] = len(uniq)
                uniq.append(t)

        # Asymmetric providers return different vectors for the same text
        # depending on task type, so query and document vectors must never share
        # a cache entry.
        cache_model = f"{self.name}#{kind}" if self.asymmetric else self.name

        vectors: dict[str, list[float]] = {}
        pending = uniq
        if self.cache is not None:
            keys = {t: EmbeddingCache.key(t) for t in uniq}
            hits = self.cache.get_many(cache_model, list(keys.values()))
            pending = []
            for t in uniq:
                vec = hits.get(keys[t])
                if vec is not None and len(vec) == self.dim:
                    vectors[t] = vec
                else:
                    pending.append(t)
            if hits:
                log.debug("embedding cache: %d/%d hits", len(uniq) - len(pending), len(uniq))

        fresh: list[tuple[str, list[float]]] = []
        for batch in self._batches(pending):
            if self.limiter is not None:
                self.limiter.acquire(sum(count_tokens_cached(t) for t in batch))
            for text, vec in zip(batch, self._with_retry(batch, kind)):
                vectors[text] = vec
                fresh.append((EmbeddingCache.key(text), vec))
        if self.cache is not None and fresh:
            self.cache.put_many(cache_model, fresh)
        return [vectors[t] for t in prepared]

    def _batches(self, texts: list[str]) -> list[list[str]]:
        """Split into request batches, bounded by count *and* token budget.

        A fixed item count is not enough on a token-metered API: 96 chunks of 900
        tokens is 86k tokens in one request, which blows past a 30k/min ceiling
        no matter how patiently we pace between requests. Batches are therefore
        also capped so a single request can never exceed the per-minute budget.
        """
        cap = self.batch_size
        token_cap = 0
        if self.limiter is not None and self.limiter.tpm:
            token_cap = max(1, int(self.limiter.tpm * 0.9))
        out: list[list[str]] = []
        cur: list[str] = []
        cur_tokens = 0
        for text in texts:
            t = count_tokens_cached(text) if token_cap else 0
            if cur and (len(cur) >= cap or (token_cap and cur_tokens + t > token_cap)):
                out.append(cur)
                cur, cur_tokens = [], 0
            cur.append(text)
            cur_tokens += t
        if cur:
            out.append(cur)
        return out

    def _prepare(self, text: str) -> str:
        """Normalise + truncate one input to the model's window."""
        from codeforge.vector.chunking import truncate_tokens
        return truncate_tokens((text or " ").strip() or " ", self.max_input_tokens)

    def _with_retry(self, batch: list[str], kind: str = "document") -> list[list[float]]:
        """Exponential backoff on rate limits and transient server errors.

        Embedding a 500-lesson corpus is thousands of requests; without this a
        single 429 aborts the whole ingest partway through and leaves the index
        half-built, which is worse than slow.
        """
        delay = 1.0
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._embed_batch(batch, kind)
            except httpx.HTTPStatusError as exc:
                last = exc
                code = exc.response.status_code
                if code not in (408, 409, 429, 500, 502, 503, 504):
                    raise
                wait = _retry_after(exc.response.headers.get("retry-after"), delay)
                log.warning("embedding HTTP %s, retry %d/%d in %.1fs",
                            code, attempt + 1, self.max_retries, wait)
                time.sleep(wait)
                delay = min(delay * 2, 30)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = exc
                log.warning("embedding transport error (%s), retry %d/%d in %.1fs",
                            exc, attempt + 1, self.max_retries, delay)
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise RuntimeError(f"embedding failed after {self.max_retries} attempts: {last}")

    @property
    def _client(self) -> httpx.Client:
        """HTTP client, built on first use.

        Lazy for two reasons. Constructing a client can fail for reasons that
        have nothing to do with embeddings — a `socks5://` proxy in the
        environment without `httpx[socks]` installed is the common one — and at
        construction time that exception propagates out of `create_embedder`,
        which runs in the container's `__init__` and takes the whole server down
        at boot. Deferring it means the failure surfaces on the first embedding
        call, where it is attributable and recoverable.

        It also lets tests inject a stub transport without ever touching the real
        network stack.
        """
        if self._client_instance is None:
            self._client_instance = httpx.Client(timeout=self.timeout,
                                                trust_env=self.trust_env)
        return self._client_instance

    @_client.setter
    def _client(self, client) -> None:
        self._client_instance = client

    def close(self) -> None:
        if self._client_instance is not None:
            try:
                self._client_instance.close()
            except Exception:                   # noqa: BLE001 — best effort
                pass
            self._client_instance = None

    def _embed_batch(self, batch: list[str], kind: str = "document") -> list[list[float]]:
        """One request. `kind` is 'document' or 'query'; symmetric providers
        ignore it."""
        raise NotImplementedError

    def describe(self) -> dict:
        """Provider facts for the settings UI and the ingest script's estimate."""
        return {"name": self.name, "dim": self.dim, "asymmetric": self.asymmetric,
                "batch_size": self.batch_size,
                "max_input_tokens": self.max_input_tokens,
                "rpm": self.limiter.rpm if self.limiter else 0,
                "tpm": self.limiter.tpm if self.limiter else 0,
                "cached": self.cache is not None}


_TOKEN_COUNT_CACHE: dict[int, int] = {}


def count_tokens_cached(text: str) -> int:
    """Token count memoised by identity+length.

    The batcher and the limiter both need a count for the same strings on every
    pass; tokenising a 4M-token corpus repeatedly is a measurable share of ingest
    time for no benefit.
    """
    from codeforge.vector.chunking import count_tokens
    key = hash(text)
    got = _TOKEN_COUNT_CACHE.get(key)
    if got is None:
        got = count_tokens(text)
        if len(_TOKEN_COUNT_CACHE) < 100_000:
            _TOKEN_COUNT_CACHE[key] = got
    return got


def _retry_after(header: str | None, fallback: float) -> float:
    """Seconds to wait from a Retry-After header (numeric form), else fallback."""
    try:
        return max(0.0, min(60.0, float(header))) if header else fallback
    except (TypeError, ValueError):
        return fallback


# ---------------------------------------------------------------------------
# local (offline) embedder
# ---------------------------------------------------------------------------
@register_embedder("local")
class LocalHashEmbedder(EmbeddingModel):
    """Feature-hashing bag-of-subtokens with L2 normalization.

    Useful for tests and fully offline demos. It matches shared *tokens*, not
    shared *meaning*, so treat it as a lexical baseline: under the hybrid store
    its job is largely taken over by the BM25 side, which does the same thing
    properly.
    """

    #: Applied when no explicit dimension is configured. Lives here rather than
    #: in Settings so that a global `embedding_dim` default cannot leak into the
    #: API-backed providers and truncate them.
    default_dim = 256

    def __init__(self, settings=None, dim: int | None = None):
        configured = int(getattr(settings, "embedding_dim", 0) or 0) if settings else 0
        self.dim = dim or configured or self.default_dim
        self.name = f"local-hash-{self.dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = []
        for tok in _TOKEN_RE.findall(text[:20000]):
            tokens += _subtokens(tok)
        for i, word in enumerate(tokens):
            h = int.from_bytes(hashlib.md5(word.encode()).digest()[:8], "big")
            idx, sign = h % self.dim, 1.0 if (h >> 62) & 1 else -1.0
            vec[idx] += sign
            if i + 1 < len(tokens):  # bigram feature for a little context sensitivity
                h2 = int.from_bytes(hashlib.md5(f"{word} {tokens[i+1]}".encode()).digest()[:8], "big")
                vec[h2 % self.dim] += 0.5 if (h2 >> 62) & 1 else -0.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


MIN_TRUNCATION_DIM = 128
"""Below this, a Matryoshka prefix is too short to retrieve usefully, so such a
request is treated as a misconfiguration and ignored in favour of the native
dimension. Failing loudly is not an option here: the value often arrives from a
leftover env var rather than a deliberate choice."""


def _truncation(settings, native: int) -> int:
    """Requested Matryoshka dimension, or 0 to use the model's native size.

    Only a *reduction* within sane bounds is honoured. Anything else — 0, a
    value at or above native, or an implausibly small one — means "native".
    """
    requested = int(getattr(settings, "embedding_dim", 0) or 0) if settings else 0
    return requested if MIN_TRUNCATION_DIM <= requested < native else 0


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
OPENAI_DIMS = {"text-embedding-3-large": 3072,
               "text-embedding-3-small": 1536,
               "text-embedding-ada-002": 1536}
DEFAULT_OPENAI_MODEL = "text-embedding-3-large"


@register_embedder("openai")
class OpenAIEmbedder(BatchedEmbedder):
    """OpenAI embeddings, default `text-embedding-3-large` (3072-dim).

    `embedding_dim` acts as a Matryoshka truncation request when it is smaller
    than the model's native size — the `-3-*` models are trained so a truncated
    prefix stays useful, trading a little accuracy for a third of the storage.
    Left at the native dimension by default, because the point of choosing this
    provider is accuracy.
    """

    batch_size = 96          # keeps each request well under the token ceiling
    max_input_tokens = 8000  # model window is 8191

    def __init__(self, settings=None):
        self.api_key = (getattr(settings, "openai_api_key", "") if settings else "") \
            or os.environ.get("OPENAI_API_KEY", "")
        model = (getattr(settings, "embedding_model", "") or "").strip() if settings else ""
        # The historical default was the local hash model's name; never send
        # that to OpenAI as a model id.
        if not model or model.startswith("local-"):
            model = DEFAULT_OPENAI_MODEL
        self.model = model
        self.name = model
        native = OPENAI_DIMS.get(model, 3072)
        self.truncate_dim = _truncation(settings, native)
        self.dim = self.truncate_dim or native
        self.base_url = ((getattr(settings, "openai_base_url", "") if settings else "")
                         or "https://api.openai.com/v1").rstrip("/")
        # Validate before building the HTTP client: client construction can fail
        # for unrelated environmental reasons (a SOCKS proxy without `httpx[socks]`,
        # for one), and that error would mask the actual problem — no API key.
        if not self.api_key:
            raise ValueError("CODEFORGE_OPENAI_API_KEY required for openai embeddings")
        self.timeout = float(
            getattr(settings, "embedding_timeout_seconds", 60) or 60) if settings else 60.0
        data_dir = getattr(settings, "data_dir", None) if settings else None
        if data_dir and bool(getattr(settings, "embedding_cache", True)):
            self.cache = EmbeddingCache(Path(data_dir) / "embedding_cache.db")

    def _embed_batch(self, batch: list[str], kind: str = "document") -> list[list[float]]:
        # OpenAI's embedding models are symmetric — no task-type hint exists, and
        # the same text yields the same vector whether it is a query or a chunk.
        payload: dict = {"model": self.model, "input": batch}
        if self.truncate_dim:
            payload["dimensions"] = self.truncate_dim
        resp = self._client.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"}, json=payload)
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [l2_normalize(d["embedding"]) for d in data]


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------
GEMINI_DIMS = {"gemini-embedding-001": 3072}
DEFAULT_GEMINI_MODEL = "gemini-embedding-001"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Free-tier ceilings, deliberately conservative. Google publishes slightly
# different figures across pages (90-100 RPM, 27-30k TPM, 950-1000 RPD), so we
# pace under the lowest of them: being 10% slow costs minutes, being 10% fast
# costs a wall of 429s.
GEMINI_FREE_RPM = 90
GEMINI_FREE_TPM = 27_000

GEMINI_TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}


@register_embedder("gemini")
class GeminiEmbedder(BatchedEmbedder):
    """Gemini embeddings — `gemini-embedding-001`, 3072-dim, free tier available.

    Three things make this provider different from OpenAI's, and all three
    affect accuracy or reliability rather than just plumbing:

    1. **It is asymmetric.** The model takes a `taskType`, and
       `RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY` produce genuinely different
       vectors optimised for each side of the comparison. Getting this wrong is
       a silent accuracy loss, so `embed` and `embed_query` diverge here and the
       cache keys them apart.
    2. **The input cap is 2,048 tokens**, four times tighter than OpenAI's 8,191.
       Excess is *silently truncated* server-side, so a chunker configured for a
       larger window would quietly lose the tail of every big chunk. We truncate
       locally instead, where it is visible and where the token count is exact.
    3. **Only 3072-dim output is pre-normalised.** Reduced (Matryoshka)
       dimensions come back un-normalised, and both vector stores here treat a
       dot product as cosine — so normalising is not cosmetic, it is required for
       correct scores.
    """

    asymmetric = True
    batch_size = 64            # sub-requests per batchEmbedContents call
    max_input_tokens = 2048    # hard model limit; excess is truncated server-side

    def __init__(self, settings=None):
        self.api_key = (getattr(settings, "gemini_api_key", "") if settings else "") \
            or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        model = (getattr(settings, "embedding_model", "") or "").strip() if settings else ""
        if not model or model.startswith(("local-", "text-embedding-")):
            model = DEFAULT_GEMINI_MODEL
        self.model = model
        self.name = model

        native = GEMINI_DIMS.get(model, 3072)
        self.truncate_dim = _truncation(settings, native)
        self.dim = self.truncate_dim or native

        self.base_url = ((getattr(settings, "gemini_base_url", "") if settings else "")
                         or GEMINI_BASE_URL).rstrip("/")

        # Validate before building the HTTP client: client construction can fail
        # for unrelated environmental reasons (a SOCKS proxy without
        # `httpx[socks]`, for one), and that error would mask the real problem —
        # no API key — behind a confusing ImportError.
        if not self.api_key:
            raise ValueError(
                "CODEFORGE_GEMINI_API_KEY required for gemini embeddings "
                "(free key: https://aistudio.google.com/apikey)")

        self.timeout = float(
            getattr(settings, "embedding_timeout_seconds", 60) or 60) if settings else 60.0

        # 0 means "use the provider default", not "unlimited": the free tier is
        # the common case here and an unpaced ingest against it simply fails.
        # A paid tier opts out explicitly with a negative value.
        rpm = int(getattr(settings, "embedding_rpm", 0) or 0) if settings else 0
        tpm = int(getattr(settings, "embedding_tpm", 0) or 0) if settings else 0
        self.limiter = RateLimiter(rpm=GEMINI_FREE_RPM if rpm == 0 else max(0, rpm),
                                   tpm=GEMINI_FREE_TPM if tpm == 0 else max(0, tpm))

        data_dir = getattr(settings, "data_dir", None) if settings else None
        if data_dir and bool(getattr(settings, "embedding_cache", True)):
            self.cache = EmbeddingCache(Path(data_dir) / "embedding_cache.db")

    def _embed_batch(self, batch: list[str], kind: str = "document") -> list[list[float]]:
        task = GEMINI_TASK_TYPES.get(kind, GEMINI_TASK_TYPES["document"])
        req: dict = {"requests": [{
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task,
            **({"outputDimensionality": self.truncate_dim} if self.truncate_dim else {}),
        } for text in batch]}
        resp = self._client.post(
            f"{self.base_url}/models/{self.model}:batchEmbedContents",
            headers={"x-goog-api-key": self.api_key,
                     "Content-Type": "application/json"}, json=req)
        resp.raise_for_status()
        body = resp.json()
        embeddings = body.get("embeddings") or body.get("embedding") or []
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"gemini returned {len(embeddings)} embeddings for {len(batch)} inputs")
        # batchEmbedContents preserves request order, so zip position == input.
        return [l2_normalize(e.get("values") or e.get("value") or []) for e in embeddings]


# ---------------------------------------------------------------------------
# Ollama (local, free, unmetered)
# ---------------------------------------------------------------------------
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"

#: Known models: (dimension, context window in tokens, prefix style).
#: The dimension is looked up rather than probed so startup costs no network
#: call; unknown models are probed lazily on first use instead.
OLLAMA_MODELS: dict[str, tuple[int, int, str]] = {
    "nomic-embed-text": (768, 8192, "nomic"),
    "nomic-embed-text-v2-moe": (768, 8192, "nomic"),
    "mxbai-embed-large": (1024, 512, "none"),
    "bge-m3": (1024, 8192, "none"),
    "bge-large": (1024, 512, "none"),
    "snowflake-arctic-embed2": (1024, 8192, "e5"),
    "all-minilm": (384, 256, "none"),
    "qwen3-embedding": (1024, 32768, "none"),
    "multilingual-e5-large": (1024, 512, "e5"),
}

#: Task prefixes some models are *trained* to require. Omitting them is not a
#: minor loss — nomic's own model card says retrieval degrades measurably without
#: them, and nothing at runtime reveals the mistake. This is exactly what the
#: `embed` / `embed_query` split exists to express.
OLLAMA_PREFIXES: dict[str, tuple[str, str]] = {      # style -> (document, query)
    "nomic": ("search_document: ", "search_query: "),
    "e5": ("passage: ", "query: "),
    "none": ("", ""),
}


@register_embedder("ollama")
class OllamaEmbedder(BatchedEmbedder):
    """Embeddings from a local Ollama server — free, offline, unmetered.

    The best option when Ollama is already running: no API key, no per-token
    cost, no rate limit to pace against, and nothing leaves the machine. That
    last point matters for a code-search tool, where the corpus is somebody's
    source.

    Two model-specific details this handles, both of which are silent when got
    wrong:

    * **Task prefixes.** `nomic-embed-text` is trained to receive
      `search_document: ` on corpus text and `search_query: ` on queries; E5-style
      models want `passage: ` / `query: `. Skipping them degrades retrieval with
      no error.
    * **Context windows vary wildly** — 8,192 tokens for nomic and bge-m3 but only
      512 for `mxbai-embed-large`, which is *smaller than this codebase's default
      512-token chunk plus its contextual prefix*. Inputs are truncated locally to
      the model's real window so the loss is bounded and visible rather than
      silently applied server-side.
    """

    batch_size = 32          # local inference: modest batches keep memory flat
    max_retries = 3          # a local server is either up or it is not
    trust_env = False        # never proxy a call to a local Ollama

    def __init__(self, settings=None):
        model = (getattr(settings, "embedding_model", "") or "").strip() if settings else ""
        # A leftover model id from another provider is never valid here.
        if not model or model.startswith(("local-", "text-embedding-", "gemini-")):
            model = DEFAULT_OLLAMA_MODEL
        self.model = model
        self.name = model

        base = (getattr(settings, "ollama_url", "") if settings else "") \
            or os.environ.get("OLLAMA_HOST", "") or "http://localhost:11434"
        if not base.startswith(("http://", "https://")):
            base = f"http://{base}"              # OLLAMA_HOST is often bare host:port
        self.base_url = base.rstrip("/")

        known = OLLAMA_MODELS.get(self._model_key(model))
        native, window, style = known or (0, 2048, "none")
        self.prefixes = OLLAMA_PREFIXES.get(style, OLLAMA_PREFIXES["none"])
        self.max_input_tokens = max(64, window - 16)   # leave room for the prefix
        self.asymmetric = bool(self.prefixes[0] or self.prefixes[1])

        self.truncate_dim = _truncation(settings, native) if native else 0
        # 0 means "not known yet" — resolved by probing on first use. Better than
        # guessing: a wrong dimension silently corrupts the ANN index.
        self.dim = self.truncate_dim or native
        self._dim_resolved = bool(native)

        self.timeout = float(
            getattr(settings, "embedding_timeout_seconds", 60) or 60) if settings else 60.0
        # No limiter: local inference has no quota, and pacing it would only make
        # a slow ingest slower.
        self.limiter = None
        data_dir = getattr(settings, "data_dir", None) if settings else None
        if data_dir and bool(getattr(settings, "embedding_cache", True)):
            self.cache = EmbeddingCache(Path(data_dir) / "embedding_cache.db")

    @staticmethod
    def _model_key(model: str) -> str:
        """Strip an Ollama tag (`bge-m3:567m`) and any registry namespace."""
        return model.split(":", 1)[0].rsplit("/", 1)[-1].lower()

    def _prepare(self, text: str) -> str:
        """Truncate to the model's window. The task prefix is added per request,
        because the same text is embedded differently as query vs document."""
        from codeforge.vector.chunking import truncate_tokens
        return truncate_tokens((text or " ").strip() or " ", self.max_input_tokens)

    def _embed_batch(self, batch: list[str], kind: str = "document") -> list[list[float]]:
        prefix = self.prefixes[1] if kind == "query" else self.prefixes[0]
        payload = {"model": self.model,
                   "input": [f"{prefix}{t}" for t in batch],
                   "truncate": True}
        try:
            resp = self._client.post(f"{self.base_url}/api/embed", json=payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise RuntimeError(
                f"Ollama is not reachable at {self.base_url} ({exc}). Start it with "
                f"`ollama serve`, and pull the model with `ollama pull {self.model}`."
            ) from exc
        if resp.status_code == 404:
            raise RuntimeError(
                f"Ollama has no model named {self.model!r}. Pull it first: "
                f"`ollama pull {self.model}`.")
        resp.raise_for_status()

        vectors = resp.json().get("embeddings") or []
        if len(vectors) != len(batch):
            # Older Ollama builds only accept a single `prompt`; a silent
            # length mismatch would attach the wrong vector to every chunk after
            # the gap, corrupting the index invisibly.
            raise RuntimeError(
                f"Ollama returned {len(vectors)} embeddings for {len(batch)} inputs. "
                "If this server is older than /api/embed's batch support, upgrade Ollama.")
        out = [l2_normalize(self._maybe_truncate(v)) for v in vectors]
        if out and not self._dim_resolved:
            self.dim = len(out[0])
            self._dim_resolved = True
            log.info("resolved %s embedding dimension: %d", self.model, self.dim)
        return out

    def _maybe_truncate(self, vec: list[float]) -> list[float]:
        """Apply a Matryoshka reduction if one was requested and is valid."""
        if self.truncate_dim and len(vec) > self.truncate_dim:
            return vec[: self.truncate_dim]
        return vec

    def resolve_dim(self) -> int:
        """Ask the server for the real vector length (one tiny embed call).

        Needed for models absent from `OLLAMA_MODELS`, where guessing would build
        the ANN index at the wrong width. Safe to call at any time; returns 0 if
        the server is unreachable rather than raising, so a settings page can
        report "unknown" instead of failing.
        """
        if self._dim_resolved and self.dim:
            return self.dim
        try:
            self._embed_batch(["dimension probe"], kind="document")
        except Exception as exc:                    # noqa: BLE001 — informational
            log.warning("could not resolve %s dimension: %s", self.model, exc)
            return 0
        return self.dim

    def describe(self) -> dict:
        info = super().describe()
        info.update({"base_url": self.base_url, "local": True, "cost": "free",
                     "context_window": self.max_input_tokens + 16,
                     "prefixes": {"document": self.prefixes[0], "query": self.prefixes[1]}})
        return info


def l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize so every store can treat a dot product as cosine.

    OpenAI returns unit vectors already, but truncated (Matryoshka) prefixes are
    *not* unit-length, and the SQLite brute-force path assumes they are.
    Normalising here keeps that invariant true on every code path.
    """
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec
