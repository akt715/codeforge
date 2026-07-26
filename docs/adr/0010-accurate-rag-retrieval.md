# ADR 0010 — Accurate RAG retrieval

Status: accepted · Date: 2026-07-25

## Context

The knowledge store shipped with a retrieval pipeline that was adequate for pinned notes
and a handful of synced pages, and inadequate for a real corpus. Ingesting the
*AI Engineering from Scratch* curriculum (503 lessons, ~2,100 documents, ~10,700 chunks)
made every weakness measurable:

1. **Chunking** packed 1,800 raw characters per chunk on blank-line boundaries. No
   overlap, so any fact spanning a boundary was in neither chunk. No structure, so a
   chunk had no idea which section it came from. Fenced code blocks and tables were cut
   in half — the worst possible failure for a curriculum built around code listings.
2. **Embeddings** defaulted to a 256-dimension feature-hashing model. It is a *lexical*
   model: it matches shared tokens, not shared meaning, so it cannot match a paraphrase.
   The OpenAI path existed but was hard-wired to `text-embedding-3-small` with no
   batching, no retry, and no cache.
3. **Retrieval** was a single dense KNN over brute-force cosine. No keyword leg, so exact
   identifiers (`scaled_dot_product_attention`), filenames and lesson numbers — a large
   fraction of real queries — were unreliable.
4. **No reranking**, so the top-k was whatever the cheap first-stage scorer produced.
5. **Search returned one row per document**, collapsing a 6,000-word lesson to a single
   "best hit" and discarding every other relevant passage in it.

Measured on the ingested curriculum with the local hash embedder, the old dense-only path
found the correct lesson in the top 10 for **45%** of held-out questions. Half of all
questions failed outright.

## Decisions

### Structure-aware, contextualised chunking (`codeforge/vector/chunking.py`)

Markdown is parsed into blocks against a live heading stack. Fenced code, tables and
list runs are atomic. Chunks are sized in **tokens** (512 target / 900 cap / 64 overlap),
not characters, because a character budget yields wildly different sizes for prose versus
dense code. Overlap is a **verbatim slice** of the previous chunk, cut at a sentence
boundary that is verified not to fall inside a code fence.

Every chunk carries a **contextual prefix**: document title, caller-supplied situating
metadata (phase, lesson, type, language), the heading breadcrumb, and the enclosing
symbol for code. This is the deterministic form of Anthropic's contextual retrieval — it
captures most of the benefit without an LLM call per chunk, and it helps *both* legs at
once: the embedding sees the topical context, and BM25 gets the section names as literal
matchable terms. A `contextualizer` hook accepts an LLM for the full version.

The prefix is on `chunk.text` (embedded and indexed) but **not** on `chunk.body` (quoted
evidence), so retrieval accuracy does not come at the cost of the model citing text the
source document never contained.

Source code is split on definition boundaries via per-language regexes rather than fixed
line windows, so a chunk is a whole function or class with its signature intact.

### Pluggable embedding providers: Ollama, OpenAI and Gemini

`OpenAIEmbedder` defaults to `text-embedding-3-large` (3072-d). Shared `BatchedEmbedder`
plumbing adds deduplication, batching, token-aware truncation, exponential backoff on
429/5xx, and a SQLite cache keyed by `(model, sha256(text))`. Embedding a 500-lesson
corpus is thousands of requests; without retry a single rate limit leaves the index
half-built, and without a cache every re-ingest pays for unchanged text again.

`embedding_dim` defaults to **0** meaning "the model's native dimension", and is honoured
only as a Matryoshka *reduction* within sane bounds. The default is deliberately not a
concrete number: a leftover `256` is indistinguishable from a user asking for 256, and would
silently truncate a 3072-dimension model to an eighth of its size with no error and nothing
in the logs. The local hash embedder, which genuinely wants 256, applies that itself.

**Ollama** is the preferred free provider and, in hindsight, should have been the first one
added — `ollama_url` was already in `Settings` for the LLM side, so the integration point
existed and went unused. It is strictly better than a hosted free tier for this use case:
no key, no quota to pace against, and the corpus never leaves the machine, which is the
right default for a tool whose corpus is somebody's source code. `trust_env=False` on its
HTTP client, because routing a localhost call through a corporate proxy is always wrong —
and merely *having* `ALL_PROXY` set is enough to make client construction fail when
`httpx[socks]` is absent.

Its models disagree with each other in two ways that are invisible at runtime:

- **Task prefixes.** `nomic-embed-text` is trained to receive `search_document: ` on corpus
  text and `search_query: ` on queries; E5-derived models want `passage: `/`query: `; BGE
  wants neither. Omitting a required prefix degrades retrieval measurably and silently.
  Handled by a per-model-family prefix table keyed off the `embed`/`embed_query` split.
- **Context windows vary 16×** — 8,192 tokens for `nomic-embed-text` and `bge-m3` against
  512 for `mxbai-embed-large`, which is *smaller than this codebase's default 512-token
  chunk once its contextual prefix is added*. Inputs are truncated locally to the real
  window, and both the probe endpoint and the settings UI warn when the window is narrower
  than the configured chunk size.

Dimensions come from a lookup table so startup costs no network call, and unknown models
(custom or namespaced) are probed lazily on first use rather than guessed — a wrong
dimension builds the ANN index at the wrong width and corrupts every later search.

**Gemini** (`gemini-embedding-001`, 3072-d) is the zero-cost route for anyone not running
Ollama. It differs from OpenAI's in three ways that each affect correctness, not just
plumbing:

- **It is asymmetric.** `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` produce genuinely
  different vectors, optimised for each side of the comparison. This required a real
  interface change: `EmbeddingModel.embed_query()` alongside `embed()`, defaulting to
  `embed()` so symmetric providers are unaffected, with `KnowledgeService.search_chunks`
  and `Retriever.retrieve` routed through it. The cache keys the two task types apart —
  sharing an entry would serve a document vector for a query.
- **The input cap is 2,048 tokens**, four times tighter than OpenAI's, and excess is
  *silently truncated server-side*. Truncating locally instead keeps the loss visible and
  the token count exact.
- **Only 3072-d output is pre-normalised.** Reduced dimensions come back un-normalised, and
  both vector stores treat a dot product as cosine, so normalising is required for correct
  scores rather than cosmetic.

Its free tier is metered on tokens per minute (~27k), which is low enough that an unpaced
loop spends its time being rejected: every 429 costs a round trip plus a backoff sleep, and
enough consecutive failures aborts the ingest with a half-built index. `RateLimiter` is a
dual token bucket over requests- and tokens-per-minute with continuous refill (a fixed
wall-clock window makes every client stall to the same instant and then stampede). Batches
are bounded by token budget as well as item count, because 96 chunks × 900 tokens is 86k
tokens in one request — over any per-minute ceiling no matter how patiently we pace
*between* requests.

The HTTP client is built lazily. Constructing one can fail for reasons unrelated to
embeddings — a `socks5://` proxy in the environment without `httpx[socks]` is the common
one — and at construction time that exception propagates out of `create_embedder`, which
runs in the container's `__init__` and takes the whole server down at boot. Deferring it
means the failure surfaces on the first embedding call, attributable and recoverable.

### Hybrid retrieval: sqlite-vec + FTS5, fused with RRF (`sqlite_hybrid.py`)

Dense retrieval fails in one predictable way: it cannot match a rare literal. BM25 has
the mirror-image weakness. Running both and fusing the *ranks* makes retrieval robust to
both query shapes.

**Reciprocal Rank Fusion, not a weighted score blend.** Cosine similarity and BM25 are on
incomparable scales — BM25 is unbounded and corpus-dependent — so any fixed weighted sum
silently changes behaviour as the corpus grows. RRF (`1/(k+rank)`, k=60) needs no
calibration and cannot be destabilised by an outlier score.

Both indexes live in the same SQLite file, so this remains a zero-infrastructure
deployment. Degradation is layered and reported on `store.status`: no `sqlite_vec` module
falls back to the exact brute-force scan (correct, just O(n)); no FTS5 falls back to
dense-only. `reindex_fts()` / `reindex_vectors()` backfill both indexes for installs that
already have vectors.

### LLM reranking (`vector/rerank.py`)

Retrieve 50, rerank, keep 8. The reranker reads query and chunk *together*, which is the
only way to tell a chunk that mentions the right words from one that answers the question.
It reuses the configured LLM provider — no new dependency, key, or model download — and
sits on the tracked LLM so its spend appears in usage accounting.

It asks for a **score per candidate**, not a reordering: a model asked only to rank will
dutifully rank garbage, and scores give a threshold to cut on. Every failure path
(exception, malformed reply, truncated reply, invented ids) falls back to retrieval order,
because a reranker that raises turns working search into broken search.

`rerank_model` lets it name its own model rather than inheriting the platform's. Reranking
is classification, not generation — a small fast model does it about as well as a frontier
one, at a fraction of the latency and cost — and it runs on *every* search, so that
difference compounds. Providers whose `complete_json` predates the `model` keyword degrade
to their configured default rather than raising.

### Configurable from the UI, split by what is safe to hot-apply

Settings gains two cards, divided along the line that actually matters:

- **Embeddings (RAG)** owns the vector space. Provider, model and dimension changes
  invalidate every stored vector and the ANN index is typed to a fixed dimension, so they
  are staged for restart and flagged for reindex. Credentials and rate limits do not touch
  the vector space, so they rebuild the embedder in place and apply immediately — including
  when staged alongside a provider switch, so the UI never claims "no key saved" right after
  the user saved one. A **Test** button probes a candidate config without persisting it,
  because a restart-only setting is an expensive place to discover a typo.
- **Retrieval & reranking** owns query-time behaviour and chunk sizing, all hot-applied. It
  reports whether a reindex is recommended (chunking changes affect only newly ingested
  documents) and offers the button.

Both cards lead with a **Live** banner read from `GET /api/knowledge/retrieval` rather than
echoing saved settings, because those two can legitimately disagree: every layer degrades
silently by design, and the saved value is what was requested, not what the server managed
to build.

### Chunk-level search with provenance

`KnowledgeService.search_chunks()` returns one row per chunk with `citation`, `section`,
`matched` (dense/lexical/both), per-leg ranks and rerank score, then expands each hit with
its neighbours by slicing the stored document at the recorded character offsets. The old
`search()` shape is preserved for API/SDK compatibility.

Provenance is exposed deliberately. Every stage here degrades silently by design, which is
right for uptime and terrible for diagnosing a "search is bad" report — so
`describe_retrieval()` and `GET /api/knowledge/retrieval` report what actually ran.

### Reindexing as a first-class operation

Existing chunks keep whatever chunking and embeddings they were built with. Without an
explicit reindex, changing the chunker or the embedding model only improves documents
ingested afterwards, and the index quietly holds a mix of both. `KnowledgeService.reindex()`,
`POST /api/knowledge/reindex` and `--reindex` cover it; `upsert_external` also treats an
embedder change as "changed" rather than "unchanged" for the same reason.

## Consequences

Measured with `scripts/eval_retrieval.py` over 10,686 chunks, using 120 held-out quiz
questions from the curriculum as a self-labelled gold set (the correct source lesson is
known without hand annotation), on the **local hash embedder** — i.e. the dense leg is at
its weakest, which understates the ceiling:

| strategy   | R@3   | R@5   | R@10  | R@20  | MRR   | failure rate |
|------------|-------|-------|-------|-------|-------|--------------|
| dense-only | 0.242 | 0.325 | 0.450 | 0.500 | 0.198 | 50.0%        |
| hybrid     | 0.600 | 0.692 | 0.858 | 0.925 | 0.390 | **7.5%**     |

An **85% reduction in failure rate**, in line with the published contextual-retrieval
figures. Switching the embedder to `text-embedding-3-large` improves the dense leg (and
therefore the fusion) further; reranking is the next lever on top.

Costs and trade-offs accepted:

- Two optional dependencies (`sqlite-vec`, `tiktoken`) in a `rag` extra. Both degrade
  gracefully; neither is required to boot.
- Hybrid search is ~3x slower than dense-only (7ms → 22ms median at this corpus size).
  Irrelevant next to an LLM call.
- Reranking adds one LLM call per search. Off by default (`rerank_provider=none`).
- Embedding this repository's corpus (4.33M tokens, 10,686 chunks) costs \$0.56 with
  `text-embedding-3-large`, \$0.09 with `-3-small`, or \$0 with Gemini at the price of ~2.7
  hours of client-side throttling. Re-ingests are near-free via the content-hash cache.
- `EmbeddingModel` grew a second method (`embed_query`). Defaulted to `embed`, so no
  existing provider or caller changed, but it is a public-contract addition.
- The offline default stack (local hash embedder, mock LLM) is unchanged, so tests and
  demos keep running with no keys and no network.
- `embedding_dim`'s default changed from 256 to 0. Existing installs on the local embedder
  are unaffected (it applies 256 itself); anyone who had explicitly set 256 keeps it.
