"""Embedding providers: Gemini, OpenAI, rate limiting, and task-type routing.

No network. Every HTTP call goes through a stub `httpx.Client` so the request
*shape* is asserted — which matters because a wrong `taskType` or a dropped
`outputDimensionality` is invisible at runtime and only shows up as quietly worse
retrieval.
"""

from __future__ import annotations

import math
import time

import httpx
import pytest

from codeforge.config import Settings
from codeforge.vector.base import create_embedder
from codeforge.vector.embeddings import (GEMINI_FREE_RPM, GEMINI_FREE_TPM,
                                         EmbeddingCache, GeminiEmbedder,
                                         LocalHashEmbedder, OllamaEmbedder,
                                         OpenAIEmbedder,
                                         RateLimiter, l2_normalize)


class StubClient:
    """Records requests and replays canned responses."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[tuple[str, dict]] = []

    def post(self, url, headers=None, json=None):          # noqa: A002
        self.calls.append((url, json or {}))
        status, payload = self.responder(url, json or {}, headers or {})
        request = httpx.Request("POST", url)
        return httpx.Response(status, json=payload, request=request)


def _gemini(tmp_path, responder, **overrides):
    base = {"embedding_model": "gemini-embedding-001"}
    base.update(overrides)
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        embedding_provider="gemini", gemini_api_key="test-key",
                        **base)
    emb = GeminiEmbedder(settings)
    emb._client = StubClient(responder)
    emb.limiter = None            # pacing tested separately; keep these fast
    return emb


def _echo(dim=3072):
    """Responder returning a distinct unit vector per input, order preserved."""
    def responder(url, body, headers):
        n = len(body.get("requests", []))
        out = []
        for i in range(n):
            v = [0.0] * dim
            v[i % dim] = 1.0
            out.append({"values": v})
        return 200, {"embeddings": out}
    return responder


# ---------------- l2 normalize ---------------------------------------------
def test_l2_normalize_makes_unit_vectors():
    v = l2_normalize([3.0, 4.0])
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-6)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]      # no div-by-zero


# ---------------- rate limiter ---------------------------------------------
@pytest.fixture
def no_sleep(monkeypatch):
    """Make pacing instantaneous but still observable.

    These tests must assert *how long the limiter decided to wait*, not spend
    that long waiting: a correct implementation legitimately sleeps up to a
    minute, which is unacceptable in a test suite and would make the assertions
    wall-clock-flaky besides. `time.sleep` is stubbed to advance a fake clock, so
    bucket refill still behaves realistically.
    """
    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

    def fake_sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr(time, "sleep", fake_sleep)
    return clock


def test_rate_limiter_disabled_when_no_limits():
    rl = RateLimiter()
    assert rl.enabled is False
    assert rl.acquire(10_000) == 0.0


def test_rate_limiter_allows_the_first_burst_then_paces(no_sleep):
    """The bucket starts full, so a cold ingest is not delayed for no reason;
    pacing only begins once the budget is actually spent."""
    rl = RateLimiter(rpm=100, tpm=30_000)
    assert rl.acquire(15_000) == 0.0
    assert rl.acquire(15_000) == 0.0
    slept = rl.acquire(6_000)                 # bucket empty → must wait
    assert slept == pytest.approx(6_000 * 60 / 30_000, rel=0.2)   # ~12s


def test_rate_limiter_paces_on_requests_alone(no_sleep):
    rl = RateLimiter(rpm=60, tpm=0)           # 1/sec
    for _ in range(60):
        assert rl.acquire() == 0.0            # full bucket drains without waiting
    assert rl.acquire() == pytest.approx(1.0, rel=0.3)


def test_buckets_refill_over_time(no_sleep):
    """Continuous refill, not a fixed window: a wall-clock window makes every
    client stall until the same instant and then stampede."""
    rl = RateLimiter(tpm=6_000)               # 100 tokens/sec
    rl.acquire(6_000)
    time.sleep(30)                            # advances the fake clock
    assert rl.acquire(3_000) == 0.0           # 30s x 100/s refilled


def test_oversized_request_is_clamped_not_deadlocked(no_sleep):
    """A request bigger than the entire per-minute budget can never fit. Waiting
    forever would hang the ingest; the provider's rejection plus retry is the
    right place to resolve it, so the wait is capped at one budget's worth."""
    rl = RateLimiter(tpm=1_000)
    rl.acquire(1_000)
    assert rl.acquire(50_000) <= 61.0


def test_limiter_tracks_time_spent_waiting(no_sleep):
    rl = RateLimiter(tpm=6_000)
    rl.acquire(6_000)
    rl.acquire(100)
    assert rl.waited_seconds > 0


# ---------------- Gemini: request shape ------------------------------------
def test_gemini_sends_retrieval_document_for_corpus_text(tmp_path):
    emb = _gemini(tmp_path, _echo())
    emb.embed(["a chunk of lesson text"])
    _url, body = emb._client.calls[0]
    assert body["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert body["requests"][0]["model"] == "models/gemini-embedding-001"
    assert body["requests"][0]["content"]["parts"][0]["text"] == "a chunk of lesson text"


def test_gemini_sends_retrieval_query_for_queries(tmp_path):
    """The asymmetry is the whole point: using the document task type for a
    query is a silent accuracy loss on this model."""
    emb = _gemini(tmp_path, _echo())
    emb.embed_query(["what is contrastive loss"])
    _url, body = emb._client.calls[0]
    assert body["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_gemini_marks_itself_asymmetric(tmp_path):
    assert _gemini(tmp_path, _echo()).asymmetric is True
    assert LocalHashEmbedder(dim=32).embed_query(["x"]) == LocalHashEmbedder(dim=32).embed(["x"])


def test_gemini_omits_output_dimensionality_at_native_size(tmp_path):
    emb = _gemini(tmp_path, _echo())
    assert emb.dim == 3072
    emb.embed(["x"])
    assert "outputDimensionality" not in emb._client.calls[0][1]["requests"][0]


def test_gemini_requests_truncation_when_dim_reduced(tmp_path):
    emb = _gemini(tmp_path, _echo(dim=768), embedding_dim=768)
    assert emb.dim == 768
    emb.embed(["x"])
    assert emb._client.calls[0][1]["requests"][0]["outputDimensionality"] == 768


def test_gemini_ignores_nonsense_dimension_requests(tmp_path):
    """The legacy default is 256 — small enough to wreck a 3072-d model if taken
    literally — and a value above native is meaningless."""
    assert _gemini(tmp_path, _echo(), embedding_dim=64).dim == 3072
    assert _gemini(tmp_path, _echo(), embedding_dim=9999).dim == 3072


def test_gemini_normalizes_reduced_dimensions(tmp_path):
    """Only 3072-d output is pre-normalised by Google. Both vector stores treat a
    dot product as cosine, so this is correctness, not cosmetics."""
    def unnormalized(url, body, headers):
        n = len(body["requests"])
        return 200, {"embeddings": [{"values": [3.0, 4.0] + [0.0] * 766} for _ in range(n)]}
    emb = _gemini(tmp_path, unnormalized, embedding_dim=768)
    vec = emb.embed(["x"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, abs_tol=1e-5)


def test_gemini_preserves_input_order(tmp_path):
    emb = _gemini(tmp_path, _echo())
    vecs = emb.embed(["first", "second", "third"])
    assert len(vecs) == 3
    assert vecs[0].index(1.0) == 0 and vecs[1].index(1.0) == 1 and vecs[2].index(1.0) == 2


def test_gemini_rejects_a_mismatched_response_length(tmp_path):
    """Silently zipping a short response to the inputs would attach the wrong
    vector to every chunk after the gap — corrupting the index invisibly."""
    emb = _gemini(tmp_path, lambda u, b, h: (200, {"embeddings": [{"values": [1.0]}]}))
    emb.max_retries = 1
    with pytest.raises(RuntimeError):
        emb.embed(["a", "b", "c"])


def test_gemini_truncates_to_its_2048_token_window(tmp_path):
    """Gemini truncates over-long input server-side and says nothing, which would
    quietly drop the tail of every large chunk. Truncating locally keeps it
    visible and exact."""
    emb = _gemini(tmp_path, _echo())
    assert emb.max_input_tokens == 2048
    emb.embed(["word " * 20_000])
    sent = emb._client.calls[0][1]["requests"][0]["content"]["parts"][0]["text"]
    assert len(sent) < len("word " * 20_000)


def test_gemini_requires_a_key_with_an_actionable_message(tmp_path):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiEmbedder(Settings(_env_file=None, data_dir=tmp_path,
                                embedding_provider="gemini", gemini_api_key=""))


def test_gemini_defaults_to_free_tier_pacing(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        embedding_provider="gemini", gemini_api_key="k")
    emb = GeminiEmbedder(settings)
    assert emb.limiter.rpm == GEMINI_FREE_RPM
    assert emb.limiter.tpm == GEMINI_FREE_TPM


def test_gemini_pacing_can_be_overridden_and_disabled(tmp_path):
    base = dict(_env_file=None, data_dir=tmp_path / "d",
                embedding_provider="gemini", gemini_api_key="k")
    assert GeminiEmbedder(Settings(**base, embedding_tpm=5000)).limiter.tpm == 5000
    off = GeminiEmbedder(Settings(**base, embedding_rpm=-1, embedding_tpm=-1))
    assert off.limiter.enabled is False


def test_gemini_ignores_a_wrong_provider_model_id(tmp_path):
    """Switching provider leaves the previous provider's model id in settings;
    sending `text-embedding-3-large` to Gemini would just fail."""
    emb = _gemini(tmp_path, _echo(), embedding_model="text-embedding-3-large")
    assert emb.model == "gemini-embedding-001"


# ---------------- batching --------------------------------------------------
def test_batches_respect_the_token_budget_not_just_item_count(tmp_path):
    """96 chunks x 900 tokens is 86k tokens in one request — over any free-tier
    per-minute ceiling no matter how patiently we pace between requests."""
    emb = _gemini(tmp_path, _echo())
    emb.limiter = RateLimiter(rpm=0, tpm=1000)
    batches = emb._batches(["word " * 100] * 40)      # ~125 tokens each
    assert len(batches) > 1
    for batch in batches:
        assert sum(len(t) // 4 for t in batch) <= 1000 * 1.2


def test_batches_respect_item_count_when_untokened(tmp_path):
    emb = _gemini(tmp_path, _echo())
    emb.limiter = None
    emb.batch_size = 5
    assert [len(b) for b in emb._batches(["x"] * 12)] == [5, 5, 2]


def test_deduplicates_identical_inputs(tmp_path):
    emb = _gemini(tmp_path, _echo())
    emb.cache = None
    vecs = emb.embed(["same", "same", "same"])
    assert len(vecs) == 3
    assert len(emb._client.calls[0][1]["requests"]) == 1     # one unique text sent
    assert vecs[0] == vecs[1] == vecs[2]


def test_empty_input_makes_no_request(tmp_path):
    emb = _gemini(tmp_path, _echo())
    assert emb.embed([]) == []
    assert emb._client.calls == []


# ---------------- retry -----------------------------------------------------
def test_retries_on_429_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    state = {"n": 0}

    def flaky(url, body, headers):
        state["n"] += 1
        if state["n"] == 1:
            return 429, {"error": "rate limited"}
        return 200, {"embeddings": [{"values": [1.0] + [0.0] * 3071}]}

    emb = _gemini(tmp_path, flaky)
    assert emb.embed(["x"])
    assert state["n"] == 2


def test_does_not_retry_a_bad_key(tmp_path, monkeypatch):
    """403 is not transient. Retrying it five times just delays a clear error."""
    monkeypatch.setattr(time, "sleep", lambda s: None)
    state = {"n": 0}

    def denied(url, body, headers):
        state["n"] += 1
        return 403, {"error": "permission denied"}

    emb = _gemini(tmp_path, denied)
    with pytest.raises(httpx.HTTPStatusError):
        emb.embed(["x"])
    assert state["n"] == 1


# ---------------- caching ---------------------------------------------------
def test_cache_keys_queries_and_documents_separately(tmp_path):
    """Asymmetric providers return different vectors for the same text by task
    type. Sharing a cache entry would serve a document vector for a query."""
    cache = EmbeddingCache(tmp_path / "c.db")

    def by_task(url, body, headers):
        task = body["requests"][0]["taskType"]
        mark = 1.0 if task == "RETRIEVAL_DOCUMENT" else -1.0
        return 200, {"embeddings": [{"values": [mark] + [0.0] * 3071}
                                    for _ in body["requests"]]}

    emb = _gemini(tmp_path, by_task)
    emb.cache = cache
    doc = emb.embed(["shared text"])[0]
    qry = emb.embed_query(["shared text"])[0]
    assert doc != qry
    # served from cache the second time, still distinct
    assert emb.embed(["shared text"])[0] == doc
    assert emb.embed_query(["shared text"])[0] == qry


def test_cache_avoids_a_second_request(tmp_path):
    emb = _gemini(tmp_path, _echo())
    emb.cache = EmbeddingCache(tmp_path / "c2.db")
    emb.embed(["reused text"])
    calls = len(emb._client.calls)
    emb.embed(["reused text"])
    assert len(emb._client.calls) == calls


def test_cache_ignores_vectors_of_the_wrong_dimension(tmp_path):
    """Guards the model-switch case: a cached 3072-d vector must not be served to
    a 768-d embedder."""
    cache = EmbeddingCache(tmp_path / "c3.db")
    cache.put_many("gemini-embedding-001#document",
                   [(EmbeddingCache.key("t"), [0.1] * 3072)])
    emb = _gemini(tmp_path, _echo(dim=768), embedding_dim=768)
    emb.cache = cache
    assert len(emb.embed(["t"])[0]) == 768


# ---------------- OpenAI ----------------------------------------------------
def test_openai_is_symmetric_and_sends_no_task_type(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path / "d",
                        embedding_provider="openai", openai_api_key="k")
    emb = OpenAIEmbedder(settings)
    emb.cache = None
    emb._client = StubClient(lambda u, b, h: (200, {"data": [
        {"index": i, "embedding": [1.0] + [0.0] * 3071} for i in range(len(b["input"]))]}))
    assert emb.asymmetric is False
    assert emb.embed(["x"]) == emb.embed_query(["x"])
    assert "taskType" not in emb._client.calls[0][1]


def test_openai_defaults_to_the_large_model(tmp_path):
    emb = OpenAIEmbedder(Settings(_env_file=None, data_dir=tmp_path / "d",
                                  embedding_provider="openai", openai_api_key="k"))
    assert emb.model == "text-embedding-3-large" and emb.dim == 3072


def test_openai_requires_a_key_before_building_a_client(tmp_path):
    """Client construction can fail for environmental reasons (a SOCKS proxy
    without httpx[socks]); that error would mask the real problem."""
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIEmbedder(Settings(_env_file=None, data_dir=tmp_path,
                                embedding_provider="openai", openai_api_key=""))


# ---------------- registry / factory ---------------------------------------
def test_gemini_is_registered_and_selectable(tmp_path):
    emb = create_embedder(Settings(_env_file=None, data_dir=tmp_path / "d",
                                   embedding_provider="gemini", gemini_api_key="k"))
    assert isinstance(emb, GeminiEmbedder)


def test_unknown_provider_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="Unknown embedding provider"):
        create_embedder(Settings(_env_file=None, data_dir=tmp_path,
                                 embedding_provider="nope"))


def test_describe_reports_provider_facts(tmp_path):
    info = _gemini(tmp_path, _echo()).describe()
    assert info["asymmetric"] is True
    assert info["max_input_tokens"] == 2048
    assert info["dim"] == 3072


# ---------------- Ollama ----------------------------------------------------
def _ollama(tmp_path, responder, model="nomic-embed-text", **overrides):
    settings = Settings(_env_file=None, data_dir=tmp_path / "o",
                        embedding_provider="ollama", embedding_model=model, **overrides)
    emb = OllamaEmbedder(settings)
    emb._client = StubClient(responder)
    emb.cache = None
    return emb


def _ollama_echo(dim=768):
    def responder(url, body, headers):
        return 200, {"embeddings": [[0.1] * dim for _ in body.get("input", [])]}
    return responder


def test_ollama_uses_the_batch_endpoint(tmp_path):
    """`/api/embed` takes an array and batches; the legacy `/api/embeddings` takes
    a single `prompt`, so using it would mean one HTTP round trip per chunk."""
    emb = _ollama(tmp_path, _ollama_echo())
    emb.embed(["one", "two", "three"])
    url, body = emb._client.calls[0]
    assert url.endswith("/api/embed")
    assert body["input"] == ["search_document: one", "search_document: two",
                             "search_document: three"]
    assert body["truncate"] is True


def test_ollama_applies_nomic_task_prefixes(tmp_path):
    """nomic-embed-text is *trained* to receive these. Omitting them degrades
    retrieval and nothing at runtime says so."""
    emb = _ollama(tmp_path, _ollama_echo())
    emb.embed(["a corpus chunk"])
    emb.embed_query(["a user question"])
    assert emb._client.calls[0][1]["input"] == ["search_document: a corpus chunk"]
    assert emb._client.calls[1][1]["input"] == ["search_query: a user question"]
    assert emb.asymmetric is True


def test_ollama_applies_e5_prefixes(tmp_path):
    emb = _ollama(tmp_path, _ollama_echo(1024), model="snowflake-arctic-embed2")
    emb.embed(["doc"])
    emb.embed_query(["q"])
    assert emb._client.calls[0][1]["input"] == ["passage: doc"]
    assert emb._client.calls[1][1]["input"] == ["query: q"]


def test_ollama_sends_no_prefix_for_models_that_do_not_want_one(tmp_path):
    emb = _ollama(tmp_path, _ollama_echo(1024), model="bge-m3")
    emb.embed(["doc"])
    emb.embed_query(["q"])
    assert emb._client.calls[0][1]["input"] == ["doc"]
    assert emb._client.calls[1][1]["input"] == ["q"]
    assert emb.asymmetric is False


def test_ollama_knows_model_dimensions_without_a_network_call(tmp_path):
    """Startup must not depend on Ollama being up."""
    for model, dim in (("nomic-embed-text", 768), ("bge-m3", 1024),
                       ("mxbai-embed-large", 1024), ("all-minilm", 384)):
        emb = OllamaEmbedder(Settings(_env_file=None, data_dir=tmp_path / "o",
                                      embedding_provider="ollama", embedding_model=model))
        assert emb.dim == dim, model


def test_ollama_strips_tags_and_namespaces_from_model_ids(tmp_path):
    for model in ("bge-m3:567m", "bge-m3:latest", "library/bge-m3"):
        emb = OllamaEmbedder(Settings(_env_file=None, data_dir=tmp_path / "o",
                                      embedding_provider="ollama", embedding_model=model))
        assert emb.dim == 1024, model


def test_ollama_resolves_an_unknown_model_by_probing(tmp_path):
    """Guessing would build the ANN index at the wrong width, which corrupts every
    subsequent search silently."""
    emb = _ollama(tmp_path, _ollama_echo(512), model="someone/custom-embed:latest")
    assert emb.dim == 0                      # unknown, not assumed
    assert emb.resolve_dim() == 512
    assert emb.dim == 512


def test_ollama_respects_a_narrow_context_window(tmp_path):
    """mxbai-embed-large allows only 512 tokens — smaller than the default chunk
    target, so truncating locally keeps the loss bounded and measurable."""
    narrow = _ollama(tmp_path, _ollama_echo(1024), model="mxbai-embed-large")
    wide = _ollama(tmp_path, _ollama_echo(), model="nomic-embed-text")
    assert narrow.max_input_tokens < 512
    assert wide.max_input_tokens > 8000

    narrow.embed(["word " * 5000])
    sent = narrow._client.calls[0][1]["input"][0]
    assert len(sent) < len("word " * 5000)


def test_ollama_reports_its_facts(tmp_path):
    info = _ollama(tmp_path, _ollama_echo()).describe()
    assert info["local"] is True and info["cost"] == "free"
    assert info["rpm"] == 0 and info["tpm"] == 0          # unmetered
    assert info["context_window"] == 8192
    assert info["prefixes"]["query"] == "search_query: "


def test_ollama_is_not_rate_limited(tmp_path):
    """Local inference has no quota; pacing it would only make ingest slower."""
    assert _ollama(tmp_path, _ollama_echo()).limiter is None


def test_ollama_never_proxies_a_localhost_call(tmp_path):
    """Routing a localhost request through a corporate SOCKS/HTTP proxy is always
    wrong, and merely having ALL_PROXY set breaks client construction when
    httpx[socks] is absent."""
    assert OllamaEmbedder.trust_env is False


def test_ollama_normalizes_host_without_a_scheme(tmp_path, monkeypatch):
    """OLLAMA_HOST is conventionally bare `host:port`."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    emb = OllamaEmbedder(Settings(_env_file=None, data_dir=tmp_path / "o",
                                  embedding_provider="ollama",
                                  ollama_url="192.168.1.9:11434"))
    assert emb.base_url == "http://192.168.1.9:11434"


def test_ollama_ignores_a_leftover_model_id_from_another_provider(tmp_path):
    for stale in ("text-embedding-3-large", "gemini-embedding-001", "local-hash-256"):
        emb = OllamaEmbedder(Settings(_env_file=None, data_dir=tmp_path / "o",
                                      embedding_provider="ollama", embedding_model=stale))
        assert emb.model == "nomic-embed-text", stale


def test_ollama_unreachable_gives_an_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)

    class Refuse:
        calls: list = []

        def post(self, url, headers=None, json=None):    # noqa: A002
            raise httpx.ConnectError("refused", request=httpx.Request("POST", url))

    emb = _ollama(tmp_path, _ollama_echo())
    emb._client = Refuse()
    emb.max_retries = 1
    with pytest.raises(RuntimeError, match="ollama serve"):
        emb.embed(["x"])


def test_ollama_missing_model_says_how_to_pull_it(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    emb = _ollama(tmp_path, lambda u, b, h: (404, {"error": "model not found"}))
    emb.max_retries = 1
    with pytest.raises(RuntimeError, match="ollama pull"):
        emb.embed(["x"])


def test_ollama_rejects_a_short_response(tmp_path, monkeypatch):
    """An older server that only honours `prompt` returns one vector for many
    inputs; zipping that would attach the wrong vector to every later chunk."""
    monkeypatch.setattr(time, "sleep", lambda s: None)
    emb = _ollama(tmp_path, lambda u, b, h: (200, {"embeddings": [[0.1] * 768]}))
    emb.max_retries = 1
    with pytest.raises(RuntimeError, match="upgrade Ollama"):
        emb.embed(["a", "b", "c"])


def test_ollama_vectors_are_normalized(tmp_path):
    emb = _ollama(tmp_path, lambda u, b, h: (
        200, {"embeddings": [[3.0, 4.0] + [0.0] * 766 for _ in b["input"]]}))
    vec = emb.embed(["x"])[0]
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, abs_tol=1e-5)


def test_ollama_matryoshka_truncation(tmp_path):
    emb = _ollama(tmp_path, _ollama_echo(), embedding_dim=256)
    assert emb.dim == 256
    assert len(emb.embed(["x"])[0]) == 256


def test_ollama_caches_query_and_document_separately(tmp_path):
    emb = _ollama(tmp_path, lambda u, b, h: (
        200, {"embeddings": [[1.0 if "document" in b["input"][0] else -1.0] + [0.0] * 767
                             for _ in b["input"]]}))
    emb.cache = EmbeddingCache(tmp_path / "oc.db")
    doc, qry = emb.embed(["same"])[0], emb.embed_query(["same"])[0]
    assert doc != qry
    assert emb.embed(["same"])[0] == doc and emb.embed_query(["same"])[0] == qry


def test_ollama_is_registered_and_needs_no_key(tmp_path):
    """No credential at all — the point of the provider."""
    emb = create_embedder(Settings(_env_file=None, data_dir=tmp_path / "o",
                                   embedding_provider="ollama"))
    assert isinstance(emb, OllamaEmbedder)
