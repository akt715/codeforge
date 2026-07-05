"""Built-in embedding providers.

- local: deterministic feature-hashing embedder. Zero dependencies, zero
  network, good enough for lexical-ish semantic recall in lightweight mode.
- openai: text-embedding-3-small via REST (no SDK dependency).

Add providers with @register_embedder("name").
"""

from __future__ import annotations

import hashlib
import math
import re

import httpx

from codeforge.vector.base import EmbeddingModel, register_embedder

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+|\d+")


def _subtokens(token: str) -> list[str]:
    """Split identifiers: snake_case, camelCase, PascalCase → words."""
    parts = token.split("_")
    out = []
    for p in parts:
        out += re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", p)
    return [w.lower() for w in out if w]


@register_embedder("local")
class LocalHashEmbedder(EmbeddingModel):
    """Feature-hashing bag-of-subtokens with L2 normalization."""

    def __init__(self, settings=None, dim: int | None = None):
        self.dim = dim or (settings.embedding_dim if settings else 256)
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


@register_embedder("openai")
class OpenAIEmbedder(EmbeddingModel):
    def __init__(self, settings=None):
        self.api_key = settings.openai_api_key
        self.model = "text-embedding-3-small"
        self.dim = 1536
        self.name = self.model
        if not self.api_key:
            raise ValueError("CODEFORGE_OPENAI_API_KEY required for openai embeddings")

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": [t[:8000] for t in texts]},
            timeout=60,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]
