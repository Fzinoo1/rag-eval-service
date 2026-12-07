"""Embedding functions.

HashedTfidfEmbedder is a dependency-free, deterministic embedder (feature hashing of
unigrams and bigrams, log-scaled, L2-normalised). It is good enough for a small corpus
and means tests and CI run with no model download and no API key. In production you
would register a VoyageAI, OpenAI or sentence-transformers function here instead; the
store and retriever do not care which.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np
from chromadb import Documents, EmbeddingFunction, Embeddings

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "it",
    "for",
    "on",
    "be",
    "by",
    "with",
    "as",
    "at",
    "that",
    "this",
    "are",
    "can",
    "must",
    "you",
    "your",
    "if",
    "not",
}


def _stem(t: str) -> str:
    """Tiny suffix stripper: enough to match 'locks' with 'lock' and 'checked' with 'check'."""
    for suf in ("ing", "ies", "ed", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


class HashedTfidfEmbedder(EmbeddingFunction):
    def __init__(self, dim: int = 4096, idf: np.ndarray | None = None):
        self.dim = dim
        self.idf = idf if idf is not None else np.ones(dim, dtype=np.float32)

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]

    def fit(self, texts: list[str]) -> HashedTfidfEmbedder:
        """Learn smoothed IDF per hash bucket from the corpus."""
        df = np.zeros(self.dim, dtype=np.float32)
        for t in texts:
            for b in {self._bucket(f) for f in self._features(t)}:
                df[b] += 1.0
        n = max(1, len(texts))
        self.idf = (np.log((n + 1) / (df + 1)) + 1.0).astype(np.float32)
        return self

    def save(self, path: Path) -> None:
        np.save(path, self.idf)

    def load(self, path: Path) -> HashedTfidfEmbedder:
        if path.exists():
            self.idf = np.load(path)
        return self

    def _bucket(self, feature: str) -> int:
        h = hashlib.blake2b(feature.encode(), digest_size=4).digest()
        return int.from_bytes(h, "little") % self.dim

    def embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for f in self._features(text):
            vec[self._bucket(f)] += 1.0
        vec = np.log1p(vec) * self.idf
        norm = math.sqrt(float(vec @ vec))
        return vec / norm if norm else vec

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (chroma's signature)
        return [self.embed_one(t).tolist() for t in input]

    # chroma persists the function name so it can validate on reload
    @staticmethod
    def name() -> str:
        return "hashed_tfidf"

    def get_config(self) -> dict:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> HashedTfidfEmbedder:
        return HashedTfidfEmbedder(dim=config.get("dim", 4096))
