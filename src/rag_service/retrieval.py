"""Hybrid retrieval: dense (Chroma) + sparse (BM25), fused with reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from rag_service.chunking import Chunk
from rag_service.embeddings import HashedTfidfEmbedder, tokenize

COLLECTION = "renting_guidance"


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None


class HybridRetriever:
    def __init__(self, chroma_path: str | Path = ".chroma", dim: int = 4096):
        self.path = Path(chroma_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.embedder = HashedTfidfEmbedder(dim=dim).load(self.path / "idf.npy")
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection = self.client.get_or_create_collection(
            COLLECTION, embedding_function=self.embedder, metadata={"hnsw:space": "cosine"}
        )
        self._bm25: BM25Okapi | None = None
        self._ids: list[str] = []
        self._docs: dict[str, dict] = {}
        self._load_sparse()

    # ---- indexing -----------------------------------------------------------------
    def index(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        self.embedder.fit([c.text for c in chunks]).save(self.path / "idf.npy")
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        self._load_sparse()
        return len(chunks)

    def _load_sparse(self) -> None:
        got = self.collection.get(include=["documents", "metadatas"])
        self._ids = list(got["ids"])
        self._docs = {
            i: {"text": d, **m}
            for i, d, m in zip(self._ids, got["documents"], got["metadatas"], strict=True)
        }
        self._bm25 = (
            BM25Okapi([tokenize(self._docs[i]["text"]) for i in self._ids]) if self._ids else None
        )

    def count(self) -> int:
        return len(self._ids)

    # ---- querying -----------------------------------------------------------------
    def search(self, query: str, k: int = 4, candidates: int = 12, rrf_k: int = 60) -> list[Hit]:
        if not self._ids:
            return []
        n = min(candidates, len(self._ids))
        dense = self.collection.query(query_texts=[query], n_results=n, include=["distances"])
        dense_rank = {cid: r for r, cid in enumerate(dense["ids"][0])}

        assert self._bm25 is not None
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self._ids)), key=lambda i: -scores[i])[:n]
        sparse_rank = {self._ids[i]: r for r, i in enumerate(order) if scores[i] > 0}

        fused: dict[str, float] = {}
        for cid, r in dense_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r + 1)
        for cid, r in sparse_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r + 1)

        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [
            Hit(
                chunk_id=cid,
                doc_id=self._docs[cid]["doc_id"],
                title=self._docs[cid]["title"],
                section=self._docs[cid]["section"],
                text=self._docs[cid]["text"],
                score=round(s, 5),
                dense_rank=dense_rank.get(cid),
                sparse_rank=sparse_rank.get(cid),
            )
            for cid, s in top
        ]
