"""FastAPI surface: /health, /ingest, /ask. /ask goes through the guarded pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_service.answering import Answerer, default_answerer
from rag_service.chunking import load_corpus
from rag_service.pipeline import ask as run_pipeline
from rag_service.retrieval import HybridRetriever

load_dotenv()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    score: float
    dense_rank: int | None
    sparse_rank: int | None


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    refused: bool
    model: str
    prompt_version: str | None
    sources: list[Source]


def create_app(
    retriever: HybridRetriever | None = None,
    answerer: Answerer | None = None,
    corpus_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Renting guidance RAG", version="0.1.0")
    app.state.retriever = retriever or HybridRetriever(os.getenv("RAG_CHROMA_PATH", ".chroma"))
    app.state.answerer = answerer or default_answerer()
    app.state.corpus_dir = corpus_dir or Path("corpus")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": app.state.retriever.count()}

    @app.post("/ingest")
    def ingest() -> dict:
        n = app.state.retriever.index(load_corpus(app.state.corpus_dir))
        return {"indexed": n}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        out = run_pipeline(req.question, app.state.retriever, app.state.answerer, req.k)
        ans = out.answer
        return AskResponse(
            answer=ans.text,
            abstained=ans.abstained,
            refused=ans.refused,
            model=ans.model,
            prompt_version=ans.prompt_version,
            sources=[Source(**{k: getattr(h, k) for k in Source.model_fields}) for h in out.hits],
        )

    return app


app = create_app()
