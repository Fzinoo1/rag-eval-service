"""CLI: rag-ingest [--corpus corpus] [--chroma .chroma]"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_service.chunking import load_corpus
from rag_service.retrieval import HybridRetriever


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus")
    p.add_argument("--chroma", default=os.getenv("RAG_CHROMA_PATH", ".chroma"))
    a = p.parse_args(argv)
    chunks = load_corpus(Path(a.corpus))
    n = HybridRetriever(a.chroma).index(chunks)
    docs = len({c.doc_id for c in chunks})
    print(f"Indexed {n} chunks from {docs} documents into {a.chroma}")


if __name__ == "__main__":
    main()
