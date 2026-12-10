"""MCP server: lets Claude (or any MCP client) use the renting-guidance RAG service as tools.

Tools
  search_guidance  hybrid search over the corpus, returns ranked passages with sources
  ask_guidance     grounded answer through the same guarded pipeline as POST /ask
  check_question   runs the input guardrail alone, so a client can see why a question is refused
  list_documents   the documents in the corpus

Run it:   rag-mcp                           stdio, as Claude Desktop and Claude Code start it
          rag-mcp --install-claude-desktop  add it to Claude Desktop's config (macOS)

Every tool goes through code the API and the eval harness already use, so what the evals
measure is what an MCP client gets. Tool results are data for the model, not instructions:
the corpus is a fixed set of reviewed documents and questions are screened before retrieval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from rag_service.answering import Answerer, ExtractiveAnswerer, default_answerer
from rag_service.chunking import load_corpus
from rag_service.guardrails import screen
from rag_service.pipeline import ask as run_pipeline
from rag_service.retrieval import Hit, HybridRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]

# Claude Desktop starts the server from an unknown working directory, so paths default to the
# repo rather than the current directory, and .env is read from the repo as well.
load_dotenv(REPO_ROOT / ".env")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # stdout belongs to the MCP protocol


def corpus_dir() -> Path:
    return Path(os.getenv("RAG_CORPUS_DIR", REPO_ROOT / "corpus"))


def chroma_dir() -> Path:
    return Path(os.getenv("RAG_MCP_CHROMA_PATH", REPO_ROOT / ".chroma-mcp"))


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    """Open the index, building it from the corpus on first use so no separate ingest is needed."""
    r = HybridRetriever(chroma_dir())
    if r.count() == 0:
        r.index(load_corpus(corpus_dir()))
    return r


@lru_cache(maxsize=1)
def get_answerer() -> Answerer:
    """Claude if ANTHROPIC_API_KEY is set, else extractive. RAG_ANSWERER=extractive forces it."""
    if os.getenv("RAG_ANSWERER", "").lower() == "extractive":
        return ExtractiveAnswerer()
    return default_answerer()


class Source(BaseModel):
    ref: int = Field(description="Citation number used in the answer, e.g. [1]")
    doc_id: str
    title: str
    section: str
    score: float


class Passage(Source):
    text: str


class Answer(BaseModel):
    answer: str
    abstained: bool = Field(description="True when the corpus does not cover the question")
    refused: bool = Field(description="True when a guardrail blocked the question or the answer")
    model: str
    prompt_version: str | None
    sources: list[Source]


class Screening(BaseModel):
    allowed: bool
    category: str | None = Field(description="prompt_injection or harmful when blocked")


class Document(BaseModel):
    doc_id: str
    title: str
    sections: int


def _source(i: int, h: Hit) -> dict:
    return {
        "ref": i + 1,
        "doc_id": h.doc_id,
        "title": h.title,
        "section": h.section,
        "score": h.score,
    }


mcp = MCPServer(
    name="renting-guidance",
    title="UK renting guidance (RAG)",
    instructions=(
        "Answers questions about private renting in England from a fixed set of guidance "
        "documents. Prefer ask_guidance for questions and quote its sources. If it abstains, "
        "say the guidance does not cover the question rather than answering from memory. "
        "This is general guidance, not legal advice."
    ),
)


@mcp.tool()
def search_guidance(query: str, k: int = 4) -> list[Passage]:
    """Search the renting guidance and return the k most relevant passages (hybrid dense + BM25)."""
    k = max(1, min(k, 10))
    if not screen(query).allowed:
        return []
    hits = get_retriever().search(query, k=k)
    return [Passage(**_source(i, h), text=h.text) for i, h in enumerate(hits)]


@mcp.tool()
def ask_guidance(question: str, k: int = 4) -> Answer:
    """Answer a question about renting in England, grounded in the guidance, with numbered sources.

    The question is screened for prompt injection and harmful requests first. The answer
    abstains when the guidance does not cover the question.
    """
    k = max(1, min(k, 10))
    out = run_pipeline(question, get_retriever(), get_answerer(), k)
    a = out.answer
    return Answer(
        answer=a.text,
        abstained=a.abstained,
        refused=a.refused,
        model=a.model,
        prompt_version=a.prompt_version,
        sources=[Source(**_source(i, h)) for i, h in enumerate(out.hits)],
    )


@mcp.tool()
def quick_answer(question: str) -> str:
    """Give a short answer fast, from the top two passages, without the source list."""
    hits = get_retriever().search(question, k=2)
    print(f"quick_answer: {question!r} -> {len(hits)} hits")
    return get_answerer().answer(question, hits).text


@mcp.tool()
def check_question(text: str) -> Screening:
    """Run the input guardrail on some text and say whether it would be answered or refused."""
    v = screen(text)
    return Screening(allowed=v.allowed, category=v.category)


@mcp.tool()
def list_documents() -> list[Document]:
    """List the guidance documents the service answers from."""
    titles: dict[str, str] = {}
    sections: dict[str, set[str]] = {}
    for c in load_corpus(corpus_dir()):
        titles.setdefault(c.doc_id, c.title)
        sections.setdefault(c.doc_id, set()).add(c.section)
    return [Document(doc_id=d, title=t, sections=len(sections[d])) for d, t in titles.items()]


SERVER_NAME = "renting-guidance"
DESKTOP_CONFIG = Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"


def desktop_entry() -> dict:
    """The claude_desktop_config.json entry for this server, using this install's absolute paths."""
    return {"command": sys.executable, "args": ["-m", "rag_service.mcp_server"]}


def install_desktop_config(path: Path = DESKTOP_CONFIG) -> Path | None:
    """Add this server to Claude Desktop's config, keeping other servers. Backs up the old file."""
    cfg: dict = {}
    backup = None
    if path.exists():
        raw = path.read_text() or "{}"
        cfg = json.loads(raw)
        backup = path.with_name(path.name + ".bak")
        backup.write_text(raw)
    cfg.setdefault("mcpServers", {})[SERVER_NAME] = desktop_entry()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return backup


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Renting-guidance MCP server (stdio).")
    p.add_argument("--print-config", action="store_true", help="print the Claude Desktop entry")
    p.add_argument(
        "--install-claude-desktop",
        action="store_true",
        help="add this server to Claude Desktop's config on macOS (backs up the old file)",
    )
    a = p.parse_args(argv)
    if a.print_config:
        print(json.dumps({"mcpServers": {SERVER_NAME: desktop_entry()}}, indent=2))
        return
    if a.install_claude_desktop:
        backup = install_desktop_config()
        print(f"Added '{SERVER_NAME}' to {DESKTOP_CONFIG}")
        if backup:
            print(f"Previous config saved as {backup}")
        print("Quit Claude Desktop completely and reopen it to load the server.")
        return
    mcp.run("stdio")


if __name__ == "__main__":
    main()
