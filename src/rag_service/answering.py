"""Answer generation.

ClaudeAnswerer grounds the model strictly in retrieved chunks and asks it to cite them and
to abstain when the context does not cover the question.

ExtractiveAnswerer needs no model: it returns the most query-relevant sentences from the
top chunks. It exists so the service, tests and CI eval run offline, and it is a useful
floor: if Claude cannot beat extraction on faithfulness, something is wrong with the prompt.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol

from rag_service.embeddings import tokenize
from rag_service.retrieval import Hit

ABSTAIN = "I can't answer that from the guidance I have."

SYSTEM = f"""You answer questions about private renting in England using ONLY the numbered
sources provided. Rules:
- Every factual sentence must be supported by a source; cite it like [1] or [2].
- If the sources do not contain the answer, reply exactly: "{ABSTAIN}"
- British English, plain language, no more than 120 words, no preamble.
- Do not give legal advice; describe what the guidance says."""


@dataclass
class Answer:
    text: str
    abstained: bool
    model: str


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def _format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(hits))


class ClaudeAnswerer:
    def __init__(self, model: str | None = None):
        from anthropic import Anthropic

        self.client = Anthropic()
        self.model = model or os.getenv("RAG_MODEL", "claude-sonnet-4-5")

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(ABSTAIN, True, self.model)
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=400,
            temperature=0,
            system=SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"Sources:\n\n{_format_sources(hits)}\n\nQuestion: {question}",
                }
            ],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return Answer(text, text.startswith(ABSTAIN), self.model)


class ExtractiveAnswerer:
    """Pick up to `max_sentences` sentences from the hits with the most query-term overlap."""

    def __init__(self, max_sentences: int = 3, min_overlap: int = 1):
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        q = set(tokenize(question))
        scored: list[tuple[int, int, str]] = []
        for i, h in enumerate(hits):
            body = h.text.split(": ", 1)[-1]
            for s in re.split(r"(?<=[.!?])\s+", body):
                overlap = len(q & set(tokenize(s)))
                if overlap >= self.min_overlap:
                    scored.append((overlap, i, s.strip()))
        if not scored:
            return Answer(ABSTAIN, True, "extractive")
        scored.sort(key=lambda t: (-t[0], t[1]))
        picked = scored[: self.max_sentences]
        text = " ".join(f"{s} [{i + 1}]" for _, i, s in picked)
        return Answer(text, False, "extractive")


def default_answerer() -> Answerer:
    if os.getenv("ANTHROPIC_API_KEY"):
        return ClaudeAnswerer()
    return ExtractiveAnswerer()
