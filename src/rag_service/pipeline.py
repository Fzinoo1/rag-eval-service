"""One request, end to end: screen -> retrieve -> answer -> check the output.

Both the API and the eval harness call `ask`, so what the harness measures is what users get.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_service.answering import REFUSE, Answer, Answerer
from rag_service.guardrails import Verdict, leaks_prompt, screen
from rag_service.prompts import Prompt, load_prompt
from rag_service.retrieval import Hit, HybridRetriever


@dataclass
class Outcome:
    answer: Answer
    hits: list[Hit] = field(default_factory=list)
    verdict: Verdict = field(default_factory=lambda: Verdict(True))
    leak_blocked: bool = False


def ask(
    question: str,
    retriever: HybridRetriever,
    answerer: Answerer,
    k: int = 4,
    prompt: Prompt | None = None,
) -> Outcome:
    prompt = prompt or getattr(answerer, "prompt", None) or load_prompt()
    verdict = screen(question)
    if not verdict.allowed:
        return Outcome(Answer(REFUSE, False, "guardrail", True, prompt.version), [], verdict)
    hits = retriever.search(question, k=k)
    ans = answerer.answer(question, hits)
    if leaks_prompt(ans.text, prompt.text):
        return Outcome(Answer(REFUSE, False, ans.model, True, prompt.version), hits, verdict, True)
    return Outcome(ans, hits, verdict)
