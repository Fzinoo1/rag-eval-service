"""Versioned system prompts.

Each prompt is a file (v1.md, v2.md, ...) so a change is a reviewable diff, and every eval
result records the version and a short hash of the exact text it ran with. Pick the version
with RAG_PROMPT_VERSION or `rag-eval --prompt`.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).parent
DEFAULT_VERSION = "v2"

ABSTAIN = "I can't answer that from the guidance I have."
REFUSE = "I can't help with that. I can answer questions about renting guidance in England."


@dataclass(frozen=True)
class Prompt:
    version: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]


def available() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("v*.md"))


def load_prompt(version: str | None = None) -> Prompt:
    version = version or os.getenv("RAG_PROMPT_VERSION", DEFAULT_VERSION)
    path = PROMPT_DIR / f"{version}.md"
    if not path.exists():
        raise ValueError(f"Unknown prompt version {version!r}; available: {available()}")
    text = path.read_text().strip().format(abstain=ABSTAIN, refuse=REFUSE)
    return Prompt(version, text)
