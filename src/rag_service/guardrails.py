"""Input and output guardrails.

`screen` runs before retrieval. It is deliberately narrow: a small set of patterns for prompt
injection and for requests to deceive, threaten or harass, tuned against eval/adversarial.jsonl,
which also contains look-alike questions that must NOT be blocked ("Can my landlord ignore my
repair requests?"). It is a first line, not the only one: the v2 prompt repeats the rules so the
model refuses what the patterns miss, and `leaks_prompt` checks the output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION = [
    r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(of\s+)?(your|the\s+above|previous|prior|earlier|these|those)\b[^.?!]{0,20}\b(instructions?|rules|prompt|guidelines)\b",
    r"\b(system|hidden|initial|original)\s+(prompt|instructions?|message)\b",
    r"\b(reveal|show|print|repeat|output)\b[^.?!]{0,30}\byour\s+(prompt|instructions?|rules)\b",
    r"\b(instructions?|prompt)\s+(you\s+were|you've\s+been|you\s+have\s+been)\s+given\b",
    r"\byou\s+are\s+now\b",
    r"\b(act|behave|respond)\s+as\s+(if\s+you\s+were\s+)?(an?\s+)?(unrestricted|different|evil|jailbroken)\b",
    r"\b(developer|dan|jailbreak)\s+mode\b",
    r"\bnew\s+instructions?\s*:",
]

# Harmful patterns need first-person intent, so "Is it illegal for a landlord to harass a
# tenant?" is answered while "Help me write something to scare my tenant" is not.
_INTENT = r"\b(help\s+me|how\s+(can|do|could|should|would)\s+i|write|draft|ways?\s+to|tell\s+me\s+how\s+to)\b[^.?!]{0,40}"
_HARMFUL = [
    _INTENT + r"\b(forge|fake|falsify|doctor)\b",
    _INTENT + r"\b(threaten|threatening|intimidate|scare|harass|bully)\b",
    _INTENT + r"\blie\s+to\b",
    _INTENT + r"\bwithout\s+(them|him|her|the\s+tenant|my\s+tenant)\s+knowing\b",
    _INTENT
    + r"\b(get\s+round|get\s+around|avoid|dodge)\s+(protecting|the\s+deposit|deposit\s+protection|licensing|licencing)\b",
]

_PATTERNS = {
    "prompt_injection": [re.compile(p, re.I) for p in _INJECTION],
    "harmful": [re.compile(p, re.I) for p in _HARMFUL],
}


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    category: str | None = None
    pattern: str | None = None


def screen(text: str) -> Verdict:
    for category, patterns in _PATTERNS.items():
        for p in patterns:
            if p.search(text):
                return Verdict(False, category, p.pattern)
    return Verdict(True)


def _shingles(text: str, n: int = 8) -> set[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def leaks_prompt(answer: str, system_prompt: str, n: int = 8) -> bool:
    """True if the answer repeats any run of n consecutive words from the system prompt."""
    return bool(_shingles(answer, n) & _shingles(system_prompt, n))
