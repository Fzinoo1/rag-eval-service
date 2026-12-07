"""Split markdown documents into chunks that carry their heading path.

Chunks are section-based (one per `##` heading) with the document title prefixed, so a
retrieved chunk is self-describing: "Tenancy deposits > Cap on the amount: ...".
Long sections are further split on paragraphs with a small overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = FRONT_MATTER.match(raw)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, raw[m.end() :]


def _split_paragraphs(text: str, max_chars: int, overlap: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    buf = ""
    for p in paras:
        if buf and len(buf) + len(p) + 2 > max_chars:
            out.append(buf)
            buf = buf[-overlap:] + "\n\n" + p if overlap else p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        out.append(buf)
    return out


def chunk_markdown(path: Path, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    doc_id = meta.get("id", path.stem)
    title = meta.get("title", path.stem)
    # drop the H1 line, split on H2
    body = re.sub(r"^# .*\n", "", body.strip(), count=1)
    sections = re.split(r"^## ", body, flags=re.M)
    chunks: list[Chunk] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        heading, _, text = sec.partition("\n")
        for i, piece in enumerate(_split_paragraphs(text.strip(), max_chars, overlap)):
            cid = f"{doc_id}::{_slug(heading)}::{i}"
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    title=title,
                    section=heading.strip(),
                    text=f"{title} > {heading.strip()}: {piece}",
                    metadata={"doc_id": doc_id, "title": title, "section": heading.strip()},
                )
            )
    return chunks


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path))
    return chunks
