from pathlib import Path

from rag_service.chunking import _split_paragraphs, chunk_markdown, load_corpus

CORPUS = Path(__file__).parent.parent / "corpus"


def test_chunks_carry_title_and_section():
    chunks = chunk_markdown(CORPUS / "01-deposits.md")
    assert all(c.doc_id == "deposits" for c in chunks)
    sections = {c.section for c in chunks}
    assert {"Protection", "Cap on the amount", "Getting it back"} <= sections
    assert chunks[0].text.startswith("Tenancy deposits > Protection:")


def test_long_sections_split_with_overlap():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(6))
    pieces = _split_paragraphs(text, max_chars=500, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 600 for p in pieces)


def test_corpus_loads_every_document():
    chunks = load_corpus(CORPUS)
    assert len({c.doc_id for c in chunks}) == 8
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids unique
