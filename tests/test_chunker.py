"""Unit tests for token-aware chunking and document loaders."""

import pytest

from src.ingestion.chunker import TokenAwareChunker
from src.ingestion.loaders import load_directory, load_file
from src.models import Document


def test_chunker_validates_bounds():
    with pytest.raises(ValueError):
        TokenAwareChunker(chunk_size=0, chunk_overlap=0, use_tiktoken=False)
    with pytest.raises(ValueError):
        TokenAwareChunker(chunk_size=10, chunk_overlap=10, use_tiktoken=False)
    with pytest.raises(ValueError):
        TokenAwareChunker(chunk_size=10, chunk_overlap=-1, use_tiktoken=False)


def test_chunker_respects_size_and_overlap_and_metadata():
    words = [f"word{i}" for i in range(25)]
    doc = Document(
        text=" ".join(words),
        source="docs/guide.md",
        metadata={"page": 3, "section": "intro"},
    )
    chunker = TokenAwareChunker(chunk_size=10, chunk_overlap=3, use_tiktoken=False)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 4
    assert all(c.token_count <= 10 for c in chunks)
    assert all(c.source == "docs/guide.md" for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert chunks[0].metadata["page"] == 3
    assert chunks[0].metadata["section"] == "intro"

    # Verify sliding-window overlap between chunk 0 and chunk 1
    assert "word7 word8 word9" in chunks[0].text
    assert "word7 word8 word9" in chunks[1].text


def test_chunker_ids_are_deterministic():
    doc = Document(text="alpha beta gamma delta", source="a.txt")
    chunker = TokenAwareChunker(chunk_size=10, chunk_overlap=2, use_tiktoken=False)
    first = chunker.chunk_document(doc)
    second = chunker.chunk_document(doc)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_loaders_read_txt_and_md_deterministically(tmp_path):
    (tmp_path / "b.md").write_text("Second doc content.", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First doc content.", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"\x00\x01")

    docs = load_directory(tmp_path)
    assert [d.metadata["file_name"] for d in docs] == ["a.txt", "b.md"]

    with pytest.raises(ValueError):
        load_file(tmp_path / "ignore.bin")
