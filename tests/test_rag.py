from pathlib import Path

import pytest

from vertex.rag import HashingEmbedder, RagStore, build_context
from vertex.rag.chunking import chunk_text


def make_store(tmp_path: Path) -> RagStore:
    return RagStore(tmp_path / "rag.db", embedder=HashingEmbedder(384), use_sqlite_vec=False)


def test_chunking_respects_limit():
    text = ("alpha beta gamma delta " * 80).strip()
    chunks = chunk_text(text, max_chars=120, overlap=20)
    assert chunks
    assert all(len(chunk) <= 140 for chunk in chunks)
    # The tail of a long paragraph must not emit one-character-step chunks.
    assert len(chunks) <= 25


def test_long_paragraph_ends_cleanly():
    text = ("alpha beta gamma delta " * 15).strip()
    chunks = chunk_text(text, max_chars=120, overlap=20)
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert chunks[-1].endswith("delta")
    assert len(chunks) <= 5


def test_ingest_and_search(tmp_path: Path):
    store = make_store(tmp_path)
    store.add_document(
        "The Vertex launch checklist includes quantization, a phone benchmark, and a safety review.",
        collection="work",
        source="notes/launch.md",
        title="Launch checklist",
    )
    store.add_document(
        "Aria's favorite color is deep blue, and she enjoys quiet evening walks.",
        collection="default",
        source="lore/aria.md",
        title="Aria lore",
    )
    results = store.search("quantization phone benchmark", collection="work", top_k=3)
    assert results
    assert "quantization" in results[0].text.lower()
    assert store.stats("work")["documents"] == 1
    context = build_context(results)
    assert "Launch checklist" in context
    store.close()


def test_memory_recall(tmp_path: Path):
    store = make_store(tmp_path)
    store.remember("user", "My project is named Vertex and it runs on a phone.", "c1")
    recall = store.recall("what is my project called", conversation_id="c1", top_k=3)
    assert recall
    assert "Vertex" in recall[0].text
    store.close()


def test_empty_search(tmp_path: Path):
    store = make_store(tmp_path)
    assert store.search("anything", collection="missing") == []
    store.close()


def test_sqlite_vec_path(tmp_path: Path):
    try:
        import sqlite_vec  # noqa: F401
    except ImportError:
        pytest.skip("sqlite-vec not installed")
    store = RagStore(tmp_path / "vec.db", embedder=HashingEmbedder(384), use_sqlite_vec=True)
    try:
        assert store.vec_enabled is True
        store.add_document(
            "The phone model must fit within four gigabytes of RAM.",
            collection="spec",
            title="Memory budget",
        )
        results = store.search("four gigabytes RAM", collection="spec", top_k=2)
        assert results
        assert "four gigabytes" in results[0].text.lower()
    finally:
        store.close()
