"""Persistent, offline RAG store.

SQLite holds documents, chunks, and FTS5 keyword indexes. When the
`sqlite-vec` extension is available, a vec0 table provides ANN vector search.
Without it, normalized float32 vectors are stored as BLOBs and scored with a
portable cosine/dot-product fallback (fine for small personal corpora).
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .chunking import chunk_text
from .embeddings import Embedder, get_embedder


@dataclass
class SearchResult:
    chunk_id: int
    document_id: int
    text: str
    source: str
    title: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_STOPWORDS = {
    "the", "is", "are", "was", "were", "what", "which", "who", "when", "where",
    "why", "how", "do", "does", "did", "can", "could", "should", "would", "my",
    "your", "our", "their", "his", "her", "its", "this", "that", "these", "those",
    "and", "or", "of", "to", "in", "on", "for", "with", "about", "from", "at",
    "me", "i", "you", "we", "they", "it", "please", "tell", "give", "show",
    "ما", "ماذا", "متى", "أين", "اين", "كيف", "لماذا", "هل", "هو", "هي",
    "في", "على", "عن", "إلى", "الى", "من", "مع", "أو", "او", "و", "هذا",
    "هذه", "ذلك", "التي", "الذي", "لي", "لك", "لنا", "أن", "ان", "إن",
}


def _fts_query(query: str) -> str:
    terms = re.findall(r"[A-Za-z0-9_\u0600-\u06ff]{2,}", query)
    terms = [term for term in terms if term.lower() not in _STOPWORDS]
    # Quote each term so FTS5 treats punctuation as data, not syntax.
    return " OR ".join(f'"{term}"' for term in terms[:16])


def build_context(results: Sequence[SearchResult], max_chars: int = 6000) -> str:
    if not results:
        return ""
    blocks: list[str] = []
    used = 0
    for index, result in enumerate(results, start=1):
        header = f"[{index}] {result.title or 'Untitled'}"
        if result.source:
            header += f" ({result.source})"
        block = f"{header}\n{result.text.strip()}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


class RagStore:
    def __init__(
        self,
        path: str | Path = "vertex_memory.db",
        embedder: Embedder | None = None,
        use_sqlite_vec: bool = True,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.embedder = embedder or get_embedder("minilm")
        self.dim = self.embedder.dim
        self.vec_enabled = False
        self._sqlite_vec = None
        if use_sqlite_vec:
            try:
                import sqlite_vec

                self.conn.enable_load_extension(True)
                try:
                    sqlite_vec.load(self.conn)
                finally:
                    self.conn.enable_load_extension(False)
                self._sqlite_vec = sqlite_vec
                self.vec_enabled = True
            except Exception:
                self.vec_enabled = False
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    collection TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    n_chars INTEGER NOT NULL,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection);
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text, content='chunks', content_rowid='id', tokenize='unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
                    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
                END;
                """
            )
            row = self.conn.execute("SELECT value FROM meta WHERE key='embedding_dim'").fetchone()
            if row and int(row["value"]) != self.dim:
                raise ValueError(
                    f"Database was built with {row['value']}-dim embeddings, "
                    f"but the current embedder uses {self.dim}."
                )
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?)",
                (str(self.dim),),
            )
            if self.vec_enabled:
                self.conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors "
                    f"USING vec0(embedding float[{self.dim}])"
                )

    def _serialize(self, vector: np.ndarray) -> bytes:
        vector = np.asarray(vector, dtype=np.float32)
        if self._sqlite_vec is not None:
            return self._sqlite_vec.serialize_float32(vector)
        return vector.tobytes()

    def add_document(
        self,
        text: str,
        collection: str = "default",
        source: str = "",
        title: str = "",
        metadata: dict[str, Any] | None = None,
        max_chars: int = 600,
        overlap: int = 100,
    ) -> int:
        chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)
        if not chunks:
            raise ValueError("document has no non-empty content")
        vectors = self.embedder.embed(chunks)
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO documents(collection, source, title, text, metadata, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (collection, source, title, text, metadata_json, _now()),
            )
            document_id = int(cursor.lastrowid)
            for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
                cursor = self.conn.execute(
                    "INSERT INTO chunks(document_id, chunk_index, text, n_chars, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (document_id, index, chunk, len(chunk), vector.astype(np.float32).tobytes()),
                )
                chunk_id = int(cursor.lastrowid)
                if self.vec_enabled:
                    self.conn.execute(
                        "INSERT INTO chunk_vectors(rowid, embedding) VALUES (?, ?)",
                        (chunk_id, self._serialize(vector)),
                    )
        return document_id

    def add_file(
        self,
        path: str | Path,
        collection: str = "default",
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError("Install pypdf to ingest PDFs") from exc
            text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        elif suffix in {".json", ".jsonl"}:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            try:
                data = json.loads(raw)
                text = json.dumps(data, ensure_ascii=False, indent=2) if not isinstance(data, str) else data
            except json.JSONDecodeError:
                text = "\n".join(
                    json.dumps(json.loads(line), ensure_ascii=False)
                    for line in raw.splitlines() if line.strip()
                )
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        return self.add_document(
            text,
            collection=collection,
            source=str(path),
            title=title or path.stem,
            metadata=metadata,
        )

    def ingest(
        self,
        path: str | Path,
        collection: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        path = Path(path)
        files = [path] if path.is_file() else [
            child for child in sorted(path.rglob("*"))
            if child.is_file() and child.suffix.lower() in {".txt", ".md", ".json", ".jsonl", ".csv", ".pdf"}
        ]
        count = 0
        for file in files:
            self.add_file(file, collection=collection, metadata=metadata)
            count += 1
        return count

    def _vector_search(self, query: str, collection: str, limit: int) -> list[tuple[int, float]]:
        query_vector = self.embedder.embed([query])[0].astype(np.float32)
        if self.vec_enabled:
            try:
                serialized = self._serialize(query_vector)
                rows = self.conn.execute(
                    "SELECT rowid, distance FROM chunk_vectors "
                    "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (serialized, max(limit * 8, 32)),
                ).fetchall()
                if not rows:
                    return []
                ids = [int(row["rowid"]) for row in rows]
                placeholders = ",".join("?" for _ in ids)
                allowed = {
                    int(row["id"])
                    for row in self.conn.execute(
                        f"SELECT c.id FROM chunks c JOIN documents d ON d.id=c.document_id "
                        f"WHERE d.collection=? AND c.id IN ({placeholders})",
                        (collection, *ids),
                    ).fetchall()
                }
                # vec0 defaults to L2 distance. Vectors are normalized, so
                # cosine = 1 - d^2 / 2. Return cosine for every backend.
                return [
                    (
                        int(row["rowid"]),
                        1.0 - (float(row["distance"]) ** 2) / 2.0,
                    )
                    for row in rows if int(row["rowid"]) in allowed
                ][:limit]
            except Exception:
                # A malformed/unsupported vec query must not break chat.
                self.vec_enabled = False
        rows = self.conn.execute(
            "SELECT c.id, c.embedding FROM chunks c JOIN documents d ON d.id=c.document_id "
            "WHERE d.collection=?",
            (collection,),
        ).fetchall()
        scored: list[tuple[int, float]] = []
        for row in rows:
            if row["embedding"] is None:
                continue
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            score = float(np.dot(query_vector, vector))
            scored.append((int(row["id"]), score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _keyword_search(self, query: str, collection: str, limit: int) -> list[tuple[int, float]]:
        match = _fts_query(query)
        if not match:
            return []
        try:
            rows = self.conn.execute(
                "SELECT c.id, bm25(chunks_fts) AS rank "
                "FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid "
                "JOIN documents d ON d.id=c.document_id "
                "WHERE chunks_fts MATCH ? AND d.collection=? "
                "ORDER BY rank LIMIT ?",
                (match, collection, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(row["id"]), -float(row["rank"])) for row in rows]

    def search(
        self,
        query: str,
        collection: str = "default",
        top_k: int = 6,
        hybrid: bool = True,
        min_vector_score: float | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            return []
        vector_hits = self._vector_search(query, collection, top_k * 3)
        if min_vector_score is not None:
            vector_hits = [
                (chunk_id, score)
                for chunk_id, score in vector_hits
                if score >= min_vector_score
            ]
        keyword_hits = self._keyword_search(query, collection, top_k * 3) if hybrid else []
        fused: dict[int, float] = {}
        for rank, (chunk_id, _) in enumerate(vector_hits):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank + 1)
        for rank, (chunk_id, _) in enumerate(keyword_hits):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (60 + rank + 1)
        if not fused:
            return []
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
        ids = [chunk_id for chunk_id, _ in ordered]
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT c.id, c.document_id, c.text, d.source, d.title, d.metadata "
            f"FROM chunks c JOIN documents d ON d.id=c.document_id "
            f"WHERE c.id IN ({placeholders}) AND d.collection=?",
            (*ids, collection),
        ).fetchall()
        by_id = {int(row["id"]): row for row in rows}
        results: list[SearchResult] = []
        for chunk_id, score in ordered:
            row = by_id.get(chunk_id)
            if not row:
                continue
            try:
                metadata = json.loads(row["metadata"])
            except json.JSONDecodeError:
                metadata = {}
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    document_id=int(row["document_id"]),
                    text=row["text"],
                    source=row["source"],
                    title=row["title"],
                    score=score,
                    metadata=metadata,
                )
            )
        return results

    def remember(
        self,
        role: str,
        content: str,
        conversation_id: str = "default",
        collection: str = "__memory__",
    ) -> int:
        return self.add_document(
            f"{role}: {content}",
            collection=collection,
            source=f"conversation:{conversation_id}",
            title=f"{role} memory",
            metadata={"role": role, "conversation_id": conversation_id},
            max_chars=800,
            overlap=80,
        )

    def recall(
        self,
        query: str,
        conversation_id: str | None = None,
        top_k: int = 4,
        min_vector_score: float | None = None,
    ) -> list[SearchResult]:
        results = self.search(
            query,
            collection="__memory__",
            top_k=top_k * 3,
            min_vector_score=min_vector_score,
        )
        if conversation_id:
            results = [
                result for result in results
                if result.metadata.get("conversation_id") == conversation_id
            ]
        return results[:top_k]

    def stats(self, collection: str | None = None) -> dict[str, int]:
        if collection:
            docs = self.conn.execute(
                "SELECT COUNT(*) AS n FROM documents WHERE collection=?", (collection,)
            ).fetchone()["n"]
            chunks = self.conn.execute(
                "SELECT COUNT(*) AS n FROM chunks c JOIN documents d ON d.id=c.document_id "
                "WHERE d.collection=?", (collection,)
            ).fetchone()["n"]
        else:
            docs = self.conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
            chunks = self.conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        return {"documents": int(docs), "chunks": int(chunks)}

    def close(self) -> None:
        self.conn.close()
