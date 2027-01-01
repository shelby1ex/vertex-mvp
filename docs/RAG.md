# RAG and Memory

## Storage

SQLite holds everything:

```sql
meta(key, value)
documents(id, collection, source, title, text, metadata, created_at)
chunks(id, document_id, chunk_index, text, n_chars, embedding)
chunks_fts  -- FTS5 external-content index
chunk_vectors -- sqlite-vec vec0(embedding float[384])
```

The embedding dimension is recorded in `meta` and checked on open. A database built with a different embedder is rejected.

## Retrieval

1. Chunk documents with paragraph awareness. Defaults: 600 characters, 100 characters overlap.
2. Embed with the configured embedder.
3. Vector search through sqlite-vec when available; otherwise cosine scan over stored vectors.
4. Keyword search through FTS5 with `bm25`, with English and Arabic stopwords.
5. Fuse both ranked lists with reciprocal rank fusion (`1/(60+rank)`).
6. Filter vector hits by `min_vector_score` when set (`--rag-min-score`, default 0.30).
7. Return results with title, source, text, and score.

## Extractive answers

When a question is factoid (what/who/when/where/how many, or Arabic equivalents) and retrieval returns a supporting chunk, the runtime scores sentences in the chunk by token overlap with the question and returns the best sentence verbatim with a citation. If the best sentence is too weak, the agent falls back to the model or refuses an explicit RAG request.

This exists because small quantized models often ignore or garble supplied context.

## Memory

Conversation turns are stored in the `__memory__` collection with `conversation_id` metadata. Recall filters by conversation. Memory answers are extractive for factoid questions (`You told me: ...`, `I said earlier: ...`).

## Embedders

- `minilm`: `sentence-transformers/all-MiniLM-L6-v2` (English, 384-d).
- `multilingual-minilm`: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (English + Arabic, 384-d).
- A local directory path: loads the model fully offline.
- `hash`: feature-hashing fallback, deterministic and non-semantic (tests and constrained devices).
