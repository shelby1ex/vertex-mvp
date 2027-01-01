# Vertex MVP runtime

Local-first CPU assistant runtime from Vertex MVP 1.0.

It runs offline on CPU with a llama.cpp GGUF model. It adds a small agent loop, deterministic tool routing in English and Arabic, SQLite retrieval, notes, conversation memory, and an HTTP API.

**This repository is the runtime only.** Model weights are not committed here; a GGUF release asset is published separately on GitHub Releases (see below). Training data, checkpoints, training code, and the Android app are not included. You can also bring your own GGUF chat model with `--model`.

## Status

- The runtime is tested. Smoke tests pass on CPU with a quantized GGUF model.
- English gate: 325/381 (target 300). Pass.
- Arabic gate: 60/120 (target 80). Fail. Arabic generation is not solved yet.
- Small models around 100M parameters cannot reliably emit tool JSON or copy answers out of context. The runtime therefore routes common tools deterministically and returns extractive, cited answers for factoid document and memory questions.

## What is in this repository

- `src/vertex/agent.py`: bounded tool loop, RAG and memory retrieval, extractive grounded answers.
- `src/vertex/routing.py`: English and Arabic intent detection for calculator, time, notes, web search, and RAG requests.
- `src/vertex/rag/`: SQLite + FTS5 + sqlite-vec hybrid retrieval, cosine fallback, chunking, sentence-level extractive answers.
- `src/vertex/tools/`: AST-whitelist calculator, time, device info, SQLite notes, web search, URL reader with SSRF guard.
- `src/vertex/runtime/llm.py`: llama.cpp chat backend, native tool-call adapter, mock and OpenAI-compatible backends.
- `src/vertex/persona.py`: validated character cards with a core policy that is always prepended.
- `src/vertex/cli.py`: `chat`, `serve`, `ingest`, `search`, `doctor`.
- `personas/assistant.json`: default neutral assistant card.
- `data/sample_corpus.txt`: small document for trying RAG.
- `docs/`: architecture, RAG, and security notes.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev,server]"
pip install -e ".[runtime]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

For semantic embeddings, also install `.[embeddings]` (PyTorch + Transformers). Without it, pass `--embedder hash` to use the deterministic non-semantic fallback, or pass a local embedding model directory to `--embedder`.

## Model weights

A GGUF checkpoint is attached to the [`model-v0.2.0` release](https://github.com/shelby1ex/vertex-mvp/releases/tag/model-v0.2.0):

- Asset: `vertex-mvp-v0.2.0-Q4_K_M.gguf` (124,764,096 bytes)
- Direct URL: `https://github.com/shelby1ex/vertex-mvp/releases/download/model-v0.2.0/vertex-mvp-v0.2.0-Q4_K_M.gguf`
- SHA256: `DA62E45E2AF99401AE2AEF0FB6F38944DD69DA5E3C0FFF819B9ECA8585353A39`
- Verified on CPU with llama.cpp: see [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). English 325/381 (pass), Arabic 60/120 (fail).

The model weights are licensed under Apache-2.0; see [`MODEL_LICENSE`](MODEL_LICENSE). That license is separate from the MIT license for the code.

## Use

Put a GGUF chat model at `models/assistant.gguf` or pass `--model PATH`.

```bash
# Check the environment
python -m vertex.cli doctor

# Ingest a document into the local RAG store
python -m vertex.cli ingest data/sample_corpus.txt --embedder hash

# Chat offline
python -m vertex.cli chat --offline --embedder hash

# Search the RAG store directly
python -m vertex.cli search "launch code" --embedder hash

# Local HTTP API on 127.0.0.1:8000
python -m vertex.cli serve --offline --embedder hash --port 8000
```

Server endpoints:

- `GET /health`
- `POST /v1/chat` with `{"message": "...", "conversation_id": "default"}`
- `POST /v1/chat/completions` (OpenAI-compatible subset)
- `GET /v1/models`

Set `VERTEX_API_KEY` or pass `--api-key` to require `Authorization: Bearer <key>`.

## Behaviour notes

- Tool routing runs before the model. `What is 17 * 3 + 81?` is answered by the calculator directly; `Explain the steps` still sends the observation to the model.
- RAG factoid questions return the best supporting sentence verbatim with a citation instead of asking a small model to copy it.
- Explicit document or memory questions with no matching source are refused instead of answered from memory.
- Memory is per conversation and stored in the same SQLite database as documents, under a separate collection.
- Persona cards cannot remove the core policy.

## Tests

```bash
pytest
```

The test suite uses deterministic embedders and a mock model. It needs no network and no model weights.

## Limits

- The published runtime is the assistant shell; the model weights are a separate release asset with their own license and model card.
- Generation quality depends entirely on the GGUF model you supply.
- Extractive answers are intentionally narrow: one supporting sentence for factoid questions. Open-ended requests still go to the model.
- `web_search` and URL reading are best-effort and disabled with `--offline`.
- Arabic support in the runtime router and retrieval is tested. Arabic model generation is below the project's own target.

## License

MIT for the code in this repository. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The model weights in the GitHub Release are Apache-2.0; see [`MODEL_LICENSE`](MODEL_LICENSE) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Third-party dependencies and embedding models keep their own licenses.
