# Architecture

The runtime is a local-first assistant stack around a llama.cpp GGUF model.

## Flow

1. `Agent.run(message)` receives the user message.
2. `routing.detect_tool_intent` checks for a confident tool intent (calculator, time, notes, web search). If found, the tool runs and its result can be answered directly without calling the model.
3. If the tool needs explanation, the prompt is built with the observation and the model generates the answer.
4. Document and memory questions trigger retrieval. For factoid questions, `rag.extractive` returns the best supporting sentence verbatim with a citation. Explicit RAG questions with no result are refused.
5. Other requests receive retrieved RAG and memory context as untrusted data in the system prompt, then the model may answer directly or emit tool calls for another bounded step.

## Components

- `src/vertex/agent.py`: bounded loop (`max_steps`), tool-call parsing, observations, citations, trace.
- `src/vertex/routing.py`: regex-based English and Arabic intent detection and direct answer formatting.
- `src/vertex/rag/`: SQLite store, chunking, embeddings, hybrid search, extractive answers.
- `src/vertex/tools/`: tool registry and built-ins.
- `src/vertex/runtime/llm.py`: llama.cpp backend, native tool-call adapter, mock backend, OpenAI-compatible client.
- `src/vertex/persona.py`: Pydantic character cards and system-prompt builder. The core policy is always prepended.
- `src/vertex/cli.py`: chat, ingest, search, serve, doctor.

## Prompt structure

The system prompt is the persona card's system prompt (or generated from its fields), followed by the core policy, tool manifest, and retrieved context. Retrieved text is placed under an untrusted-data heading. The user message follows, then the model reply or tool observation.

## Dependencies

Core: NumPy, Pydantic, sqlite-vec. Optional: llama-cpp-python, psutil, FastAPI, Uvicorn, PyTorch, Transformers, pypdf.
