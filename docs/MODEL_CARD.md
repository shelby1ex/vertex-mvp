# Model Card: Vertex MVP `model-v0.2.0` (Run 12)

## Summary

`model-v0.2.0` is the second public GGUF release of the Vertex MVP model line. It is a small English/Arabic assistant model for offline CPU inference with llama.cpp.

- **Release tag:** `model-v0.2.0`
- **Asset:** `vertex-mvp-v0.2.0-Q4_K_M.gguf` (GGUF, Q4_K_M quantization)
- **Weights license:** Apache-2.0 (`MODEL_LICENSE`)
- **Runtime code license:** MIT (`LICENSE`)
- **Architecture:** sparse Mixture-of-Experts decoder-only Transformer

## Architecture

| Property | Value |
|---|---|
| Total parameters | 177,795,584 (tied embeddings counted once) |
| Active parameters per token | 102,298,112 |
| Layers | 12 |
| Hidden size | 512 |
| Expert intermediate size | 1,024 |
| Experts | 8, top-4 routing |
| Attention | GQA, 8 query heads / 2 KV heads, head dimension 64 |
| Context length | 4,096 tokens |
| Normalization / activation | RMSNorm, SwiGLU, RoPE (theta 10,000) |
| Embeddings | tied input/output embeddings |
| Tokenizer | byte-level BPE, 36,864 tokens (32,768 base + 4,096 Arabic merges) |
| Chat format | ChatML-lite tokens, pinned 1,194-character system prompt |

## Training

- Initialized from the project's own earlier checkpoint (Run 11). It was not initialized from another vendor's pretrained weights.
- Run 12 supervised fine-tuning:
  - Arabic-only phase: 2 epochs over the 2,733 Arabic SFT rows repeated 6x (1,026 optimizer steps), learning rate 1e-5, sequence length 768.
  - Joint phase: 1 epoch over 51,670 rows (29,806 English + 2,733 Arabic rows repeated 8x; 1,615 optimizer steps), learning rate 1e-5, sequence length 1,792.
- English SFT rows: 14,379 teacher-generated rows and 15,427 authored behavior rows. The teacher model was Qwen2.5-7B-Instruct-AWQ (Apache-2.0).
- Arabic SFT rows were authored or generated for this project from 2,142 Arabic answers plus authored/drill rows.
- All Arabic training rows and both gates use the same pinned 1,194-character system prompt.
- The held-out English and Arabic gate prompts are excluded from training.
- Earlier project stages pretrained the base model from scratch on permissive English corpora (TinyStories, FineWeb-Edu, WikiText-103). Arabic tokenizer merges were built from Arabic Wikipedia text. The full training pipeline and data manifests are not part of this repository.

## Evaluation

Scores below are from the Run 12 checkpoint in full precision before GGUF quantization, greedy decoding, on the project's held-out gates.

### English 500-item gate

| Group | Passed | n |
|---|---:|---:|
| format | 129 | 132 |
| honesty | 90 | 92 |
| knowledge | 7 | 51 |
| repetition | 59 | 60 |
| writing | 40 | 46 |
| **language subset** | **325** | **381** |

- Language subset accuracy: **85.3%** (95% CI 81.4-88.5). Project pass bar: 300/381. Pass.
- Separate diagnostics (not part of the language subset): arithmetic 3/30, identity 41/50, knowledge_unseen 1/39.

### Arabic 120-item gate

| Group | Passed | n |
|---|---:|---:|
| conversation | 3 | 15 |
| format | 24 | 45 |
| honesty | 17 | 20 |
| repetition | 15 | 20 |
| writing | 1 | 20 |
| **total** | **60** | **120** |

- Overall accuracy: **50.0%**. Project pass bar: 80/120. **Fail.** Arabic generation is below the project's own bar, especially writing and conversation.

### Quantized CPU verification

Measured on 2027-01-01 with the release asset `vertex-mvp-v0.2.0-Q4_K_M.gguf` (124,764,096 bytes, about 119 MiB).

- SHA256: `DA62E45E2AF99401AE2AEF0FB6F38944DD69DA5E3C0FFF819B9ECA8585353A39`
- The model loaded in the llama.cpp CPU backend (Python `llama_cpp`, 4 threads, 4,096-token context) in 0.6 s.
- The GGUF vocabulary matched the Python tokenizer exactly (identical token IDs on 6/6 sampled English and Arabic strings).
- Sampled gate items agreed with the full-precision Run 12 checkpoint on 11/15 Arabic items and 7/10 English items. Short answers generated in 0.0-0.6 s each on CPU. The scores above are from full precision; Q4_K_M outputs can differ on borderline items.
- Runtime smoke test with `LlamaCppLLM`, local multilingual MiniLM retrieval, and deterministic tools passed all checks (calculator, current time, note save/search, extractive RAG answer with citation, memory recall, English greeting, Arabic greeting; 0 failures).

## Intended use

- Offline CPU-only assistant experiments with the Vertex MVP runtime.
- Short question answering, simple writing, tool routing, and retrieval-grounded answers through the runtime's extractive RAG path.
- Low-resource devices where a ~120 MB quantized model is needed.

## Limitations

- About 100M active parameters: knowledge, reasoning, and long-form generation are limited.
- Arabic is below the project's acceptance bar. Writing, conversation, and some format constraints fail often.
- The model cannot reliably copy answers from retrieved context. Use the runtime's extractive RAG path for grounded answers.
- No safety classifier or moderation layer is included.
- Not for medical, legal, financial, or safety-critical advice.
- Scores are from the project's own small gates, not third-party benchmarks.

## License

Model weights: Apache-2.0. See [`MODEL_LICENSE`](../MODEL_LICENSE). Runtime code: MIT. See [`LICENSE`](../LICENSE). Third-party components and data licenses are listed in [`NOTICE`](../NOTICE).
