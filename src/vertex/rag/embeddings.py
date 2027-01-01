"""Embedding backends for on-device retrieval.

Default: all-MiniLM-L6-v2 (384 dims, ~90MB fp32, ~23MB int8). It is small
enough to run alongside a quantized 0.5B model on a 4GB phone, especially in
int8/ONNX form. The Python implementation uses transformers directly to avoid
the heavy scikit/scipy dependency chain of sentence-transformers.
HashingEmbedder is a deterministic, dependency-free fallback for tests and
for extremely constrained devices; it is not a semantic embedder.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-9, None)


class SentenceTransformerEmbedder:
    """MiniLM sentence embedder implemented with transformers + mean pooling."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.dim = int(self.model.config.hidden_size)
        self.name = model_name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        inputs = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            output = self.model(**inputs)
            hidden = output.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
            pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)


class HashingEmbedder:
    """Feature-hashing bag-of-words baseline. Fast, deterministic, non-semantic."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-zA-Z0-9_']+", text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        return vector

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.stack([self._vector(text) for text in texts]).astype(np.float32)
        return _normalize(matrix)


def get_embedder(name: str = "minilm", device: str = "cpu") -> Embedder:
    if name in {"hash", "hashing", "test"}:
        return HashingEmbedder()
    if name in {"minilm", "default", "all-MiniLM-L6-v2"}:
        return SentenceTransformerEmbedder(device=device)
    if name in {"multilingual", "multilingual-minilm"}:
        return SentenceTransformerEmbedder(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=device
        )
    # A local model directory keeps retrieval fully offline.
    from pathlib import Path

    if Path(name).expanduser().exists():
        return SentenceTransformerEmbedder(str(Path(name).expanduser().resolve()), device=device)
    raise ValueError(f"Unknown embedder: {name}")
