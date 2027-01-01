"""Chat backends. The phone path is llama.cpp/GGUF on CPU."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Sequence


class LlamaCppLLM:
    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        n_batch: int = 256,
        n_gpu_layers: int = 0,
        verbose: bool = False,
        seed: int = 1337,
    ):
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install with: "
                "pip install llama-cpp-python --extra-index-url "
                "https://abetlen.github.io/llama-cpp-python/whl/cpu"
            ) from exc
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run `python -m vertex.runtime.bootstrap` first."
            )
        self.model_path = model_path
        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads or max(1, min(4, os.cpu_count() or 4)),
            n_batch=n_batch,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            seed=seed,
        )
        self.n_ctx = n_ctx

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> str:
        response = self.llm.create_chat_completion(
            messages=[dict(message) for message in messages],
            max_tokens=max_tokens or 512,
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
            stop=list(stop) if stop else None,
        )
        return (response["choices"][0]["message"].get("content") or "").strip()

    def chat_with_tools(
        self,
        messages: Sequence[dict[str, str]],
        tools: Sequence[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> str:
        """Use llama.cpp's native tool-call template when the GGUF supports it."""
        response = self.llm.create_chat_completion(
            messages=[dict(message) for message in messages],
            tools=list(tools),
            tool_choice="auto",
            max_tokens=max_tokens or 512,
            temperature=0.7 if temperature is None else temperature,
            top_p=0.9 if top_p is None else top_p,
        )
        message = response["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        native_calls = message.get("tool_calls") or []
        if native_calls:
            normalized = []
            for call in native_calls:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                normalized.append(
                    {
                        "tool": function.get("name", ""),
                        "arguments": function.get("arguments", {}),
                    }
                )
            content = (content + "\n" + json.dumps({"tool_calls": normalized})).strip()
        return content


class MockLLM:
    """Scripted model for deterministic agent tests."""

    def __init__(self, responses: Sequence[str]):
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, **kwargs) -> str:
        self.calls.append([dict(message) for message in messages])
        if not self.responses:
            return "No more scripted responses."
        return self.responses.pop(0)


class OpenAICompatLLM:
    """Optional cloud fallback for local-first deployments. Never the default."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [dict(message) for message in messages],
                "max_tokens": max_tokens or 512,
                "temperature": 0.7 if temperature is None else temperature,
                "top_p": 0.9 if top_p is None else top_p,
                "stop": list(stop) if stop else None,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return (data["choices"][0]["message"].get("content") or "").strip()
