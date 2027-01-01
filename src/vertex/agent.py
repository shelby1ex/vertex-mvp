"""A small, inspectable ReAct agent for on-device use."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from .persona import CharacterCard, build_system_prompt
from .rag import (
    RagStore,
    SearchResult,
    build_context,
    extract_answer,
    grounded_answer,
    is_factoid,
)
from .routing import (
    ToolIntent,
    detect_tool_intent,
    direct_answer,
    is_rag_request,
    wants_explanation,
)
from .tools import ToolRegistry


class ChatModel(Protocol):
    def chat(
        self,
        messages: Sequence[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> str:
        ...


@dataclass
class AgentConfig:
    max_steps: int = 5
    max_context_chars: int = 6000
    rag_top_k: int = 6
    memory_top_k: int = 4
    history_turns: int = 8
    max_observation_chars: int = 4000
    rag_min_score: float = 0.30
    tool_routing: bool = True
    extractive_rag: bool = True


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentStep:
    raw: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AgentResult:
    answer: str
    citations: list[SearchResult] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    trace: list[AgentStep] = field(default_factory=list)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    # Qwen's GGUF chat template emits doubled braces around native tool calls.
    if text.startswith("{{") and text.endswith("}}"):
        text = text[1:-1]
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            value = json.loads(fenced.group(1))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Parse the text protocol, accepting common JSON/tool-call variants."""
    candidates: list[dict[str, Any]] = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        parsed = _extract_json_object(block)
        if parsed:
            candidates.append(parsed)
    if not candidates:
        parsed = _extract_json_object(text)
        if parsed:
            candidates.append(parsed)

    calls: list[ToolCall] = []
    for candidate in candidates:
        if "tool_calls" in candidate and isinstance(candidate["tool_calls"], list):
            raw_calls = candidate["tool_calls"]
        elif "tool" in candidate or "name" in candidate:
            raw_calls = [candidate]
        else:
            continue
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            function = item.get("function")
            if isinstance(function, dict):
                name = function.get("name")
                arguments = function.get("arguments", {})
            else:
                name = item.get("tool") or item.get("name")
                arguments = item.get("arguments", item.get("args", {}))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if isinstance(name, str) and isinstance(arguments, dict):
                calls.append(ToolCall(name=name, arguments=arguments))
    return calls


def _observation_text(name: str, result: dict[str, Any], limit: int) -> str:
    payload = json.dumps(result, ensure_ascii=False)
    if len(payload) > limit:
        payload = payload[:limit] + "...[truncated]"
    return f"Tool observation for {name}:\n{payload}"


class Agent:
    def __init__(
        self,
        llm: ChatModel,
        tools: ToolRegistry,
        rag: RagStore | None = None,
        persona: CharacterCard | None = None,
        config: AgentConfig | None = None,
        conversation_id: str = "default",
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.rag = rag
        self.persona = persona or CharacterCard(name="Vertex", tagline="a local assistant")
        self.config = config or AgentConfig()
        self.conversation_id = conversation_id
        self.on_event = on_event
        self.history: list[dict[str, str]] = []

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.on_event:
            self.on_event(event, data)

    def _retrieve(
        self, message: str, explicit: bool = False
    ) -> tuple[list[SearchResult], str, str, list[SearchResult]]:
        results: list[SearchResult] = []
        memory_results: list[SearchResult] = []
        memory_text = ""
        if self.rag is None:
            return results, "", memory_text, memory_results
        for collection in self.persona.rag_collections[:3]:
            try:
                results.extend(
                    self.rag.search(
                        message,
                        collection=collection,
                        top_k=self.config.rag_top_k,
                        hybrid=explicit,
                        min_vector_score=self.config.rag_min_score,
                    )
                )
            except Exception:
                continue
        # Keep the best unique chunks.
        seen: set[int] = set()
        unique: list[SearchResult] = []
        for result in sorted(results, key=lambda item: item.score, reverse=True):
            if result.chunk_id not in seen:
                seen.add(result.chunk_id)
                unique.append(result)
        results = unique[: self.config.rag_top_k]
        if self.persona.memory_enabled:
            try:
                memory_results = self.rag.recall(
                    message,
                    conversation_id=self.conversation_id,
                    top_k=self.config.memory_top_k,
                    min_vector_score=self.config.rag_min_score,
                )
                if memory_results:
                    memory_text = build_context(memory_results, max_chars=2000)
            except Exception:
                pass
        return (
            results,
            build_context(results, self.config.max_context_chars),
            memory_text,
            memory_results,
        )

    def _finish(
        self,
        user_message: str,
        answer: str,
        calls: list[ToolCall],
        trace: list[AgentStep],
        citations: list[SearchResult],
    ) -> AgentResult:
        self.history.extend(
            [{"role": "user", "content": user_message}, {"role": "assistant", "content": answer}]
        )
        max_history = self.config.history_turns * 2
        self.history = self.history[-max_history:]
        if self.rag is not None and self.persona.memory_enabled:
            try:
                self.rag.remember("user", user_message, self.conversation_id)
                self.rag.remember("assistant", answer, self.conversation_id)
            except Exception:
                pass
        return AgentResult(
            answer=answer,
            citations=citations,
            tool_calls=calls,
            trace=trace,
        )

    def run(self, user_message: str) -> AgentResult:
        explicit_rag = is_rag_request(user_message)
        rag_results, rag_context, memory_context, memory_results = self._retrieve(
            user_message, explicit=explicit_rag
        )
        language = "ar" if re.search(r"[\u0600-\u06ff]", user_message) else "en"
        allowed_tools = self.tools
        if self.persona.tools_allowed is not None:
            allowed_tools = ToolRegistry(
                {name: tool for name, tool in self.tools.tools.items() if name in self.persona.tools_allowed}
            )
        native_tools = hasattr(self.llm, "chat_with_tools")
        system = build_system_prompt(
            self.persona,
            tools_manifest=allowed_tools.prompt_manifest(),
            rag_context=rag_context,
            memory_context=memory_context,
            native_tools=native_tools,
            base_prompt=self.persona.system_prompt,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        messages.extend(self.history[-self.config.history_turns * 2 :])
        messages.append({"role": "user", "content": user_message})

        trace: list[AgentStep] = []
        all_calls: list[ToolCall] = []
        final_answer = ""

        # Small models do not emit tool JSON reliably. Route explicit commands
        # in the runtime, then use the model only when a sentence or
        # explanation is actually needed.
        intent: ToolIntent | None = None
        if self.config.tool_routing:
            intent = detect_tool_intent(user_message, allowed=allowed_tools.names())
        if intent is not None:
            result = allowed_tools.execute(intent.name, intent.arguments)
            call = ToolCall(name=intent.name, arguments=intent.arguments)
            step = AgentStep(raw="", tool_calls=[call], observations=[result])
            trace.append(step)
            all_calls.append(call)
            self._emit("tool_result", {"tool": intent.name, "result": result})
            answer = direct_answer(intent, result)
            if answer is not None and not wants_explanation(user_message):
                return self._finish(
                    user_message, answer, all_calls, trace, rag_results
                )
            messages.append(
                {
                    "role": "user",
                    "content": _observation_text(
                        intent.name, result, self.config.max_observation_chars
                    ),
                }
            )

        # A 100M model cannot reliably copy a value out of retrieved text.
        # Answer factoid document/memory questions from the best matching
        # sentence verbatim, and cite the source. Open-ended requests still
        # go to the model with the full context.
        if self.config.extractive_rag and intent is None:
            embedder = getattr(self.rag, "embedder", None)
            document_hit = None
            memory_hit = None
            if is_factoid(user_message):
                document_hit = extract_answer(user_message, rag_results, embedder=embedder)
                memory_hit = extract_answer(user_message, memory_results, embedder=embedder)
            if (
                memory_hit is not None
                and not explicit_rag
                and (document_hit is None or memory_hit.score >= document_hit.score)
            ):
                sentence = memory_hit.sentence
                role_match = re.match(r"^(user|assistant)\s*:\s*", sentence, re.IGNORECASE)
                role = role_match.group(1).lower() if role_match else ""
                if role_match:
                    sentence = sentence[role_match.end() :].strip()
                if language == "ar":
                    lead = "قلت سابقاً:" if role == "assistant" else "أخبرتني:"
                else:
                    lead = "I said earlier:" if role == "assistant" else "You told me:"
                return self._finish(
                    user_message, f"{lead} {sentence}", all_calls, trace, []
                )
            if document_hit is not None:
                return self._finish(
                    user_message,
                    grounded_answer(document_hit, language=language),
                    all_calls,
                    trace,
                    [document_hit.result],
                )
            if explicit_rag:
                answer = (
                    "لم أجد إجابة واضحة في المستندات المتاحة."
                    if language == "ar"
                    else "I could not find a clear answer in the available documents."
                )
                return self._finish(user_message, answer, all_calls, trace, [])

        for step_index in range(self.config.max_steps):
            if native_tools:
                try:
                    raw = self.llm.chat_with_tools(
                        messages,
                        tools=allowed_tools.specs(),
                        max_tokens=self.persona.max_tokens,
                        temperature=self.persona.temperature,
                        top_p=self.persona.top_p,
                    )
                except Exception:
                    raw = self.llm.chat(
                        messages,
                        max_tokens=self.persona.max_tokens,
                        temperature=self.persona.temperature,
                        top_p=self.persona.top_p,
                        stop=["<|end|>", "<|user|>"],
                    )
            else:
                raw = self.llm.chat(
                    messages,
                    max_tokens=self.persona.max_tokens,
                    temperature=self.persona.temperature,
                    top_p=self.persona.top_p,
                    stop=["<|end|>", "<|user|>", "<|im_end|>"],
                )
            calls = parse_tool_calls(raw)
            agent_step = AgentStep(raw=raw, tool_calls=calls)
            trace.append(agent_step)
            self._emit("assistant_raw", {"step": step_index, "text": raw})
            if not calls:
                final_answer = raw.strip()
                break
            all_calls.extend(calls)
            messages.append({"role": "assistant", "content": raw})
            for call in calls[:3]:
                result = allowed_tools.execute(call.name, call.arguments)
                agent_step.observations.append(result)
                self._emit("tool_result", {"tool": call.name, "result": result})
                messages.append(
                    {
                        "role": "user",
                        "content": _observation_text(
                            call.name, result, self.config.max_observation_chars
                        ),
                    }
                )
        if not final_answer:
            final_answer = (
                "I reached the tool-call limit before finishing. "
                "Here is what I found; ask me to continue if you need more."
            )
            if trace:
                final_answer += "\n\nLast model output:\n" + trace[-1].raw.strip()

        return self._finish(
            user_message, final_answer, all_calls, trace, rag_results
        )
