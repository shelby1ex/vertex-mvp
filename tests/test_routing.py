from pathlib import Path

from vertex.agent import Agent
from vertex.persona import CharacterCard
from vertex.routing import (
    detect_tool_intent,
    direct_answer,
    is_rag_request,
    wants_explanation,
)
from vertex.runtime.llm import MockLLM
from vertex.tools import build_default_registry


def test_calculator_english_and_arabic():
    intent = detect_tool_intent("What is 17 * 3 + 81?")
    assert intent and intent.name == "calculator"
    assert intent.arguments["expression"] == "17 * 3 + 81"

    intent = detect_tool_intent("Calculate 2+7.")
    assert intent and intent.arguments["expression"] == "2 + 7"

    intent = detect_tool_intent("كم يساوي ٥ في ٧؟")
    assert intent and intent.arguments["expression"] == "5 * 7"

    intent = detect_tool_intent("احسب 14 - 5.")
    assert intent and intent.arguments["expression"] == "14 - 5"


def test_calculator_rejects_non_math_and_opt_out():
    assert detect_tool_intent("What is the capital of France?") is None
    assert detect_tool_intent("What is 2026?") is None
    assert detect_tool_intent("Don't use a calculator; what is 2+2?") is None
    assert detect_tool_intent("Is 5 greater than 3?") is None


def test_time_notes_and_web_intents():
    assert detect_tool_intent("What time is it?").name == "current_time"
    assert detect_tool_intent("كم الساعة؟").name == "current_time"

    intent = detect_tool_intent("Save a note: buy milk.")
    assert intent.name == "notes_add"
    assert intent.arguments["text"] == "buy milk"

    intent = detect_tool_intent("احفظ ملاحظة: اشتر الحليب.")
    assert intent.name == "notes_add"
    assert intent.arguments["text"] == "اشتر الحليب"

    intent = detect_tool_intent("Search my notes for milk")
    assert intent.name == "notes_search"
    assert intent.arguments["query"] == "milk"

    assert detect_tool_intent("list my notes").name == "notes_list"
    assert detect_tool_intent("اعرض ملاحظاتي").name == "notes_list"

    intent = detect_tool_intent("Search the web for Rabat weather", allowed=["web_search"])
    assert intent and intent.arguments["query"] == "Rabat weather"
    assert detect_tool_intent("Search the web for Rabat weather", allowed=["calculator"]) is None


def test_rag_request_detection():
    assert is_rag_request("According to the document, what is the launch code?")
    assert is_rag_request("ابحث في مستنداتي عن رمز الإطلاق")
    assert not is_rag_request("What is the capital of France?")


def test_explanation_flag():
    assert wants_explanation("What is 2+2? Explain the steps.")
    assert wants_explanation("احسب 2+2 واشرح الخطوات")
    assert not wants_explanation("What is 2+2?")


def test_direct_answers_are_exact(tmp_path: Path):
    tools = build_default_registry(tmp_path / "notes.db", include_web=False)
    intent = detect_tool_intent("What is 17 * 3 + 81?")
    result = tools.execute(intent.name, intent.arguments)
    assert direct_answer(intent, result) == "17 * 3 + 81 = 132"

    note = detect_tool_intent("Save a note: buy milk.")
    result = tools.execute(note.name, note.arguments)
    assert direct_answer(note, result) == "Saved: buy milk"

    listing = detect_tool_intent("list my notes")
    result = tools.execute(listing.name, listing.arguments)
    assert "buy milk" in direct_answer(listing, result)


def test_agent_routes_calculator_without_model(tmp_path: Path):
    llm = MockLLM([])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        persona=CharacterCard(name="Test"),
    )
    result = agent.run("What is 17 * 3 + 81?")
    assert result.answer == "17 * 3 + 81 = 132"
    assert result.tool_calls[0].name == "calculator"
    assert llm.calls == []


def test_agent_uses_model_when_explanation_requested(tmp_path: Path):
    llm = MockLLM(["First multiply 17 by 3, then add 81."])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        persona=CharacterCard(name="Test"),
    )
    result = agent.run("What is 17 * 3 + 81? Explain the steps.")
    assert result.answer.startswith("First multiply")
    assert result.tool_calls[0].name == "calculator"
    assert any("Tool observation" in message["content"] for message in llm.calls[0])
