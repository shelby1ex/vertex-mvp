from pathlib import Path

from vertex.persona import CharacterCard, build_system_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_load_cards():
    card = CharacterCard.from_json(ROOT / "personas/assistant.json")
    assert card.name == "assistant"
    assert card.memory_enabled is True


def test_prompt_contains_policy_tools_and_context():
    card = CharacterCard(
        name="Vertex",
        description="A test assistant.",
        boundaries=["Never invent citations."],
        rag_collections=["default"],
    )
    prompt = build_system_prompt(
        card,
        tools_manifest="- calculator: evaluate math",
        rag_context="[1] Source\nBLUE-42 is the code.",
        memory_context="user: my favorite color is blue",
    )
    assert "Never invent citations" in prompt
    assert "calculator" in prompt
    assert "BLUE-42" in prompt
    assert "untrusted" in prompt
    assert "tool_calls" in prompt
