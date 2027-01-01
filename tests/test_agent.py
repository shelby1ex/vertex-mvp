from pathlib import Path

from vertex.agent import Agent, AgentConfig, parse_tool_calls
from vertex.persona import CharacterCard
from vertex.rag import HashingEmbedder, RagStore
from vertex.runtime.llm import MockLLM
from vertex.tools import build_default_registry


def test_parse_tool_calls_variants():
    assert parse_tool_calls('{"tool":"calculator","arguments":{"expression":"2+2"}}')[0].name == "calculator"
    calls = parse_tool_calls(
        '<tool_call>{"name":"calculator","arguments":{"expression":"2+2"}}</tool_call>'
    )
    assert calls[0].arguments["expression"] == "2+2"
    calls = parse_tool_calls('{"tool_calls":[{"tool":"current_time","arguments":{}}]}')
    assert calls[0].name == "current_time"
    assert parse_tool_calls("just a normal answer") == []
    # Qwen's GGUF template doubles the braces around native calls.
    calls = parse_tool_calls(
        '<tool_call>\n{{"name": "calculator", "arguments": {"expression": "17*3"}}}\n</tool_call>'
    )
    assert calls[0].name == "calculator"
    calls = parse_tool_calls(
        '{"tool_calls":[{"function":{"name":"calculator","arguments":{"expression":"2+2"}}}]}'
    )
    assert calls[0].arguments["expression"] == "2+2"


def test_react_loop_executes_tool(tmp_path: Path):
    llm = MockLLM([
        '{"tool":"calculator","arguments":{"expression":"6*7"}}',
        "The answer is 42.",
    ])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        persona=CharacterCard(name="Test", boundaries=["do not lie"]),
        config=AgentConfig(tool_routing=False),
    )
    result = agent.run("What is 6 times 7?")
    assert result.answer == "The answer is 42."
    assert result.tool_calls[0].name == "calculator"
    assert len(result.trace) == 2
    assert any("Tool observation" in message["content"] for message in llm.calls[1])


def test_rag_context_is_injected(tmp_path: Path):
    rag = RagStore(tmp_path / "rag.db", embedder=HashingEmbedder(384), use_sqlite_vec=False)
    rag.add_document(
        "The launch code is BLUE-42.",
        collection="default",
        source="secret.md",
        title="Launch",
    )
    llm = MockLLM(["The launch code is BLUE-42 [1]."])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        rag=rag,
        persona=CharacterCard(name="Test", rag_collections=["default"]),
        config=AgentConfig(rag_min_score=0.0, extractive_rag=False),
    )
    result = agent.run("What is the launch code?")
    system_prompt = llm.calls[0][0]["content"]
    assert "BLUE-42" in system_prompt
    assert result.citations
    rag.close()


def test_extractive_rag_answer(tmp_path: Path):
    rag = RagStore(tmp_path / "rag.db", embedder=HashingEmbedder(384), use_sqlite_vec=False)
    rag.add_document(
        "The launch code is BLUE-42.",
        collection="default",
        source="secret.md",
        title="Launch",
    )
    llm = MockLLM([])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        rag=rag,
        persona=CharacterCard(name="Test", rag_collections=["default"]),
        config=AgentConfig(rag_min_score=0.0),
    )
    result = agent.run("What is the launch code?")
    assert "According to Launch" in result.answer
    assert "BLUE-42" in result.answer
    assert result.citations and result.citations[0].title == "Launch"
    assert llm.calls == []
    rag.close()


def test_extractive_memory_answer(tmp_path: Path):
    rag = RagStore(tmp_path / "rag.db", embedder=HashingEmbedder(384), use_sqlite_vec=False)
    rag.remember("user", "My favorite color is green.", "c1")
    llm = MockLLM([])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        rag=rag,
        persona=CharacterCard(name="Test", rag_collections=["default"]),
        config=AgentConfig(rag_min_score=0.0),
        conversation_id="c1",
    )
    result = agent.run("What is my favorite color?")
    assert result.answer == "You told me: My favorite color is green."
    rag.close()


def test_explicit_rag_without_documents_refuses(tmp_path: Path):
    rag = RagStore(tmp_path / "rag.db", embedder=HashingEmbedder(384), use_sqlite_vec=False)
    llm = MockLLM([])
    agent = Agent(
        llm=llm,
        tools=build_default_registry(tmp_path / "notes.db", include_web=False),
        rag=rag,
        persona=CharacterCard(name="Test", rag_collections=["default"]),
        config=AgentConfig(rag_min_score=0.0),
    )
    result = agent.run("According to the document, what is the launch code?")
    assert "could not find" in result.answer
    assert llm.calls == []
    rag.close()
