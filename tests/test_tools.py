from pathlib import Path

from vertex.tools import build_default_registry
from vertex.tools.builtin import calculator, current_time, NoteStore


def test_calculator_allows_math():
    assert calculator("(17*3)+sqrt(81)")["result"] == 60.0
    assert calculator("2**8")["result"] == 256


def test_calculator_rejects_code_execution():
    for expression in ["__import__('os').system('echo hi')", "open('x')", "lambda: 1", "1 if 1 else 2"]:
        try:
            calculator(expression)
        except Exception:
            pass
        else:
            raise AssertionError(f"unsafe expression accepted: {expression}")


def test_time_and_notes(tmp_path: Path):
    now = current_time()
    assert "iso" in now
    notes = NoteStore(tmp_path / "notes.db")
    note = notes.add("buy oat milk")
    assert note["id"] == 1
    assert notes.list()["notes"][0]["text"] == "buy oat milk"
    assert notes.search("oat")["notes"]


def test_registry_executes_and_reports_errors(tmp_path: Path):
    registry = build_default_registry(tmp_path / "notes.db", include_web=False)
    result = registry.execute("calculator", {"expression": "6*7"})
    assert result["ok"] is True and result["result"]["result"] == 42
    missing = registry.execute("does_not_exist", {})
    assert missing["ok"] is False
    bad = registry.execute("calculator", {"wrong": "6*7"})
    assert bad["ok"] is False
