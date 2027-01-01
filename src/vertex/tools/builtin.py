"""Safe built-in tools for Vertex agents."""

from __future__ import annotations

import ast
import html
import ipaddress
import json
import math
import operator
import os
import platform
import re
import socket
import sqlite3
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .base import ToolRegistry

USER_AGENT = "VertexMVP/0.1 (+local assistant)"


class _Calculator(ast.NodeVisitor):
    _binops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    _unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    _functions = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "pow": pow, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "log10": math.log10, "exp": math.exp,
        "floor": math.floor, "ceil": math.ceil,
    }
    _constants = {"pi": math.pi, "e": math.e, "tau": math.tau}

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("only numeric constants are allowed")

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self._constants:
            return self._constants[node.id]
        raise ValueError(f"unknown name: {node.id}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        operation = self._binops.get(type(node.op))
        if operation is None:
            raise ValueError("operator not allowed")
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return operation(left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operation = self._unary.get(type(node.op))
        if operation is None:
            raise ValueError("unary operator not allowed")
        return operation(self.visit(node.operand))

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name) or node.func.id not in self._functions:
            raise ValueError("function not allowed")
        if node.keywords:
            raise ValueError("keyword arguments are not allowed")
        return self._functions[node.func.id](*[self.visit(arg) for arg in node.args])

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"unsupported expression: {type(node).__name__}")


def calculator(expression: str) -> dict[str, Any]:
    if not expression or len(expression) > 300:
        raise ValueError("expression must be 1..300 characters")
    tree = ast.parse(expression, mode="eval")
    value = _Calculator().visit(tree)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError("result is not finite")
    return {"expression": expression, "result": value}


def current_time(timezone_name: str = "local") -> dict[str, str]:
    if timezone_name and timezone_name != "local":
        from zoneinfo import ZoneInfo

        now = datetime.now(ZoneInfo(timezone_name))
    else:
        now = datetime.now().astimezone()
    return {
        "iso": now.isoformat(),
        "timezone": str(now.tzinfo),
        "utc": datetime.now(timezone.utc).isoformat(),
    }


def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        info["memory_total_mb"] = round(memory.total / (1024 * 1024))
        info["memory_available_mb"] = round(memory.available / (1024 * 1024))
    except Exception:
        pass
    return info


class _DuckParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = attributes.get("class", "") or ""
        if tag == "a" and "result__a" in classes:
            self._current = {
                "title": "",
                "url": _clean_ddg_url(attributes.get("href", "") or ""),
                "snippet": "",
            }
            self._capture = "title"
        elif "result__snippet" in classes and self._current is not None:
            self._capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self._current is not None and self._capture:
            self._current[self._capture] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture == "title" and self._current is not None:
            self._capture = None
        elif self._capture == "snippet" and tag in {"a", "div", "span"} and self._current is not None:
            self._capture = None
            if self._current.get("title"):
                self.results.append(self._current)
            self._current = None


def _clean_ddg_url(url: str) -> str:
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if "uddg" in query and query["uddg"]:
        return query["uddg"][0]
    return url


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    if not query.strip():
        raise ValueError("query is empty")
    max_results = max(1, min(int(max_results), 10))
    # DuckDuckGo's HTML endpoint expects a POST; a GET with ?q= can return the
    # homepage instead of results on some networks.
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    request = urllib.request.Request(
        "https://html.duckduckgo.com/html/",
        data=data,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 Chrome/125 Safari/537.36",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    with urllib.request.urlopen(request, timeout=12) as response:
        body = response.read(2_000_000).decode("utf-8", errors="ignore")
    parser = _DuckParser()
    parser.feed(body)
    results = parser.results[:max_results]
    return {
        "query": query,
        "results": [
            {
                "title": re.sub(r"\s+", " ", item["title"]).strip(),
                "url": item["url"],
                "snippet": re.sub(r"\s+", " ", item["snippet"]).strip(),
            }
            for item in results
        ],
        "note": "DuckDuckGo HTML results; verify important facts at the source.",
    }


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if not self._skip:
            self.parts.append(data)


def _is_public_host(host: str) -> bool:
    if not host:
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except socket.gaierror:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def read_url(url: str, max_chars: int = 8000) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("only public http(s) URLs are allowed")
    if not _is_public_host(parsed.hostname):
        raise ValueError("private, loopback, and reserved hosts are blocked")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=15) as response:
        final_url = response.geturl()
        final = urllib.parse.urlparse(final_url)
        if final.scheme not in {"http", "https"} or not final.hostname or not _is_public_host(final.hostname):
            raise ValueError("redirected to a blocked host")
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            raise ValueError(f"unsupported content type: {content_type}")
        body = response.read(3_000_000).decode("utf-8", errors="ignore")
    if "text/html" in content_type:
        parser = _TextParser()
        parser.feed(body)
        text = html.unescape("".join(parser.parts))
        title = re.sub(r"\s+", " ", parser.title).strip()
    else:
        text = body
        title = final_url
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return {"url": final_url, "title": title, "text": text[:max_chars], "truncated": len(text) > max_chars}


class NoteStore:
    def __init__(self, path: str | Path = ".vertex/notes.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS notes ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        self.conn.commit()

    def add(self, text: str) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("note is empty")
        cursor = self.conn.execute(
            "INSERT INTO notes(text, created_at) VALUES (?, datetime('now'))", (text.strip(),)
        )
        self.conn.commit()
        return {"id": cursor.lastrowid, "text": text.strip()}

    def list(self, limit: int = 20) -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT id, text, created_at FROM notes ORDER BY id DESC LIMIT ?", (max(1, min(limit, 100)),)
        ).fetchall()
        return {"notes": [{"id": row[0], "text": row[1], "created_at": row[2]} for row in rows]}

    def search(self, query: str, limit: int = 10) -> dict[str, Any]:
        rows = self.conn.execute(
            "SELECT id, text, created_at FROM notes WHERE text LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{query}%", max(1, min(limit, 50))),
        ).fetchall()
        return {"notes": [{"id": row[0], "text": row[1], "created_at": row[2]} for row in rows]}


def build_default_registry(
    notes_path: str | Path = ".vertex/notes.db",
    include_web: bool = True,
) -> ToolRegistry:
    registry = ToolRegistry()
    notes = NoteStore(notes_path)

    registry.add(
        "calculator",
        "Evaluate a numeric expression with + - * / // % ** and basic math functions.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. (17*3)+sqrt(81)"}},
            "required": ["expression"],
        },
        calculator,
    )
    registry.add(
        "current_time",
        "Get the current local or IANA timezone time.",
        {
            "type": "object",
            "properties": {"timezone_name": {"type": "string", "default": "local"}},
        },
        current_time,
    )
    registry.add(
        "device_info",
        "Read basic device, CPU, Python, and available-memory information.",
        {"type": "object", "properties": {}},
        device_info,
    )
    registry.add(
        "notes_add",
        "Save a short note on this device.",
        {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        notes.add,
    )
    registry.add(
        "notes_list",
        "List recent saved notes.",
        {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}},
        notes.list,
    )
    registry.add(
        "notes_search",
        "Search saved notes by substring.",
        {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 10}},
            "required": ["query"],
        },
        notes.search,
    )
    if include_web:
        registry.add(
            "web_search",
            "Search the public web with DuckDuckGo when the answer needs current information.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            web_search,
        )
        registry.add(
            "read_url",
            "Read readable text from a public web page. Use after web_search.",
            {
                "type": "object",
                "properties": {"url": {"type": "string"}, "max_chars": {"type": "integer", "default": 8000}},
                "required": ["url"],
            },
            read_url,
        )
    return registry
