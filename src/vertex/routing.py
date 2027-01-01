"""Deterministic tool routing for a small on-device model.

The 100M model does not reliably emit tool-call JSON, especially in English.
The runtime therefore recognizes a small, explicit set of tool intents in
English and Arabic and executes the matching tool itself. Open conversation
and document questions still go to the model.

Routing is deliberately conservative: if an expression or command is not
clear, no tool runs and the model handles the request normally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ARABIC = re.compile(r"[\u0600-\u06ff]")

_EN_CALC = re.compile(
    r"\b(?:calculate|compute|evaluate|solve|what\s+is|what's|how\s+much\s+is|how\s+many\s+is)\b",
    re.IGNORECASE,
)
_AR_CALC = re.compile(r"(?:احسب|احسبي|احسبوا|احل|كم\s+يساوي|كم\s+يبلغ|ما\s+ناتج|ما\s+نتيجة|ما\s+هو\s+ناتج)")
_NO_TOOL = re.compile(
    r"(?:without\s+(?:a\s+)?calculator|don't\s+use|do\s+not\s+use|no\s+calculator|"
    r"بدون\s+آلة|بدون\s+حاسبة|لا\s+تستخدم)",
    re.IGNORECASE,
)
_EXPLAIN = re.compile(
    r"(?:explain|show\s+(?:the\s+)?steps|step\s+by\s+step|how\s+did\s+you|"
    r"اشرح|خطوة\s+بخطوة|كيف\s+حسبت|بالتفصيل)",
    re.IGNORECASE,
)

_EN_TIME = re.compile(
    r"(?:what(?:'s|\s+is)\s+the\s+time|what\s+time\s+is\s+it|current\s+time|"
    r"tell\s+me\s+the\s+time|time\s+right\s+now|what\s+time\s+is\s+it\s+now)",
    re.IGNORECASE,
)
_AR_TIME = re.compile(
    r"(?:كم\s+الساعة|الساعة\s+الآن|الوقت\s+الآن|ما\s+هو\s+الوقت|ما\s+الوقت|"
    r"أخبرني\s+بالوقت|اعطني\s+الوقت|أعطني\s+الوقت)"
)

_EN_NOTE_ADD = re.compile(
    r"\b(?:save\s+(?:a\s+)?note|make\s+(?:a\s+)?note|add\s+(?:a\s+)?note|"
    r"remember\s+that|note\s+that)\b[:\s]*(?P<text>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_AR_NOTE_ADD = re.compile(
    r"(?:احفظ\s+ملاحظة|سجل\s+ملاحظة|أضف\s+ملاحظة|تذكر\s+أن|تذكري\s+أن)[:\s]*(?P<text>.+)$",
    re.DOTALL,
)
_EN_NOTE_LIST = re.compile(
    r"\b(?:list|show|read|what\s+are)\s+(?:me\s+)?(?:my\s+)?(?:saved\s+)?notes\b",
    re.IGNORECASE,
)
_AR_NOTE_LIST = re.compile(r"(?:اعرض|أظهر|اقرأ|ما\s+هي|قائمة)\s+ملاحظاتي")
_EN_NOTE_SEARCH = re.compile(
    r"\b(?:search|find|look)\s+(?:in\s+)?(?:my\s+)?notes\s+(?:for\s+)?[:\s]*(?P<query>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_AR_NOTE_SEARCH = re.compile(
    r"(?:ابحث|فتش|وجد)\s+في\s+ملاحظاتي\s+(?:عن\s+)?[:\s]*(?P<query>.+)$",
    re.DOTALL,
)

_EN_WEB = re.compile(
    r"\b(?:search\s+(?:the\s+)?(?:web|internet|online)|look\s+up|google)\b[:\s]*(?P<query>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_AR_WEB = re.compile(
    r"(?:ابحث\s+(?:في\s+)?(?:الإنترنت|الانترنت|الويب|على\s+الإنترنت)|"
    r"ابحث\s+عن)[:\s]*(?P<query>.+)$",
    re.DOTALL,
)

_EN_RAG = re.compile(
    r"\b(?:my\s+documents?|my\s+files?|the\s+document|the\s+file|"
    r"according\s+to\s+(?:the\s+)?(?:document|file|notes?)|"
    r"search\s+(?:my\s+)?(?:documents?|files?))\b",
    re.IGNORECASE,
)
_AR_RAG = re.compile(
    r"(?:مستنداتي|ملفاتي|وثائقي|الوثيقة|المستند|الملف|حسب\s+الملف|حسب\s+الوثيقة|"
    r"في\s+ملفاتي|في\s+مستنداتي|ابحث\s+في\s+(?:ملفاتي|مستنداتي))"
)


@dataclass
class ToolIntent:
    name: str
    arguments: dict[str, Any]
    language: str
    expression: str = ""


def normalize_digits(text: str) -> str:
    return text.translate(_AR_DIGITS)


def detect_language(text: str) -> str:
    return "ar" if _ARABIC.search(text) else "en"


def wants_explanation(text: str) -> bool:
    return bool(_EXPLAIN.search(text))


def is_rag_request(text: str) -> bool:
    return bool(_EN_RAG.search(text) or _AR_RAG.search(text))


def _expression_from(text: str) -> str:
    text = normalize_digits(text)
    text = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    lowered = text.lower()
    lowered = re.sub(r"\b(?:plus|added to|add)\b", "+", lowered)
    lowered = re.sub(r"\b(?:minus|subtract)\b", "-", lowered)
    lowered = re.sub(r"\b(?:multiplied by|times)\b", "*", lowered)
    lowered = re.sub(r"\b(?:divided by|over)\b", "/", lowered)
    lowered = lowered.replace("زائد", "+").replace("ناقص", "-")
    lowered = re.sub(r"(?:مضروب\s+في|ضرب)", "*", lowered)
    lowered = re.sub(r"(?:مقسوم\s+على|تقسيم)", "/", lowered)
    # Arabic "في" means multiply only when it sits between two numbers.
    lowered = re.sub(r"(?<=\d)\s*في\s*(?=\d)", "*", lowered)
    # "x" between numbers is multiplication, not a letter.
    lowered = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", lowered)

    # Keep only a plausible arithmetic run; letters are not part of it.
    match = re.search(r"[-+]?\d[\d\s.+\-*/()]*", lowered)
    if not match:
        return ""
    expression = match.group(0).strip()
    expression = re.sub(r"\s+", " ", expression).rstrip(" .=?؟")
    expression = re.sub(r"\s*([+\-*/])\s*", r" \1 ", expression).strip()
    if not re.search(r"\d", expression):
        return ""
    if not re.search(r"[+\-*/]", expression):
        return ""
    if len(re.findall(r"\d+(?:\.\d+)?", expression)) < 2:
        return ""
    # Reject dates and phone-like strings.
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expression):
        return ""
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", expression):
        return ""
    if not re.fullmatch(r"[0-9.+\-*/() ]+", expression):
        return ""
    return expression


def _calculator_intent(text: str) -> ToolIntent | None:
    if _NO_TOOL.search(text):
        return None
    if not (_EN_CALC.search(text) or _AR_CALC.search(text) or re.fullmatch(r"[\d\s.+\-*/()؟?=]+", text.strip())):
        return None
    expression = _expression_from(text)
    if not expression:
        return None
    return ToolIntent(
        name="calculator",
        arguments={"expression": expression},
        language=detect_language(text),
        expression=expression,
    )


def _time_intent(text: str) -> ToolIntent | None:
    if _EN_TIME.search(text) or _AR_TIME.search(text):
        return ToolIntent(
            name="current_time",
            arguments={"timezone_name": "local"},
            language=detect_language(text),
        )
    return None


def _note_intent(text: str) -> ToolIntent | None:
    language = detect_language(text)
    match = _EN_NOTE_SEARCH.search(text) or _AR_NOTE_SEARCH.search(text)
    if match:
        query = match.group("query").strip(" .!?؟")
        if query:
            return ToolIntent("notes_search", {"query": query}, language)
    match = _EN_NOTE_ADD.search(text) or _AR_NOTE_ADD.search(text)
    if match:
        note = match.group("text").strip(" .!?؟")
        if note:
            return ToolIntent("notes_add", {"text": note}, language)
    if _EN_NOTE_LIST.search(text) or _AR_NOTE_LIST.search(text):
        return ToolIntent("notes_list", {"limit": 20}, language)
    return None


def _web_intent(text: str) -> ToolIntent | None:
    match = _EN_WEB.search(text) or _AR_WEB.search(text)
    if not match:
        return None
    query = match.group("query").strip(" .!?؟")
    query = re.sub(r"^(?:for|about)\s+", "", query, flags=re.IGNORECASE)
    if not query:
        return None
    return ToolIntent("web_search", {"query": query, "max_results": 5}, detect_language(text))


def detect_tool_intent(
    text: str, allowed: Sequence[str] | None = None
) -> ToolIntent | None:
    """Return the first confident tool intent, or None."""
    if not text or not text.strip():
        return None
    allowed_set = set(allowed) if allowed is not None else None

    candidates = [
        _calculator_intent(text),
        _time_intent(text),
        _note_intent(text),
        _web_intent(text),
    ]
    for intent in candidates:
        if intent is None:
            continue
        if allowed_set is not None and intent.name not in allowed_set:
            continue
        return intent
    return None


_AR_WEEKDAYS = {
    0: "الاثنين", 1: "الثلاثاء", 2: "الأربعاء", 3: "الخميس",
    4: "الجمعة", 5: "السبت", 6: "الأحد",
}
_AR_MONTHS = {
    1: "يناير", 2: "فبراير", 3: "مارس", 4: "أبريل", 5: "مايو", 6: "يونيو",
    7: "يوليوز", 8: "غشت", 9: "شتنبر", 10: "أكتوبر", 11: "نونبر", 12: "دجنبر",
}


def format_time_answer(result: dict[str, Any], language: str = "en") -> str:
    iso = str(result.get("iso") or "")
    try:
        now = datetime.fromisoformat(iso)
    except ValueError:
        return "I could not read the local time."
    if language == "ar":
        return (
            f"الساعة الآن {now:%H:%M} يوم {_AR_WEEKDAYS[now.weekday()]} "
            f"{now.day} {_AR_MONTHS[now.month]} {now.year} (التوقيت المحلي)."
        )
    return f"It is {now:%H:%M} on {now:%A, %B} {now.day}, {now.year} (local time)."


def format_note_answer(intent: ToolIntent, result: dict[str, Any]) -> str | None:
    if not result.get("ok"):
        return None
    if intent.name == "notes_add":
        text = result.get("result", {}).get("text", intent.arguments.get("text", ""))
        return f"تم الحفظ: {text}" if intent.language == "ar" else f"Saved: {text}"
    notes = result.get("result", {}).get("notes", [])
    if intent.name == "notes_search":
        if not notes:
            return "لا توجد ملاحظات مطابقة." if intent.language == "ar" else "No matching notes."
        lines = [f"- {note['text']}" for note in notes]
        header = "الملاحظات المطابقة:" if intent.language == "ar" else "Matching notes:"
        return header + "\n" + "\n".join(lines)
    if intent.name == "notes_list":
        if not notes:
            return "لا توجد ملاحظات محفوظة." if intent.language == "ar" else "You have no saved notes."
        lines = [f"- {note['text']}" for note in notes]
        header = "ملاحظاتك:" if intent.language == "ar" else "Your notes:"
        return header + "\n" + "\n".join(lines)
    return None


def direct_answer(intent: ToolIntent, result: dict[str, Any]) -> str | None:
    """Return a deterministic answer for tool results that must be exact."""
    if not result.get("ok"):
        return None
    if intent.name == "calculator":
        value = result.get("result", {}).get("result")
        if value is None:
            return None
        expression = intent.expression or intent.arguments.get("expression", "")
        if intent.language == "ar":
            return f"{expression} = {value}"
        return f"{expression} = {value}"
    if intent.name == "current_time":
        return format_time_answer(result.get("result", {}), intent.language)
    if intent.name in {"notes_add", "notes_list", "notes_search"}:
        return format_note_answer(intent, result)
    return None
