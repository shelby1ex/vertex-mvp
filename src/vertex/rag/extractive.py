"""Extractive grounded answers for small models.

A 100M model cannot reliably copy a value out of retrieved context. When a
question is a factoid and the retrieved chunks contain the answer, the runtime
returns the best supporting sentence verbatim and cites its source. This keeps
RAG answers correct and auditable. Open-ended requests still go to the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .store import SearchResult

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_PUNCT = re.compile(r"[^\w\s\u0600-\u06ff]", re.UNICODE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\n+")

_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of",
    "to", "in", "on", "at", "for", "with", "about", "from", "by", "as", "and",
    "or", "but", "if", "then", "than", "that", "this", "these", "those", "it",
    "its", "my", "your", "our", "their", "his", "her", "i", "you", "we", "they",
    "me", "us", "them", "what", "which", "who", "whom", "whose", "when", "where",
    "why", "how", "do", "does", "did", "can", "could", "should", "would", "will",
    "please", "tell", "give", "show", "according", "document", "documents", "file",
    "files", "context", "answer", "question", "user", "assistant",
    "ما", "ماذا", "متى", "أين", "اين", "كيف", "لماذا", "هل", "هو", "هي", "هم",
    "في", "على", "عن", "إلى", "الى", "من", "مع", "أو", "او", "و", "هذا", "هذه",
    "ذلك", "التي", "الذي", "لي", "لك", "لنا", "أن", "ان", "إن", "يا", "أي", "اي",
    "هناك", "هنا", "كل", "بعض", "قد", "كان", "كانت", "يكون", "تكون", "قال", "قلت",
}

_FACTOID = re.compile(
    r"(?:what|who|when|where|which|whose|how\s+(?:much|many|old|long)|"
    r"what(?:'s|\s+is)|tell\s+me|"
    r"ما|ماذا|من|متى|أين|اين|كم|أي|اي|هل)\b",
    re.IGNORECASE,
)
_SUMMARIZE = re.compile(
    r"(?:summarize|summary|explain|overview|الخطوط|لخص|تلخيص|اشرح|ملخص)",
    re.IGNORECASE,
)


@dataclass
class ExtractedAnswer:
    sentence: str
    result: SearchResult
    score: float


def _normalize(text: str) -> str:
    text = text.lower()
    text = _DIACRITICS.sub("", text)
    text = (
        text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        .replace("ٱ", "ا").replace("ى", "ي").replace("ة", "ه")
    )
    return text


def _tokens(text: str) -> set[str]:
    normalized = _normalize(text)
    words = _PUNCT.sub(" ", normalized).split()
    result: set[str] = set()
    for word in words:
        if len(word) < 2 or word in _STOP:
            continue
        # Light Arabic stemming for the definite article.
        if word.startswith("ال") and len(word) > 4:
            word = word[2:]
            if word in _STOP:
                continue
        result.add(word)
    return result


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    return [part for part in parts if len(part.split()) >= 3]


def is_factoid(question: str) -> bool:
    return bool(_FACTOID.search(question)) and not bool(_SUMMARIZE.search(question))


def _cosine(embedder, left: str, right: str) -> float:
    if embedder is None:
        return 0.0
    try:
        vectors = embedder.embed([left, right])
        return float(vectors[0] @ vectors[1])
    except Exception:
        return 0.0


def extract_answer(
    question: str,
    results: Sequence[SearchResult],
    embedder=None,
    min_lexical: float = 0.45,
    min_semantic: float = 0.55,
) -> ExtractedAnswer | None:
    query_tokens = _tokens(question)
    if not query_tokens or not results:
        return None
    query_language = "ar" if re.search(r"[\u0600-\u06ff]", question) else "en"
    best: ExtractedAnswer | None = None
    for result in results:
        for sentence in split_sentences(result.text):
            sentence_tokens = _tokens(sentence)
            if not sentence_tokens:
                continue
            overlap = len(query_tokens & sentence_tokens)
            lexical = overlap / len(query_tokens)
            semantic = _cosine(embedder, question, sentence)
            if lexical < min_lexical and semantic < min_semantic:
                continue
            if lexical < 0.2 and semantic < min_semantic:
                continue
            score = 0.65 * lexical + 0.35 * max(0.0, semantic)
            sentence_language = "ar" if re.search(r"[\u0600-\u06ff]", sentence) else "en"
            if sentence_language == query_language:
                score += 0.05
            if re.search(r"\d", sentence) and re.search(
                r"(?:code|number|when|date|كم|متى|رمز|رقم)", question, re.IGNORECASE
            ):
                score += 0.05
            candidate = ExtractedAnswer(sentence=sentence, result=result, score=score)
            if best is None or candidate.score > best.score:
                best = candidate
    return best


def grounded_answer(extracted: ExtractedAnswer, language: str = "en") -> str:
    sentence = extracted.sentence.strip()
    # Drop stored role prefixes from memory rows.
    sentence = re.sub(r"^(?:user|assistant)\s*:\s*", "", sentence, flags=re.IGNORECASE)
    title = extracted.result.title or extracted.result.source or "your documents"
    if language == "ar":
        return f"حسب {title}: {sentence}"
    return f"According to {title}: {sentence}"
