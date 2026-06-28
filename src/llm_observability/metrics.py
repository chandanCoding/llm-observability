"""Lightweight evaluation metrics for LLM outputs."""
from __future__ import annotations
import re

_TOK = re.compile(r"[a-z0-9]+")


def _toks(text: str) -> set[str]:
    return {t for t in _TOK.findall(text.lower()) if len(t) > 2}


def groundedness(answer: str, context: str) -> float:
    """Fraction of answer content tokens supported by the provided context."""
    a = _toks(answer)
    if not a:
        return 0.0
    return round(len(a & _toks(context)) / len(a), 3)


def relevance(answer: str, question: str) -> float:
    q = _toks(question)
    return round(len(q & _toks(answer)) / (len(q) or 1), 3)


def contains_refusal(answer: str) -> bool:
    return bool(re.search(r"\b(i can't|i cannot|i'm not able|as an ai)\b", answer, re.I))


def evaluate(answer: str, question: str, context: str = "") -> dict[str, float | bool]:
    return {
        "groundedness": groundedness(answer, context) if context else 0.0,
        "relevance": relevance(answer, question),
        "refusal": contains_refusal(answer),
    }
