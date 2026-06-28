"""Trace store capturing LLM spans with tokens, cost, latency, and metadata."""
from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMSpan:
    name: str
    span_id: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    latency_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceStore:
    spans: list[LLMSpan] = field(default_factory=list)

    def add(self, span: LLMSpan) -> None:
        self.spans.append(span)

    # aggregate views ---------------------------------------------------------
    def total_cost(self) -> float:
        return round(sum(s.usd for s in self.spans), 6)

    def total_tokens(self) -> int:
        return sum(s.input_tokens + s.output_tokens for s in self.spans)

    def p95_latency(self) -> float:
        if not self.spans:
            return 0.0
        lat = sorted(s.latency_ms for s in self.spans)
        idx = max(0, int(round(0.95 * (len(lat) - 1))))
        return round(lat[idx], 2)

    def by_model(self) -> dict[str, dict[str, float]]:
        agg: dict[str, dict[str, float]] = {}
        for s in self.spans:
            m = agg.setdefault(s.model, {"calls": 0, "tokens": 0, "usd": 0.0})
            m["calls"] += 1
            m["tokens"] += s.input_tokens + s.output_tokens
            m["usd"] = round(m["usd"] + s.usd, 6)
        return agg

    def summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.spans),
            "total_tokens": self.total_tokens(),
            "total_usd": self.total_cost(),
            "p95_latency_ms": self.p95_latency(),
            "by_model": self.by_model(),
        }


def new_span_id() -> str:
    return uuid.uuid4().hex[:8]
