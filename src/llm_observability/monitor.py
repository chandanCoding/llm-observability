"""Instrumentation: wrap LLM calls to capture tokens, cost, and latency."""
from __future__ import annotations
import functools
import time
from typing import Any, Callable

from .cost import estimate_cost
from .tracing import LLMSpan, TraceStore, new_span_id


class Monitor:
    """Collects spans across instrumented calls.

    Use as a decorator on a function returning ``(text, usage_dict)`` where
    ``usage_dict`` has ``prompt_tokens`` / ``completion_tokens``.
    """

    def __init__(self) -> None:
        self.store = TraceStore()

    def instrument(self, model: str, name: str | None = None) -> Callable:
        def decorator(fn: Callable[..., tuple[str, dict]]) -> Callable[..., str]:
            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> str:
                start = time.perf_counter()
                text, usage = fn(*args, **kwargs)
                latency = (time.perf_counter() - start) * 1000
                inp = int(usage.get("prompt_tokens", 0))
                out = int(usage.get("completion_tokens", 0))
                cost = estimate_cost(model, inp, out)
                self.store.add(LLMSpan(
                    name or fn.__name__, new_span_id(), model,
                    inp, out, cost.usd, round(latency, 2),
                ))
                return text
            return wrapper
        return decorator

    def record(self, model: str, name: str, input_tokens: int,
               output_tokens: int, latency_ms: float = 0.0, **attrs: Any) -> None:
        cost = estimate_cost(model, input_tokens, output_tokens)
        self.store.add(LLMSpan(name, new_span_id(), model, input_tokens,
                               output_tokens, cost.usd, latency_ms, dict(attrs)))

    def report(self) -> dict[str, Any]:
        return self.store.summary()
