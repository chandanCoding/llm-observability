"""Token-cost accounting with a configurable model price book (USD per 1K tokens)."""
from __future__ import annotations
from dataclasses import dataclass

# Illustrative public list prices (USD / 1K tokens). Override as needed.
PRICE_BOOK: dict[str, tuple[float, float]] = {
    # model: (input_per_1k, output_per_1k)
    "gpt-4o":        (0.0025, 0.010),
    "gpt-4o-mini":   (0.00015, 0.0006),
    "o4-mini":       (0.0011, 0.0044),
    "gemini-1.5-pro":(0.00125, 0.005),
    "azure-gpt-4o":  (0.0025, 0.010),
}


@dataclass
class Cost:
    model: str
    input_tokens: int
    output_tokens: int
    usd: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Cost:
    pin, pout = PRICE_BOOK.get(model, (0.0, 0.0))
    usd = round(input_tokens / 1000 * pin + output_tokens / 1000 * pout, 6)
    return Cost(model, input_tokens, output_tokens, usd)
