# 📈 llm-observability

A lightweight **observability + evaluation layer for LLM applications**: instrument
calls to capture **tokens, cost, and latency**, aggregate by model, and score output
quality (**groundedness, relevance, refusal**). Pure Python, zero dependencies.

> The GenAI-observability discipline I instrument in production (prompt/response
> tracing, token-cost, latency, grounding/eval) — distilled into a drop-in library.

## Usage

```python
from llm_observability import Monitor, evaluate
mon = Monitor()

@mon.instrument(model="gpt-4o-mini", name="answer")
def call_llm(prompt: str) -> tuple[str, dict]:
    ...  # return (text, {"prompt_tokens": ..., "completion_tokens": ...})

call_llm("How long do refunds take?")
print(mon.report())
# {'calls': 1, 'total_tokens': 51, 'total_usd': 1.5e-05, 'p95_latency_ms': 0.1,
#  'by_model': {'gpt-4o-mini': {'calls': 1, 'tokens': 51, 'usd': 1.5e-05}}}
```

## What you get
- **Cost accounting** — configurable `PRICE_BOOK` (USD / 1K tokens) per model.
- **Tracing** — per-call spans; aggregate cost, tokens, p95 latency, breakdown by model.
- **Evaluation** — `groundedness` (answer ⊆ context), `relevance` (answer ∩ question), refusal detection.
- **Drop-in** — decorate any function returning `(text, usage)`; or call `mon.record(...)` manually.

## Quickstart
```bash
python examples/demo.py
```

## Tests
```bash
pip install pytest && pytest -q
```

## Tech
Python 3.10+ · stdlib only (optional: `pytest`)
