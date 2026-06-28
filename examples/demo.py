"""Instrument 'LLM' calls, then print a cost/latency/eval report — runs offline."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_observability import Monitor, evaluate

mon = Monitor()


@mon.instrument(model="gpt-4o-mini", name="answer")
def fake_llm(prompt: str) -> tuple[str, dict]:
    # a real provider returns (text, usage); here we simulate deterministically
    text = "Refunds are processed within 5 business days."
    usage = {"prompt_tokens": len(prompt.split()) + 40, "completion_tokens": len(text.split())}
    return text, usage


def main() -> None:
    context = "Approved refunds are processed within 5 business days."
    for q in ["How long do refunds take?", "What is the refund timeline?"]:
        ans = fake_llm(q)
        print("Q:", q, "->", ans)
        print("   eval:", evaluate(ans, q, context))
    print("\n=== Observability report ===")
    import json
    print(json.dumps(mon.report(), indent=2))


if __name__ == "__main__":
    main()
