import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_observability import Monitor, estimate_cost, evaluate, groundedness


def test_cost_math():
    c = estimate_cost("gpt-4o-mini", 1000, 1000)
    assert c.usd == round(0.00015 + 0.0006, 6)
    assert c.total_tokens == 2000


def test_monitor_aggregates():
    mon = Monitor()

    @mon.instrument(model="gpt-4o", name="x")
    def call(p):
        return "ok", {"prompt_tokens": 100, "completion_tokens": 50}

    call("hi"); call("there")
    rep = mon.report()
    assert rep["calls"] == 2
    assert rep["total_tokens"] == 300
    assert rep["by_model"]["gpt-4o"]["calls"] == 2


def test_metrics():
    assert groundedness("refund in 5 days", "refund processed in 5 business days") > 0.5
    e = evaluate("I cannot help with that", "help me", "")
    assert e["refusal"] is True
