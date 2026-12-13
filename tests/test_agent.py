"""Agent tests use a scripted fake LLM, so they run offline and deterministically."""

from triage.agent import TriageAgent
from triage.log_parser import parse_log
from triage.models import Category

LOG = """tests/test_api.py::test_get FAILED
E       AssertionError: assert 500 == 200
FAILED tests/test_api.py::test_get - AssertionError
"""


class ScriptedLLM:
    """Returns pre-written assistant turns one after another."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    def create(self, system, messages, tools):
        self.calls += 1
        if isinstance(self.turns[0], Exception):
            raise self.turns.pop(0)
        return {"content": self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]}


def tool(name, input=None, id="t1"):
    return {"type": "tool_use", "id": id, "name": name, "input": input or {}}


def verdict(category="code_bug", confidence=0.9, evidence=("E       AssertionError: assert 500 == 200",)):
    return tool("submit_verdict", {"category": category, "confidence": confidence,
                                   "summary": "API returns 500.", "evidence": list(evidence)}, id="v")


def run(turns, **kw):
    return TriageAgent(ScriptedLLM(turns), **kw).run(LOG, parse_log(LOG))


def test_happy_path_uses_tools_then_submits():
    r = run([[tool("get_log_excerpt")], [tool("get_rule_baseline", id="t2")], [verdict()]])
    assert r.verdict.category is Category.CODE_BUG
    assert r.verdict.source == "llm"
    assert r.tool_calls == ["get_log_excerpt", "get_rule_baseline", "submit_verdict"]
    assert r.fallback_reason is None


def test_hallucinated_evidence_falls_back_to_rules():
    r = run([[verdict(evidence=["Segmentation fault in libfoo.so"])]])
    assert r.verdict.source == "rules"
    assert r.verdict.needs_human
    assert "hallucination" in r.fallback_reason


def test_invalid_category_falls_back():
    r = run([[verdict(category="cosmic_rays")]])
    assert r.fallback_reason.startswith("invalid category")


def test_low_confidence_flags_human():
    r = run([[verdict(confidence=0.3)]])
    assert r.verdict.source == "llm" and r.verdict.needs_human


def test_max_steps_guardrail():
    r = run([[tool("get_signals")]], max_steps=3)
    assert "max_steps" in r.fallback_reason
    assert r.steps == 3


def test_llm_error_falls_back():
    r = run([RuntimeError("429 rate limited")])
    assert "LLM call failed" in r.fallback_reason
    assert r.verdict.category is Category.CODE_BUG  # rule baseline still answers
