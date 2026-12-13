"""LLM triage agent with tool use and guardrails.

The agent gets a short task description and a set of tools. It calls tools to look
at the log, test history and candidate commits, then must finish by calling
``submit_verdict``. Guardrails around the loop:

* hard cap on steps, so a confused model can't loop forever;
* the verdict is schema-checked (valid category, confidence in [0, 1]);
* every evidence quote must actually appear in the log, which catches hallucinated evidence;
* below a confidence threshold, or on any guardrail failure, it falls back to the
  rule-based verdict and flags the run for a human.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests

from . import rules
from .history import TestHistory
from .models import Category, ParsedLog, Verdict

SYSTEM_PROMPT = """You are a CI failure triage engineer.
Decide why a CI run failed. Categories:
- code_bug: a real regression in the code under test (assertion, exception in app code, compile error)
- flaky_test: non-deterministic test (timing, ordering, ports, known flake history)
- infra: the CI machine or network failed (OOM-killed, disk full, runner lost, registry unreachable)
- dependency: package resolution / version conflict / a dependency removed an API
Use the tools to gather evidence before deciding. Quote evidence lines exactly as they appear in the log.
Finish by calling submit_verdict exactly once."""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_log_excerpt",
        "description": "Return the size-bounded excerpt of the CI log around every error line, with line numbers.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_signals",
        "description": "Return the structured error signals (kind, line number, text, files) found in the log.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_flake_rate",
        "description": "Historical flake rate (0..1) of a test: share of commits where it both passed and failed.",
        "input_schema": {"type": "object", "properties": {"test_name": {"type": "string"}},
                         "required": ["test_name"]},
    },
    {
        "name": "get_rule_baseline",
        "description": "Return what the deterministic rule-based classifier thinks, with its scores and evidence.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "submit_verdict",
        "description": "Submit the final verdict. Call exactly once.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": [c.value for c in Category]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "summary": {"type": "string", "description": "One or two sentences for the PR comment."},
                "evidence": {"type": "array", "items": {"type": "string"},
                             "description": "Exact lines copied from the log that support the verdict."},
            },
            "required": ["category", "confidence", "summary", "evidence"],
        },
    },
]


class LLMClient(Protocol):
    def create(self, system: str, messages: list[dict], tools: list[dict]) -> dict: ...


class AnthropicClient:
    """Minimal Anthropic Messages API client (no SDK dependency)."""

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 60):
        self.model = model or os.environ.get("TRIAGE_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.environ["ANTHROPIC_API_KEY"]
        self.timeout = timeout

    def create(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": self.model, "max_tokens": 1024, "system": system,
                  "messages": messages, "tools": tools},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()


@dataclass
class AgentResult:
    verdict: Verdict
    steps: int
    tool_calls: list[str] = field(default_factory=list)
    fallback_reason: str | None = None


class TriageAgent:
    def __init__(self, llm: LLMClient, history: TestHistory | None = None,
                 max_steps: int = 6, min_confidence: float = 0.55):
        self.llm = llm
        self.history = history or TestHistory()
        self.max_steps = max_steps
        self.min_confidence = min_confidence

    # ---- tools -------------------------------------------------------------
    def _tool_impls(self, parsed: ParsedLog, baseline: Verdict) -> dict[str, Callable[[dict], Any]]:
        return {
            "get_log_excerpt": lambda _: parsed.excerpt,
            "get_signals": lambda _: [
                {"kind": s.kind, "line": s.line_no, "text": s.text, "files": s.files} for s in parsed.signals[:40]
            ],
            "get_flake_rate": lambda a: {"test_name": a["test_name"],
                                         "flake_rate": self.history.flake_rate(a["test_name"])},
            "get_rule_baseline": lambda _: baseline.to_dict(),
        }

    # ---- guardrails --------------------------------------------------------
    @staticmethod
    def _validate(args: dict, raw_log: str) -> str | None:
        """Return an error string if the submitted verdict breaks a guardrail."""
        try:
            Category.parse(args["category"])
        except (KeyError, ValueError):
            return f"invalid category: {args.get('category')!r}"
        conf = args.get("confidence")
        if not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
            return f"confidence out of range: {conf!r}"
        evidence = args.get("evidence") or []
        if not evidence:
            return "no evidence given"
        missing = [e for e in evidence if e.strip() and e.strip()[:80] not in raw_log]
        if missing:
            return f"evidence not found in log (possible hallucination): {missing[0][:80]!r}"
        return None

    # ---- main loop ---------------------------------------------------------
    def run(self, raw_log: str, parsed: ParsedLog) -> AgentResult:
        baseline = rules.classify(parsed, self.history.flake_rates(parsed.failed_tests))
        impls = self._tool_impls(parsed, baseline)
        messages: list[dict] = [{
            "role": "user",
            "content": f"A CI run failed. Log has {parsed.total_lines} lines; failing tests: "
                       f"{parsed.failed_tests or 'unknown'}. Triage it.",
        }]
        calls: list[str] = []

        for step in range(1, self.max_steps + 1):
            try:
                reply = self.llm.create(SYSTEM_PROMPT, messages, TOOLS)
            except Exception as exc:  # noqa: BLE001 - any LLM failure must degrade to the rule baseline
                return self._fallback(baseline, step, calls, f"LLM call failed: {exc}")

            messages.append({"role": "assistant", "content": reply["content"]})
            tool_uses = [b for b in reply["content"] if b.get("type") == "tool_use"]
            if not tool_uses:
                return self._fallback(baseline, step, calls, "model stopped without submitting a verdict")

            results = []
            for tu in tool_uses:
                calls.append(tu["name"])
                if tu["name"] == "submit_verdict":
                    args = tu["input"]
                    err = self._validate(args, raw_log)
                    if err:
                        return self._fallback(baseline, step, calls, err)
                    verdict = Verdict(
                        category=Category.parse(args["category"]),
                        confidence=float(args["confidence"]),
                        summary=args["summary"],
                        evidence=list(args["evidence"])[:5],
                        source="llm",
                    )
                    if verdict.confidence < self.min_confidence:
                        verdict.needs_human = True
                    return AgentResult(verdict, step, calls)
                impl = impls.get(tu["name"])
                output = impl(tu.get("input", {})) if impl else {"error": f"unknown tool {tu['name']}"}
                results.append({"type": "tool_result", "tool_use_id": tu["id"],
                                "content": json.dumps(output) if not isinstance(output, str) else output})
            messages.append({"role": "user", "content": results})

        return self._fallback(baseline, self.max_steps, calls, f"hit max_steps={self.max_steps}")

    @staticmethod
    def _fallback(baseline: Verdict, steps: int, calls: list[str], reason: str) -> AgentResult:
        baseline.needs_human = True
        return AgentResult(baseline, steps, calls, fallback_reason=reason)
