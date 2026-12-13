"""Deterministic baseline classifier.

Every signal kind votes for one or more categories with a weight. Test history
(how often this test has failed and then passed on the same commit) adds a vote
for FLAKY_TEST. The baseline is cheap, explainable, and it is what the LLM agent
is compared against in the eval harness.
"""

from __future__ import annotations

from collections import defaultdict

from .models import Category, ParsedLog, Verdict

# signal kind -> {category: weight}
WEIGHTS: dict[str, dict[Category, float]] = {
    "assertion":         {Category.CODE_BUG: 2.0, Category.FLAKY_TEST: 0.4},
    "exception":         {Category.CODE_BUG: 2.0},
    "compile_error":     {Category.CODE_BUG: 3.0},
    "timeout":           {Category.FLAKY_TEST: 1.5, Category.INFRA: 1.0},
    "race":              {Category.FLAKY_TEST: 2.5},
    "oom":               {Category.INFRA: 3.0},
    "disk":              {Category.INFRA: 3.0},
    "network":           {Category.INFRA: 2.0, Category.DEPENDENCY: 0.5},
    "runner":            {Category.INFRA: 3.5},
    "resolve_error":     {Category.DEPENDENCY: 3.5},
    "missing_module":    {Category.DEPENDENCY: 2.0, Category.CODE_BUG: 0.8},
    "deprecation_break": {Category.DEPENDENCY: 2.5},
    "flaky_marker":      {Category.FLAKY_TEST: 3.0},
}

# Below this margin between the top two categories we ask a human instead of guessing.
AMBIGUITY_MARGIN = 0.15


def classify(parsed: ParsedLog, flaky_rates: dict[str, float] | None = None) -> Verdict:
    """Score each category and return the winner.

    Args:
        parsed: output of ``log_parser.parse_log``.
        flaky_rates: optional {test_name: historical flake rate 0..1} from ``history.TestHistory``.
    """
    scores: dict[Category, float] = defaultdict(float)
    evidence: list[str] = []
    seen_kinds: set[str] = set()

    for sig in parsed.signals:
        # Count each kind at most twice so one spammy line can't dominate.
        weight_scale = 1.0 if sig.kind not in seen_kinds else 0.5
        if sig.kind in seen_kinds and sum(1 for s in parsed.signals if s.kind == sig.kind) > 2:
            weight_scale = 0.0
        seen_kinds.add(sig.kind)
        for cat, w in WEIGHTS.get(sig.kind, {}).items():
            scores[cat] += w * weight_scale
        if weight_scale and len(evidence) < 5:
            evidence.append(f"L{sig.line_no} [{sig.kind}] {sig.text[:140]}")

    if flaky_rates:
        worst = max((flaky_rates.get(t, 0.0) for t in parsed.failed_tests), default=0.0)
        if worst >= 0.2:
            # Measured history beats log text: a test that has both passed and failed on
            # the same commit before is strong evidence, so this weight is deliberately high.
            scores[Category.FLAKY_TEST] += 6.0 * worst
            evidence.append(f"history: failing test has a {worst:.0%} flake rate")

    if not scores:
        return Verdict(Category.CODE_BUG, 0.2, "No known failure pattern found.", evidence,
                       needs_human=True, source="rules")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(scores.values())
    top_cat, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = round(top / total, 2)
    margin = (top - second) / total
    return Verdict(
        category=top_cat,
        confidence=confidence,
        summary=_summary(top_cat, parsed),
        evidence=evidence,
        needs_human=margin < AMBIGUITY_MARGIN,
        source="rules",
    )


def _summary(cat: Category, parsed: ParsedLog) -> str:
    tests = ", ".join(parsed.failed_tests[:3]) or "no specific test"
    return {
        Category.CODE_BUG: f"Likely a real regression ({tests}).",
        Category.FLAKY_TEST: f"Likely a flaky test ({tests}); safe to re-run, but track it.",
        Category.INFRA: "CI infrastructure problem (runner, memory, disk or network), not your code.",
        Category.DEPENDENCY: "Dependency resolution or version problem.",
    }[cat]
