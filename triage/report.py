"""Render a verdict as a Markdown PR comment."""

from __future__ import annotations

from .models import Category, Verdict
from .suspect import Suspect

ICON = {
    Category.CODE_BUG: "🐛",
    Category.FLAKY_TEST: "🎲",
    Category.INFRA: "🏗️",
    Category.DEPENDENCY: "📦",
}
ACTION = {
    Category.CODE_BUG: "Fix the regression before merging.",
    Category.FLAKY_TEST: "Re-run the job; open a ticket to de-flake the test.",
    Category.INFRA: "Re-run the job. If it repeats, check runner capacity.",
    Category.DEPENDENCY: "Pin or update the dependency, then re-run.",
}

MARKER = "<!-- ci-triage-agent -->"  # lets us update our own comment instead of spamming new ones


def render(verdict: Verdict, suspect: Suspect | None = None, run_url: str | None = None) -> str:
    title = verdict.category.value.replace("_", " ").title()
    lines = [
        MARKER,
        f"### {ICON[verdict.category]} CI triage: **{title}** ({verdict.confidence:.0%} confidence)",
        "",
        verdict.summary,
        "",
        f"**Suggested action:** {ACTION[verdict.category]}",
    ]
    if verdict.needs_human:
        lines += ["", "> ⚠️ Low confidence. A human should take a look."]
    if suspect:
        c = suspect.commit
        lines += ["", f"**Suspect commit:** `{c.sha[:8]}` {c.message} ({c.author})"]
        lines += [f"- {r}" for r in suspect.reasons[:3]]
    if verdict.evidence:
        lines += ["", "<details><summary>Evidence</summary>", "", "```"]
        lines += verdict.evidence
        lines += ["```", "</details>"]
    footer = f"source: {verdict.source}"
    if run_url:
        footer += f" · [workflow run]({run_url})"
    lines += ["", f"<sub>{footer}</sub>"]
    return "\n".join(lines)
