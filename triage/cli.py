"""Command-line entry point.

    triage analyze path/to/ci.log [--repo . --good SHA --bad SHA] [--llm] [--json]
    triage github --repo owner/name --run-id 123 --pr 45 [--llm]
    triage eval [--llm]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import rules
from .history import TestHistory
from .log_parser import parse_log
from .report import render
from .suspect import find_suspect


def _triage(raw: str, history: TestHistory, use_llm: bool, repo: str | None, good: str | None, bad: str | None):
    parsed = parse_log(raw)
    if use_llm:
        from .agent import AnthropicClient, TriageAgent
        result = TriageAgent(AnthropicClient(), history).run(raw, parsed)
        verdict = result.verdict
        if result.fallback_reason:
            print(f"[agent] fell back to rules: {result.fallback_reason}", file=sys.stderr)
    else:
        verdict = rules.classify(parsed, history.flake_rates(parsed.failed_tests))

    suspect = None
    if repo and good and bad and verdict.category.value in ("code_bug", "dependency"):
        trace_files = [f for s in parsed.signals for f in s.files]
        suspect = find_suspect(repo, good, bad, trace_files, parsed.failed_tests)
        if suspect:
            verdict.suspect_commit = suspect.commit.sha
    return verdict, suspect


def cmd_analyze(a: argparse.Namespace) -> int:
    raw = Path(a.log).read_text(encoding="utf-8", errors="replace")
    history = TestHistory(a.db)
    verdict, suspect = _triage(raw, history, a.llm, a.repo, a.good, a.bad)
    history.record_verdict(None, verdict.category.value, verdict.confidence, verdict.source)
    print(json.dumps(verdict.to_dict(), indent=2) if a.json else render(verdict, suspect))
    return 0


def cmd_github(a: argparse.Namespace) -> int:
    from .github import GitHubClient
    gh = GitHubClient(a.repo)
    raw = gh.run_logs(a.run_id)
    history = TestHistory(a.db)
    verdict, suspect = _triage(raw, history, a.llm, a.checkout, a.good, a.bad)
    history.record_verdict(str(a.run_id), verdict.category.value, verdict.confidence, verdict.source)
    run_url = gh.run_info(a.run_id).get("html_url")
    body = render(verdict, suspect, run_url)
    if a.pr:
        print("commented:", gh.upsert_pr_comment(a.pr, body))
    else:
        print(body)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(body)
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from evals.run_eval import main as run_eval
    return run_eval(use_llm=a.llm)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="triage", description="Triage failed CI runs.")
    p.add_argument("--db", default=os.environ.get("TRIAGE_DB", "triage.db"), help="SQLite history file")
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="triage a local log file")
    an.add_argument("log")
    an.add_argument("--repo"), an.add_argument("--good"), an.add_argument("--bad")
    an.add_argument("--llm", action="store_true", help="use the LLM agent (needs ANTHROPIC_API_KEY)")
    an.add_argument("--json", action="store_true")
    an.set_defaults(fn=cmd_analyze)

    gh = sub.add_parser("github", help="triage a GitHub Actions run and comment on the PR")
    gh.add_argument("--repo", required=True, help="owner/name")
    gh.add_argument("--run-id", type=int, required=True)
    gh.add_argument("--pr", type=int)
    gh.add_argument("--checkout", default=".", help="local clone used for suspect-commit search")
    gh.add_argument("--good"), gh.add_argument("--bad")
    gh.add_argument("--llm", action="store_true")
    gh.set_defaults(fn=cmd_github)

    ev = sub.add_parser("eval", help="score the classifier on the labelled dataset")
    ev.add_argument("--llm", action="store_true")
    ev.set_defaults(fn=cmd_eval)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
