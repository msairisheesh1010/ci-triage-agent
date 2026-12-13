"""Find the commit most likely to have caused a failure.

Given the last green commit and the first red commit, look at every commit in
between and score it by how much its changed files overlap with the files that
appear in the failure's stack trace and failing test names.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import PurePosixPath


@dataclass
class CommitInfo:
    sha: str
    author: str
    message: str
    files: list[str]


@dataclass
class Suspect:
    commit: CommitInfo
    score: float
    reasons: list[str]


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout


def commits_between(repo: str, good: str, bad: str) -> list[CommitInfo]:
    """Commits reachable from ``bad`` but not from ``good`` (newest first)."""
    out = _git(repo, "log", "--format=%x1e%H%x1f%an%x1f%s", "--name-only", f"{good}..{bad}")
    commits = []
    for block in out.split("\x1e"):
        block = block.strip()
        if not block:
            continue
        header, *files = block.splitlines()
        sha, author, msg = header.split("\x1f")
        commits.append(CommitInfo(sha, author, msg, [f for f in files if f.strip()]))
    return commits


def _stem(path: str) -> str:
    return PurePosixPath(path).stem.lower().removeprefix("test_").removesuffix("test").removesuffix("_")


def rank(commits: list[CommitInfo], trace_files: list[str], failed_tests: list[str]) -> list[Suspect]:
    """Score commits. Exact path match > same module name > touches the failing test."""
    trace_paths = {f.lstrip("./") for f in trace_files}
    trace_stems = {_stem(f) for f in trace_files}
    test_stems = {_stem(t.split("::")[0].split(" > ")[0]) for t in failed_tests}

    results = []
    for c in commits:
        score, reasons = 0.0, []
        for f in c.files:
            if any(f.endswith(p) or p.endswith(f) for p in trace_paths):
                score += 3.0
                reasons.append(f"changed {f}, which is in the stack trace")
            elif _stem(f) in trace_stems:
                score += 1.5
                reasons.append(f"changed {f}, same module as a stack frame")
            elif _stem(f) in test_stems:
                score += 1.0
                reasons.append(f"changed {f}, related to a failing test")
        if any(k in c.message.lower() for k in ("bump", "upgrade", "update dependency", "deps")):
            score += 0.5
            reasons.append("dependency change")
        results.append(Suspect(c, score, reasons))
    return sorted(results, key=lambda s: s.score, reverse=True)


def find_suspect(repo: str, good: str, bad: str, trace_files: list[str], failed_tests: list[str]) -> Suspect | None:
    ranked = rank(commits_between(repo, good, bad), trace_files, failed_tests)
    return ranked[0] if ranked and ranked[0].score > 0 else None
