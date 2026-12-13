import subprocess

import pytest

from triage.models import Category, Verdict
from triage.report import MARKER, render
from triage.suspect import find_suspect


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "dev@example.com")
    git(tmp_path, "config", "user.name", "Dev")

    def commit(path, msg):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(msg)
        git(tmp_path, "add", ".")
        git(tmp_path, "commit", "-qm", msg)
        return git(tmp_path, "rev-parse", "HEAD")

    good = commit("README.md", "init")
    commit("docs/guide.md", "docs: typo")
    culprit = commit("src/billing/tax.py", "change tax rounding")
    bad = commit("src/ui/button.ts", "tweak button color")
    return tmp_path, good, bad, culprit


def test_suspect_is_commit_touching_stack_trace_file(repo):
    path, good, bad, culprit = repo
    s = find_suspect(str(path), good, bad, ["src/billing/tax.py"], ["tests/test_tax.py::test_rate"])
    assert s.commit.sha == culprit
    assert "stack trace" in s.reasons[0]


def test_no_overlap_returns_none(repo):
    path, good, bad, _ = repo
    assert find_suspect(str(path), good, bad, ["src/other/thing.py"], []) is None


def test_report_contains_marker_and_warning():
    v = Verdict(Category.FLAKY_TEST, 0.4, "Flaky.", ["L3 RERUN"], needs_human=True)
    md = render(v, run_url="https://github.com/x/y/actions/runs/1")
    assert MARKER in md
    assert "Flaky Test" in md and "40%" in md
    assert "human should take a look" in md
