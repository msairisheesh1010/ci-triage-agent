"""Shared data types used across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Category(str, Enum):
    """The four buckets every CI failure is sorted into."""

    CODE_BUG = "code_bug"        # a real regression: assertion failed, compile error, exception in app code
    FLAKY_TEST = "flaky_test"    # passes on retry / timing-dependent / known-flaky test
    INFRA = "infra"              # runner died, OOM, disk full, network to registry down, timeout of the job
    DEPENDENCY = "dependency"    # package resolution failed, version conflict, missing module after upgrade

    @classmethod
    def parse(cls, value: str) -> Category:
        return cls(value.strip().lower())


@dataclass
class ErrorSignal:
    """One interesting line (or block) pulled out of a raw log."""

    kind: str            # e.g. "assertion", "timeout", "oom", "resolve_error"
    line_no: int
    text: str
    files: list[str] = field(default_factory=list)   # source files mentioned in the stack trace
    test_name: str | None = None


@dataclass
class ParsedLog:
    signals: list[ErrorSignal]
    failed_tests: list[str]
    excerpt: str          # compact, size-bounded slice of the log for the LLM
    total_lines: int


@dataclass
class Verdict:
    category: Category
    confidence: float                 # 0.0 - 1.0
    summary: str
    evidence: list[str] = field(default_factory=list)
    suspect_commit: str | None = None
    needs_human: bool = False
    source: str = "rules"            # "rules" or "llm"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["category"] = self.category.value
        return d
