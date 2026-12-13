"""Turn a raw, noisy CI log into a short list of error signals.

CI logs are often tens of thousands of lines. Sending all of that to an LLM is slow,
expensive and dilutes the signal, so this module finds the lines that matter
(errors, stack frames, test names) and builds a size-bounded excerpt around them.
"""

from __future__ import annotations

import re

from .models import ErrorSignal, ParsedLog

# GitHub Actions prefixes every line with an ISO timestamp; strip it so patterns stay simple.
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z\s?")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")

# (kind, regex). Order does not matter; every match becomes a signal.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("assertion", re.compile(r"AssertionError|assert .+ ==|expected:? .+ but (was|got)|Expected .+ to (equal|be)", re.IGNORECASE)),
    ("exception", re.compile(r"\b(NullPointerException|TypeError|KeyError|IndexError|ValueError|AttributeError|"
                             r"IllegalStateException|IllegalArgumentException|ReferenceError|panic:)\b")),
    ("compile_error", re.compile(r"error: cannot find symbol|error TS\d+|SyntaxError|compilation failed|"
                                 r"error\[E\d+\]|undefined reference to", re.IGNORECASE)),
    ("timeout", re.compile(r"timed? ?out|TimeoutError|deadline exceeded|exceeded the maximum execution time", re.IGNORECASE)),
    ("race", re.compile(r"ConcurrentModificationException|race condition|data race|connection reset by peer|"
                        r"address already in use|port \d+ (is )?(already )?in use", re.IGNORECASE)),
    ("oom", re.compile(r"OutOfMemoryError|out of memory|Killed\s*$|exit code 137|ENOMEM|JavaScript heap out of memory", re.IGNORECASE)),
    ("disk", re.compile(r"No space left on device|ENOSPC|disk quota exceeded", re.IGNORECASE)),
    ("network", re.compile(r"Could not resolve host|ECONNREFUSED|ETIMEDOUT|Temporary failure in name resolution|"
                           r"503 Service Unavailable|502 Bad Gateway|TLS handshake timeout|rate limit exceeded", re.IGNORECASE)),
    ("runner", re.compile(r"The runner has received a shutdown signal|lost communication with the server|"
                          r"The operation was canceled|runner .* (offline|lost)", re.IGNORECASE)),
    ("resolve_error", re.compile(r"Could not resolve dependencies|ResolutionImpossible|ERESOLVE|"
                                 r"No matching distribution found|version solving failed|"
                                 r"Could not find artifact|conflicting dependencies", re.IGNORECASE)),
    ("missing_module", re.compile(r"ModuleNotFoundError|Cannot find module|ImportError|NoClassDefFoundError|"
                                  r"ClassNotFoundException", re.IGNORECASE)),
    ("deprecation_break", re.compile(r"has no attribute .+ \(removed in|was removed in version|is deprecated and was removed", re.IGNORECASE)),
    ("flaky_marker", re.compile(r"\bflaky\b|RERUN|passed on retry|Retrying \(\d+/\d+\)|rerun \d+", re.IGNORECASE)),
]

# Test-name patterns for pytest, JUnit/Gradle, Jest and Go.
_TEST_NAME = [
    re.compile(r"^FAILED\s+(\S+::\S+)"),                         # pytest summary line
    re.compile(r"^(\S+) > (\S+) FAILED"),                        # Gradle
    re.compile(r"^\s*●\s+(.+?)\s+›\s+(.+)$"),                   # Jest
    re.compile(r"^--- FAIL: (\S+)"),                             # Go
]

# Stack-frame file references: python, java, js/ts, go.
_FILE_REF = re.compile(
    r'File "([^"]+\.py)"'
    r"|\(([\w/]+\.(?:java|kt))(?::\d+)?\)"
    r"|at .*?\(?((?:src|lib|app)/[\w/.-]+\.(?:js|ts|tsx))"
    r"|((?:[\w-]+/)+[\w-]+\.go):\d+"
    r"|^((?:src|tests?|app|lib)/[\w/.-]+\.\w+):\d+"
)


def _clean(line: str) -> str:
    return _ANSI.sub("", _TIMESTAMP.sub("", line)).rstrip("\n")


def _extract_test(line: str) -> str | None:
    for pat in _TEST_NAME:
        m = pat.search(line)
        if m:
            return " > ".join(g for g in m.groups() if g)
    return None


def _extract_files(line: str) -> list[str]:
    out = []
    for m in _FILE_REF.finditer(line):
        path = next((g for g in m.groups() if g), None)
        if path and "site-packages" not in path and "node_modules" not in path:
            out.append(path)
    return out


def parse_log(raw: str, context: int = 3, max_excerpt_chars: int = 6000) -> ParsedLog:
    """Parse a raw CI log.

    Args:
        raw: full log text.
        context: lines of context kept around each signal in the excerpt.
        max_excerpt_chars: hard cap so the excerpt always fits an LLM prompt.
    """
    lines = [_clean(l) for l in raw.splitlines()]
    signals: list[ErrorSignal] = []
    failed_tests: list[str] = []
    keep: set[int] = set()

    for i, line in enumerate(lines):
        test = _extract_test(line)
        if test and test not in failed_tests:
            failed_tests.append(test)
            keep.add(i)
        for kind, pat in PATTERNS:
            if pat.search(line):
                signals.append(ErrorSignal(kind=kind, line_no=i + 1, text=line.strip()[:300], test_name=test))
                keep.update(range(max(0, i - context), min(len(lines), i + context + 1)))

    # Attach stack-frame file paths to the nearest preceding signal.
    for i, line in enumerate(lines):
        files = _extract_files(line)
        if not files:
            continue
        prior = [s for s in signals if s.line_no - 1 <= i + 15]
        target = min(prior, key=lambda s: abs(s.line_no - 1 - i)) if prior else None
        if target:
            for f in files:
                if f not in target.files:
                    target.files.append(f)
        keep.add(i)

    excerpt = _build_excerpt(lines, sorted(keep), max_excerpt_chars)
    return ParsedLog(signals=signals, failed_tests=failed_tests, excerpt=excerpt, total_lines=len(lines))


def _build_excerpt(lines: list[str], idx: list[int], max_chars: int) -> str:
    parts: list[str] = []
    prev = -2
    size = 0
    for i in idx:
        chunk = ("..." + "\n" if i != prev + 1 and parts else "") + f"{i + 1:>6}| {lines[i]}"
        if size + len(chunk) > max_chars:
            parts.append(f"... [excerpt truncated at {max_chars} chars]")
            break
        parts.append(chunk)
        size += len(chunk) + 1
        prev = i
    return "\n".join(parts)
