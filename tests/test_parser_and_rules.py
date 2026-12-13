from triage import rules
from triage.history import TestHistory
from triage.log_parser import parse_log
from triage.models import Category

PYTEST_FAIL = """2026-12-01T10:00:00.0000001Z Collecting requests
2026-12-01T10:00:01.0000001Z tests/test_billing.py::test_tax FAILED
  File "src/billing/tax.py", line 12, in compute_tax
E       AssertionError: assert 3 == 4
FAILED tests/test_billing.py::test_tax - AssertionError: assert 3 == 4
"""


def test_parser_finds_test_signal_and_file():
    p = parse_log(PYTEST_FAIL)
    assert p.failed_tests == ["tests/test_billing.py::test_tax"]
    kinds = {s.kind for s in p.signals}
    assert "assertion" in kinds
    assert any("src/billing/tax.py" in s.files for s in p.signals)


def test_parser_strips_timestamps_and_ansi():
    p = parse_log("2026-12-01T10:00:00.1Z \x1b[31mOutOfMemoryError\x1b[0m")
    assert p.signals[0].text == "OutOfMemoryError"


def test_excerpt_is_bounded():
    big = "\n".join(f"line {i} AssertionError" for i in range(5000))
    p = parse_log(big, max_excerpt_chars=1000)
    assert len(p.excerpt) < 1200
    assert "truncated" in p.excerpt


def test_rules_code_bug():
    assert rules.classify(parse_log(PYTEST_FAIL)).category is Category.CODE_BUG


def test_rules_infra_oom():
    v = rules.classify(parse_log("Starting tests\nError: Process completed with exit code 137."))
    assert v.category is Category.INFRA


def test_rules_dependency():
    v = rules.classify(parse_log("npm ERR! code ERESOLVE\nnpm ERR! ERESOLVE unable to resolve dependency tree"))
    assert v.category is Category.DEPENDENCY


def test_history_turns_assertion_into_flaky():
    h = TestHistory()
    t = "tests/test_billing.py::test_tax"
    for commit, passed in [("a", True), ("a", False), ("b", True), ("b", False)]:
        h.record(t, commit, passed)
    p = parse_log(PYTEST_FAIL)
    assert rules.classify(p, h.flake_rates(p.failed_tests)).category is Category.FLAKY_TEST


def test_no_signals_needs_human():
    v = rules.classify(parse_log("everything looks fine\nexit 1"))
    assert v.needs_human


def test_flake_rate_math():
    h = TestHistory()
    for commit, passed in [("a", True), ("a", False), ("b", True), ("c", False)]:
        h.record("t", commit, passed)
    assert h.flake_rate("t") == round(1 / 3, 3)
    assert h.flake_rate("unknown") == 0.0
    assert h.top_flaky() == [("t", round(1 / 3, 3))]
