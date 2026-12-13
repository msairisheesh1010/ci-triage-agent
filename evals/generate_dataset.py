"""Generate the labelled evaluation set.

The logs are synthetic but modelled on real GitHub Actions output from pytest,
Gradle/JUnit, Jest and Go projects: setup noise, interleaved timestamps, retries and
misleading lines (e.g. a timeout that is really a deadlock bug, or a network error
during `pip install` that is really a missing package version). Each case carries
its ground-truth label and, where relevant, test history.

Hard cases are deliberate, so the rule baseline is *not* expected to get 100%.
Add your own real logs to evals/dataset/ with a line in labels.jsonl to extend it.

    python -m evals.generate_dataset
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "dataset"
rng = random.Random(42)

SETUP = [
    "##[group]Run actions/checkout@v4",
    "Syncing repository: acme/payments-service",
    "##[endgroup]",
    "##[group]Run actions/setup-python@v5",
    "Successfully set up CPython (3.12.4)",
    "##[endgroup]",
    "Collecting requests==2.32.3",
    "  Downloading requests-2.32.3-py3-none-any.whl (64 kB)",
    "Installing collected packages: urllib3, idna, charset-normalizer, certifi, requests",
    "Successfully installed requests-2.32.3",
    "> Task :compileJava UP-TO-DATE",
    "> Task :processResources NO-SOURCE",
    "npm WARN deprecated inflight@1.0.6: This module is not supported",
    "added 812 packages in 14s",
]
PASSING = [
    "tests/test_utils.py::test_slugify PASSED",
    "tests/test_utils.py::test_money_round PASSED",
    "com.acme.LedgerTest > postsDoubleEntry() PASSED",
    "✓ renders checkout button (41 ms)",
    "=== RUN   TestParseConfig\n--- PASS: TestParseConfig (0.00s)",
]


def ts(i: int) -> str:
    return f"2026-12-0{rng.randint(1, 9)}T1{rng.randint(0, 9)}:{rng.randint(10, 59)}:{rng.randint(10, 59)}.{i:07d}Z "


def wrap(body: list[str]) -> str:
    noise = rng.sample(SETUP, k=rng.randint(5, len(SETUP)))
    passing = rng.sample(PASSING, k=rng.randint(2, len(PASSING)))
    lines = noise + passing + body + ["##[error]Process completed with exit code 1."]
    return "\n".join(ts(i) + l for i, l in enumerate(lines))


# ---- case builders -------------------------------------------------------------
def code_bug_python():
    fn = rng.choice(["apply_discount", "settle_invoice", "compute_tax", "split_payment"])
    exp, got = rng.randint(90, 120), rng.randint(10, 89)
    return wrap([
        f"tests/test_billing.py::test_{fn} FAILED",
        "=================================== FAILURES ===================================",
        f"___________________________ test_{fn} ___________________________",
        f'  File "src/billing/{fn}.py", line {rng.randint(10, 90)}, in {fn}',
        f"    return round(total * rate, 2)",
        f"E       AssertionError: assert {got} == {exp}",
        f"FAILED tests/test_billing.py::test_{fn} - AssertionError: assert {got} == {exp}",
        "========================= 1 failed, 213 passed in 41.20s =========================",
    ]), "code_bug", {}


def code_bug_java():
    cls = rng.choice(["Ledger", "Refund", "Payout"])
    return wrap([
        f"com.acme.{cls}ServiceTest > handlesEmptyCart() FAILED",
        "    java.lang.NullPointerException: Cannot invoke \"java.util.List.size()\" because \"items\" is null",
        f"        at com.acme.{cls}Service.total({cls}Service.java:{rng.randint(20, 200)})",
        f"        at com.acme.{cls}ServiceTest.handlesEmptyCart({cls}ServiceTest.java:44)",
        "212 tests completed, 1 failed",
        "> Task :test FAILED",
    ]), "code_bug", {}


def code_bug_compile():
    return wrap([
        "> Task :compileJava FAILED",
        f"src/main/java/com/acme/Invoice.java:{rng.randint(10, 99)}: error: cannot find symbol",
        "        return lineItems.stream().mapToLong(LineItem::cents).summ();",
        "                                                            ^",
        "  symbol:   method summ()",
        "1 error",
    ]), "code_bug", {}


def code_bug_ts():
    return wrap([
        "src/cart/total.ts(14,7): error TS2322: Type 'string' is not assignable to type 'number'.",
        "Found 1 error in src/cart/total.ts:14",
    ]), "code_bug", {}


def code_bug_disguised_timeout():
    # Looks like a timeout, but it's a real deadlock introduced in app code; no flake history.
    return wrap([
        "tests/test_queue.py::test_consumer_drains FAILED",
        '  File "src/queue/consumer.py", line 77, in drain',
        "    with self._lock:",
        "E       TimeoutError: test exceeded 30s",
        "E       AssertionError: queue not drained: 12 items left",
        "FAILED tests/test_queue.py::test_consumer_drains - TimeoutError",
    ]), "code_bug", {"tests/test_queue.py::test_consumer_drains": [("c1", True), ("c2", True), ("c3", True)]}


def flaky_marker():
    t = rng.choice(["test_webhook_delivery", "test_cache_ttl", "test_parallel_upload"])
    return wrap([
        f"tests/test_integration.py::{t} RERUN",
        f"tests/test_integration.py::{t} RERUN",
        f"tests/test_integration.py::{t} FAILED",
        "E       AssertionError: expected 3 events but got 2",
        f"FAILED tests/test_integration.py::{t} - AssertionError (3 reruns)",
    ]), "flaky_test", {}


def flaky_port():
    return wrap([
        "--- FAIL: TestServerStarts (0.31s)",
        "    server_test.go:22: listen tcp 127.0.0.1:8080: bind: address already in use",
        "FAIL\tgithub.com/acme/api/server\t0.412s",
    ]), "flaky_test", {}


def flaky_history_only():
    # Plain assertion: only the history reveals it's flaky.
    t = "tests/test_search.py::test_ranking_is_stable"
    hist = {t: [("a1", True), ("a1", False), ("b2", True), ("b2", False), ("c3", True), ("d4", True)]}
    return wrap([
        f"{t} FAILED",
        '  File "tests/test_search.py", line 51, in test_ranking_is_stable',
        "E       AssertionError: assert ['b', 'a', 'c'] == ['a', 'b', 'c']",
        f"FAILED {t} - AssertionError",
    ]), "flaky_test", hist


def flaky_jest_timeout():
    return wrap([
        "  ● Checkout flow › submits order",
        "    thrown: \"Exceeded timeout of 5000 ms for a test.",
        "    Add a timeout value to this test to increase the timeout, if this is a long-running test.\"",
        "Tests:       1 failed, 87 passed, 88 total",
    ]), "flaky_test", {}


def flaky_race():
    return wrap([
        "com.acme.EventBusTest > deliversInOrder() FAILED",
        "    java.util.ConcurrentModificationException",
        "        at java.base/java.util.ArrayList$Itr.next(ArrayList.java:1052)",
        "        at com.acme.EventBusTest.deliversInOrder(EventBusTest.java:61)",
    ]), "flaky_test", {}


def infra_oom():
    return wrap([
        "> Task :test",
        "Starting 4 test workers",
        rng.choice(["Killed", "Error: Process completed with exit code 137.",
                    "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory"]),
    ]), "infra", {}


def infra_disk():
    return wrap([
        "Step 7/12 : RUN npm ci",
        "npm ERR! code ENOSPC",
        "npm ERR! nospc ENOSPC: no space left on device, write",
    ]), "infra", {}


def infra_runner():
    return wrap([
        "##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped, or a manually started runner is canceled.",
        "##[error]The operation was canceled.",
    ]), "infra", {}


def infra_network():
    return wrap([
        "Run docker pull ghcr.io/acme/base:3.4",
        "Error response from daemon: Get \"https://ghcr.io/v2/\": net/http: TLS handshake timeout",
        "##[warning]Retrying (1/3)",
        "Error response from daemon: received unexpected HTTP status: 503 Service Unavailable",
    ]), "infra", {}


def infra_job_timeout():
    return wrap([
        "##[error]The job running on runner GitHub Actions 14 has exceeded the maximum execution time of 360 minutes.",
        "##[error]The operation was canceled.",
    ]), "infra", {}


def dep_resolve():
    return wrap([
        rng.choice([
            "ERROR: Could not find a version that satisfies the requirement fastapi==0.200.0\nERROR: No matching distribution found for fastapi==0.200.0",
            "npm ERR! code ERESOLVE\nnpm ERR! ERESOLVE unable to resolve dependency tree\nnpm ERR! peer react@\"^19.0.0\" from react-dom@19.1.0",
            "Because app depends on pydantic >=3.0 which doesn't match any versions, version solving failed.",
            "[ERROR] Failed to execute goal on project ledger: Could not resolve dependencies for project com.acme:ledger:jar:1.4.0",
        ]),
    ]), "dependency", {}


def dep_missing_module():
    return wrap([
        "ImportError while importing test module '/home/runner/work/app/tests/test_api.py'.",
        "E   ModuleNotFoundError: No module named 'httpx'",
    ]), "dependency", {}


def dep_removed_api():
    return wrap([
        "tests/test_models.py::test_schema FAILED",
        "E       AttributeError: module 'numpy' has no attribute 'float' (removed in numpy 1.24)",
        "FAILED tests/test_models.py::test_schema",
    ]), "dependency", {}


def dep_network_during_install():
    # Network-looking error, but the cause is a yanked/nonexistent package version.
    return wrap([
        "Collecting internal-sdk==4.2.0",
        "  WARNING: Retrying (Retry(total=4)) after connection broken by 'ReadTimeoutError'",
        "ERROR: No matching distribution found for internal-sdk==4.2.0",
    ]), "dependency", {}


BUILDERS = [
    (code_bug_python, 6), (code_bug_java, 4), (code_bug_compile, 3), (code_bug_ts, 2), (code_bug_disguised_timeout, 2),
    (flaky_marker, 4), (flaky_port, 2), (flaky_history_only, 3), (flaky_jest_timeout, 3), (flaky_race, 2),
    (infra_oom, 4), (infra_disk, 2), (infra_runner, 2), (infra_network, 3), (infra_job_timeout, 2),
    (dep_resolve, 5), (dep_missing_module, 3), (dep_removed_api, 2), (dep_network_during_install, 2),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.log"):
        old.unlink()
    rows = []
    n = 0
    for builder, count in BUILDERS:
        for _ in range(count):
            n += 1
            log, label, history = builder()
            name = f"{n:03d}_{builder.__name__}.log"
            (OUT / name).write_text(log + "\n")
            rows.append({"file": name, "label": label,
                         "history": {t: [[c, p] for c, p in runs] for t, runs in history.items()}})
    (OUT / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"wrote {n} cases to {OUT}")


if __name__ == "__main__":
    main()
