"""Test-run history stored in SQLite.

A test is "flaky" when it both failed and passed on the *same commit*. Tracking that
over time turns a vague feeling ("this test is flaky") into a number the classifier
and the agent can use.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS test_runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    test_name  TEXT    NOT NULL,
    commit_sha TEXT    NOT NULL,
    passed     INTEGER NOT NULL,          -- 1 = passed, 0 = failed
    run_id     TEXT,
    created_at TEXT    DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_runs_test ON test_runs(test_name);

CREATE TABLE IF NOT EXISTS verdicts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT,
    category    TEXT NOT NULL,
    confidence  REAL NOT NULL,
    source      TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class TestHistory:
    __test__ = False  # stop pytest from collecting this class

    def __init__(self, path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def record(self, test_name: str, commit_sha: str, passed: bool, run_id: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO test_runs (test_name, commit_sha, passed, run_id) VALUES (?, ?, ?, ?)",
            (test_name, commit_sha, int(passed), run_id),
        )
        self.conn.commit()

    def record_verdict(self, run_id: str | None, category: str, confidence: float, source: str) -> None:
        self.conn.execute(
            "INSERT INTO verdicts (run_id, category, confidence, source) VALUES (?, ?, ?, ?)",
            (run_id, category, confidence, source),
        )
        self.conn.commit()

    def flake_rate(self, test_name: str) -> float:
        """Share of commits where this test both passed and failed."""
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS commits,
                   SUM(CASE WHEN mixed THEN 1 ELSE 0 END) AS flaky
            FROM (SELECT commit_sha, MIN(passed) = 0 AND MAX(passed) = 1 AS mixed
                  FROM test_runs WHERE test_name = ? GROUP BY commit_sha)
            """,
            (test_name,),
        ).fetchone()
        commits, flaky = row[0], row[1] or 0
        return round(flaky / commits, 3) if commits else 0.0

    def flake_rates(self, test_names: list[str]) -> dict[str, float]:
        return {t: self.flake_rate(t) for t in test_names}

    def top_flaky(self, limit: int = 10) -> list[tuple[str, float]]:
        names = [r[0] for r in self.conn.execute("SELECT DISTINCT test_name FROM test_runs")]
        rates = sorted(((n, self.flake_rate(n)) for n in names), key=lambda x: x[1], reverse=True)
        return [r for r in rates if r[1] > 0][:limit]
