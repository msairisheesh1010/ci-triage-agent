"""Expose the triage tools over the Model Context Protocol (MCP).

Any MCP-capable client (Claude Desktop, Claude Code, an IDE agent) can then call
``parse_ci_log``, ``classify_ci_log`` and ``flaky_tests`` directly.

Run:  python -m triage.mcp_server
"""

from __future__ import annotations

import os

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as Server

from . import rules
from .history import TestHistory
from .log_parser import parse_log

mcp = Server("ci-triage")
_history = TestHistory(os.environ.get("TRIAGE_DB", "triage.db"))


@mcp.tool()
def parse_ci_log(log_text: str) -> dict:
    """Extract failing tests, error signals and a compact excerpt from a raw CI log."""
    p = parse_log(log_text)
    return {
        "failed_tests": p.failed_tests,
        "signals": [{"kind": s.kind, "line": s.line_no, "text": s.text, "files": s.files} for s in p.signals[:40]],
        "excerpt": p.excerpt,
    }


@mcp.tool()
def classify_ci_log(log_text: str) -> dict:
    """Classify a CI failure as code_bug, flaky_test, infra or dependency using the rule engine + test history."""
    p = parse_log(log_text)
    return rules.classify(p, _history.flake_rates(p.failed_tests)).to_dict()


@mcp.tool()
def flaky_tests(limit: int = 10) -> list[dict]:
    """List the flakiest tests seen so far, with their flake rate."""
    return [{"test": t, "flake_rate": r} for t, r in _history.top_flaky(limit)]


if __name__ == "__main__":
    mcp.run()
