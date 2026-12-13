"""Thin GitHub REST client: download a failed run's logs and post or update the triage comment."""

from __future__ import annotations

import io
import os
import zipfile

import requests

from .report import MARKER

API = "https://api.github.com"


class GitHubClient:
    def __init__(self, repo: str, token: str | None = None):
        self.repo = repo  # "owner/name"
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token or os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })

    def run_logs(self, run_id: int) -> str:
        """Download the zipped logs for a workflow run and join the failed steps into one string."""
        r = self.s.get(f"{API}/repos/{self.repo}/actions/runs/{run_id}/logs", timeout=60)
        r.raise_for_status()
        parts = []
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".txt"):
                    parts.append(f"##[group]{name}\n" + z.read(name).decode("utf-8", "replace"))
        return "\n".join(parts)

    def run_info(self, run_id: int) -> dict:
        r = self.s.get(f"{API}/repos/{self.repo}/actions/runs/{run_id}", timeout=30)
        r.raise_for_status()
        return r.json()

    def upsert_pr_comment(self, pr_number: int, body: str) -> str:
        """Edit our previous comment if there is one, otherwise create a new one. Returns the comment URL."""
        url = f"{API}/repos/{self.repo}/issues/{pr_number}/comments"
        existing = self.s.get(url, params={"per_page": 100}, timeout=30).json()
        mine = next((c for c in existing if MARKER in c.get("body", "")), None)
        if mine:
            r = self.s.patch(f"{API}/repos/{self.repo}/issues/comments/{mine['id']}", json={"body": body}, timeout=30)
        else:
            r = self.s.post(url, json={"body": body}, timeout=30)
        r.raise_for_status()
        return r.json()["html_url"]
