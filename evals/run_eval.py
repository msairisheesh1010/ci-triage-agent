"""Score the classifier against the labelled dataset.

    python -m evals.run_eval          # rule baseline (no API key needed)
    python -m evals.run_eval --llm    # LLM agent (needs ANTHROPIC_API_KEY)

Prints accuracy, per-class precision/recall, a confusion matrix, and how often the
system correctly said "I'm not sure" (needs_human) on the cases it got wrong.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from triage import rules
from triage.history import TestHistory
from triage.log_parser import parse_log
from triage.models import Category

DATA = Path(__file__).parent / "dataset"
CATS = [c.value for c in Category]


def load() -> list[dict]:
    if not (DATA / "labels.jsonl").exists():  # dataset is generated, not committed
        from evals.generate_dataset import main as generate
        generate()
    return [json.loads(l) for l in (DATA / "labels.jsonl").read_text().splitlines() if l.strip()]


def predict(case: dict, use_llm: bool, agent=None):
    raw = (DATA / case["file"]).read_text()
    history = TestHistory()
    for test, runs in case.get("history", {}).items():
        for commit, passed in runs:
            history.record(test, commit, passed)
    parsed = parse_log(raw)
    if use_llm:
        agent.history = history
        return agent.run(raw, parsed).verdict
    return rules.classify(parsed, history.flake_rates(parsed.failed_tests))


def main(use_llm: bool = False) -> int:
    cases = load()
    agent = None
    if use_llm:
        from triage.agent import AnthropicClient, TriageAgent
        agent = TriageAgent(AnthropicClient())

    confusion: Counter[tuple[str, str]] = Counter()
    wrong, flagged_wrong, flagged_right = [], 0, 0
    t0 = time.perf_counter()
    for case in cases:
        v = predict(case, use_llm, agent)
        pred, gold = v.category.value, case["label"]
        confusion[(gold, pred)] += 1
        if pred != gold:
            wrong.append((case["file"], gold, pred))
            flagged_wrong += v.needs_human
        else:
            flagged_right += v.needs_human
    elapsed = time.perf_counter() - t0

    correct = sum(n for (g, p), n in confusion.items() if g == p)
    print(f"\nmode: {'llm agent' if use_llm else 'rule baseline'}   cases: {len(cases)}   "
          f"time: {elapsed * 1000 / len(cases):.1f} ms/case")
    print(f"accuracy: {correct}/{len(cases)} = {correct / len(cases):.1%}\n")

    print(f"{'class':<12}{'precision':>10}{'recall':>9}{'support':>9}")
    for c in CATS:
        tp = confusion[(c, c)]
        pred_n = sum(n for (g, p), n in confusion.items() if p == c)
        gold_n = sum(n for (g, p), n in confusion.items() if g == c)
        prec = tp / pred_n if pred_n else 0.0
        rec = tp / gold_n if gold_n else 0.0
        print(f"{c:<12}{prec:>10.2f}{rec:>9.2f}{gold_n:>9}")

    print("\nconfusion (rows = truth, cols = predicted)")
    print(" " * 12 + "".join(f"{c[:10]:>11}" for c in CATS))
    for g in CATS:
        print(f"{g:<12}" + "".join(f"{confusion[(g, p)]:>11}" for p in CATS))

    if wrong:
        print(f"\nmisclassified ({len(wrong)}), flagged needs_human on {flagged_wrong} of them:")
        for f, g, p in wrong:
            print(f"  {f}: truth={g} predicted={p}")
    print(f"needs_human raised on correct answers: {flagged_right}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    raise SystemExit(main(ap.parse_args().llm))
