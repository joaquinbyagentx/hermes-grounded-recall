"""Measure actual evidence blocks, NOT model answers or provider billing.

Use PYTHONPATH=. (or point it at a separate release checkout), with PyYAML
and tiktoken installed. The first tokenizer load may download vocabulary data.
Only this repository's fictional Acme notes are used. No network model.
"""
import json
from pathlib import Path

import tiktoken
import yaml

from grounded_recall.core import GroundedRecall
from grounded_recall import freshness

DEMO = Path(__file__).resolve().parent


def measure(selective, tokenizer):
    vault = DEMO / "sample-vault"
    settings = dict(roots=[str(vault)], audit_log=False, sessions_enabled=False,
                    use_ripgrep=False, selective=selective)
    engine = GroundedRecall(settings.get, environ={})
    data = yaml.safe_load((DEMO / "questions.yaml").read_text(encoding="utf-8"))
    # Freeze only the calendar, not the retrieval code, at the fixture snapshot.
    original = freshness.date
    class Snapshot(original):
        @classmethod
        def today(cls):
            return cls.fromisoformat(str(data["snapshot_date"]))
    rows = []
    try:
        freshness.date = Snapshot
        for case in data["questions"]:
            message = case["question"]
            output = engine.recall(user_message=message)
            text = (output or {}).get("context", "")
            label = case["expected_evidence_label"]
            lines = [line for line in text.splitlines() if line.startswith("- [" + label)
                     and any("/" + p + ":" in line for p in case["proof_pages"])]
            # One factual anchor per query, restricted to the labelled proof page.
            # This is a retrieval diagnostic, not full answer grading.
            found = any(str(term).lower() in line.lower() for line in lines
                        for term in case["expected_facts"][0])
            rows.append(dict(case=case["id"], tokens=len(tokenizer.encode(text)), hit=found))
        misses = [engine.recall(user_message=x) for x in ("origami tulip", "sourdough recipe")]
        return dict(selective=engine.settings().selective if hasattr(engine.settings(), "selective") else False,
                    hits=sum(row["hit"] for row in rows), queries=len(rows),
                    evidence_tokens=sum(row["tokens"] for row in rows),
                    empty_turn_tokens=sum(len(tokenizer.encode((x or {}).get("context", ""))) for x in misses),
                    rows=rows)
    finally:
        freshness.date = original


if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("o200k_base")
    print(json.dumps([measure(flag, tokenizer) for flag in (False, True)], indent=2))
