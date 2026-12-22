"""Compare prompt evidence using an isolated Hermes MemoryStore and an identical folder.
All facts are synthetic. Run in a new subprocess with Hermes on PYTHONPATH.
Do not install in a running agent; this process intentionally changes its own HERMES_HOME.
"""
import json
import os
from pathlib import Path
import sys
from datetime import date
from tempfile import TemporaryDirectory


def compare(folder):
    os.environ["HERMES_HOME"] = str(folder)
    from tools.memory_tool_store import MemoryStore
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from grounded_recall.core import GroundedRecall
    db = MemoryStore._path_for("memory")
    assert folder in db.resolve().parents and not db.exists(), "not an isolated profile"
    db.parent.mkdir(exist_ok=True, parents=True)
    root = folder / "Notes"
    root.mkdir()
    items = ["Orchid", "Lotus", "Jasmine", "Clover", "Violet", "Lilac", "Dahlia", "Olive"]
    def seed(offset):
        pages = []
        for n, name in enumerate(items):
            text = (f"> [!info] Current state ({date.today()})\n"
                    f"> {name} backup window: {offset+n:02d}:00 UTC.\n\n"
                    f"## History\n{name} backup window: {n:02d}:00 UTC.")
            (root / f"{name}.md").write_text(text, encoding="utf-8")
            pages.append(text)
        raw = "\n§\n".join(pages)
        assert len(raw) < 2200
        db.write_text(raw, encoding="utf-8")
    seed(8)
    store = MemoryStore()
    store.load_from_disk()
    settings = dict(roots=[str(root)], selective=True, sessions_enabled=False,
                    rule_enabled=False, use_ripgrep=False, audit_log=False)
    engine = GroundedRecall(settings.get, environ={})
    for stage, offset in [("loaded",8), ("edited_on_disk",16), ("reloaded",16)]:
        if stage == "edited_on_disk":
            seed(offset)
        if stage == "reloaded":
            store.load_from_disk()
        static = store.format_for_system_prompt("memory")
        assert static and "Orchid backup window" in static
        result = []
        for n, name in enumerate(items):
            query = name + " backup window"
            evidence = (engine.recall(user_message=query) or {}).get("context", "")
            fact = f"{query}: {offset+n:02d}:00 UTC."
            result.append((fact in static, fact in evidence,
                           any(fact in line and "[CURRENT" in line for line in evidence.splitlines()),
                           len(static), len(evidence)))
        print(json.dumps(dict(stage=stage, queries=len(items), native_hits=sum(r[0] for r in result),
                              recall_hits=sum(r[1] for r in result), labelled_hits=sum(r[2] for r in result),
                              native_chars=sum(r[3] for r in result), evidence_chars=sum(r[4] for r in result))))


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        compare(Path(temp).resolve())
