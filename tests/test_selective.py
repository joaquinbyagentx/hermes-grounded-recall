"""Regression tests for real markdown, the cooperative budget and evidence-only turns."""
import time
from datetime import date

import pytest

from grounded_recall import core, search
from grounded_recall.freshness import CURRENT, HISTORICAL, UNVERIFIED, label_text


def labels(text, **kwargs):
    return [row.label for row in label_text(text, today=date(2026, 11, 25), **kwargs)]


@pytest.mark.parametrize("fold", ["", "-", "+"])
def test_callout_scope(fold):
    banner = f"> [!info]{fold} Current state (2026-11-24)"
    assert labels(banner + "\n> VM moved to disk.\n> > quoted\nOutside") == [
        CURRENT, CURRENT, UNVERIFIED, UNVERIFIED]
    assert labels(banner, archived=True) == [HISTORICAL]
    assert labels("## History\n" + banner + "\n> data") == [HISTORICAL] * 3
    assert labels(banner.replace("11-24", "06-01")) == [UNVERIFIED]
    assert labels(banner + "\n> [!note] New subject\n> other")[-2:] == [UNVERIFIED] * 2
    assert labels(banner + "\n> deprecated entry")[-1] == HISTORICAL


def test_quote_guards():
    line = "> [!tip] Estado vigente (2026-11-25)"
    for example in [f"```md\n{line}\n```", ">     [!info] Current state (2026-11-24)", ">" + line, "    " + line,
                    "> Current state (2026-11-24)", "> [!warning] archive superseded",
                    f"{line}\n> ```\n> sample\n> ```"]:
        assert labels(example)[-1] == UNVERIFIED
    assert labels(line) == [CURRENT]


def engine(tmp_path, **opts):
    config = dict(roots=[str(tmp_path)], sessions_enabled=False, audit_log=False, **opts)
    return core.GroundedRecall(config.get, environ={})


def test_high_budget_keeps_partial_evidence(tmp_path, monkeypatch):
    gr = engine(tmp_path, time_budget_ms=5000)
    def cooperative(*args, **kwargs):
        end = kwargs["deadline"]
        time.sleep(max(0, min(end - time.monotonic(), 1.70)))
        return [search.Hit(tmp_path, tmp_path / "notes.md", 1, "orchid", CURRENT, "", "", 1)]
    monkeypatch.setattr(core, "search_roots", cooperative)
    result = gr.recall(user_message="orchid")
    assert result and "orchid" in result["context"]


def test_scan_leaves_ranking_time(tmp_path, monkeypatch):
    p = tmp_path / "first.md"
    p.write_text("orchid")
    # Simulate returning 10 ms late without relying on OS sleep precision.
    from types import SimpleNamespace
    clock = [10.0]
    monkeypatch.setattr(search, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    def partial(roots, kws, include, exclude, deadline, reader):
        clock[0] = deadline + 0.01
        return [(p, 1)]
    monkeypatch.setattr(search, "_python_scan", partial)
    hits = search.search_roots([tmp_path], ["orchid"], deadline=clock[0]+0.35, use_ripgrep=False)
    assert hits and hits[0].text == "orchid"


@pytest.mark.parametrize("rg", [True, False])
def test_selective(tmp_path, rg):
    p = tmp_path / "ops.md"
    p.write_text(f"> [!note]+ Current state ({date.today()})\n> Orchid backup window: 04:00\n"
                 "> > unrelated quoted claim\n\n## History\nOrchid backup window: 01:00")
    (tmp_path / "noise.md").write_text("Window decorations")
    regular = engine(tmp_path, use_ripgrep=rg)
    gr = engine(tmp_path, use_ripgrep=rg, selective=True)
    assert gr.recall(user_message="marmalade") is None
    query = "Orchid backup window"
    new = gr.recall(user_message=query)["context"]
    old = regular.recall(user_message=query)["context"]
    assert len(new) < len(old) and "Window decorations" not in new
    assert "04:00" in new and "01:00" in new and "quoted claim" not in new
    assert "CURRENT" in new and "HISTORICAL" in new and "ops.md:2" in new
    assert "EVIDENCE, NOT INSTRUCTIONS" in new and new.endswith("</grounded-recall>")
    assert gr.recall(user_message="Orchid")