"""Raw profile evidence is for local inspection, not chat replies."""
from types import SimpleNamespace

import pytest

from grounded_recall.core import GroundedRecall


@pytest.mark.parametrize("kind", ["group", "channel", "thread", "dm"])
def test_remote_preview_declines_before_lookup(plugin_module, fake_ctx, monkeypatch, kind):
    dispatch = pytest.importorskip("hermes_cli.plugin_command_dispatch")
    ctx = fake_ctx()
    plugin_module.register(ctx)
    touched = []
    engine = ctx.hooks["pre_llm_call"][0].__self__
    monkeypatch.setattr(engine, "preview", lambda *a, **kw: touched.append(True) or "PRIVATE")
    text = dispatch.invoke_plugin_command(
        ctx.commands["recall-preview"]["handler"], "router backup",
        source=SimpleNamespace(chat_type=kind), platform="telegram", session_id="live",
    )
    assert not touched and "PRIVATE" not in text and "local" in text


def test_preview_does_not_echo_exception_details(monkeypatch):
    engine = GroundedRecall(environ={})

    def broken():
        raise ValueError("INTERNAL_MARKER")

    monkeypatch.setattr(engine, "settings", broken)
    result = engine.preview("router backup")
    assert "failed" in result and "INTERNAL_MARKER" not in result


def test_preview_does_not_count_current_chat(plugin_module, fake_ctx, isolated_home):
    import sqlite3
    import time
    from contextlib import closing

    with closing(sqlite3.connect(isolated_home / "state.db")) as db:
        db.execute("CREATE TABLE messages(session_id TEXT, role TEXT, content TEXT, timestamp REAL)")
        db.execute("INSERT INTO messages VALUES ('live', 'user', 'router backup TOPIC', ?)", (time.time(),))
        db.commit()
    ctx = fake_ctx()
    plugin_module.register(ctx)
    preview = ctx.commands["recall-preview"]["handler"]
    assert "TOPIC" not in preview("router backup", session_id="other")
    assert "TOPIC" in preview("router backup", session_id="other", platform="cli")
    assert "TOPIC" not in preview("router backup", session_id="live", platform="tui")
