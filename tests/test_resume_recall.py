"""Picking a long diagnostic back up in a new chat, with no search request.

Recall must surface the last finding of the matching past session, stay out of
other profiles, inject nothing when the only overlap is one incidental word,
and let the user preview exactly what a message would inject.
"""
import json
import sqlite3
import time

from grounded_recall.audit import audit_path
from grounded_recall.config import load_settings
from grounded_recall.core import GroundedRecall


def engine(settings=None):
    settings = settings or {}
    return GroundedRecall(get_config=lambda k, d=None: settings.get(k, d), environ={})


def _db(path, rows):
    c = sqlite3.connect(path)
    c.execute("create table messages (id integer primary key, session_id text, role text, content text, "
              "timestamp real)")
    c.executemany("insert into messages(session_id, role, content, timestamp) values (?,?,?,?)", rows)
    c.commit()
    c.close()


FINDING = "Verified: the nas01 backup stalls because the usb enclosure sleeps after 20 minutes"


def _diagnostic_case(home):
    now = time.time()
    h = 3600
    _db(home / "state.db", [
        ("diag", "user", "nas01 backup stalls at 40 percent every night", now - 30 * h),
        ("diag", "assistant", "Check whether nas01 backup logs show the disk going offline", now - 29 * h),
        ("diag", "user", "nas01 backup log pasted: device offline at 02:14", now - 28 * h),
        ("diag", "assistant", FINDING + "; disable enclosure sleep.", now - 27 * h),
        ("diag", "user", "ok, disabling sleep on the nas01 backup enclosure tonight", now - 26.9 * h),
        ("diag", "user", "nas01 backup enclosure firmware is 1.2, sleep option found", now - 26.8 * h),
        ("diag", "user", "nas01 backup enclosure sleep now set to never", now - 26.7 * h),
        ("chat", "user", "remind me to buy a new backup drive", now - 5 * h),
    ])


def test_restarted_diagnostic_surfaces_last_finding(isolated_home):
    _diagnostic_case(isolated_home)
    out = engine().recall(session_id="new", user_message="nas01 backup stalled again last night")
    ctx = out["context"]
    assert "usb enclosure sleeps after 20 minutes" in ctx
    assert ctx.count("session diag") == 1          # one line per past session, its newest finding
    assert "buy a new backup drive" not in ctx      # one incidental shared word is not a match


def test_weak_single_word_overlap_injects_nothing(isolated_home):
    now = time.time()
    _db(isolated_home / "state.db", [
        ("s1", "user", "the printer in the office needs toner", now - 3600),
        ("s1", "assistant", "Order toner cartridge 26A for the printer", now - 3500),
    ])
    assert engine().recall(session_id="new", user_message="draw a printer icon for the website header") is None


def test_other_profile_sessions_never_surface(isolated_home, tmp_path, monkeypatch):
    other = tmp_path / "profiles" / "work"
    other.mkdir(parents=True)
    _diagnostic_case(other)
    mine = isolated_home
    _db(mine / "state.db", [("x", "user", "unrelated grocery list", time.time() - 60)])
    monkeypatch.setenv("HERMES_HOME", str(mine))
    assert engine().recall(session_id="new", user_message="nas01 backup stalled again last night") is None


def test_session_min_terms_setting():
    assert load_settings(environ={}).session_min_terms == 2
    assert load_settings(lambda k, d=None: {"session_min_terms": 1}.get(k, d), environ={}).session_min_terms == 1


def test_preview_command_shows_block_without_auditing(plugin_module, fake_ctx, isolated_home):
    _diagnostic_case(isolated_home)
    ctx = fake_ctx()
    plugin_module.register(ctx)

    def handler(message):
        return ctx.commands["recall-preview"]["handler"](message, platform="cli")

    text = handler("nas01 backup stalled again last night")
    assert "usb enclosure sleeps after 20 minutes" in text
    assert "Sources searched: past sessions" in text
    assert not audit_path(isolated_home).exists()
    assert "nothing would be injected" in handler("draw a printer icon").lower()
    assert "usage" in handler("").lower()
    json.dumps(text)  # plain string
