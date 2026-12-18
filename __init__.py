"""Hermes Agent plugin entry point for grounded-recall.

Registers (public plugin API only):

* ``pre_llm_call`` hook: per-turn lexical recall (optional semantic re-rank) over
  configured markdown roots, secret-manager item titles and this profile's past
  sessions, injected as an escaped ``<grounded-recall>`` evidence block.
* ``grounded-recall.key-facts`` system prompt section: the "search before you say no"
  rule plus an optional key-facts markdown file. Registered only when there is
  something to say (a key-facts file or at least one knowledge root), so a
  zero-config install adds nothing to the prompt.
* ``/recall-preview <message>`` slash command: locally previews standalone recall,
  sources and caps without writing an audit entry.
"""
from __future__ import annotations

import logging

try:
    from .grounded_recall.core import GroundedRecall
except ImportError:  # imported without a parent package (e.g. pytest collecting the repo root)
    from grounded_recall.core import GroundedRecall

SECTION_ID = "grounded-recall.key-facts"
COMMAND = "recall-preview"
log = logging.getLogger(__name__)


def register(ctx) -> None:
    get_config = getattr(ctx, "get_config", None)
    engine = GroundedRecall(get_config=get_config if callable(get_config) else None)
    ctx.register_hook("pre_llm_call", engine.recall)
    register_command = getattr(ctx, "register_command", None)
    if callable(register_command):

        def recall_preview(raw_args: str = "", session_id: str = "", *,
                           source=None, platform: str = "") -> str:
            # A profile may serve several chats. Never print its raw evidence to
            # a messaging surface or a host that omits command context.
            if source is not None or platform not in ("cli", "tui"):
                return "Use /recall-preview in a local Hermes CLI or TUI with command context."
            return engine.preview(raw_args, session_id=session_id or "")

        try:
            register_command(COMMAND, recall_preview, args_hint="<message>",
                             description="Preview standalone recall locally (CLI/TUI only, no audit write)")
        except Exception as exc:  # name clash or older Hermes: the hook still works
            log.warning("grounded-recall: /%s not registered: %s", COMMAND, exc)
    try:
        if engine.wants_section():
            ctx.register_system_prompt_section(SECTION_ID, engine.section,
                                               position="after_memory", max_chars=4000)
    except Exception as exc:  # older Hermes without sections, or id clash: hook still works
        log.warning("grounded-recall: system prompt section not registered: %s", exc)
