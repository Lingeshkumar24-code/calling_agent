"""Cross-call conversation memory for the collections assistant.

A caller who reconnects should not have to repeat themselves, so the last few
turns of each conversation are kept as text in a small JSON file per caller and
replayed into the system instructions on the next call.

Design notes:
  * text only — no audio, no account data beyond what the caller said aloud;
  * bounded (``max_turns``, ``MAX_TEXT`` chars per turn) so the prompt stays
    small and latency does not grow with call history;
  * one file per key, written atomically, so a crash cannot corrupt it.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

logger = logging.getLogger("calling_agent.memory")

MAX_TURNS = 6
MAX_TEXT = 240


def memory_key(room_name: str, caller_identity: str | None = None) -> str:
    """Pick a stable memory key for this conversation.

    A Discord bridge uses a fresh room per run (``discord-<channel>-<epoch>``),
    but the human is the same, so the channel part is the key. Other rooms fall
    back to the caller identity, then the room name.
    """
    match = re.match(r"^(discord-\d+)", room_name or "")
    if match:
        return match.group(1)
    raw = (caller_identity or room_name or "default").strip()
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)[:64] or "default"


class CallMemory:
    """Bounded, durable, per-caller transcript of previous conversations."""

    def __init__(self, base_dir: str | Path = "memory_store", max_turns: int = MAX_TURNS) -> None:
        self.base_dir = Path(base_dir)
        self.max_turns = max_turns
        self._cache: dict[str, list[dict[str, object]]] = {}

    def _path(self, key: str) -> Path:
        return self.base_dir / f"{key}.json"

    def load(self, key: str) -> list[dict[str, object]]:
        if key in self._cache:
            return self._cache[key]
        turns: list[dict[str, object]] = []
        path = self._path(key)
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                turns = list(payload.get("turns", []))
            except (OSError, ValueError):
                logger.warning("could not read conversation memory %s", path, exc_info=True)
        self._cache[key] = turns[-self.max_turns :]
        return self._cache[key]

    def has_history(self, key: str) -> bool:
        return bool(self.load(key))

    def remember(self, key: str, role: str, text: str) -> None:
        """Append one turn (``role`` is ``caller`` or ``agent``)."""
        text = " ".join((text or "").split())
        if not text:
            return
        turns = self.load(key)
        turns.append({"role": role, "text": text[:MAX_TEXT], "at": round(time.time(), 3)})
        del turns[: -self.max_turns]
        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            path = self._path(key)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"key": key, "turns": turns}, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(path)
        except OSError:
            logger.warning("could not persist conversation memory for %s", key, exc_info=True)

    def prompt_block(self, key: str) -> str:
        """Instructions fragment describing what was said last time."""
        turns = self.load(key)
        if not turns:
            return ""
        lines = [
            "- {}: {}".format("Caller" if turn.get("role") == "caller" else "You", turn.get("text"))
            for turn in turns
        ]
        return (
            "Previous conversation with this caller (oldest first). Reply in the "
            "language of the caller's latest message even if these older turns are "
            "in another language. Use this only for facts already given; do not ask "
            "again for anything already answered.\n" + "\n".join(lines)
        )
