"""Cross-call memory: bounded, durable, and per-conversation."""

from __future__ import annotations

from calling_agent.memory import CallMemory, memory_key


def test_memory_key_prefers_discord_channel(tmp_path):
    # A Discord bridge uses a fresh room per run; the channel keeps continuity.
    assert (
        memory_key("discord-763430535472087040-1796810102", "discord-bridge")
        == "discord-763430535472087040"
    )
    assert memory_key("probe-123", "caller-ramesh") == "caller-ramesh"
    assert memory_key("solo-room", None) == "solo-room"
    assert memory_key("", None) == "default"


def test_memory_round_trips_and_is_bounded(tmp_path):
    memory = CallMemory(base_dir=tmp_path, max_turns=4)
    for i in range(6):
        memory.remember("caller-1", "caller", f"line {i}")

    # A new instance (next call / next process) sees the persisted turns.
    reopened = CallMemory(base_dir=tmp_path, max_turns=4)
    turns = reopened.load("caller-1")
    assert [t["text"] for t in turns] == ["line 2", "line 3", "line 4", "line 5"]

    block = reopened.prompt_block("caller-1")
    assert "Previous conversation" in block
    assert "line 5" in block and "line 1" not in block


def test_memory_ignores_empty_text(tmp_path):
    memory = CallMemory(base_dir=tmp_path)
    memory.remember("caller-2", "caller", "   ")
    assert memory.has_history("caller-2") is False
    assert memory.prompt_block("caller-2") == ""
