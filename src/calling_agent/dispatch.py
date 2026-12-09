"""Explicit LiveKit agent dispatch.

The worker registers under a fixed name (``AGENT_DISPATCH_NAME``, default
``policy-line``) so a room can be created and dispatched deterministically.
Rooms created with an explicit dispatch do **not** trigger automatic dispatch,
which stops a stray or stale worker in the same LiveKit project from grabbing
the call and answering with silence (the failure mode where "the agent joined
but never spoke").
"""

from __future__ import annotations

import logging
import os

from livekit import api

logger = logging.getLogger("calling_agent.dispatch")


def dispatch_name() -> str:
    """Name the agent worker registers under; empty means automatic dispatch."""
    return os.getenv("AGENT_DISPATCH_NAME", "policy-line").strip()


def _agent_list() -> list[api.RoomAgentDispatch]:
    name = dispatch_name()
    return [api.RoomAgentDispatch(agent_name=name)] if name else []


async def create_room_with_agent(
    room: str,
    *,
    empty_timeout: int = 60,
    url: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
) -> None:
    """Create the room and dispatch this project's worker into it."""
    agents = _agent_list()
    async with api.LiveKitAPI(url=url, api_key=api_key, api_secret=api_secret) as lk:
        await lk.room.create_room(
            api.CreateRoomRequest(name=room, empty_timeout=empty_timeout, agents=agents)
        )
    logger.info("LiveKit room %s ready (dispatch=%s)", room, dispatch_name() or "auto")


async def dispatch_into_room(
    room: str,
    *,
    url: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
) -> None:
    """Dispatch the worker into a room that already exists (SIP, browser demo)."""
    name = dispatch_name()
    if not name:
        return
    async with api.LiveKitAPI(url=url, api_key=api_key, api_secret=api_secret) as lk:
        await lk.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(agent_name=name, room=room)
        )
    logger.info("dispatched %s into existing room %s", name, room)
