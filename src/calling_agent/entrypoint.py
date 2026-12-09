"""CLI entry point for the LiveKit calling agent worker.

Run with:

    calling-agent dev   # local development (uses localhost LiveKit)
    calling-agent start # connect to a remote LiveKit server

Or directly:

    python -m calling_agent.entrypoint dev
"""

from __future__ import annotations

import functools
import logging
import os
import ssl

from dotenv import load_dotenv
from livekit.agents import AgentServer, cli

from .agent import entrypoint
from .config import Settings

logger = logging.getLogger(__name__)

# Read .env before the worker name is resolved: registration happens at import.
load_dotenv()

# On Windows, building a default TLS context walks the certificate store and
# blocks for 2-3 seconds. aiohttp does that inside the event loop on the first
# request of a new client (edge-tts opens one per sentence), and the log showed
# "event loop blocked for 3041ms at ssl.py create_default_context" right when
# the agent should have started talking - the main source of the "slow reply".
# The context is reusable, so build it once at startup and hand the same one
# out afterwards.
_ORIGINAL_CREATE_DEFAULT_CONTEXT = ssl.create_default_context


@functools.lru_cache(maxsize=8)
def _cached_default_context(*args: object, **kwargs: object) -> ssl.SSLContext:
    return _ORIGINAL_CREATE_DEFAULT_CONTEXT(*args, **kwargs)


ssl.create_default_context = _cached_default_context  # type: ignore[assignment]

try:  # warm it before the event loop exists, so no call pays the cost later
    ssl.create_default_context()
except Exception:  # pragma: no cover - never block worker startup
    logger.debug("TLS context pre-warm failed", exc_info=True)

# A named worker only accepts explicit dispatch. Room creators in this repo
# (Discord bridge, demo page, dialer) dispatch to this name, so a stale worker
# in the same LiveKit project can no longer grab the call and answer with
# silence. Set AGENT_DISPATCH_NAME="" to fall back to automatic dispatch.
DISPATCH_NAME = os.getenv("AGENT_DISPATCH_NAME", "policy-line").strip()

# Register the session entrypoint with the 1.x AgentServer API.
server = AgentServer()
server.rtc_session(entrypoint, agent_name=DISPATCH_NAME)


def main() -> None:
    """Run the LiveKit agent worker.

    `AgentServer` handles job assignment, reconnection, and graceful shutdown;
    `cli.run_app` parses the `dev` / `start` subcommands. Settings are validated
    per job inside `entrypoint`, after the dev CLI has supplied its local
    LiveKit credentials.
    """
    load_dotenv()
    agent_settings = Settings()
    logger.info(
        "LiveKit calling agent worker starting (agent=%s, dispatch=%s)",
        agent_settings.agent.name,
        DISPATCH_NAME or "auto",
    )

    cli.run_app(server)


if __name__ == "__main__":
    main()
