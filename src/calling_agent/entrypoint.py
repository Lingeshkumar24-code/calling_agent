"""CLI entry point for the LiveKit calling agent worker.

Run with:

    calling-agent dev   # local development (uses localhost LiveKit)
    calling-agent start # connect to a remote LiveKit server

Or directly:

    python -m calling_agent.entrypoint dev
"""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv
from livekit.agents import AgentServer, cli

from .agent import entrypoint
from .config import Settings

logger = logging.getLogger(__name__)

# Read .env before the worker name is resolved: registration happens at import.
load_dotenv()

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
