"""CLI entry point for the LiveKit calling agent worker.

Run with:

    calling-agent dev   # local development (uses localhost LiveKit)
    calling-agent start # connect to a remote LiveKit server

Or directly:

    python -m calling_agent.entrypoint dev
"""

from __future__ import annotations

import logging

from dotenv import load_dotenv
from livekit.agents import AgentServer, cli

from .agent import entrypoint
from .config import Settings

logger = logging.getLogger(__name__)

# Register the session entrypoint with the 1.x AgentServer API.
server = AgentServer()
server.rtc_session(entrypoint)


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
        "LiveKit calling agent worker starting (agent=%s)",
        agent_settings.agent.name,
    )

    cli.run_app(server)


if __name__ == "__main__":
    main()
