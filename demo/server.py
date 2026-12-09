"""Static + token server for the demo page.

Serving the page over plain HTTP on a LAN address blocks the phone's microphone
(``getUserMedia`` needs a secure context), so this server is meant to sit behind
an HTTPS tunnel. It also mints a short-lived LiveKit token per device instead of
shipping a hard-coded one, which keeps two callers from fighting over the same
identity.

Run:
    LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... \
        python demo/server.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import time
import urllib.parse
from datetime import timedelta
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv
from livekit import api

ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(Path(ROOT).parent / ".env")
TOKEN_TTL = timedelta(hours=12)
AGENT_DISPATCH_NAME = os.environ.get("AGENT_DISPATCH_NAME", "policy-line").strip()


def ensure_room(room: str) -> None:
    """Create the room and dispatch our agent, so only it answers.

    Without an explicit dispatch the room is open to every unnamed worker in
    the LiveKit project, including stale ones that can only publish silence.
    """
    import asyncio

    async def _go() -> None:
        agents = (
            [api.RoomAgentDispatch(agent_name=AGENT_DISPATCH_NAME)]
            if AGENT_DISPATCH_NAME
            else []
        )
        async with api.LiveKitAPI() as lk:
            try:
                await lk.room.create_room(
                    api.CreateRoomRequest(name=room, empty_timeout=60, agents=agents)
                )
            except Exception as exc:  # already exists, or LiveKit unreachable
                print(f"room {room} not created ({exc}); relying on auto-dispatch", flush=True)

    asyncio.run(_go())


def make_token(room: str, identity: str, name: str | None = None) -> str:
    token = api.AccessToken(
        os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"]
    )
    token = (
        token.with_identity(identity)
        .with_name(name or identity)
        .with_ttl(TOKEN_TTL)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
    )
    return token.to_jwt()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=ROOT, **kwargs)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/token":
            if parsed.path == "/":
                self.path = "/index.html"
            return super().do_GET()

        query = urllib.parse.parse_qs(parsed.query)
        room = (query.get("room") or [""])[0].strip()
        identity = (query.get("identity") or [""])[0].strip()
        if not room or not identity:
            return self._json(400, {"error": "room and identity are required"})
        if len(room) > 64 or len(identity) > 64:
            return self._json(400, {"error": "room/identity too long"})
        for value in (room, identity):
            if not all(c.isalnum() or c in "-_." for c in value):
                return self._json(400, {"error": "invalid characters"})

        try:
            ensure_room(room)
            token = make_token(room, identity)
        except KeyError as exc:
            return self._json(500, {"error": f"missing env var {exc}"})
        return self._json(
            200,
            {
                "token": token,
                "url": os.environ.get("LIVEKIT_URL", ""),
                "room": room,
                "identity": identity,
            },
        )

    def log_message(self, fmt: str, *args) -> None:
        if "/health" in self.path:
            return
        super().log_message(fmt, *args)


def main() -> int:
    parser = argparse.ArgumentParser(description="Demo page + LiveKit token server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"serving {ROOT} on http://{args.bind}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
