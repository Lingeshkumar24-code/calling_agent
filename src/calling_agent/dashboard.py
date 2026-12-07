"""Render dashboard for the Discord voice bridge."""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .discord_bridge import run_bridge

COOKIE_NAME = "calling_agent_dashboard"
COOKIE_MAX_AGE = 8 * 60 * 60
REQUIRED_ENV = (
    "DISCORD_BOT_TOKEN",
    "DISCORD_VOICE_CHANNEL_ID",
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
)


class LoginRequest(BaseModel):
    password: str


class BridgeController:
    def __init__(self) -> None:
        self.status = "stopped"
        self.detail = "Click Start Discord to connect the bot to its voice channel."
        self.updated_at = time.time()
        self.task: asyncio.Task[None] | None = None
        self.lock = asyncio.Lock()

    def update(self, status: str, detail: str | None = None) -> None:
        self.status = status
        if detail:
            self.detail = detail
        self.updated_at = time.time()

    def snapshot(self) -> dict[str, Any]:
        channel_id = os.getenv("DISCORD_VOICE_CHANNEL_ID", "").strip()
        return {
            "status": self.status,
            "detail": self.detail,
            "channel_id": channel_id or None,
            "updated_at": self.updated_at,
        }

    async def start(self) -> dict[str, Any]:
        async with self.lock:
            if self.task is not None and not self.task.done():
                return self.snapshot()

            missing = [name for name in REQUIRED_ENV if not os.getenv(name, "").strip()]
            if missing:
                self.update("error", "Add these Render environment variables: " + ", ".join(missing))
                return self.snapshot()

            try:
                int(os.environ["DISCORD_VOICE_CHANNEL_ID"])
            except ValueError:
                self.update("error", "DISCORD_VOICE_CHANNEL_ID must be a numeric voice-channel ID.")
                return self.snapshot()

            self.update("starting", "Starting the Discord voice bridge…")
            self.task = asyncio.create_task(self._run(), name="discord-voice-bridge")
            return self.snapshot()

    async def _run(self) -> None:
        try:
            channel_id = int(os.environ["DISCORD_VOICE_CHANNEL_ID"])
            await run_bridge(channel_id, status_callback=self.update)
        except asyncio.CancelledError:
            self.update("stopped", "Discord bridge stopped.")
            raise
        except Exception as exc:
            message = f"Bridge error: {type(exc).__name__}"
            detail = str(exc).strip()
            if detail:
                for name in REQUIRED_ENV:
                    secret = os.getenv(name, "")
                    if secret:
                        detail = detail.replace(secret, "[hidden]")
                message += f" — {detail[:240]}"
            self.update("error", message)
        else:
            self.update("stopped", "Discord bridge stopped.")

    async def stop(self) -> dict[str, Any]:
        async with self.lock:
            task = self.task
            if task is None or task.done():
                self.update("stopped", "Discord bridge is stopped.")
                return self.snapshot()
            self.update("stopping", "Disconnecting the Discord bot…")
            task.cancel()

        try:
            await asyncio.wait_for(task, timeout=15)
        except asyncio.CancelledError:
            pass
        except TimeoutError:
            self.update("error", "The bridge did not shut down cleanly; restart the Render service.")
        return self.snapshot()


controller = BridgeController()
active_sessions: set[str] = set()
failed_logins: dict[str, tuple[int, float]] = {}


def _dashboard_password() -> str:
    return os.getenv("DASHBOARD_PASSWORD", "").strip()


def _require_session(request: Request) -> None:
    if not _dashboard_password():
        return
    token = request.cookies.get(COOKIE_NAME, "")
    if not token or token not in active_sessions:
        raise HTTPException(status_code=401, detail="Sign in to manage the Discord bridge.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await controller.stop()


app = FastAPI(title="Calling Agent Dashboard", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
async def config() -> dict[str, bool]:
    return {"auth_enabled": bool(_dashboard_password())}


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.post("/api/login")
async def login(body: LoginRequest, request: Request, response: Response) -> dict[str, str]:
    password = _dashboard_password()
    if len(password) < 16:
        raise HTTPException(
            status_code=503,
            detail="Set DASHBOARD_PASSWORD to a password with at least 16 characters in Render.",
        )

    client = request.client.host if request.client else "unknown"
    attempts, started = failed_logins.get(client, (0, time.time()))
    if time.time() - started > 300:
        attempts, started = 0, time.time()
    if attempts >= 5:
        raise HTTPException(status_code=429, detail="Too many attempts. Wait five minutes and try again.")
    if not hmac.compare_digest(body.password, password):
        failed_logins[client] = (attempts + 1, started)
        raise HTTPException(status_code=401, detail="That password was not accepted.")

    failed_logins.pop(client, None)
    token = secrets.token_urlsafe(32)
    active_sessions.add(token)
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=COOKIE_MAX_AGE,
        httponly=True,
        secure=True,
        samesite="strict",
        path="/",
    )
    return {"status": "signed_in"}


@app.post("/api/logout")
async def logout(request: Request, response: Response) -> dict[str, str]:
    token = request.cookies.get(COOKIE_NAME, "")
    active_sessions.discard(token)
    response.delete_cookie(COOKIE_NAME, path="/", secure=True, httponly=True, samesite="strict")
    return {"status": "signed_out"}


@app.get("/api/status")
async def status(request: Request) -> dict[str, Any]:
    _require_session(request)
    return controller.snapshot()


@app.post("/api/bridge/start")
async def start_bridge(request: Request) -> dict[str, Any]:
    _require_session(request)
    return await controller.start()


@app.post("/api/bridge/stop")
async def stop_bridge(request: Request) -> dict[str, Any]:
    _require_session(request)
    return await controller.stop()
