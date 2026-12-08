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
        self.rate_limit_until = 0.0
        self.rate_limit_count = 0
        self.startup_watchdog: asyncio.TimerHandle | None = None

    def update(self, status: str, detail: str | None = None) -> None:
        self.status = status
        if detail:
            self.detail = detail
        self.updated_at = time.time()
        if status in {"connected", "stopped", "error", "rate_limited"}:
            if self.startup_watchdog is not None:
                self.startup_watchdog.cancel()
                self.startup_watchdog = None

    def _startup_timed_out(self, task: asyncio.Task[None]) -> None:
        if self.task is not task or task.done() or self.status not in {"starting", "connecting"}:
            return
        self.rate_limit_count += 1
        cooldown = min(900 * (2 ** (self.rate_limit_count - 1)), 6 * 60 * 60)
        self.rate_limit_until = time.time() + cooldown
        minutes = max(1, int((cooldown + 59) // 60))
        self.update(
            "rate_limited",
            "Discord did not finish connecting within 45 seconds. It may still be rate limiting this service. "
            f"Retries are paused for about {minutes} minute(s).",
        )
        task.cancel()

    def snapshot(self) -> dict[str, Any]:
        channel_id = os.getenv("DISCORD_VOICE_CHANNEL_ID", "").strip()
        retry_after = max(0, int(self.rate_limit_until - time.time() + 0.999))
        status = self.status
        detail = self.detail
        if status == "rate_limited" and retry_after == 0:
            status = "error"
            detail = "The Discord retry pause ended. You can try starting the bridge again."
        return {
            "status": status,
            "detail": detail,
            "channel_id": channel_id or None,
            "retry_after": retry_after,
            "updated_at": self.updated_at,
        }

    async def start(self) -> dict[str, Any]:
        async with self.lock:
            if self.task is not None and not self.task.done():
                return self.snapshot()

            if self.rate_limit_until > time.time():
                self.update(
                    "rate_limited",
                    "Discord connection retries are paused. Wait for the cooldown before trying again.",
                )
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
            self.startup_watchdog = asyncio.get_running_loop().call_later(
                45, self._startup_timed_out, self.task
            )
            return self.snapshot()

    async def _run(self) -> None:
        bridge_task: asyncio.Task[None] | None = None
        try:
            channel_id = int(os.environ["DISCORD_VOICE_CHANNEL_ID"])
            bridge_task = asyncio.create_task(
                run_bridge(channel_id, status_callback=self.update),
                name="discord-bridge-runtime",
            )
            # Keep a controller-level deadline so a stalled cleanup inside
            # the Discord client cannot leave the dashboard stuck at Starting.
            await asyncio.wait_for(asyncio.shield(bridge_task), timeout=95)
        except asyncio.CancelledError:
            if bridge_task is not None and not bridge_task.done():
                bridge_task.cancel()
            if self.status != "rate_limited":
                self.update("stopped", "Discord bridge stopped.")
            raise
        except TimeoutError as exc:
            if bridge_task is not None and not bridge_task.done():
                bridge_task.cancel()
            logger.exception("Discord bridge did not connect before the startup timeout")
            self.rate_limit_count += 1
            cooldown = min(900 * (2 ** (self.rate_limit_count - 1)), 6 * 60 * 60)
            self.rate_limit_until = time.time() + cooldown
            minutes = max(1, int((cooldown + 59) // 60))
            detail = str(exc).strip() or "Discord connection timed out."
            self.update(
                "rate_limited",
                f"{detail} Retries are paused for about {minutes} minute(s) to prevent repeated requests.",
            )
        except Exception as exc:
            logger.exception("Discord bridge stopped unexpectedly")
            message = f"Bridge error: {type(exc).__name__}"
            detail = str(exc).strip()
            if detail:
                for name in REQUIRED_ENV:
                    secret = os.getenv(name, "")
                    if secret:
                        detail = detail.replace(secret, "[hidden]")
                message += f" — {detail[:240]}"
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", {}) or {}
            try:
                retry_after = float(headers.get("Retry-After", 0))
            except (TypeError, ValueError):
                retry_after = 0
            is_rate_limited = getattr(exc, "status", None) == 429 or (
                "429" in detail and "rate limit" in detail.lower()
            )
            if is_rate_limited:
                self.rate_limit_count += 1
                cooldown = max(retry_after, min(900 * (2 ** (self.rate_limit_count - 1)), 6 * 60 * 60))
                self.rate_limit_until = time.time() + cooldown
                minutes = max(1, int((cooldown + 59) // 60))
                self.update(
                    "rate_limited",
                    f"Discord temporarily rate limited this service. Automatic retries are paused for about {minutes} minute(s).",
                )
            else:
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
