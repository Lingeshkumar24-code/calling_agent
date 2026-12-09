"""Bridge a Discord voice channel to the LiveKit agent.

Phone carriers want an account and money; Discord voice does not. A bot joins a
voice channel, publishes the caller's audio into a LiveKit room (where the
existing agent picks it up), and plays the agent's TTS back into the channel.

    export DISCORD_BOT_TOKEN=...
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    python -m calling_agent.discord_bridge --channel <voice-channel-id>

Then join that voice channel on your phone. The bridge creates a LiveKit room
and explicitly dispatches the agent worker into it, so the agent talks to you.

Audio path::

    Discord 48 kHz stereo (20 ms)
        -> downmix mono -> LiveKit publish (48 kHz mono)
        -> agent STT/LLM/TTS
        -> LiveKit subscribe (24 kHz mono) -> upsample 48 kHz stereo -> Discord

No ffmpeg is needed: raw PCM is fed to discord.py directly.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import discord
import numpy as np
from dotenv import load_dotenv

from .config import LiveKitSettings
from .dispatch import create_room_with_agent

logger = logging.getLogger("calling_agent.discord_bridge")

DISCORD_RATE = 48_000
FRAME_SAMPLES = 960  # 20 ms at 48 kHz
FRAME_BYTES = FRAME_SAMPLES * 2 * 2  # stereo, 16-bit


# --------------------------------------------------------------------------- #
# Discord playback: a never-ending PCM source fed by LiveKit
# --------------------------------------------------------------------------- #
class LiveKitToDiscord(discord.AudioSource):
    """Plays 48 kHz stereo PCM written by the LiveKit subscriber."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._silence = bytes(FRAME_BYTES)
        self.frames_read = 0

    def write(self, pcm: bytes) -> None:
        if not pcm:
            return
        with self._lock:
            self._buf.extend(pcm)
            # Bound latency to ~1 s so a slow consumer cannot build a delay.
            excess = len(self._buf) - DISCORD_RATE * 4
            if excess > 0:
                del self._buf[:excess]

    def read(self) -> bytes:
        self.frames_read += 1
        with self._lock:
            if len(self._buf) >= FRAME_BYTES:
                chunk = bytes(self._buf[:FRAME_BYTES])
                del self._buf[:FRAME_BYTES]
                return chunk
        # Returning b"" would end playback, so pad with silence instead.
        return self._silence

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        with self._lock:
            self._buf.clear()


# --------------------------------------------------------------------------- #
# Discord -> LiveKit
# --------------------------------------------------------------------------- #
@dataclass
class BridgeState:
    room_name: str
    channel_id: int
    published: bool = False
    frames_in: int = 0
    frames_out: int = 0
    started_at: float = field(default_factory=time.time)


def _downmix_to_mono(pcm: bytes) -> bytes:
    """48 kHz stereo s16le -> 48 kHz mono s16le."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size < 2:
        return b""
    if samples.size % 2:
        samples = samples[:-1]
    mono = samples.reshape(-1, 2).mean(axis=1).astype(np.int16)
    return mono.tobytes()


def _to_discord_stereo(pcm: bytes, sample_rate: int, channels: int) -> bytes:
    """Any PCM s16le layout -> 48 kHz stereo s16le for Discord."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return b""
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    if sample_rate != DISCORD_RATE:
        target = int(round(samples.size * DISCORD_RATE / sample_rate))
        if target <= 0:
            return b""
        x_old = np.linspace(0.0, 1.0, samples.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target, dtype=np.float32)
        resampled = np.interp(x_new, x_old, samples.astype(np.float32))
        samples = resampled.astype(np.int16)
    stereo = np.column_stack((samples, samples)).ravel()
    return stereo.tobytes()


async def run_bridge(
    channel_id: int | None = None,
    *,
    discover: bool = False,
    status_callback: Callable[[str, str | None], None] | None = None,
) -> None:
    import discord
    from discord.gateway import DiscordVoiceWebSocket
    from discord.voice_state import VoiceConnectionState
    from discord.ext import voice_recv
    from livekit import api, rtc

    _install_dave_transition_fix(DiscordVoiceWebSocket, VoiceConnectionState)

    def _report_status(status: str, detail: str | None = None) -> None:
        if status_callback is not None:
            status_callback(status, detail)

    _report_status("starting", "Connecting to Discord…")

    load_dotenv()
    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set DISCORD_BOT_TOKEN first.")
    if channel_id is None:
        configured_channel = os.environ.get("DISCORD_VOICE_CHANNEL_ID", "").strip()
        if configured_channel:
            try:
                channel_id = int(configured_channel)
            except ValueError as exc:
                raise SystemExit("DISCORD_VOICE_CHANNEL_ID must be a numeric Discord channel ID.") from exc

    # Discovery only needs Discord, not LiveKit credentials.
    livekit = None if discover else LiveKitSettings()
    # LiveKit only auto-dispatches an agent when a room is created, so every
    # bridge run gets its own room name; the Discord channel stays the same.
    room_name = f"discord-{channel_id or 'auto'}-{int(time.time())}"
    state = BridgeState(room_name=room_name, channel_id=channel_id or 0)

    intents = discord.Intents.default()
    intents.voice_states = True
    intents.guilds = True
    client = discord.Client(intents=intents)

    loop = asyncio.get_running_loop()
    bridge_ready = asyncio.Event()
    voice_joined = asyncio.Event()

    # LiveKit side
    lk_room = rtc.Room() if not discover else None
    audio_source = rtc.AudioSource(DISCORD_RATE, 1) if not discover else None
    output = LiveKitToDiscord()
    caller_frames: asyncio.Queue[rtc.AudioFrame] = asyncio.Queue(maxsize=50)
    caller_audio_task: asyncio.Task[None] | None = None

    async def _capture_caller_frames() -> None:
        assert audio_source is not None
        failures = 0
        while True:
            frame = await caller_frames.get()
            try:
                await audio_source.capture_frame(frame)
            except Exception as exc:
                failures += 1
                if failures == 1 or failures % 100 == 0:
                    logger.warning("LiveKit audio capture failed (%d frames): %s", failures, exc)

    async def publish_mic() -> None:
        assert lk_room is not None and audio_source is not None
        track = rtc.LocalAudioTrack.create_audio_track("discord-caller", audio_source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await lk_room.local_participant.publish_track(track, options)
        state.published = True
        logger.info("published caller audio track into %s", room_name)

    def _on_participant_connected(participant) -> None:
        logger.info("LiveKit participant joined room %s: %s", room_name, participant.identity)
        if participant.identity.startswith("agent-"):
            _report_status("connected", "The agent is live — speak in the voice channel.")

    async def _wait_for_audience(voice, channel, timeout: float = 60.0) -> None:
        """Block until a human is present and Discord can encrypt outgoing audio.

        The bot's DAVE/E2EE session stays ``can_encrypt=False`` while it is
        alone in the channel, and Discord silently discards anything it sends
        in that state. Waiting here keeps the greeting from being wasted; the
        wait for a human is unbounded, only the encryption warm-up is capped.
        """
        reported = False
        while True:
            if voice is None or not voice.is_connected() or client.is_closed():
                return
            humans = [m.display_name for m in channel.members if not m.bot]
            if humans:
                break
            if not reported:
                reported = True
                _report_status(
                    "waiting",
                    f"Joined {channel.name}. Join the voice channel — the agent "
                    "starts speaking once you are there.",
                )
                logger.info(
                    "waiting for a caller to join %s before starting the agent",
                    channel.name,
                )
            await asyncio.sleep(0.5)

        logger.info("caller present (%s); waiting for DAVE to encrypt", humans)
        started = time.monotonic()
        ready = False
        while time.monotonic() - started < timeout:
            if voice is None or not voice.is_connected():
                return
            conn = getattr(voice, "_connection", None)
            dave = getattr(conn, "dave_session", None)
            ready = bool(getattr(dave, "can_encrypt", False)) if dave is not None else True
            if ready:
                break
            await asyncio.sleep(0.5)
        if ready:
            logger.info("caller present (%s) and DAVE ready; starting the agent", humans)
        else:
            logger.warning(
                "DAVE not ready after %.0fs with %s present; starting anyway", timeout, humans
            )

    if lk_room is not None:
        lk_room.on("participant_connected", _on_participant_connected)

    async def pump_agent_audio(track: rtc.Track) -> None:
        stream = rtc.AudioStream(track)
        async for event in stream:
            frame = event.frame
            pcm = _to_discord_stereo(bytes(frame.data), frame.sample_rate, frame.num_channels)
            output.write(pcm)
            state.frames_out += 1
            if state.frames_out == 1 or state.frames_out % 250 == 0:
                logger.info(
                    "agent audio out: frames=%d buffered=%d",
                    state.frames_out,
                    len(output._buf),
                )

    if lk_room is not None:
        @lk_room.on("track_subscribed")
        def _on_subscribed(track, publication, participant) -> None:
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                logger.info("agent audio from %s", participant.identity)
                loop.create_task(pump_agent_audio(track))

    # Discord side
    class CallerSink(voice_recv.AudioSink):
        def __init__(self) -> None:
            super().__init__()
            self._pcm_errors = 0
            self._packets_seen = 0

        def wants_opus(self) -> bool:
            # The installed DAVE-aware voice-recv layer decrypts and decodes
            # before calling this sink. Asking for Opus here would bypass its
            # decoder and feed encrypted DAVE payloads to discord.opus.
            return False

        def write(self, user, data) -> bool:
            self._packets_seen += 1
            pcm = getattr(data, "pcm", None)
            opus_bytes = getattr(data, "opus", None)
            if self._packets_seen == 1 or self._packets_seen % 250 == 0:
                conn = getattr(voice, "_connection", None) if voice is not None else None
                dave = getattr(conn, "dave_session", None) if conn is not None else None
                logger.info(
                    "Discord receive packet=%d user=%s pcm_bytes=%s opus_bytes=%s dave_epoch=%s dave_ready=%s",
                    self._packets_seen,
                    getattr(user, "display_name", user),
                    len(pcm) if pcm else 0,
                    len(opus_bytes) if opus_bytes else 0,
                    getattr(dave, "epoch", None),
                    getattr(dave, "ready", None),
                )
            if user is None or user.bot:
                return True
            if not pcm:
                return True
            conn = getattr(voice, "_connection", None) if voice is not None else None
            dave = getattr(conn, "dave_session", None) if conn is not None else None
            if not isinstance(pcm, (bytes, bytearray, memoryview)):
                self._pcm_errors += 1
                if self._pcm_errors == 1 or self._pcm_errors % 100 == 0:
                    logger.warning("voice receiver returned invalid PCM data (%d packets)", self._pcm_errors)
                return True
            mono = _downmix_to_mono(pcm)
            if not mono:
                return True
            state.frames_in += 1
            if state.frames_in == 1 or state.frames_in % 250 == 0:
                arr = np.frombuffer(mono, dtype=np.int16)
                peak = int(np.max(np.abs(arr))) if arr.size else 0
                logger.info(
                    "caller audio: %s frames=%d bytes=%d peak=%d dave_ver=%s dave_ready=%s",
                    getattr(user, "display_name", user),
                    state.frames_in,
                    len(mono),
                    peak,
                    getattr(conn, "dave_protocol_version", None),
                    getattr(dave, "ready", None),
                )
            samples = len(mono) // 2
            frame = rtc.AudioFrame(
                data=mono,
                sample_rate=DISCORD_RATE,
                num_channels=1,
                samples_per_channel=samples,
            )

            def _enqueue_frame() -> None:
                if caller_frames.full():
                    try:
                        caller_frames.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                caller_frames.put_nowait(frame)

            loop.call_soon_threadsafe(_enqueue_frame)
            return True

        def cleanup(self) -> None:
            logger.info("caller sink closed (%d frames in)", state.frames_in)

    def _new_caller_sink() -> "CallerSink":
        return CallerSink()

    voice: voice_recv.VoiceRecvClient | None = None
    bridge_initialized = False

    @client.event
    async def on_ready() -> None:
        nonlocal voice, caller_audio_task, bridge_initialized
        logger.info("discord connected as %s", client.user)
        if bridge_initialized:
            logger.info("Discord client resumed; voice bridge is already initialized")
            return
        _report_status("connecting", "Discord connected; joining the voice channel…")

        if discover:
            for guild in client.guilds:
                logger.info("guild %s (%s)", guild.name, guild.id)
                for ch in guild.voice_channels:
                    humans = [m.display_name for m in ch.members if not m.bot]
                    logger.info("  voice %-24s id=%s members=%s", ch.name, ch.id, humans)
            await client.close()
            return

        channel = None
        if channel_id is not None:
            channel = client.get_channel(channel_id)
            if channel is None:
                try:
                    channel = await client.fetch_channel(channel_id)
                except discord.NotFound:
                    logger.error("Discord channel %s does not exist or is not visible to this bot", channel_id)
                    await client.close()
                    return
                except discord.Forbidden:
                    logger.error("Bot cannot view channel %s; grant View Channel, Connect and Speak", channel_id)
                    await client.close()
                    return
            if not isinstance(channel, discord.VoiceChannel):
                logger.error("Discord channel %s is %s, expected a voice channel", channel_id, type(channel).__name__)
                await client.close()
                return
            logger.info(
                "voice channel members before bridge join: %s",
                [
                    (
                        member.display_name,
                        member.voice.self_mute if member.voice else None,
                        member.voice.mute if member.voice else None,
                        member.voice.self_deaf if member.voice else None,
                    )
                    for member in channel.members
                ],
            )
        if channel is None:
            # No id given: join wherever a human is already sitting.
            for guild in client.guilds:
                for candidate in guild.voice_channels:
                    if any(not m.bot for m in candidate.members):
                        channel = candidate
                        break
                if channel:
                    break
        if channel is None:
            logger.error(
                "no voice channel to join. guilds=%s — join a voice channel first, "
                "or pass --channel <id>",
                [(g.name, [c.name for c in g.voice_channels]) for g in client.guilds],
            )
            await client.close()
            return

        assert lk_room is not None and audio_source is not None and livekit is not None
        voice = await channel.connect(
            cls=voice_recv.VoiceRecvClient, self_deaf=False, self_mute=False
        )
        # Discord connectivity is established here; waiting for a human to join
        # afterwards is normal, not a startup failure.
        voice_joined.set()
        try:
            # Discord drops the bot's outgoing audio until its DAVE/E2EE
            # session is active, and that session only completes once another
            # member is in the channel. Starting the LiveKit room earlier means
            # the agent greets an empty channel and the caller hears silence.
            await _wait_for_audience(voice, channel)
            # Create the room ourselves and dispatch our worker explicitly, so
            # only this agent answers. Automatic dispatch would also hand the
            # call to any stale/unnamed worker in the project, which then sits
            # in the room publishing silence.
            await create_room_with_agent(
                room_name,
                empty_timeout=120,
                url=livekit.url,
                api_key=livekit.api_key,
                api_secret=livekit.api_secret,
            )
            await lk_room.connect(livekit.url, _mint_token(livekit, room_name, "discord-bridge"))
            await publish_mic()
            caller_audio_task = asyncio.create_task(_capture_caller_frames())
        except Exception:
            await voice.disconnect(force=True)
            voice = None
            raise
        voice.listen(_new_caller_sink())
        voice.play(output)  # start transmitting the agent's audio
        conn = getattr(voice, "_connection", None)
        logger.info(
            "joined voice channel %s (%s); playing=%s dave_ver=%s; talk now",
            channel.name,
            channel.id,
            voice.is_playing(),
            getattr(conn, "dave_protocol_version", None),
        )
        logger.info(
            "Discord bridge ready. LiveKit room=%s; agent worker must be running "
            "and registered for dispatch. Speak in the voice channel to test.",
            room_name,
        )
        _report_status(
            "connected",
            f"Connected to {channel.name}; waiting for the LiveKit agent.",
        )
        bridge_initialized = True
        bridge_ready.set()

        async def _monitor_dave() -> None:
            last_state = None
            while voice is not None and voice.is_connected():
                d = getattr(conn, "dave_session", None)
                if d is not None:
                    users = d.get_user_ids() if hasattr(d, "get_user_ids") else []
                    state = (
                        getattr(d, "status", None),
                        getattr(d, "epoch", None),
                        getattr(d, "ready", None),
                        tuple(users),
                    )
                    if state != last_state:
                        logger.info(
                            "dave state: status=%s epoch=%s ready=%s can_encrypt=%s users=%s",
                            state[0],
                            state[1],
                            state[2],
                            getattr(d, "can_encrypt", None),
                            users,
                        )
                        last_state = state

                    if getattr(d, "ready", False):
                        # The DAVE transition rebuilds the voice connection's
                        # encoder; a player started before it can stay alive
                        # (is_playing() True) while sending nothing.
                        if voice is not None and voice.is_connected():
                            try:
                                voice.stop()
                            except Exception:
                                logger.debug("voice.stop() during DAVE restart failed", exc_info=True)
                            try:
                                voice.play(output)
                                logger.info("DAVE ready; Discord playback restarted")
                            except Exception:
                                logger.exception("could not restart playback after DAVE became ready")
                            if voice.is_connected() and not voice.is_listening():
                                voice.listen(_new_caller_sink())
                                logger.info("re-attached caller sink after DAVE transition")
                        return
                await asyncio.sleep(2)

        loop.create_task(_monitor_dave())

        async def _monitor_receive() -> None:
            was_connected = voice.is_connected() if voice is not None else False
            while voice is not None and not client.is_closed():
                await asyncio.sleep(10)
                connected = voice.is_connected()
                if connected != was_connected:
                    if connected:
                        _report_status("connected", "Discord voice reconnected.")
                    else:
                        _report_status("reconnecting", "Discord voice disconnected; reconnecting…")
                    was_connected = connected
                reader = getattr(voice, "_reader", None)
                sink = getattr(reader, "sink", None)
                receiver_health = reader.health() if reader is not None and hasattr(reader, "health") else None
                logger.info(
                    "Discord receive health: connected=%s listening=%s caller_frames=%d sink_packets=%s receiver=%s",
                    voice.is_connected(),
                    voice.is_listening(),
                    state.frames_in,
                    getattr(sink, "_packets_seen", None),
                    receiver_health,
                )

        loop.create_task(_monitor_receive())

        async def _monitor_playback() -> None:
            """Restart the audio sender if Discord drops it or stops draining it."""
            last_read = output.frames_read
            last_out = state.frames_out
            stalls = 0
            while voice is not None and not client.is_closed():
                await asyncio.sleep(2)
                if not voice.is_connected():
                    continue
                playing = voice.is_playing()
                reads = output.frames_read
                produced = state.frames_out - last_out
                # Agent audio keeps arriving but the player consumed nothing:
                # the sender was orphaned (usually by a DAVE transition).
                stalled = playing and reads == last_read and produced > 0
                last_read, last_out = reads, state.frames_out
                stalls = stalls + 1 if stalled else 0
                if playing and stalls < 3:
                    continue
                reason = "stopped" if not playing else "stalled"
                try:
                    if playing:
                        voice.stop()
                    voice.play(output)
                except Exception:
                    logger.exception("could not restart Discord audio playback")
                else:
                    stalls = 0
                    if voice.is_connected() and not voice.is_listening():
                        voice.listen(_new_caller_sink())
                    logger.warning(
                        "Discord audio player %s; playback restarted (buffered=%d)",
                        reason,
                        len(output._buf),
                    )

        loop.create_task(_monitor_playback())

    client_task = asyncio.create_task(client.start(token), name="discord-client")
    ready_waiter: asyncio.Task[bool] | None = None
    try:
        if not discover:
            ready_waiter = asyncio.create_task(voice_joined.wait(), name="discord-voice-joined")
            done, _ = await asyncio.wait(
                {client_task, ready_waiter},
                timeout=90,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise TimeoutError(
                    "Discord did not finish connecting within 90 seconds. "
                    "Its API may still be rate limiting this service."
                )
        await client_task
    finally:
        async def _bounded_cleanup(coro, label: str, timeout: float = 2) -> None:
            cleanup_task = asyncio.create_task(coro, name=f"cleanup-{label}")
            done, _ = await asyncio.wait({cleanup_task}, timeout=timeout)
            if cleanup_task not in done:
                logger.warning("%s cleanup exceeded %.1f seconds", label, timeout)
                cleanup_task.cancel()
            else:
                try:
                    cleanup_task.result()
                except Exception:
                    logger.debug("%s cleanup failed", label, exc_info=True)

        if ready_waiter is not None and not ready_waiter.done():
            ready_waiter.cancel()
            await asyncio.wait({ready_waiter}, timeout=1)
        if not client_task.done():
            client_task.cancel()
            # discord.py can be inside a rate-limit/backoff wait that doesn't
            # finish promptly after cancellation. Don't let shutdown cleanup
            # hold the dashboard in "Starting" forever.
            await asyncio.wait({client_task}, timeout=1)
        if client_task.done() and not client_task.cancelled():
            # Retrieve any exception when cancellation races with completion.
            try:
                client_task.exception()
            except asyncio.CancelledError:
                pass
        if voice is not None:
            try:
                voice.stop_listening()
                await _bounded_cleanup(voice.disconnect(force=True), "Discord voice")
            except Exception:
                pass
        output.cleanup()
        if caller_audio_task is not None:
            caller_audio_task.cancel()
            await asyncio.wait({caller_audio_task}, timeout=1)
        if lk_room is not None:
            try:
                await _bounded_cleanup(lk_room.disconnect(), "LiveKit room")
            except Exception:
                pass
        await _bounded_cleanup(client.close(), "Discord client")


def _install_dave_transition_fix(websocket_type, connection_type) -> None:
    """Complete DAVE MLS transitions that discord.py currently leaves pending."""
    if getattr(websocket_type, "_calling_agent_dave_fix", False):
        return

    original_binary = websocket_type.received_binary_message
    original_execute = connection_type._execute_transition
    prepared_transitions: set[tuple[int, int]] = set()

    async def received_binary_message(self, msg: bytes) -> None:
        if len(msg) < 5 or self._connection.dave_session is None:
            await original_binary(self, msg)
            return

        opcode = msg[2]
        if opcode not in (self.MLS_ANNOUNCE_COMMIT_TRANSITION, self.MLS_WELCOME):
            await original_binary(self, msg)
            return

        self.seq_ack = struct.unpack_from(">H", msg, 0)[0]
        state = self._connection
        session = state.dave_session
        transition_id = struct.unpack_from(">H", msg, 3)[0]
        try:
            if opcode == self.MLS_ANNOUNCE_COMMIT_TRANSITION:
                should_prepare = session.process_commit(msg[5:])
                if should_prepare is False:
                    return
            else:
                session.process_welcome(msg[5:])

            session.prepare_transition(transition_id, state.dave_protocol_version)
            prepared_transitions.add((id(session), transition_id))
            if transition_id == 0:
                session.execute_transition(transition_id)
                prepared_transitions.discard((id(session), transition_id))
                logger.info(
                    "DAVE initial transition applied: epoch=%s ready=%s can_encrypt=%s",
                    session.epoch,
                    session.ready,
                    session.can_encrypt,
                )
            else:
                state.dave_pending_transitions[transition_id] = state.dave_protocol_version
                await self.send_transition_ready(transition_id)
        except Exception:
            await state._recover_from_invalid_commit(transition_id)

    async def execute_transition(self, transition_id: int) -> None:
        await original_execute(self, transition_id)
        session = self.dave_session
        if session is not None:
            key = (id(session), transition_id)
            if key not in prepared_transitions:
                session.prepare_transition(transition_id, self.dave_protocol_version)
            executed = session.execute_transition(transition_id)
            prepared_transitions.discard(key)
            logger.info(
                "DAVE transition %s executed=%s epoch=%s ready=%s can_encrypt=%s",
                transition_id,
                executed,
                session.epoch,
                session.ready,
                session.can_encrypt,
            )

    websocket_type.received_binary_message = received_binary_message
    connection_type._execute_transition = execute_transition
    websocket_type._calling_agent_dave_fix = True


def _mint_token(settings: LiveKitSettings, room: str, identity: str) -> str:
    from livekit import api

    token = (
        api.AccessToken(settings.api_key, settings.api_secret)
        .with_identity(identity)
        .with_name("Discord caller")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="calling_agent.discord_bridge",
        description="Bridge a Discord voice channel to the LiveKit calling agent.",
    )
    parser.add_argument("--channel", type=int, default=None, help="Discord voice channel id")
    parser.add_argument("--discover", action="store_true", help="list guilds and voice channels, then exit")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    try:
        asyncio.run(run_bridge(args.channel, discover=args.discover))
    except KeyboardInterrupt:
        return 130
    except socket.gaierror as exc:
        logging.getLogger("calling_agent.discord_bridge").error(
            "DNS lookup failed while connecting to Discord (%s). Check internet "
            "access/DNS, then retry; the bot cannot connect or list channels offline.",
            exc,
        )
        return 2
    except (discord.LoginFailure, discord.PrivilegedIntentsRequired) as exc:
        logging.getLogger("calling_agent.discord_bridge").error(
            "Discord rejected the bot login/intents (%s). Check DISCORD_BOT_TOKEN "
            "and enable the required Server Members intent only if your bot needs it.",
            exc,
        )
        return 2
    except (OSError, discord.DiscordException) as exc:
        logging.getLogger("calling_agent.discord_bridge").error(
            "Discord connection failed (%s). Check outbound network/DNS access to "
            "discord.com:443 and confirm the bot is online in your server.", exc
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
