"""Bridge a Discord voice channel to the LiveKit agent.

Phone carriers want an account and money; Discord voice does not. A bot joins a
voice channel, publishes the caller's audio into a LiveKit room (where the
existing agent picks it up), and plays the agent's TTS back into the channel.

    export DISCORD_BOT_TOKEN=...
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    python -m calling_agent.discord_bridge --channel <voice-channel-id>

Then join that voice channel on your phone. The agent auto-dispatches into the
room and talks to you.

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
import sys
import threading
import time
from dataclasses import dataclass, field

import discord
import numpy as np
from dotenv import load_dotenv

from .config import LiveKitSettings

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


async def run_bridge(channel_id: int | None = None, *, discover: bool = False) -> None:
    import discord
    from discord.ext import voice_recv
    from livekit import api, rtc

    load_dotenv()
    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set DISCORD_BOT_TOKEN first.")

    livekit = LiveKitSettings()
    # LiveKit only auto-dispatches an agent when a room is created, so every
    # bridge run gets its own room name; the Discord channel stays the same.
    room_name = f"discord-{channel_id or 'auto'}-{int(time.time())}"
    state = BridgeState(room_name=room_name, channel_id=channel_id or 0)

    intents = discord.Intents.default()
    intents.voice_states = True
    intents.guilds = True
    client = discord.Client(intents=intents)

    loop = asyncio.get_running_loop()

    # LiveKit side
    lk_room = rtc.Room()
    audio_source = rtc.AudioSource(DISCORD_RATE, 1)
    output = LiveKitToDiscord()

    async def publish_mic() -> None:
        track = rtc.LocalAudioTrack.create_audio_track("discord-caller", audio_source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await lk_room.local_participant.publish_track(track, options)
        state.published = True
        logger.info("published caller audio track into %s", room_name)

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

    @lk_room.on("track_subscribed")
    def _on_subscribed(track, publication, participant) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            logger.info("agent audio from %s", participant.identity)
            loop.create_task(pump_agent_audio(track))

    # Discord side
    class CallerSink(voice_recv.AudioSink):
        def __init__(self) -> None:
            super().__init__()
            self._decoders: dict[int, discord.opus.Decoder] = {}
            self._opus_errors = 0
            self._dave_errors = 0

        def wants_opus(self) -> bool:
            return True

        def write(self, user, data) -> bool:
            if user is None or user.bot:
                return True
            opus_bytes = getattr(data, "opus", None)
            if not opus_bytes:
                return True
            uid = getattr(user, "id", 0)
            conn = getattr(voice, "_connection", None) if voice is not None else None
            dave = getattr(conn, "dave_session", None) if conn is not None else None
            if (
                dave is not None
                and getattr(conn, "dave_protocol_version", 0) > 0
            ):
                try:
                    import davey

                    opus_bytes = dave.decrypt(uid, davey.MediaType.audio, bytes(opus_bytes))
                except Exception as exc:
                    self._dave_errors += 1
                    if self._dave_errors == 1 or self._dave_errors % 100 == 0:
                        logger.warning(
                            "dave.decrypt failed (%d total, uid=%s status=%s epoch=%s ready=%s): %s",
                            self._dave_errors,
                            uid,
                            getattr(dave, "status", None),
                            getattr(dave, "epoch", None),
                            getattr(dave, "ready", None),
                            exc,
                        )
            decoder = self._decoders.get(uid)
            if decoder is None:
                decoder = discord.opus.Decoder()
                self._decoders[uid] = decoder
            try:
                pcm = decoder.decode(opus_bytes, fec=False)
            except discord.opus.OpusError as exc:
                self._opus_errors += 1
                if self._opus_errors == 1 or self._opus_errors % 100 == 0:
                    logger.warning(
                        "dropped undecodable opus packet (%d total): %s",
                        self._opus_errors,
                        exc,
                    )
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
            fut = asyncio.run_coroutine_threadsafe(audio_source.capture_frame(frame), loop)
            def _log_cap(f):
                exc = f.exception()
                if exc is not None:
                    logger.warning("capture_frame failed: %s", exc)
            fut.add_done_callback(_log_cap)
            return True

        def cleanup(self) -> None:
            logger.info("caller sink closed (%d frames in)", state.frames_in)

    voice: voice_recv.VoiceRecvClient | None = None

    @client.event
    async def on_ready() -> None:
        nonlocal voice
        logger.info("discord connected as %s", client.user)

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

        await lk_room.connect(livekit.url, _mint_token(livekit, room_name, "discord-bridge"))
        await publish_mic()

        voice = await channel.connect(
            cls=voice_recv.VoiceRecvClient, self_deaf=False, self_mute=False
        )
        voice.listen(CallerSink())
        voice.play(output)  # start transmitting the agent's audio
        conn = getattr(voice, "_connection", None)
        logger.info(
            "joined voice channel %s (%s); playing=%s dave_ver=%s; talk now",
            channel.name,
            channel.id,
            voice.is_playing(),
            getattr(conn, "dave_protocol_version", None),
        )

        async def _log_dave_after() -> None:
            await asyncio.sleep(1.5)
            d = getattr(conn, "dave_session", None)
            if d is not None:
                if not getattr(d, "ready", False) and hasattr(d, "execute_transition"):
                    try:
                        d.execute_transition(0)
                    except Exception as exc:
                        logger.warning("execute_transition(0) failed: %s", exc)
                logger.info(
                    "dave state: status=%s epoch=%s ready=%s can_encrypt=%s users=%s",
                    getattr(d, "status", None),
                    getattr(d, "epoch", None),
                    getattr(d, "ready", None),
                    getattr(d, "can_encrypt", None),
                    d.get_user_ids() if hasattr(d, "get_user_ids") else None,
                )

        loop.create_task(_log_dave_after())

    try:
        await client.start(token)
    finally:
        if voice is not None:
            try:
                voice.stop_listening()
                await voice.disconnect(force=True)
            except Exception:
                pass
        output.cleanup()
        try:
            await lk_room.disconnect()
        except Exception:
            pass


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
