"""Keyless TTS via Microsoft Edge's neural voices (the ``edge-tts`` package).

LiveKit Cloud inference is the easiest way to get speech, but its gateway
credits are metered and run out. ``edge-tts`` talks to the same neural voice
endpoint that the Edge browser uses, needs no API key and no account, and speaks
Indian languages as well as English.

The agent pipeline only needs ``synthesize()``; LiveKit wraps a non-streaming
TTS in ``StreamAdapter`` and feeds it one sentence at a time, so this class
decodes the returned MP3 to 24 kHz mono PCM and pushes it to the emitter.

Indian voices are picked by the script of each sentence: an English voice
cannot pronounce Devanagari or Tamil, so the plugin swaps to the matching
native voice (and keeps the speaker's gender), which also gives every reply an
Indian accent instead of a generic US one.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid

import av
import edge_tts
from livekit.agents import tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

logger = logging.getLogger(__name__)

# 24 kHz mono s16 is what the voice pipeline expects from most TTS providers.
SAMPLE_RATE = 24000

# Pushing ~100 ms at a time keeps the emitter's frames small without adding
# noticeable overhead.
_PUSH_BYTES = SAMPLE_RATE * 2 // 10

# Fallback used when a voice name is rejected by the service.
_FALLBACK_VOICE = "en-IN-NeerjaNeural"

# One voice per script, so a Hindi or Tamil sentence is read by a native
# speaker instead of an English voice mangling the transliteration.
_FEMALE_VOICES: dict[str, str] = {
    "latin": "en-IN-NeerjaExpressiveNeural",
    "deva": "hi-IN-SwaraNeural",
    "beng": "bn-IN-TanishaaNeural",
    "gujr": "gu-IN-DhwaniNeural",
    "taml": "ta-IN-PallaviNeural",
    "telu": "te-IN-ShrutiNeural",
    "knda": "kn-IN-SapnaNeural",
    "mlym": "ml-IN-SobhanaNeural",
    "arab": "ur-IN-GulNeural",
}

_MALE_VOICES: dict[str, str] = {
    "latin": "en-IN-PrabhatNeural",
    "deva": "hi-IN-MadhurNeural",
    "beng": "bn-IN-BashkarNeural",
    "gujr": "gu-IN-NiranjanNeural",
    "taml": "ta-IN-ValluvarNeural",
    "telu": "te-IN-MohanNeural",
    "knda": "kn-IN-GaganNeural",
    "mlym": "ml-IN-MidhunNeural",
    "arab": "ur-IN-SalmanNeural",
}

# Unicode blocks we can recognise. Gurmukhi/Odia have no Indian Edge voice, so
# they borrow the closest available one rather than falling back to English.
_SCRIPT_RANGES: tuple[tuple[str, int, int], ...] = (
    ("arab", 0x0600, 0x06FF),
    ("deva", 0x0900, 0x097F),
    ("beng", 0x0980, 0x09FF),
    ("guru", 0x0A00, 0x0A7F),
    ("gujr", 0x0A80, 0x0AFF),
    ("orya", 0x0B00, 0x0B7F),
    ("taml", 0x0B80, 0x0BFF),
    ("telu", 0x0C00, 0x0C7F),
    ("knda", 0x0C80, 0x0CFF),
    ("mlym", 0x0D00, 0x0D7F),
)

_SCRIPT_ALIASES = {"guru": "deva", "orya": "beng"}

_KNOWN_MALE = {
    "en-IN-PrabhatNeural",
    "en-US-AndrewMultilingualNeural",
    "en-GB-RyanNeural",
    *_MALE_VOICES.values(),
}


def _decode_mp3(data: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Decode an MP3 byte string to raw s16 little-endian mono PCM."""
    if not data:
        return b""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    pcm = bytearray()
    with av.open(io.BytesIO(data), mode="r") as container:
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                pcm += out_frame.to_ndarray().tobytes()
        for out_frame in resampler.resample(None):
            pcm += out_frame.to_ndarray().tobytes()
    return bytes(pcm)


def _script_of(text: str) -> str:
    """Return the dominant script key of ``text`` ("latin" when it is all Latin)."""
    counts: dict[str, int] = {}
    for char in text:
        code = ord(char)
        for name, low, high in _SCRIPT_RANGES:
            if low <= code <= high:
                counts[name] = counts.get(name, 0) + 1
                break
    if not counts:
        return "latin"
    dominant = max(counts, key=lambda key: counts[key])
    return _SCRIPT_ALIASES.get(dominant, dominant)


class EdgeTTS(tts.TTS):
    """``edge-tts`` backed TTS: free, keyless, Indian-accented neural voices."""

    def __init__(
        self,
        *,
        voice: str | None = None,
        rate: str = "+3%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._voice = voice or _FEMALE_VOICES["latin"]
        self._male = self._voice in _KNOWN_MALE
        self._pinned_script: str | None = None
        self._rate = rate
        self._volume = volume
        self._pitch = pitch
        self._warmed = False

    @property
    def model(self) -> str:
        return "edge-tts"

    @property
    def provider(self) -> str:
        return "edge"

    @property
    def voice(self) -> str:
        return self._voice

    def set_language(self, language: str) -> None:
        """Pin the voice to one language for the rest of the call.

        Script sniffing per sentence is the right default, but once the caller
        has chosen a language the model sometimes leaves a whole English clause
        in a Kannada reply. Sniffing that clause would switch to the English
        voice in the middle of the answer, so the caller's choice wins.
        """
        try:
            from .language import LANGUAGE_SCRIPT

            script = LANGUAGE_SCRIPT.get(language)
        except Exception:  # pragma: no cover - never break a live call for this
            script = None
        self._pinned_script = script if script and script != "latin" else None

    def voice_for(self, text: str) -> str:
        """Pick the Indian voice that matches ``text`` (or the pinned language)."""
        script = self._pinned_script or _script_of(text)
        if script == "latin":
            return self._voice
        table = _MALE_VOICES if self._male else _FEMALE_VOICES
        return table.get(script, table["deva"])

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "EdgeChunkedStream":
        return EdgeChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        """Warm the TLS/websocket path so the first reply is not slower.

        edge-tts opens a fresh websocket per sentence; the first connection in
        a process costs ~1 s more than the next ones, which would land on the
        greeting. Synthesising a couple of tokens in the background removes it.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._warm(), name="edge-tts-prewarm")

    async def _warm(self) -> None:
        if self._warmed:
            return
        self._warmed = True
        try:
            stream = self.synthesize("Hi.")
            async for _event in stream:
                break
        except Exception:  # never let a warm-up failure affect the call
            logger.debug("edge-tts prewarm failed", exc_info=True)


class EdgeChunkedStream(tts.ChunkedStream):
    """One sentence -> MP3 over the wire -> PCM into the audio emitter.

    The MP3 is decoded and pushed *as it arrives*: edge-tts delivers a whole
    sentence in about a second, so waiting for the last byte would add dead air
    that grows with the length of the reply.
    """

    async def _iter_audio(self, text: str, voice: str):
        communicate = edge_tts.Communicate(
            text,
            voice,
            rate=self._tts._rate,  # type: ignore[attr-defined]
            volume=self._tts._volume,  # type: ignore[attr-defined]
            pitch=self._tts._pitch,  # type: ignore[attr-defined]
            connect_timeout=int(max(self._conn_options.timeout, 10.0)),
            receive_timeout=int(max(self._conn_options.timeout, 30.0)),
        )
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                yield chunk["data"]

    async def _hedged_audio(self, text: str, voice: str, hedge_after: float = 0.6):
        """Race a second request when the first edge-tts connection is slow.

        Microsoft's free endpoint occasionally takes 1.5-2 s to start a new
        websocket (about a third of calls) while normally answering in ~0.5 s.
        Waiting on one request makes those turns feel stalled, so a duplicate is
        started and whichever speaks first is kept; the other is closed.
        """
        first = self._iter_audio(text, voice).__aiter__()
        pending = asyncio.ensure_future(first.__anext__())
        timer = asyncio.ensure_future(asyncio.sleep(hedge_after))
        second: object = None
        try:
            done, _ = await asyncio.wait(
                {pending, timer}, return_when=asyncio.FIRST_COMPLETED
            )
            if pending in done:
                timer.cancel()
                try:
                    yield pending.result()
                except StopAsyncIteration:
                    return
                async for chunk in first:
                    yield chunk
                return

            # First attempt is late: start a duplicate and keep the winner.
            second = self._iter_audio(text, voice).__aiter__()
            backup = asyncio.ensure_future(second.__anext__())
            done, _ = await asyncio.wait(
                {pending, backup}, return_when=asyncio.FIRST_COMPLETED
            )
            winner, loser = (backup, pending) if backup in done else (pending, backup)
            winner_iter, loser_iter = (
                (second, first) if backup in done else (first, second)
            )
            loser.cancel()
            try:
                await loser_iter.aclose()  # type: ignore[attr-defined]
            except Exception:
                pass
            try:
                yield winner.result()
            except StopAsyncIteration:
                return
            async for chunk in winner_iter:  # type: ignore[union-attr]
                yield chunk
        finally:
            timer.cancel()
            if not pending.done():
                pending.cancel()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        started = time.monotonic()
        first_push: float | None = None
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )

        voice = self._tts.voice_for(self._input_text)  # type: ignore[attr-defined]
        decoder = av.CodecContext.create("mp3", "r")
        resampler = av.AudioResampler(
            format="s16", layout="mono", rate=self._tts.sample_rate
        )
        carry = bytearray()
        pushed = 0

        def drain(frames) -> None:
            nonlocal pushed, first_push
            for frame in frames:
                for out in resampler.resample(frame):
                    carry.extend(out.to_ndarray().tobytes())
                    while len(carry) >= _PUSH_BYTES:
                        if first_push is None:
                            first_push = time.monotonic() - started
                            logger.info(
                                "edge-tts first pcm in %.2fs (%r)", first_push, self._input_text[:40]
                            )
                        output_emitter.push(bytes(carry[:_PUSH_BYTES]))
                        del carry[:_PUSH_BYTES]
                        pushed += _PUSH_BYTES

        async def decode_stream(selected_voice: str) -> None:
            async for data in self._hedged_audio(self._input_text, selected_voice):
                for packet in decoder.parse(data):
                    drain(decoder.decode(packet))

        try:
            await decode_stream(voice)
        except Exception:
            # A rejected/retired voice name must never silence the call. Only
            # retry when nothing has been spoken yet, so nothing is repeated.
            if voice == _FALLBACK_VOICE or pushed:
                raise
            logger.warning("edge-tts voice %s failed; retrying with fallback", voice)
            decoder = av.CodecContext.create("mp3", "r")
            resampler = av.AudioResampler(
                format="s16", layout="mono", rate=self._tts.sample_rate
            )
            carry.clear()
            await decode_stream(_FALLBACK_VOICE)

        # Drain the decoders, then push the trailing partial frame.
        drain(decoder.decode(None))
        drain(resampler.resample(None))
        if carry:
            output_emitter.push(bytes(carry))
            pushed += len(carry)
        if not pushed:
            raise tts.TTSError("edge-tts returned no audio for the given text")
        output_emitter.flush()
