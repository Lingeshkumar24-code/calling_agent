"""Keyless TTS via Microsoft Edge's neural voices (the ``edge-tts`` package).

LiveKit Cloud inference is the easiest way to get speech, but its gateway
credits are metered and run out. ``edge-tts`` talks to the same neural voice
endpoint that the Edge browser uses, needs no API key and no account, and speaks
Indian languages as well as English.

The agent pipeline only needs ``synthesize()``; LiveKit wraps a non-streaming
TTS in ``StreamAdapter`` and feeds it one sentence at a time, so this class
decodes the returned MP3 to 24 kHz mono PCM and pushes it to the emitter.
"""

from __future__ import annotations

import asyncio
import io
import uuid

import av
import edge_tts
from livekit.agents import tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

# 24 kHz mono s16 is what the voice pipeline expects from most TTS providers.
SAMPLE_RATE = 24000

# Pushing ~100 ms at a time keeps the emitter's frames small without adding
# noticeable overhead.
_PUSH_BYTES = SAMPLE_RATE * 2 // 10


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


class EdgeTTS(tts.TTS):
    """``edge-tts`` backed TTS: free, keyless, multilingual neural voices."""

    def __init__(
        self,
        *,
        voice: str = "en-US-AvaMultilingualNeural",
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._voice = voice
        self._rate = rate
        self._volume = volume
        self._pitch = pitch

    @property
    def model(self) -> str:
        return "edge-tts"

    @property
    def provider(self) -> str:
        return "edge"

    @property
    def voice(self) -> str:
        return self._voice

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "EdgeChunkedStream":
        return EdgeChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        # Voice listing is cached by the package; nothing to open up front.
        return None


class EdgeChunkedStream(tts.ChunkedStream):
    """One sentence -> MP3 over the wire -> PCM into the audio emitter."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )

        communicate = edge_tts.Communicate(
            self._input_text,
            self._tts._voice,  # type: ignore[attr-defined]
            rate=self._tts._rate,  # type: ignore[attr-defined]
            volume=self._tts._volume,  # type: ignore[attr-defined]
            pitch=self._tts._pitch,  # type: ignore[attr-defined]
            connect_timeout=int(max(self._conn_options.timeout, 10.0)),
            receive_timeout=int(max(self._conn_options.timeout, 30.0)),
        )

        mp3 = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                mp3 += chunk["data"]

        if not mp3:
            raise tts.TTSError("edge-tts returned no audio for the given text")

        # Decoding is CPU work in the event loop; MP3 segments are short
        # (one sentence), so this stays well under the latency budget.
        pcm = await asyncio.to_thread(_decode_mp3, bytes(mp3), self._tts.sample_rate)
        if not pcm:
            raise tts.TTSError("edge-tts audio could not be decoded to PCM")

        for start in range(0, len(pcm), _PUSH_BYTES):
            output_emitter.push(pcm[start : start + _PUSH_BYTES])
        output_emitter.flush()
