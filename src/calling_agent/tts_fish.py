"""Fish Audio TTS with a cloned Indian customer-care voice.

Fish's free ``s3-pro-free`` model answers in ~0.3-0.4 s to first byte when the
voice is referenced, and speaks Hindi/Tamil text as well as English, so the
caller hears the same speaker in the language they used.

The response is MP3 over a chunked HTTP body, so the decoder is fed as bytes
arrive and PCM is pushed straight to the emitter (:mod:`.tts_audio`), the same
progressive path edge-tts uses.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

import aiohttp
from livekit.agents import tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from .tts_audio import StreamingPcmDecoder

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
DEFAULT_BASE_URL = "https://api.fish.audio/v1/tts"


class FishTTS(tts.TTS):
    """Fish Audio neural TTS over the streaming HTTP endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "s3-pro-free",
        reference_id: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False, aligned_transcript=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._api_key = api_key
        self._model = model
        self._reference_id = reference_id
        self._base_url = base_url
        self._warmed = False

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "fish"

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "FishChunkedStream":
        return FishChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        """Synthesise a syllable in the background to remove the cold start.

        The very first request on a fresh key/process can take many seconds
        while Fish warms the voice; doing it at session start keeps that off
        the caller's first turn.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._warm(), name="fish-tts-prewarm")

    async def _warm(self) -> None:
        if self._warmed:
            return
        self._warmed = True
        try:
            stream = self.synthesize("Hi.")
            async for _event in stream:
                break
        except Exception:  # never let a warm-up failure affect the call
            logger.debug("fish tts prewarm failed", exc_info=True)

    async def open_stream(
        self, text: str, timeout: float
    ) -> tuple[aiohttp.ClientSession, aiohttp.ClientResponse]:
        payload: dict[str, object] = {"text": text, "format": "mp3"}
        if self._reference_id:
            payload["reference_id"] = self._reference_id
        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(
                total=max(timeout, 60.0), sock_connect=min(10.0, timeout)
            )
        )
        try:
            response = await session.post(
                self._base_url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "model": self._model,
                    "Content-Type": "application/json",
                },
            )
        except Exception:
            await session.close()
            raise
        return session, response


class FishChunkedStream(tts.ChunkedStream):
    """One sentence -> progressive MP3 -> PCM into the audio emitter."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        settings: FishTTS = self._tts  # type: ignore[assignment]
        started = time.monotonic()
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=settings.sample_rate,
            num_channels=settings.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )
        decoder = StreamingPcmDecoder(output_emitter, settings.sample_rate)
        session, response = await settings.open_stream(
            self._input_text, self._conn_options.timeout
        )
        try:
            if response.status >= 400:
                body = (await response.text())[:300]
                raise tts.TTSError(f"fish tts failed ({response.status}): {body}")
            async for chunk in response.content.iter_any():
                if chunk:
                    decoder.feed(chunk)
        finally:
            response.release()
            await session.close()

        pushed = decoder.close()
        if pushed <= 0:
            raise tts.TTSError("fish tts returned no audio for the given text")
        logger.info(
            "fish-tts %d chars -> %.2fs audio in %.2fs",
            len(self._input_text),
            pushed / 2 / settings.sample_rate,
            time.monotonic() - started,
        )
        output_emitter.flush()
