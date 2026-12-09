"""Fish Audio TTS (``s3-pro-free``) as an optional voice backend.

Fish's free tier needs a key but no card. It returns MP3 over a chunked HTTP
response, so the decoder is fed as bytes arrive and PCM is pushed straight to
the emitter (see :mod:`.tts_audio`), the same progressive path edge-tts uses.

Note: measured time-to-first-byte on the free tier is 9-16 s, which is fine for
recorded prompts but too slow for a live conversation. EdgeTTS remains the
default; set ``AGENT_TTS_PROVIDER=fish`` only for offline rendering.
"""

from __future__ import annotations

import logging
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

    async def _post(self, text: str, timeout: float) -> aiohttp.ClientResponse:
        payload: dict[str, object] = {"text": text, "format": "mp3"}
        if self._reference_id:
            payload["reference_id"] = self._reference_id
        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=max(timeout, 60.0))
        )
        response = await session.post(
            self._base_url,
            json=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "model": self._model,
                "Content-Type": "application/json",
            },
        )
        # Keep the session alive for the lifetime of the response; the stream
        # closes it in a finally block.
        response.session = session  # type: ignore[attr-defined]
        return response


class FishChunkedStream(tts.ChunkedStream):
    """One sentence -> progressive MP3 -> PCM into the audio emitter."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        settings: FishTTS = self._tts  # type: ignore[assignment]
        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=settings.sample_rate,
            num_channels=settings.num_channels,
            mime_type="audio/pcm",
            stream=False,
        )
        decoder = StreamingPcmDecoder(output_emitter, settings.sample_rate)
        response = await settings._post(
            self._input_text, self._conn_options.timeout
        )
        try:
            if response.status >= 400:
                body = (await response.text())[:300]
                raise tts.TTSError(
                    f"fish tts failed ({response.status}): {body}"
                )
            async for chunk in response.content.iter_chunked(8192):
                if chunk:
                    decoder.feed(chunk)
        finally:
            response.release()
            session = getattr(response, "session", None)
            if session is not None:
                await session.close()

        if decoder.close() <= 0:
            raise tts.TTSError("fish tts returned no audio for the given text")
        output_emitter.flush()
