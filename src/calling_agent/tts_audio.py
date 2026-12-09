"""Incremental MP3 -> PCM pushing, shared by the free TTS backends.

Both edge-tts and Fish Audio return MP3 over a streaming HTTP response.
Waiting for the last byte before decoding adds dead air that grows with the
length of the reply, so the decoder is fed as chunks arrive and PCM is pushed
to the audio emitter immediately.
"""

from __future__ import annotations

import av
from livekit.agents import tts


class StreamingPcmDecoder:
    """Feed MP3 bytes as they arrive; PCM frames are pushed straight out."""

    def __init__(self, emitter: tts.AudioEmitter, sample_rate: int) -> None:
        self._emitter = emitter
        self._sample_rate = sample_rate
        # ~100 ms per push keeps the emitter's frames small.
        self._push_bytes = sample_rate * 2 // 10
        self._decoder = av.CodecContext.create("mp3", "r")
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=sample_rate
        )
        self._carry = bytearray()
        self.pushed = 0

    def reset(self) -> None:
        """Restart decoding after a failed attempt that pushed no audio."""
        self._decoder = av.CodecContext.create("mp3", "r")
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=self._sample_rate
        )
        self._carry.clear()
        self.pushed = 0

    def _drain(self, frames) -> None:
        for frame in frames:
            for out in self._resampler.resample(frame):
                self._carry.extend(out.to_ndarray().tobytes())
                while len(self._carry) >= self._push_bytes:
                    self._emitter.push(bytes(self._carry[: self._push_bytes]))
                    del self._carry[: self._push_bytes]
                    self.pushed += self._push_bytes

    def feed(self, data: bytes) -> None:
        for packet in self._decoder.parse(data):
            self._drain(self._decoder.decode(packet))

    def close(self) -> int:
        """Flush the decoder; returns the total number of PCM bytes pushed."""
        self._drain(self._decoder.decode(None))
        self._drain(self._resampler.resample(None))
        if self._carry:
            self._emitter.push(bytes(self._carry))
            self.pushed += len(self._carry)
            self._carry.clear()
        return self.pushed
