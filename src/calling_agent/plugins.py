"""Plugin assembly for Global + Indian Multilingual STT, LLM, TTS, and VAD."""

from __future__ import annotations

from livekit.agents import llm as livekit_llm
from livekit.agents import stt as livekit_stt
from livekit.agents import tts as livekit_tts
from livekit.agents import vad as livekit_vad

from livekit.plugins import cartesia, deepgram, openai, silero

from .config import (
    AgentSettings,
    LLMProviderSettings,
    SIPProviderSettings,
    STTProviderSettings,
    TTSProviderSettings,
)


def build_stt(
    settings: STTProviderSettings,
    *,
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
) -> livekit_stt.STT:
    """Build Deepgram STT configured for global + Indian multilingual recognition.

    When ``use_inference`` is set, requests are routed through LiveKit Cloud
    inference so no separate Deepgram key is needed.
    """
    if use_inference:
        from livekit.agents import inference

        kwargs: dict[str, object] = {"model": "deepgram/nova-3"}
        if settings.language:
            kwargs["language"] = settings.language
        if livekit_api_key:
            kwargs["api_key"] = livekit_api_key
        if livekit_api_secret:
            kwargs["api_secret"] = livekit_api_secret
        return inference.STT(**kwargs)  # type: ignore[arg-type]

    return deepgram.STT(
        api_key=settings.api_key,
        model=settings.model,
        language=settings.language,
    )


def build_llm(
    settings: LLMProviderSettings,
    *,
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
) -> livekit_llm.LLM:
    """Build the OpenAI / declared API LLM plugin.

    When ``use_inference`` is set, requests are routed through LiveKit Cloud
    inference so no separate OpenAI key is needed.
    """
    if use_inference:
        from livekit.agents import inference

        kwargs: dict[str, object] = {"model": "openai/gpt-4o-mini"}
        if livekit_api_key:
            kwargs["api_key"] = livekit_api_key
        if livekit_api_secret:
            kwargs["api_secret"] = livekit_api_secret
        return inference.LLM(**kwargs)  # type: ignore[arg-type]

    return openai.LLM(api_key=settings.api_key, model=settings.model)


def build_tts(
    settings: TTSProviderSettings,
    *,
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
) -> livekit_tts.TTS:
    """Build Cartesia Sonic multilingual TTS plugin.

    When ``use_inference`` is set, requests are routed through LiveKit Cloud
    inference so no separate Cartesia key is needed.
    """
    if use_inference:
        from livekit.agents import inference

        kwargs: dict[str, object] = {"model": "cartesia/sonic-2"}
        if settings.language:
            kwargs["language"] = settings.language
        if settings.voice_id:
            kwargs["voice"] = settings.voice_id
        if livekit_api_key:
            kwargs["api_key"] = livekit_api_key
        if livekit_api_secret:
            kwargs["api_secret"] = livekit_api_secret
        return inference.TTS(**kwargs)  # type: ignore[arg-type]

    kwargs = {
        "api_key": settings.api_key,
        "model": settings.model,
        "language": settings.language,
    }
    if settings.voice_id:
        kwargs["voice"] = settings.voice_id
    return cartesia.TTS(**kwargs)  # type: ignore[arg-type]


def build_vad() -> livekit_vad.VAD:
    """Build the Silero VAD plugin (bundled, no API key required)."""
    return silero.VAD.load()


def build_all_plugins(
    agent_settings: AgentSettings,
    llm_settings: LLMProviderSettings,
    stt_settings: STTProviderSettings,
    tts_settings: TTSProviderSettings,
    sip_settings: SIPProviderSettings,
    *,
    use_livekit_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
) -> dict[str, object]:
    """Build every plugin and return them keyed by name."""
    inference_kwargs = {
        "use_inference": use_livekit_inference,
        "livekit_api_key": livekit_api_key,
        "livekit_api_secret": livekit_api_secret,
    }
    plugins: dict[str, object] = {
        "stt": build_stt(stt_settings, **inference_kwargs),
        "llm": build_llm(llm_settings, **inference_kwargs),
        "tts": build_tts(tts_settings, **inference_kwargs),
        "vad": build_vad(),
    }
    plugins["sip_configured"] = bool(sip_settings.trunk_id)
    plugins["agent_name"] = agent_settings.name
    plugins["agent_instructions"] = agent_settings.instructions
    return plugins
