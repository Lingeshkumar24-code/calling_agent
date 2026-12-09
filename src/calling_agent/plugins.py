"""Plugin assembly for Global + Indian Multilingual STT, LLM, TTS, and VAD."""

from __future__ import annotations

import logging

from livekit.agents import llm as livekit_llm
from livekit.agents import stt as livekit_stt
from livekit.agents import tts as livekit_tts
from livekit.agents import vad as livekit_vad

from livekit.plugins import cartesia, deepgram, openai, silero

from .config import (
    AgentSettings,
    GroqSettings,
    LLMProviderSettings,
    SIPProviderSettings,
    STTProviderSettings,
    TTSProviderSettings,
)

logger = logging.getLogger("calling_agent.plugins")


def _resolve_provider(requested: str | None, *, use_inference: bool, fallback: str) -> str:
    """Turn ``auto`` into a concrete backend for the current credentials."""
    value = (requested or "auto").strip().lower()
    if value in {"", "auto"}:
        return "livekit" if use_inference else fallback
    return value


def build_stt(
    settings: STTProviderSettings,
    *,
    provider: str | None = "auto",
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
    groq: GroqSettings | None = None,
) -> livekit_stt.STT:
    """Build multilingual STT.

    ``livekit`` routes through LiveKit Cloud inference (no separate key),
    ``groq`` uses Groq's free Whisper endpoint through the OpenAI-compatible
    plugin, and ``deepgram`` uses a Deepgram key.
    """
    backend = _resolve_provider(provider, use_inference=use_inference, fallback="deepgram")
    auto = (provider or "auto").strip().lower() == "auto"
    if backend == "livekit" and auto and groq is not None and groq.api_key:
        # Free first: a Groq key beats burned-out inference credits.
        backend = "groq"
    if backend == "groq" and (groq is None or not groq.api_key):
        logger.warning("GROQ_API_KEY missing - falling back to LiveKit inference")
        backend = "livekit" if use_inference else "deepgram"

    if backend == "groq" and groq is not None:
        language = settings.language or "multi"
        # "multi" lets Whisper detect the language per request. Note that a
        # detected language is not the same as a transcription hint: passing
        # language="en" here would force English and ruin Indic transcription,
        # so the hint is only sent when a single language was configured.
        auto_detect = language == "multi"
        kwargs: dict[str, object] = {
            "api_key": groq.api_key,
            "base_url": groq.base_url,
            "model": groq.stt_model,
            "detect_language": auto_detect,
            # Greedy decoding keeps short phone turns stable and repeatable.
            "temperature": 0,
        }
        if not auto_detect:
            kwargs["language"] = language.split("-")[0]
        if groq.stt_prompt:
            kwargs["prompt"] = groq.stt_prompt
        return openai.STT(**kwargs)  # type: ignore[arg-type]

    if backend == "livekit":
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
    provider: str | None = "auto",
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
    groq: GroqSettings | None = None,
) -> livekit_llm.LLM:
    """Build the chat LLM.

    ``groq`` uses Groq's free OpenAI-compatible endpoint, ``livekit`` routes
    through LiveKit Cloud inference, and ``openai`` uses an OpenAI key.
    """
    backend = _resolve_provider(provider, use_inference=use_inference, fallback="openai")
    auto = (provider or "auto").strip().lower() == "auto"
    if backend == "livekit" and auto and groq is not None and groq.api_key:
        # Free first: a Groq key beats burned-out inference credits.
        backend = "groq"
    if backend == "groq" and (groq is None or not groq.api_key):
        # Keep the worker alive so the greeting still plays; switch to the
        # next available backend instead of failing the whole call.
        logger.warning("GROQ_API_KEY missing - falling back to LiveKit inference")
        backend = "livekit" if use_inference else "openai"

    if backend == "groq" and groq is not None:
        return openai.LLM(
            api_key=groq.api_key,
            base_url=groq.base_url,
            model=groq.llm_model,
        )

    if backend == "livekit":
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
    provider: str | None = "auto",
    use_inference: bool = False,
    livekit_api_key: str | None = None,
    livekit_api_secret: str | None = None,
    voice: str | None = None,
) -> livekit_tts.TTS:
    """Build multilingual TTS.

    ``edge`` is keyless and free (Microsoft Edge neural voices), ``livekit``
    routes through LiveKit Cloud inference, and ``cartesia`` uses a Cartesia
    key.
    """
    # Voice is what the caller hears first, so `auto` must never land on
    # metered inference: exhausted credits make the agent join and stay silent.
    requested = (provider or "auto").strip().lower()
    backend = "edge" if requested in {"", "auto"} else requested

    if backend == "edge":
        from .tts_edge import EdgeTTS

        # EdgeTTS picks the Indian voice per script; only override it when a
        # specific voice was configured.
        return EdgeTTS(voice=voice or settings.voice_id or None)

    if backend == "livekit":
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
    groq: GroqSettings | None = None,
) -> dict[str, object]:
    """Build every plugin and return them keyed by name."""
    inference_kwargs = {
        "use_inference": use_livekit_inference,
        "livekit_api_key": livekit_api_key,
        "livekit_api_secret": livekit_api_secret,
        "groq": groq,
    }
    plugins: dict[str, object] = {
        "stt": build_stt(stt_settings, provider=agent_settings.stt_provider, **inference_kwargs),
        "llm": build_llm(llm_settings, provider=agent_settings.llm_provider, **inference_kwargs),
        "tts": build_tts(
            tts_settings,
            provider=agent_settings.tts_provider,
            voice=agent_settings.edge_tts_voice,
            **{k: v for k, v in inference_kwargs.items() if k != "groq"},
        ),
        "vad": build_vad(),
    }
    plugins["sip_configured"] = bool(sip_settings.trunk_id)
    plugins["agent_name"] = agent_settings.name
    plugins["agent_instructions"] = agent_settings.instructions
    return plugins
