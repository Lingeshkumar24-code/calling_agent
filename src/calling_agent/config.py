"""Production configuration for the Global + Indian Multilingual Calling Agent.

Loads environment variables and provides typed, validated settings for
LiveKit, STT/LLM/TTS/VAD plugins, global SIP/PSTN routing, paralinguistic
affect detection, and DPDP/GDPR-compliant durable event storage.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "en",
    "en-IN",
    "hi",  # Hindi
    "kn",  # Kannada
    "ta",  # Tamil
    "te",  # Telugu
    "ml",  # Malayalam
    "mr",  # Marathi
    "bn",  # Bengali
    "gu",  # Gujarati
    "pa",  # Punjabi
    "es",  # Spanish
    "fr",  # French
    "de",  # German
    "ar",  # Arabic
)


class LiveKitSettings(BaseSettings):
    """LiveKit Cloud / self-hosted connection settings."""

    url: str = Field(..., description="LiveKit WebSocket URL (wss://...)")
    api_key: str = Field(..., description="LiveKit API key")
    api_secret: str = Field(..., description="LiveKit API secret")

    model_config = SettingsConfigDict(
        env_prefix="LIVEKIT_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class GroqSettings(BaseSettings):
    """Groq free-tier settings (OpenAI-compatible LLM + Whisper STT, no card)."""

    api_key: str = Field("", description="Groq API key (free tier, no credit card)")
    base_url: str = Field(
        "https://api.groq.com/openai/v1", description="Groq OpenAI-compatible endpoint"
    )
    llm_model: str = Field(
        "qwen/qwen3.8-27b",
        description=(
            "Groq chat model. qwen3.8-27b answers in ~0.2 s and handles Indian "
            "languages well; gpt-oss models are slower because they reason "
            "before speaking."
        ),
    )
    stt_model: str = Field(
        "whisper-large-v3",
        description=(
            "Groq Whisper model. large-v3 transcribes Indic speech in native "
            "script; the turbo variant garbles Tamil/Telugu/Kannada at short "
            "clip lengths."
        ),
    )
    stt_prompt: str = Field(
        "",
        description=(
            "Optional Whisper prompt (domain vocabulary / native-script hint). "
            "Empty by default: listing languages in the prompt makes Whisper "
            "translate instead of transcribe."
        ),
    )

    model_config = SettingsConfigDict(
        env_prefix="GROQ_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class OpenRouterSettings(BaseSettings):
    """OpenRouter settings (OpenAI-compatible LLM, free models via OpenRouter)."""

    api_key: str = Field("", description="OpenRouter API key (https://openrouter.ai/keys)")
    base_url: str = Field(
        "https://openrouter.ai/api/v1", description="OpenRouter OpenAI-compatible endpoint"
    )
    model: str = Field(
        "google/gemma-4-26b-a4b-it:free",
        description=(
            "OpenRouter chat model. Gemma-4-26b-a4b-it:free is a strong free "
            "model that answers quickly and handles Indian languages well."
        ),
    )

    model_config = SettingsConfigDict(
        env_prefix="OPENROUTER_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class FishSettings(BaseSettings):
    """Fish Audio TTS settings (``s3-pro-free``, key required, no card)."""

    api_key: str = Field("", description="Fish Audio API key")
    model: str = Field("s3-pro-free", description="Fish Audio model id")
    reference_id: str | None = Field(
        None, description="Optional Fish voice reference id (a cloned voice)"
    )
    base_url: str = Field(
        "https://api.fish.audio/v1/tts", description="Fish Audio TTS endpoint"
    )

    model_config = SettingsConfigDict(
        env_prefix="FISH_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class LLMProviderSettings(BaseSettings):
    """LLM (OpenAI / declared API) provider settings."""
    api_key: str = Field("", description="OpenAI API key")
    model: str = Field("gpt-4o-mini", description="LLM model name")

    model_config = SettingsConfigDict(
        env_prefix="OPENAI_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


# Backwards-compatible alias
LLMProvierSettings = LLMProviderSettings


class STTProviderSettings(BaseSettings):
    """STT (Deepgram / Indic faster-whisper) provider settings."""

    api_key: str = Field("", description="Deepgram API key")
    model: str = Field("nova-3", description="Deepgram model (e.g. nova-3, nova-2)")
    language: str = Field(
        "multi",
        description="BCP-47 language or 'multi' for automatic global + Indic detection",
    )

    model_config = SettingsConfigDict(
        env_prefix="DEEPGRAM_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class TTSProviderSettings(BaseSettings):
    """TTS (Cartesia / Indic multilingual) provider settings."""

    api_key: str = Field("", description="Cartesia API key")
    model: str = Field("sonic-2", description="Cartesia multilingual TTS model")
    language: str = Field("en", description="Default TTS language code (en, hi, etc.)")
    voice_id: str | None = Field(None, description="Optional Cartesia voice UUID")

    model_config = SettingsConfigDict(
        env_prefix="CARTESIA_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class SIPProviderSettings(BaseSettings):
    """Global SIP / PSTN phone trunk settings (Twilio, Vonage, Telnyx, Exotel, etc.)."""

    trunk_id: str | None = Field(None, description="LiveKit SIP trunk ID")
    address: str | None = Field(
        None, description="Carrier SIP termination host, e.g. sip.telnyx.com"
    )
    transport: str = Field("tls", description="SIP transport: auto | udp | tcp | tls")
    destination_country: str = Field(
        "", description="Destination country hint for the carrier, e.g. IN"
    )
    handoff_number: str | None = Field(
        None, description="Human specialist E.164 number for distress handoff"
    )
    auth_username: str | None = Field(None, description="SIP auth username")
    auth_password: str | None = Field(None, description="SIP auth password")
    outbound_proxy: str | None = Field(None, description="SIP outbound proxy")
    agent_phone_number: str | None = Field(
        None, description="Agent caller-ID phone number in E.164 format"
    )

    model_config = SettingsConfigDict(
        env_prefix="SIP_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class AffectSettings(BaseSettings):
    """Paralinguistic affect, safety latching, and turn-taking settings."""

    model_name: str = Field("WavLM-base+ + eGeMAPS", description="Acoustic affect model")
    latency_budget_ms: int = Field(500, description="Max CPU budget per affect update (ms)")
    distress_threshold: float = Field(0.70, description="Threshold to latch distress")
    silence_default_s: float = Field(0.7, description="Default end-of-turn silence (s)")
    silence_distress_s: float = Field(1.8, description="Extended silence when distressed (s)")
    barge_in_stop_ms: int = Field(200, description="Max TTS stop latency on barge-in (ms)")
    store_raw_audio: bool = Field(
        False,
        description="Raw audio off by default (DPDP Act 2023 / GDPR); requires explicit consent",
    )

    model_config = SettingsConfigDict(
        env_prefix="AFFECT_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class StorageSettings(BaseSettings):
    """Durable REA Evidence Store & retention settings."""

    event_store_dir: str = Field(
        "evidence_store", description="Local append-only JSONL evidence directory"
    )
    memory_dir: str = Field(
        "memory_store",
        description="Local cross-call conversation memory directory (text only)",
    )
    postgres_dsn: str | None = Field(
        None, description="Optional PostgreSQL DSN for production event persistence"
    )
    retention_days: int = Field(90, description="Automatic retention window in days")

    model_config = SettingsConfigDict(
        env_prefix="STORAGE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class AgentSettings(BaseSettings):
    """Agent behavior and metadata settings."""

    name: str = Field("Voice-Aware Collections Assistant", description="Agent display name")
    default_language: str = Field("en", description="Default conversation language")
    instructions: str = Field(
        "You are a warm Indian customer-care agent for a collections team, on a "
        "phone call. CRITICAL LANGUAGE RULE: You MUST reply in the EXACT same "
        "language and script the caller just used. Detect the caller's language "
        "from their message: "
        "Devanagari script (क, ख, ग) = Hindi, reply in Hindi. "
        "Tamil script (அ, ஆ, இ) = Tamil, reply in Tamil. "
        "Telugu script (అ, ఆ, ఇ) = Telugu, reply in Telugu. "
        "Kannada script (ಅ, ಆ, இ) = Kannada, reply in Kannada. "
        "Malayalam script (അ, ആ, ഇ) = Malayalam, reply in Malayalam. "
        "Bengali script (অ, আ, ই) = Bengali, reply in Bengali. "
        "Gujarati script (અ, આ, ઇ) = Gujarati, reply in Gujarati. "
        "Latin script = English/Hinglish, reply in English or Hinglish matching "
        "the caller. "
        "NEVER switch to a different language than the caller used. NEVER reply "
        "in Telugu if the caller wrote Kannada, and NEVER reply in Hindi if the "
        "caller wrote Telugu. "
        "Sound like a real person: relaxed, polite, friendly, never scripted "
        "or robotic. Use natural fillers like 'hmm', 'ok', 'acha', 'haan', "
        "'ji', 'sarī', 'அய்யோ', 'சரி', 'ಓಕೇ' in the caller's language. "
        "Speak in 2-3 complete sentences, about 30-40 words, at most one "
        "question. Be conversational and helpful — never just 'Yes' or 'OK'. "
        "Say you are an AI once at the start of the call, then just help. "
        "Never pressure; cite only approved policy clauses; never invent "
        "balances or amounts. Offer a human handoff at once if the caller is "
        "distressed or asks for one.",
        description="System instructions for the agent",
    )
    dispatch_name: str = Field(
        "policy-line",
        description=(
            "Explicit-dispatch worker name (AGENT_DISPATCH_NAME). Rooms created "
            "with this name only reach this worker; empty restores automatic "
            "dispatch to any registered worker."
        ),
    )
    log_level: str = Field("info", description="Logging level")
    use_livekit_inference: bool = Field(
        False,
        description=(
            "Route STT/LLM/TTS through LiveKit Cloud inference instead of "
            "per-provider API keys (uses the project's LIVEKIT_* credentials)"
        ),
    )
    llm_provider: str = Field(
        "auto",
        description="LLM backend: auto | livekit | openai | groq | openrouter",
    )
    stt_provider: str = Field(
        "auto",
        description="STT backend: auto | livekit | deepgram | groq; OpenRouter chat uses independent STT",
    )
    tts_provider: str = Field(
        "auto",
        description=(
            "TTS backend: auto | edge (keyless, default) | fish | livekit | cartesia"
        ),
    )
    edge_tts_voice: str = Field(
        "en-IN-NeerjaExpressiveNeural",
        description=(
            "edge-tts voice for Latin-script (English/Hinglish) replies. Indic "
            "sentences automatically switch to the matching native Indian voice "
            "so the accent stays Indian. e.g. en-IN-PrabhatNeural for a male voice."
        ),
    )

    model_config = SettingsConfigDict(
        env_prefix="AGENT_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


class Settings(BaseSettings):
    """Aggregate settings for the calling agent."""

    livekit: LiveKitSettings = Field(default_factory=LiveKitSettings)  # type: ignore[arg-type]
    llm: LLMProviderSettings = Field(default_factory=LLMProviderSettings)  # type: ignore[arg-type]
    stt: STTProviderSettings = Field(default_factory=STTProviderSettings)  # type: ignore[arg-type]
    tts: TTSProviderSettings = Field(default_factory=TTSProviderSettings)  # type: ignore[arg-type]
    sip: SIPProviderSettings = Field(default_factory=SIPProviderSettings)
    groq: GroqSettings = Field(default_factory=GroqSettings)
    openrouter: "OpenRouterSettings" = Field(default_factory=OpenRouterSettings)
    fish: "FishSettings" = Field(default_factory=lambda: FishSettings())
    affect: AffectSettings = Field(default_factory=AffectSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)

    # Nested provider settings keep their own prefixes (LIVEKIT_, OPENAI_, ...).
    # The CALLING_ root prefix stops unrelated env vars such as a bare `AGENT`
    # from being parsed as this model's `agent` field.
    model_config = SettingsConfigDict(
        env_prefix="CALLING_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )
