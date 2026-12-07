"""Production Global + Indian Multilingual Voice-Aware Collections Calling Agent."""

from .agent import AudioTurnBuffer, CallingAgent, entrypoint
from .config import SUPPORTED_LANGUAGES, Settings
from .dialogue import (
    DialogueManager,
    FloorController,
    JSONLEventStore,
    PolicyKB,
    ReplyGuardrail,
    StreamBus,
    detect_script_language,
    enforce_reply_guardrail,
    generate_post_call_report,
)
from .paralinguistics import (
    AcousticFrame,
    AffectSmoother,
    EmotionalState,
    SafetyAction,
    SafetyEngine,
)
from .phone import SIPCall, SIPPhone, validate_e164

__all__ = [
    "AcousticFrame",
    "AffectSmoother",
    "AudioTurnBuffer",
    "CallingAgent",
    "DialogueManager",
    "EmotionalState",
    "FloorController",
    "JSONLEventStore",
    "PolicyKB",
    "ReplyGuardrail",
    "SIPCall",
    "SIPPhone",
    "SUPPORTED_LANGUAGES",
    "SafetyAction",
    "SafetyEngine",
    "Settings",
    "StreamBus",
    "detect_script_language",
    "enforce_reply_guardrail",
    "entrypoint",
    "generate_post_call_report",
    "validate_e164",
]
__version__ = "1.2.0"
