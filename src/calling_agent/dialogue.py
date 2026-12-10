"""Meeting Point, Multilingual NLP, Grounded Policy RAG, Guardrails & Durable REA Store.

Supports global + Indian multilingual deployments (en, en-IN, hi, kn, ta, te, ml, mr, bn, gu):
  - StreamBus + JSONLEventStore: ordered, replayable, append-only per-call evidence.
  - SimpleNLPAnalyzer: script + keyword detection for English & Indian languages.
  - PolicyKB: versioned multilingual policy clauses with abstain-on-low-confidence.
  - ReplyGuardrail + enforce_reply_guardrail: pre-TTS safety & citation enforcement.
  - FloorController: human-like turn-taking with adaptive silence & <200ms barge-in.
  - DialogueManager: single meeting point combining Left Lane + Right Lane.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import re
from typing import Any, Sequence

from .paralinguistics import (
    EmotionalState,
    SafetyAction,
    SafetyDecision,
    SmoothedAffectState,
)


# ---------------------------------------------------------------------------
# REA Stream Bus & Durable Append-Only Event Store
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CallEvent:
    """Ordered, replayable event published by every pipeline stage."""

    seq: int
    call_id: str
    stage: str
    payload: dict[str, Any]
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class JSONLEventStore:
    """Append-only durable event store writing one JSONL file per call."""

    def __init__(self, base_dir: str | Path = "evidence_store") -> None:
        self.base_dir = Path(base_dir)

    def append(self, event: CallEvent) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", event.call_id)
        path = self.base_dir / f"{safe_id}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
        return path

    def load(self, call_id: str) -> list[CallEvent]:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", call_id)
        path = self.base_dir / f"{safe_id}.jsonl"
        if not path.exists():
            return []
        events: list[CallEvent] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    data = json.loads(line)
                    events.append(CallEvent(**data))
        return events


class StreamBus:
    """Per-call, ordered, replayable event bus feeding the Event Store."""

    def __init__(
        self,
        call_id: str,
        store: JSONLEventStore | None = None,
    ) -> None:
        self.call_id = call_id
        self.store = store
        self._events: list[CallEvent] = []

    def publish(self, stage: str, payload: dict[str, Any]) -> CallEvent:
        event = CallEvent(
            seq=len(self._events) + 1,
            call_id=self.call_id,
            stage=stage,
            payload=dict(payload),
        )
        self._events.append(event)
        if self.store is not None:
            self.store.append(event)
        return event

    def replay(self) -> list[CallEvent]:
        """Return an ordered copy of all events for this call."""
        return list(self._events)


# ---------------------------------------------------------------------------
# Left Lane: Global + Indian Multilingual NLP Analysis (words only)
# ---------------------------------------------------------------------------

def detect_script_language(
    text: str, default: str = "en", *, stt_language: str | None = None
) -> str:
    """Detect Indian or global language from Unicode script & Hinglish cues."""
    normalized_stt = ""
    if stt_language:
        normalized_stt = stt_language.lower().replace("_", "-").split("-")[0]
        aliases = {
            "mar": "mr", "hin": "hi", "kan": "kn", "tel": "te",
            "tam": "ta", "mal": "ml", "ben": "bn", "guj": "gu",
        }
        normalized_stt = aliases.get(normalized_stt, normalized_stt)
        if normalized_stt not in {"en", "hi", "kn", "te", "ta", "ml", "bn", "gu", "mr"}:
            normalized_stt = ""
        # NOTE: the detector's verdict is only a tie-breaker now. Its audio-based
        # language ID confuses Kannada/Telugu and Telugu/Hindi on short phone
        # audio (measured: a 1.5 s Kannada clip is labelled Telugu), so it must
        # never override the script the transcript was actually written in.
        # It is still useful when the transcript came out in Latin script.
    script_counts: dict[str, int] = {}
    for ch in text:
        code = ord(ch)
        language = None
        if 0x0900 <= code <= 0x097F:  # Devanagari (Hindi / Marathi)
            language = "hi"
        elif 0x0C80 <= code <= 0x0CFF:  # Kannada
            language = "kn"
        elif 0x0B80 <= code <= 0x0BFF:  # Tamil
            language = "ta"
        elif 0x0C00 <= code <= 0x0C7F:  # Telugu
            language = "te"
        elif 0x0D00 <= code <= 0x0D7F:  # Malayalam
            language = "ml"
        elif 0x0980 <= code <= 0x09FF:  # Bengali
            language = "bn"
        elif 0x0A80 <= code <= 0x0AFF:  # Gujarati
            language = "gu"
        elif 0x0600 <= code <= 0x06FF:  # Arabic
            language = "ar"
        if language:
            script_counts[language] = script_counts.get(language, 0) + 1
    if script_counts:
        maximum = max(script_counts.values())
        # A tied mixture commonly contains a short greeting/loanword in one
        # script followed by the actual request in another; use the last
        # script encountered as a stable tie-breaker.
        tied = {language for language, count in script_counts.items() if count == maximum}
        for ch in reversed(text):
            code = ord(ch)
            reverse_language = (
                "hi" if 0x0900 <= code <= 0x097F else
                "kn" if 0x0C80 <= code <= 0x0CFF else
                "ta" if 0x0B80 <= code <= 0x0BFF else
                "te" if 0x0C00 <= code <= 0x0C7F else
                "ml" if 0x0D00 <= code <= 0x0D7F else
                "bn" if 0x0980 <= code <= 0x09FF else
                "gu" if 0x0A80 <= code <= 0x0AFF else
                "ar" if 0x0600 <= code <= 0x06FF else None
            )
            if reverse_language in tied:
                return reverse_language
        return next(iter(tied))
    # No Indic script in the transcript: only now is the detector's own verdict
    # worth anything (it is the difference between "Namaskara" as English and
    # as Kannada).
    if normalized_stt:
        return normalized_stt
    if re.search(r"\b(nahi|paise|baat|madad|kal|karunga|chahiye|insaan)\b", text, re.I):
        return "hi"
    return default


@dataclass(frozen=True)
class NLPAnalysis:
    """Left Lane output from multilingual encoder + rules."""

    transcript: str
    language_id: str = "en"
    intent: str = "general_inquiry"
    hardship_disclosure: bool = False
    promise_to_pay: bool = False
    request_for_human: bool = False


class SimpleNLPAnalyzer:
    """Multilingual rule + keyword baseline for English + Indian languages."""

    _HUMAN_PATTERNS = re.compile(
        r"(human|agent|person|manager|representative|supervisor|transfer|"
        r"insaan|kisi se baat|manager se|adhikari|"
        r"इंसान|मैनेजर|अधिकारी|बात करनी|"
        r"ಮನುಷ್ಯ|ಮ್ಯಾನೇಜರ್|ಮಾತನಾಡಬೇಕು|"
        r"மனிதர்|மேலாளர்|"
        r"మనిషి|మేనేజర్)",
        re.IGNORECASE,
    )
    _HARDSHIP_PATTERNS = re.compile(
        r"(lost job|medical|hospital|hardship|cannot pay|can't pay|unemployed|crisis|"
        r"naukri|bimari|paise nahi|mushkil|"
        r"नौकरी|बीमारी|पैसे नहीं|मुश्किल|अस्पताल|"
        r"ಕೆಲಸ|ಆಸ್ಪತ್ರೆ|ಹಣ ಇಲ್ಲ|ಕಷ್ಟ|"
        r"வேலை|மருத்துவமனை|பணம் இல்லை|"
        r"ఉద్యోగం|ఆసుపత్రి|డబ్బు లేదు)",
        re.IGNORECASE,
    )
    _PTP_PATTERNS = re.compile(
        r"(will pay|pay by|pay tomorrow|pay next week|promise to pay|send payment|"
        r"kal dunga|de dunga|pay karunga|"
        r"भुगतान|कल दूंगा|दे दूंगा|पैसे भेज|"
        r"ಪಾವತಿ|ನಾಳೆ ಕೊಡುತ್ತೇನೆ|"
        r"செலுத்துவேன்|நாளை தருகிறேன்|"
        r"చెల్లిస్తాను|రేపు ఇస్తాను)",
        re.IGNORECASE,
    )

    def analyze(self, transcript: str, language_id: str | None = None) -> NLPAnalysis:
        detected_lang = language_id or detect_script_language(transcript)
        request_human = bool(self._HUMAN_PATTERNS.search(transcript))
        hardship = bool(self._HARDSHIP_PATTERNS.search(transcript))
        ptp = bool(self._PTP_PATTERNS.search(transcript))

        intent = "general_inquiry"
        if request_human:
            intent = "request_for_human"
        elif hardship:
            intent = "hardship_disclosure"
        elif ptp:
            intent = "promise_to_pay"

        return NLPAnalysis(
            transcript=transcript,
            language_id=detected_lang,
            intent=intent,
            hardship_disclosure=hardship,
            promise_to_pay=ptp,
            request_for_human=request_human,
        )


# ---------------------------------------------------------------------------
# Advanced RAG over Versioned Multilingual Policy KB
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyClause:
    """Versioned, compliance-approved policy chunk."""

    clause_id: str
    version: str
    effective_date: str
    product: str
    language: str
    text: str
    score: float = 1.0


class PolicyKB:
    """Versioned multilingual Policy KB (replace/back with pgvector + BM25 in prod)."""

    def __init__(self, clauses: Sequence[PolicyClause] | None = None) -> None:
        self.clauses: list[PolicyClause] = list(clauses or self._default_clauses())

    @staticmethod
    def _default_clauses() -> list[PolicyClause]:
        return [
            PolicyClause(
                clause_id="POL-AI-01",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text="Disclose clearly at call start that the borrower is speaking with an AI assistant.",
            ),
            PolicyClause(
                clause_id="POL-HARD-02",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text="When hardship is disclosed, offer an empathetic payment restructuring review without pressure.",
            ),
            PolicyClause(
                clause_id="POL-HANDOFF-03",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text="Immediately transfer to a human specialist when distress is detected or a human is requested.",
            ),
            PolicyClause(
                clause_id="POL-PTP-04",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text="Confirm any voluntary promise-to-pay date and amount neutrally without coercive language.",
            ),
            PolicyClause(
                clause_id="POL-BAL-05",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text=(
                    "For balance, outstanding amount, or statement inquiries, state the "
                    "verified amount due from the account record and offer a written "
                    "summary. Never invent or estimate figures."
                ),
            ),
            PolicyClause(
                clause_id="POL-PAY-06",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text=(
                    "For payment options, due dates, instalment plans, or a message about "
                    "a loan, explain the available payment channels and offer a "
                    "restructuring review on request."
                ),
            ),
            PolicyClause(
                clause_id="POL-ACC-07",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="en",
                text=(
                    "For identity, account number, or contact-detail questions, verify the "
                    "borrower against the account on record before confirming any detail."
                ),
            ),
            PolicyClause(
                clause_id="POL-HARD-02-HI",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="hi",
                text="कठिनाई या बीमारी की स्थिति में बिना किसी दबाव के भुगतान पुनर्गठन (restructuring) विकल्प प्रदान करें।",
            ),
            PolicyClause(
                clause_id="POL-HANDOFF-03-HI",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="hi",
                text="तनाव या मानव प्रतिनिधि के अनुरोध पर तुरंत विशेषज्ञ को कॉल ट्रांसफर करें।",
            ),
            PolicyClause(
                clause_id="POL-HARD-02-KN",
                version="v1.1",
                effective_date="2026-11-01",
                product="retail_collections",
                language="kn",
                text="ಕಷ್ಟ ಅಥವಾ ಆರ್ಥಿಕ ತೊಂದರೆ ಇದ್ದಾಗ ಒತ್ತಡವಿಲ್ಲದೆ ಪಾವತಿ ಮರುಹೊಂದಾಣಿಕೆ (restructuring) ಆಯ್ಕೆ ನೀಡಿ.",
            ),
        ]

    def hybrid_search(
        self,
        query: str,
        *,
        language: str = "en",
        min_confidence: float = 0.20,
    ) -> list[PolicyClause]:
        """Language-aware hybrid retrieval with fallback to 'en' & abstain threshold."""
        q_tokens = set(re.findall(r"\w+", query.lower()))
        lang_clauses = [c for c in self.clauses if c.language == language]
        if not lang_clauses and language != "en":
            lang_clauses = [c for c in self.clauses if c.language == "en"]

        scored: list[PolicyClause] = []
        for clause in lang_clauses:
            c_tokens = set(re.findall(r"\w+", clause.text.lower()))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            if overlap >= min_confidence:
                scored.append(
                    PolicyClause(
                        clause_id=clause.clause_id,
                        version=clause.version,
                        effective_date=clause.effective_date,
                        product=clause.product,
                        language=clause.language,
                        text=clause.text,
                        score=overlap,
                    )
                )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored

    _GENERAL_CLAUSE = PolicyClause(
        clause_id="POL-GEN-00",
        version="v1.1",
        effective_date="2026-11-01",
        product="retail_collections",
        language="en",
        text=(
            "For questions not covered by a specific clause, acknowledge the question, "
            "share only verified account facts, and offer a written summary or a human "
            "specialist."
        ),
    )

    def general_clause(self) -> PolicyClause:
        """Always-safe clause that grounds replies when retrieval abstains."""
        return self._GENERAL_CLAUSE


# ---------------------------------------------------------------------------
# Reply Guardrail (Pre-TTS Enforcement: No Pressure + Citation Check)
# ---------------------------------------------------------------------------

class ReplyGuardrail:
    """Blocks coercive/pressure wording and enforces policy clause citations."""

    _PRESSURE_PATTERNS = re.compile(
        r"\b(legal action|arrest|seize|immediately or else|final warning|sue you|penalty now)\b",
        re.IGNORECASE,
    )

    def check(
        self,
        draft: str,
        cited_clauses: Sequence[str],
        safety: SafetyDecision,
    ) -> tuple[bool, str]:
        """Return (allowed, reason). Blocks pressure wording or missing citations."""
        if self._PRESSURE_PATTERNS.search(draft):
            return False, "Blocked: pressure or coercive wording detected"
        if safety.distress_latched and safety.action != SafetyAction.HAND_OFF:
            return False, "Blocked: distress is latched; only handoff is permitted"
        if not cited_clauses:
            return False, "Blocked: reply must cite at least one retrieved policy clause"
        return True, "ok"


def enforce_reply_guardrail(
    draft: str,
    cited_clauses: Sequence[str],
    safety: SafetyDecision,
    guardrail: ReplyGuardrail | None = None,
    *,
    language: str = "en",
) -> tuple[str, bool, str]:
    """Enforce ReplyGuardrail before TTS speaks; substitute safe message if blocked."""
    gr = guardrail or ReplyGuardrail()
    ok, reason = gr.check(draft, cited_clauses, safety)
    if ok:
        return draft, True, reason
    language_fallbacks = {
        "kn": "ನಿಮ್ಮ ಆಯ್ಕೆಗಳನ್ನು ಅಧಿಕೃತ ನೀತಿಯ ಪ್ರಕಾರ ಪರಿಶೀಲಿಸಿ ಸಹಾಯ ಮಾಡುತ್ತೇನೆ.",
        "te": "మీ ఎంపికలను అధికారిక విధానం ప్రకారం పరిశీలించి సహాయం చేస్తాను.",
        "ta": "உங்கள் விருப்பங்களை அதிகாரப்பூர்வ கொள்கையின்படி சரிபார்த்து உதவுகிறேன்.",
        "hi": "मैं आधिकारिक नीति के अनुसार आपके विकल्प देखकर मदद करता हूँ।",
        "ml": "ഔദ്യോഗിക നയമനുസരിച്ച് നിങ്ങളുടെ മാർഗങ്ങൾ പരിശോധിച്ച് സഹായിക്കാം.",
    }
    safe_fallback = (
        language_fallbacks.get(language, "Let me connect you with a human specialist who can review your options calmly.")
        if safety.distress_latched
        else language_fallbacks.get(language, "Let me check our official policy options and share a supportive payment plan.")
    )
    return safe_fallback, False, reason


# ---------------------------------------------------------------------------
# Human-Like Turn-Taking (Floor Controller)
# ---------------------------------------------------------------------------

class FloorState(str, Enum):
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    HANDED_OFF = "handed_off"


@dataclass
class FloorController:
    """Manages turn-taking, adaptive silence, and <200ms barge-in."""

    default_silence_s: float = 0.7
    distress_silence_s: float = 1.8
    barge_in_stop_ms: int = 200
    state: FloorState = FloorState.LISTENING
    pending_draft_discarded: int = 0
    barge_in_count: int = 0

    def end_of_turn_silence_s(self, affect: SmoothedAffectState | None) -> float:
        """Extend silence to 1.5-2.0s when borrower shows distress or hesitation."""
        if affect is None:
            return self.default_silence_s
        if affect.raw.state in (
            EmotionalState.DISTRESSED,
            EmotionalState.STRESSED,
            EmotionalState.HESITANT,
        ) or affect.smoothed_distress >= 0.45:
            return self.distress_silence_s
        return self.default_silence_s

    def on_barge_in(self) -> None:
        """Borrower interrupted during TTS: stop speech within 200ms and listen."""
        if self.state == FloorState.SPEAKING:
            self.barge_in_count += 1
        self.state = FloorState.LISTENING

    def on_borrower_resumed_while_thinking(self) -> None:
        """Discard speculative draft if borrower resumes speaking."""
        if self.state == FloorState.THINKING:
            self.pending_draft_discarded += 1
        self.state = FloorState.LISTENING


# ---------------------------------------------------------------------------
# Meeting Point: Dialogue Manager
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DialogueTurnResult:
    """Combined decision from Left Lane (NLP) + Right Lane (Safety) + RAG."""

    action: SafetyAction
    handoff_required: bool
    cited_clauses: list[str]
    guardrail_passed: bool
    guardrail_reason: str
    abstained: bool
    silence_timeout_s: float
    language_id: str = "en"


class DialogueManager:
    """Single meeting point for the words lane and the voice/affect lane."""

    def __init__(
        self,
        *,
        kb: PolicyKB | None = None,
        guardrail: ReplyGuardrail | None = None,
        floor: FloorController | None = None,
        bus: StreamBus | None = None,
    ) -> None:
        self.kb = kb or PolicyKB()
        self.guardrail = guardrail or ReplyGuardrail()
        self.floor = floor or FloorController()
        self.bus = bus
        self.turn_history: list[dict[str, Any]] = []

    def process_turn(
        self,
        nlp: NLPAnalysis,
        affect: SmoothedAffectState,
        safety: SafetyDecision,
        draft_reply: str = "",
    ) -> DialogueTurnResult:
        """Combine Left Lane (NLP) + Right Lane (Safety) and enforce guardrails."""
        silence_s = self.floor.end_of_turn_silence_s(affect)

        if self.bus is not None:
            self.bus.publish(
                "dialogue_manager.inputs",
                {
                    "intent": nlp.intent,
                    "language_id": nlp.language_id,
                    "safety_action": safety.action.value,
                    "distress_latched": safety.distress_latched,
                    "smoothed_distress": round(affect.smoothed_distress, 4),
                    "uncertainty": round(affect.uncertainty, 4),
                    "silence_timeout_s": silence_s,
                },
            )

        if safety.action == SafetyAction.HAND_OFF:
            self.floor.state = FloorState.HANDED_OFF
            result = DialogueTurnResult(
                action=SafetyAction.HAND_OFF,
                handoff_required=True,
                cited_clauses=["POL-HANDOFF-03"],
                guardrail_passed=True,
                guardrail_reason="Immediate handoff to human console",
                abstained=False,
                silence_timeout_s=silence_s,
                language_id=nlp.language_id,
            )
            self.turn_history.append({"nlp": nlp.intent, "action": result.action.value})
            return result

        query = f"{nlp.intent} {safety.action.value} {nlp.transcript}"
        clauses = self.kb.hybrid_search(query, language=nlp.language_id)
        abstained = not clauses
        if abstained:
            # No specific clause matched. Ground the turn in the always-safe
            # general clause so the agent can still answer conversationally
            # instead of replacing every reply with a canned line.
            clauses = [self.kb.general_clause()]

        cited = [c.clause_id for c in clauses[:2]]
        candidate_reply = draft_reply or clauses[0].text
        ok, reason = self.guardrail.check(candidate_reply, cited, safety)
        if abstained and ok:
            reason = "Grounded in general handling clause (no specific clause matched)"

        if self.bus is not None:
            self.bus.publish(
                "reply_guardrail",
                {"passed": ok, "reason": reason, "cited_clauses": cited},
            )

        self.turn_history.append({"nlp": nlp.intent, "action": safety.action.value})
        return DialogueTurnResult(
            action=safety.action,
            handoff_required=False,
            cited_clauses=cited,
            guardrail_passed=ok,
            guardrail_reason=reason,
            abstained=abstained,
            silence_timeout_s=silence_s,
            language_id=nlp.language_id,
        )


@dataclass(frozen=True)
class AgentWhisperCard:
    """Human-Agent Console Whisper Card generated on handoff (Section 4)."""

    call_id: str
    borrower_language: str
    distress_indicators: list[str]
    hardship_context: str
    relevant_policy_clauses: list[str]
    latch_reason: str


def build_whisper_card(
    call_id: str,
    nlp: NLPAnalysis,
    affect: SmoothedAffectState,
    safety: SafetyDecision,
    cited_clauses: Sequence[str],
) -> AgentWhisperCard:
    """Build an Agent Whisper Card so the borrower never has to repeat themselves."""
    indicators: list[str] = [f"state={affect.raw.state.value}"]
    if affect.smoothed_distress >= 0.45:
        indicators.append(f"distress={affect.smoothed_distress:.2f}")
    if affect.raw.non_speech.sobbing:
        indicators.append("sobbing")
    if affect.raw.non_speech.trembling_breath:
        indicators.append("trembling_breath")
    if affect.raw.non_speech.sighing:
        indicators.append("sighing")

    hardship_ctx = (
        f"Hardship disclosed ({nlp.intent}): {nlp.transcript[:160]}"
        if nlp.hardship_disclosure
        else f"Intent={nlp.intent}: {nlp.transcript[:160]}"
    )
    return AgentWhisperCard(
        call_id=call_id,
        borrower_language=nlp.language_id,
        distress_indicators=indicators,
        hardship_context=hardship_ctx,
        relevant_policy_clauses=list(cited_clauses),
        latch_reason=safety.reason,
    )


# ---------------------------------------------------------------------------
# Post-Call Report Generator (REA Evidence -> Archive)
# ---------------------------------------------------------------------------

def generate_post_call_report(bus: StreamBus) -> dict[str, Any]:
    """Assemble the post-call audit report from ordered StreamBus events."""
    events = bus.replay()
    handoffs = [
        e for e in events if e.payload.get("safety_action") == SafetyAction.HAND_OFF.value
    ]
    guardrail_blocks = [
        e
        for e in events
        if e.stage in ("reply_guardrail", "reply_guardrail.out")
        and not e.payload.get("passed", True)
    ]
    languages = sorted(
        {
            str(e.payload["language_id"])
            for e in events
            if "language_id" in e.payload
        }
    )
    return {
        "call_id": bus.call_id,
        "languages_detected": languages,
        "total_events": len(events),
        "handoff_triggered": bool(handoffs),
        "guardrail_blocks": len(guardrail_blocks),
        "events": [
            {
                "seq": e.seq,
                "stage": e.stage,
                "timestamp": e.timestamp,
                "payload": e.payload,
            }
            for e in events
        ],
    }


__all__: Sequence[str] = [
    "AgentWhisperCard",
    "CallEvent",
    "DialogueManager",
    "DialogueTurnResult",
    "FloorController",
    "FloorState",
    "JSONLEventStore",
    "NLPAnalysis",
    "PolicyClause",
    "PolicyKB",
    "ReplyGuardrail",
    "SimpleNLPAnalyzer",
    "StreamBus",
    "build_whisper_card",
    "detect_script_language",
    "enforce_reply_guardrail",
    "generate_post_call_report",
]
