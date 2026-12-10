"""Core voice agent — Production Global + Indian Multilingual Collections Assistant.

Implements the two-lane, content-invariant architecture for Debt Collections
(Problem 1: Paralinguistic State Detection from Voice):
  - Left Lane (Words): Silero VAD + Deepgram Multilingual STT -> SimpleNLPAnalyzer
  - Right Lane (Voice): Real-time AudioTurnBuffer -> AcousticAffectModel (raw audio
                        only, 500 ms budget) -> AffectSmoother -> SafetyEngine (latched)
  - Meeting Point: DialogueManager -> Hybrid Policy RAG -> ReplyGuardrail
                   -> Cartesia Sonic TTS -> FloorController (<200 ms barge-in)
  - REA Evidence: StreamBus + JSONLEventStore records every stage for audit reports.
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import re
import time
from typing import Optional

from livekit import agents, rtc
from livekit.agents import llm
from livekit.agents.voice import Agent
from livekit.agents.voice.agent_session import (
    AgentSession,
    EndpointingOptions,
    TurnHandlingOptions,
    get_job_context,
)
from livekit.agents.voice.room_io import RoomInputOptions, RoomOutputOptions
from livekit.plugins import cartesia, deepgram, openai, silero

from .config import Settings
from dataclasses import asdict
from .dialogue import (
    AgentWhisperCard,
    DialogueManager,
    DialogueTurnResult,
    FloorController,
    FloorState,
    JSONLEventStore,
    SimpleNLPAnalyzer,
    StreamBus,
    build_whisper_card,
    detect_script_language,
    enforce_reply_guardrail,
    generate_post_call_report,
)
from .paralinguistics import (
    AcousticAffectModel,
    AcousticFrame,
    AffectSmoother,
    BaselineAcousticAffectModel,
    SafetyAction,
    SafetyDecision,
    SafetyEngine,
)
from .memory import CallMemory, memory_key
from .phone import SIPPhone
from .plugins import build_llm, build_stt, build_tts, build_vad
from .language import (
    LANGUAGE_NAMES,
    detect_language_request,
    is_confusable_language,
    language_instruction,
    reply_language_ok,
    script_language,
    should_lock_language,
)

logger = logging.getLogger(__name__)

# Groq's free tier allows about 8k tokens per minute and every turn resends the
# whole chat, so a long call would rate-limit itself. Older turns are already
# summarised by the cross-call memory, so only the recent ones are replayed.
_MAX_HISTORY_ITEMS = 10

# End of a spoken sentence in English and the main Indic scripts.
_SENTENCE_END = re.compile(r"[.!?।॥؟]+[\"'”’)\]]?\s+|\n+")

# Dots inside these must not end a sentence ("Rs. 5,000", "Mr. Ramesh").
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "rs", "inr", "no", "vs", "etc", "e.g", "i.e", "approx",
}

# Used only when the model returns nothing usable, so a silent turn never
# follows a caller's question.
_EMPTY_REPLY_FALLBACK = {
    "en": "Sorry, I did not catch that. Could you say it once more, please?",
    "hi": "माफ़ कीजिए, मैं समझ नहीं पाया। कृपया एक बार फिर बोलिए।",
    "ta": "மன்னிக்கவும், எனக்கு புரியவில்லை. தயவுசெய்து மீண்டும் சொல்லுங்கள்.",
    "te": "క్షమించండి, నాకు అర్థం కాలేదు. దయచేసి మళ్లీ చెప్పండి.",
    "kn": "ಕ್ಷಮಿಸಿ, ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಇನ್ನೊಮ್ಮೆ ಹೇಳಿ.",
    "ml": "ക്ഷമിക്കണം, എനിക്ക് മനസ്സിലായില്ല. ഒന്നുകൂടി പറയാമോ?",
}

_LANGUAGE_NAMES = LANGUAGE_NAMES

# Common LLM Hindi/Tamil errors that break natural-sounding replies.
# Applied before TTS so the caller never hears a typo or mixed-script phrase.
_REPLY_CORRECTIONS: dict[str, list[tuple[str, str]]] = {
    "hi": [
        # LLM sometimes writes "गुटर" instead of "चिंता" (worry)
        ("गुटर न करें", "चिंता न करें"),
        ("गुटर", "चिंता"),
        # Hinglish leakage
        ("स्पेशल पेमेंट प्लान", "छोटी किस्तों की योजना"),
        ("स्पेशल प्लान", "छोटी किस्तों की योजना"),
        ("हoy में", "आज"),
        ("आज में", "आज"),
        ("असली एजेंट", "मानव एजेंट"),
        ("रियल एजेंट", "मानव एजेंट"),
        # Grammar fixes
        ("कर सकत हूँ", "कर सकता हूँ"),
        ("कर सकती हूँ", "कर सकता हूँ"),
    ],
    "ta": [
        # LLM sometimes transliterates English "sorry" instead of Tamil
        ("சாரிங்கள்", "மன்னிக்கவும்"),
        # STT/LLM confusion between similar Tamil words
        ("தவளை", "தவணை"),
        ("தவளிளைக்", "தவணையை"),
    ],
    "en": [
        # Avoid robotic phrasing
        ("I am an AI assistant", "I'm an AI assistant"),
    ],
    "kn": [
        # qwen sometimes emits a nonsense filler ("ಮಂಡೆ" = head) instead of a
        # natural "okay". Keep the observed bad phrases out of the caller's ear.
        ("ಮಂಡೆ ಮಂಡೆ", "ಸರಿ ಸರಿ"),
        ("ಮಂಡೆ", "ಸರಿ"),
        ("ಸೆಂಟ್ರಿಲ್ ಟೀಮ್", "ಸೀನಿಯರ್ ತಂಡ"),
        ("ಸ್ಟ್ಯಾಂಡರ್ರ್ಡ್ ಪ್ರೊಸೀಡರ್", "ನಿಯಮದ ಪ್ರಕಾರ"),
        ("ಭರ್ಜಾರಿ", "ಚೆನ್ನಾಗಿದೆ"),
    ],
    "te": [
        # Repeated affirmations and invented English team names.
        ("అవును అవును", "అవునండి"),
        ("సెంట్రిల్ టీమ్", "సీనియర్ టీమ్"),
        ("రామేష్ భర్యా", "రమేష్ గారు"),
    ],
    "ml": [
        ("കാര്യമില്ല", "കുഴപ്പമില്ല"),
    ],
}


def _correct_reply(reply: str, lang: str) -> str:
    """Fix common LLM errors in the reply before TTS speaks it."""
    corrections = _REPLY_CORRECTIONS.get(lang, [])
    corrected = reply
    for wrong, right in corrections:
        corrected = corrected.replace(wrong, right)
    return corrected


def _reply_has_foreign_indic_script(text: str, language: str) -> bool:
    """Whether a reply is written in the wrong language for ``language``.

    Delegates to :func:`calling_agent.language.reply_language_ok`, which also
    catches a fully English answer to an Indian-language caller - the old
    Indic-only comparison let those through.
    """
    return not reply_language_ok(text, language)


def _pop_sentence(text: str) -> tuple[str | None, str]:
    """Split off the first finished sentence, or return ``(None, text)``.

    Only a full sentence is released so the TTS never speaks half a clause, but
    releasing it early is what removes a whole LLM completion from the delay
    before the caller hears anything.
    """
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        if end < 20:  # "Yes." alone is not worth a separate synthesis call
            continue
        head = text[: match.start()]
        word = head.rsplit(None, 1)[-1].lower().strip("\"'(") if head.strip() else ""
        if word in _ABBREVIATIONS:
            continue
        # Keep the trailing whitespace: the TTS sentence tokenizer needs it to
        # see the boundary, otherwise "Ramesh.We can" is read as one sentence
        # and the whole reply is synthesized as a single request.
        return text[:end], text[end:]
    return None, text


def _trim_history(chat_ctx: llm.ChatContext) -> llm.ChatContext:
    """Keep only real user/assistant turns; discard AgentConfigUpdate etc.

    Groq's free tier re-sends the whole chat every turn and has ~8k tokens/min.
    Older turns are summarised by cross-call memory, so only the recent ones
    matter. The context also carries AgentConfigUpdate items (no role, no
    text_content); slicing those into the context used to crash the LLM node
    or leave it with a half-finished turn, which made it emit one-word
    fragments ("You", "I", "Is").
    """
    items = list(chat_ctx.items)

    # Separate system prompt from conversation items
    system = [item for item in items if getattr(item, "role", "") == "system"][:1]

    # Keep only genuine user/assistant messages
    turns = [
        item for item in items if getattr(item, "role", "") in ("user", "assistant")
    ]
    if len(turns) <= _MAX_HISTORY_ITEMS:
        return llm.ChatContext(items=system + turns)

    # Keep only the most recent _MAX_HISTORY_ITEMS turns
    tail = turns[-_MAX_HISTORY_ITEMS:]
    # Never start on a dangling assistant line – trim from the front until
    # we hit a user message.
    while tail and getattr(tail[0], "role", "") != "user":
        tail.pop(0)
    return llm.ChatContext(items=system + tail)

# LiveKit data topic used by the demo page's text fallback (when no mic is available).
TEXT_CHAT_TOPIC = "calling.chat"


class AudioTurnBuffer:
    """Bounded ring buffer capturing real-time caller PCM bytes per turn."""

    def __init__(self, max_bytes: int = 32000 * 4) -> None:
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._max_bytes = max_bytes

    def push(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        self._chunks.append(pcm_bytes)
        self._size += len(pcm_bytes)
        while self._size > self._max_bytes and self._chunks:
            removed = self._chunks.popleft()
            self._size -= len(removed)

    def drain_frame(self, sample_rate_hz: int = 8000) -> AcousticFrame:
        data = b"".join(self._chunks)
        self._chunks.clear()
        self._size = 0
        duration_ms = int((len(data) / max(1, sample_rate_hz * 2)) * 1000)
        return AcousticFrame(
            pcm_bytes=data,
            sample_rate_hz=sample_rate_hz,
            duration_ms=duration_ms,
        )


class CallingAgent(Agent):
    """Production Voice-Aware Collections Agent for LiveKit rooms and global SIP calls."""

    def __init__(
        self,
        *,
        stt: deepgram.STT,
        llm: openai.LLM,
        tts: cartesia.TTS,
        vad: silero.VAD,
        instructions: str | None = None,
        sip_phone_number: Optional[str] = None,
        sip_trunk_id: Optional[str] = None,
        sip_handoff_number: Optional[str] = None,
        sip_phone: Optional[SIPPhone] = None,
        affect_model: Optional[AcousticAffectModel] = None,
        distress_threshold: float = 0.70,
        store_raw_audio: bool = False,
        event_store_dir: str = "evidence_store",
        memory: CallMemory | None = None,
    ) -> None:
        self._base_instructions = instructions or (
            "You are a polite, empathetic AI debt collections assistant supporting "
            "global and Indian languages. Disclose that you are an AI, never use "
            "pressure wording, and offer a human handoff whenever distress appears. "
            "Keep every spoken reply to one or two short sentences."
        )
        super().__init__(
            instructions=self._base_instructions,
            stt=stt,
            llm=llm,
            tts=tts,
            vad=vad,
        )

        self._sip_phone_number = sip_phone_number
        self._sip_trunk_id = sip_trunk_id
        self._sip_handoff_number = sip_handoff_number
        self._sip_phone = sip_phone
        self._store_raw_audio = store_raw_audio
        self._room: Optional[rtc.Room] = None
        self._caller_identity: Optional[str] = None
        # Kept so an empty model reply can still apologise in the caller's language.
        self._last_language = "en"
        # The language the caller chose for this call. Once set, the recogniser,
        # the model and the voice are all forced into it: Whisper cannot tell
        # Kannada from Telugu on short turns, so guessing every turn is unsafe.
        self._locked_language: str | None = None
        self._language_changed_this_turn = False
        # Consecutive turns that produced the same script, used to confirm a
        # language from short utterances before locking the call.
        self._script_votes: dict[str, int] = {}
        self._last_transcript = ""
        self._turns_seen = 0
        # The "which language?" line is said at most once, so a caller who
        # ignores it never hears the same prompt twice.
        self._menu_shown = False
        self._stt_languages: dict[str, str] = {}
        self._session: Optional[AgentSession] = None
        self._memory = memory or CallMemory()
        self._memory_key: Optional[str] = None
        self._recalled_memory = ""
        self._audio_tasks: list[asyncio.Task[None]] = []
        self._consumed_track_sids: set[str] = set()
        self.audio_buffer = AudioTurnBuffer()

        # Two-lane + durable REA evidence state
        self.event_store = JSONLEventStore(base_dir=event_store_dir)
        self.bus = StreamBus(call_id="pending", store=self.event_store)
        self.affect_model: AcousticAffectModel = (
            affect_model or BaselineAcousticAffectModel()
        )
        self.affect_smoother = AffectSmoother()
        self.safety_engine = SafetyEngine(distress_threshold=distress_threshold)
        self.nlp_analyzer = SimpleNLPAnalyzer()
        self.floor_controller = FloorController()
        self.dialogue_manager = DialogueManager(
            floor=self.floor_controller,
            bus=self.bus,
        )
        self.latest_whisper_card: Optional[AgentWhisperCard] = None
        self._latest_safety: Optional[SafetyDecision] = None
        self._latest_cited_clauses: list[str] = []
        self._turn_at: Optional[float] = None

    @property
    def sip_phone_number(self) -> Optional[str]:
        return self._sip_phone_number

    @property
    def caller_identity(self) -> Optional[str]:
        return self._caller_identity

    async def _consume_audio_track(self, track: rtc.Track) -> None:
        """Stream incoming caller audio frames into the real-time turn buffer."""
        # Ask LiveKit for 8 kHz telephony PCM16 so the affect model receives
        # the format it was written for.
        stream = rtc.AudioStream(track, sample_rate=8000)
        async for event in stream:
            self.audio_buffer.push(bytes(event.frame.data))

    def _start_audio_task(self, track: rtc.Track) -> None:
        """Start one consumer per subscribed track (idempotent by track SID)."""
        sid = track.sid
        if not sid or sid in self._consumed_track_sids:
            return
        self._consumed_track_sids.add(sid)
        self._audio_tasks.append(asyncio.create_task(self._consume_audio_track(track)))

    async def _handle_text_packet(self, packet: rtc.DataPacket) -> None:
        """Handle a typed caller message (fallback when no microphone is available).

        The words lane processes the text normally; the voice lane receives the
        buffered audio for this turn (empty for typed input, so affect abstains).
        """
        if packet.topic not in (TEXT_CHAT_TOPIC, "lk.chat"):
            return
        sender = packet.participant.identity if packet.participant is not None else None
        if self._caller_identity and sender and sender != self._caller_identity:
            return
        if sender:
            self._caller_identity = sender
        try:
            text = packet.data.decode("utf-8").strip()
        except UnicodeDecodeError:
            return
        if not text or self._session is None:
            return

        self.floor_controller.state = FloorState.THINKING
        frame = self.audio_buffer.drain_frame(sample_rate_hz=8000)
        self._remember("caller", text)
        turn_result = self.evaluate_turn(text, frame)
        logger.info(
            "Text turn from %s | lang=%s | action=%s | handoff=%s | cited=%s",
            sender or "unknown",
            turn_result.language_id,
            turn_result.action.value,
            turn_result.handoff_required,
            turn_result.cited_clauses,
        )
        if turn_result.handoff_required and self._sip_handoff_number:
            await self.transfer_to_sip(self._sip_handoff_number)
        self.floor_controller.state = FloorState.SPEAKING
        try:
            await self._session.generate_reply(user_input=text)
        except RuntimeError:
            logger.warning("Typed turn dropped: the agent session is no longer running")

    async def on_enter(self) -> None:
        """Called when the agent enters the room (Ingress & Consent Gateway)."""
        ctx = get_job_context()
        if ctx is not None:
            self._room = ctx.room
            self.bus.call_id = ctx.job.id or self._room.name

            @self._room.on("track_subscribed")
            def _on_track_subscribed(
                track: rtc.Track,
                publication: rtc.RemoteTrackPublication,
                participant: rtc.RemoteParticipant,
            ) -> None:
                if track.kind == rtc.TrackKind.KIND_AUDIO:
                    self._caller_identity = participant.identity
                    self._start_audio_task(track)
                    asyncio.create_task(self._refresh_memory())

            @self._room.on("data_received")
            def _on_data_received(packet: rtc.DataPacket) -> None:
                # Text fallback for browsers/environments without microphone access.
                asyncio.create_task(self._handle_text_packet(packet))

            # The caller (and their audio track) is usually already subscribed by
            # the time on_enter runs, so `track_subscribed` alone would miss it.
            for participant in self._room.remote_participants.values():
                for publication in participant.track_publications.values():
                    track = publication.track
                    if track is not None and track.kind == rtc.TrackKind.KIND_AUDIO:
                        self._caller_identity = participant.identity
                        self._start_audio_task(track)

            if self._session is not None:
                self._session.on("agent_state_changed", self._on_agent_state_changed)

            # Recall what this caller said last time (computed after the track
            # scan so the caller identity is known; Discord falls back to the
            # channel id because a fresh room is used per run).
            await self._refresh_memory()

            self.bus.publish(
                "ingress_gateway",
                {
                    "room_name": self._room.name,
                    "job_id": ctx.job.id,
                    "raw_audio_stored": self._store_raw_audio,
                    "ai_disclosed": True,
                },
            )
            logger.info(
                "CallingAgent entered room %s (job %s, raw_audio=%s)",
                self._room.name,
                ctx.job.id,
                self._store_raw_audio,
            )

        if self._session is not None:
            self.floor_controller.state = FloorState.SPEAKING
            returning = bool(self._memory_key and self._memory.has_history(self._memory_key))
            greeting = (
                "Hello again, this is the collections team. I still have our last "
                "conversation on record. Shall we continue in the same language?"
                if returning
                else (
                    "Namaste, this is the collections team. I'm an AI assistant, so "
                    "you can ask for a human any time. I can speak English, Hindi, "
                    "Tamil, Telugu, Kannada or Malayalam. Which language would you "
                    "prefer?"
                )
            )
            await self._session.say(greeting)
            self.floor_controller.state = FloorState.LISTENING

    def _remember(self, role: str, text: str) -> None:
        """Persist one turn so the next call can recall it."""
        if not text or not text.strip() or self._memory_key is None:
            return
        self._memory.remember(self._memory_key, role, text)

    async def _refresh_memory(self) -> None:
        """(Re)compute the memory key and replay history into the instructions.

        The caller identity often arrives after ``on_enter`` (the participant
        publishes its track a moment later), so this runs again on the first
        subscribed track and upgrades a room-based key to the caller's key.
        """
        room_name = self._room.name if self._room is not None else ""
        key = memory_key(room_name, self._caller_identity)
        if key == self._memory_key:
            return
        self._memory_key = key
        recalled = self._memory.prompt_block(key)
        self._recalled_memory = recalled
        if recalled:
            await self._apply_turn_instructions()
            logger.info(
                "Recalled %d previous turns for %s",
                len(self._memory.load(key)),
                key,
            )

    def evaluate_turn(
        self,
        transcript: str,
        audio_frame: AcousticFrame,
        *,
        language_id: str | None = None,
    ) -> DialogueTurnResult:
        """Run both lanes independently and meet at DialogueManager."""
        # Left lane (words only)
        nlp = self.nlp_analyzer.analyze(transcript, language_id=language_id)
        self.bus.publish(
            "left_lane.nlp",
            {
                "intent": nlp.intent,
                "language_id": nlp.language_id,
                "hardship": nlp.hardship_disclosure,
                "promise_to_pay": nlp.promise_to_pay,
                "request_for_human": nlp.request_for_human,
            },
        )

        # Right lane (voice only — never sees transcript)
        raw_affect = self.affect_model.predict(audio_frame)
        smoothed = self.affect_smoother.update(raw_affect)
        safety = self.safety_engine.evaluate(
            smoothed,
            request_for_human=nlp.request_for_human,
            hardship_disclosure=nlp.hardship_disclosure,
        )
        self.bus.publish(
            "right_lane.safety",
            {
                "state": raw_affect.state.value,
                "arousal": round(smoothed.smoothed_arousal, 4),
                "valence": round(smoothed.smoothed_valence, 4),
                "distress": round(smoothed.smoothed_distress, 4),
                "uncertainty": round(smoothed.uncertainty, 4),
                "vocal_confidence": round(raw_affect.vocal_confidence, 4),
                "action": safety.action.value,
                "distress_latched": safety.distress_latched,
            },
        )

        result = self.dialogue_manager.process_turn(nlp, smoothed, safety)
        self._latest_safety = safety
        self._latest_cited_clauses = list(result.cited_clauses)
        if result.handoff_required:
            card = build_whisper_card(
                self.bus.call_id,
                nlp,
                smoothed,
                safety,
                result.cited_clauses,
            )
            self.latest_whisper_card = card
            self.bus.publish("human_console.whisper_card", asdict(card))
        return result

    async def on_user_turn_completed(
        self,
        turn_ctx: llm.ChatContext,
        new_message: llm.ChatMessage,
    ) -> None:
        """Called when the user finishes speaking, before the LLM responds."""
        transcript = new_message.text_content or ""
        self._last_transcript = transcript.strip()
        if not transcript.strip():
            # Noise or a clipped word: stay silent and keep listening rather
            # than answering something that was never said.
            return

        self._remember("caller", transcript)
        self._turn_at = time.monotonic()
        self._turns_seen += 1
        self.floor_controller.state = FloorState.THINKING
        frame = self.audio_buffer.drain_frame(sample_rate_hz=8000)
        turn_result = self.evaluate_turn(transcript, frame)
        self._language_changed_this_turn = await self._resolve_language(
            transcript,
            stt_language=(
                self._stt_languages.pop(new_message.id, None)
                or getattr(new_message, "language", None)
                or getattr(new_message, "language_id", None)
            ),
        )
        await self._apply_turn_instructions()

        logger.info(
            "Turn from %s | heard=%r | lang=%s | locked=%s | action=%s | handoff=%s | silence=%.1fs | cited=%s",
            self._caller_identity or "unknown",
            transcript[:120],
            turn_result.language_id,
            self._locked_language or "-",
            turn_result.action.value,
            turn_result.handoff_required,
            turn_result.silence_timeout_s,
            turn_result.cited_clauses,
        )

        if turn_result.handoff_required and self._sip_handoff_number:
            await self.transfer_to_sip(self._sip_handoff_number)

    async def _resolve_language(self, transcript: str, *, stt_language: str | None) -> bool:
        """Decide the reply language for this call. Returns True if it changed.

        Order of authority:

        1. An explicit choice ("Kannada", "speak in Tamil", "ಕನ್ನಡ") always
           wins and locks the call, even if the detector heard something else.
        2. A language already locked earlier in the call stays locked.
        3. Otherwise the transcript's own script decides - but only when there
           is enough of it. Whisper writes 1.5 s of Kannada as Telugu, so a
           short clip is announced to the model as an unsure guess and is not
           allowed to lock the call.
        """
        previous = self._last_language

        requested = detect_language_request(transcript)
        if requested:
            if requested != self._locked_language:
                logger.info(
                    "Caller chose %s (%s) - locking the call to it",
                    requested,
                    _LANGUAGE_NAMES.get(requested, requested),
                )
                self._locked_language = requested
                await self._sync_stt_language(requested)
            self._last_language = requested
            return requested != previous

        if self._locked_language:
            # Ignore the detector entirely while locked: it is the least
            # reliable signal we have, and the caller already told us.
            self._last_language = self._locked_language
            return False

        script_lang, evidence = script_language(transcript)
        if script_lang:
            # Count agreeing turns; reset the others so votes cannot pile up
            # across a conversation in different languages.
            for other in list(self._script_votes):
                if other != script_lang:
                    del self._script_votes[other]
            self._script_votes[script_lang] = self._script_votes.get(script_lang, 0) + 1
            votes = self._script_votes[script_lang]
        else:
            votes = 0

        if should_lock_language(script_lang, evidence, votes):
            logger.info(
                "Locking call to %s from %d script characters (%d agreeing turn(s))",
                script_lang,
                evidence,
                votes,
            )
            self._locked_language = script_lang
            await self._sync_stt_language(script_lang)
            self._last_language = script_lang
            return script_lang != previous

        detected = detect_script_language(transcript, stt_language=stt_language)[:2]
        self._last_language = detected
        if is_confusable_language(detected) and evidence < 24:
            # e.g. Whisper called a short Kannada clip "Telugu". Reply in the
            # guess but do not lock, so the next full sentence can correct it.
            logger.info(
                "Unconfirmed %s guess from a short transcript (%d script chars, %d vote(s)); not locking",
                detected,
                evidence,
                votes,
            )
        return detected != previous

    async def _sync_stt_language(self, language: str) -> None:
        """Force the recogniser into ``language`` for the rest of the call.

        Forcing the language is what makes the transcript come out in the right
        script; only the *choice* of language was unreliable. Failures here are
        logged, never raised: a call must keep working even if the STT plugin
        does not support runtime options.
        """
        stt = getattr(self, "stt", None)
        update = getattr(stt, "update_options", None)
        if update is None:
            logger.debug("STT does not support runtime language switching")
            return
        try:
            update(language=language)
        except Exception as exc:
            logger.warning("could not force STT language %s: %s", language, str(exc)[:160])
            return
        logger.info(
            "STT now transcribing in %s (%s)",
            language,
            _LANGUAGE_NAMES.get(language, language),
        )
        tts = getattr(self, "tts", None)
        pin = getattr(tts, "set_language", None)
        if pin is not None:
            try:
                pin(language)
            except Exception:
                logger.debug("could not pin the TTS voice to %s", language, exc_info=True)

    async def _apply_turn_instructions(self) -> None:
        """Refresh model guidance while retaining memory and the active language."""
        rule = language_instruction(
            self._last_language, locked=self._locked_language is not None
        )
        if self._language_changed_this_turn:
            name = _LANGUAGE_NAMES.get(self._last_language, "English")
            rule += (
                f" The caller just chose {name}, so open with one short, warm "
                f"sentence in {name} acknowledging it, then continue helping."
            )
        sections = [self._base_instructions, rule]
        if self._recalled_memory:
            sections.append(self._recalled_memory)
        await self.update_instructions("\n\n".join(sections))

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: object,
    ):
        """Buffer the full reply, then speak it as one complete message.

        The old sentence-by-sentence streaming handed each sentence to TTS as
        a separate request, which created gaps between sentences and made the
        voice sound chopped up ("one word at a time"). qwen3.8-27b answers in
        ~0.2 s, so buffering the full draft costs almost nothing and gives the
        caller a smooth, complete sentence every time.
        """
        t0 = time.monotonic()
        chat_ctx = _trim_history(chat_ctx)
        safety = self._latest_safety

        if safety is not None and safety.action == SafetyAction.HAND_OFF:
            # Do not let the LLM improvise during a latched handoff.
            async for _chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):  # type: ignore[arg-type]
                pass
            line = (
                "I hear that this is stressful, and I am connecting you to a "
                "human specialist right now."
            )
            line = self._translate_fixed_safety_line(line, self._last_language)
            self._remember("agent", line)
            yield line
            return

        if not self._last_transcript:
            logger.info("Empty transcript; staying silent instead of guessing")
            return

        menu = self._language_menu_line()
        if menu is not None:
            logger.info("Asking for the language again (opening answer was too short)")
            self._remember("agent", menu)
            yield menu
            return

        draft: list[str] = []
        try:
            async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):  # type: ignore[arg-type]
                delta = ""
                if isinstance(chunk, str):
                    delta = chunk
                elif isinstance(chunk, llm.ChatChunk) and chunk.delta:
                    delta = chunk.delta.content or ""
                if not delta:
                    continue
                draft.append(delta)
        except Exception as exc:
            # Both OpenRouter and Groq can be rate-limited. Never leave the
            # caller in silence - apologise in their language instead.
            logger.warning(
                "LLM call failed: %s; replying in caller language",
                str(exc)[:200],
            )

        reply = "".join(draft).strip()
        first_at = time.monotonic() - t0

        if not reply:
            # An empty draft would otherwise be pure silence after a question.
            reply = _empty_reply_fallback(self._last_language)
            logger.warning(
                "LLM returned no usable text; apologising in %s",
                self._last_language,
            )

        if not reply_language_ok(reply, self._last_language):
            reply = await self._ensure_reply_language(
                chat_ctx, tools, model_settings, reply
            )

        if safety is not None:
            reply, allowed, reason = enforce_reply_guardrail(
                reply, self._latest_cited_clauses, safety, language=self._last_language
            )
            self.bus.publish(
                "reply_guardrail.out",
                {
                    "passed": allowed,
                    "reason": reason,
                    "cited_clauses": self._latest_cited_clauses,
                },
            )

        self._remember("agent", reply)
        logger.info(
            "LLM reply in %.2fs (messages=%d, prompt_chars=%d, chars=%d)",
            time.monotonic() - t0,
            len(chat_ctx.items),
            sum(len(getattr(item, "text_content", None) or "") for item in chat_ctx.items),
            len(reply),
        )

        # Fix common LLM language errors before TTS speaks (typos, mixed-script,
        # transliterated words) so the caller always hears clean natural speech.
        corrected = _correct_reply(reply, self._last_language)
        if corrected != reply:
            logger.info(
                "reply corrected (%s): %r -> %r",
                self._last_language,
                reply[:60],
                corrected[:60],
            )
            self._remember("agent", corrected)
        yield corrected

    def _language_menu_line(self) -> str | None:
        """Re-ask for the language when the opening answer was too short to read.

        A bare "Telugu" is an 0.8 s clip, and Whisper turns that into nonsense
        ("Telle beau"). Replaying a fixed, clear menu is far better than letting
        the model invent an answer in a language the caller never chose.
        """
        if self._locked_language is not None or self._turns_seen > 2:
            return None
        if self._menu_shown:
            return None
        if self._last_language != "en":
            return None
        words = [word for word in self._last_transcript.split() if word]
        if len(words) > 4:
            return None
        self._menu_shown = True
        return (
            "Sorry, I missed that. Please tell me the language you prefer - "
            "English, Hindi, Tamil, Telugu, Kannada or Malayalam - or simply "
            "start speaking."
        )

    async def _draft_once(self, chat_ctx, tools, model_settings) -> str:
        """Run one non-streaming draft through the default LLM node."""
        parts: list[str] = []
        try:
            async for chunk in Agent.default.llm_node(  # type: ignore[arg-type]
                self, chat_ctx, tools, model_settings
            ):
                if isinstance(chunk, str):
                    parts.append(chunk)
                elif isinstance(chunk, llm.ChatChunk) and chunk.delta:
                    parts.append(chunk.delta.content or "")
        except Exception as exc:
            logger.warning("LLM draft failed: %s", str(exc)[:160])
        return "".join(parts).strip()

    async def _ensure_reply_language(
        self, chat_ctx, tools, model_settings, reply: str
    ) -> str:
        """Repair a reply that came back in the wrong language.

        Two cheap repairs before giving up: regenerate with a strict directive,
        then translate the draft we already have. The apology is the last resort
        because it is a worse answer than a correctly translated one.
        """
        language = self._last_language
        name = _LANGUAGE_NAMES.get(language, "English")
        logger.warning(
            "Reply drafted in the wrong language for %s (%r); repairing",
            language,
            reply[:60],
        )

        retry_ctx = chat_ctx.copy()
        retry_ctx.add_message(
            role="system",
            content=(
                f"LANGUAGE CORRECTION: the previous draft was not in {name}. Write "
                f"the whole answer again in {name} ({language}), using its native "
                "script, with no English sentence and no other Indian language. "
                "Keep the meaning and keep it to two short spoken sentences."
            ),
        )
        retried = await self._draft_once(retry_ctx, tools, model_settings)
        if retried and reply_language_ok(retried, language):
            logger.info("Language correction succeeded for %s", language)
            return retried

        source = retried or reply
        translate_ctx = chat_ctx.copy()
        translate_ctx.add_message(
            role="system",
            content=(
                f"Translate the text below into {name} exactly, keeping its meaning, "
                f"tone and length. Answer with the {name} text only, written in its "
                f"native script.\n\n{source}"
            ),
        )
        translated = await self._draft_once(translate_ctx, tools, model_settings)
        if translated and reply_language_ok(translated, language):
            logger.info("Translated the reply into %s instead of dropping it", language)
            return translated

        logger.warning(
            "Could not repair the reply language for %s; using localized clarification",
            language,
        )
        return _empty_reply_fallback(language)

    @staticmethod
    def _translate_fixed_safety_line(line: str, language: str) -> str:
        """Use localized, fixed safety copy for the handoff path."""
        localized = {
            "kn": "ನಿಮಗೆ ಇದು ಒತ್ತಡವಾಗಿರುವುದು ನನಗೆ ಅರ್ಥವಾಗುತ್ತದೆ. ಈಗಲೇ ನಿಮ್ಮನ್ನು ಮಾನವ ಪ್ರತಿನಿಧಿಗೆ ಸಂಪರ್ಕಿಸುತ್ತಿದ್ದೇನೆ.",
            "te": "ఇది మీకు ఒత్తిడిగా ఉందని అర్థం చేసుకుంటున్నాను. ఇప్పుడు మిమ్మల్ని మానవ ప్రతినిధికి కలుపుతున్నాను.",
            "ta": "இது உங்களுக்கு மனஅழுத்தமாக இருப்பதைப் புரிந்துகொள்கிறேன். இப்போது உங்களை மனித பிரதிநிதியுடன் இணைக்கிறேன்.",
            "hi": "मैं समझता हूँ कि यह आपके लिए तनावपूर्ण है। अभी आपको एक मानव प्रतिनिधि से जोड़ रहा हूँ।",
            "ml": "ഇത് നിങ്ങൾക്ക് സമ്മർദ്ദമാണെന്ന് മനസ്സിലാക്കുന്നു. ഇപ്പോൾ നിങ്ങളെ ഒരു മനുഷ്യ പ്രതിനിധിയുമായി ബന്ധിപ്പിക്കുകയാണ്.",
        }
        return localized.get(language, line)

    def _on_agent_state_changed(self, event: object) -> None:
        """Track the floor state and emit TTS completion evidence."""
        new_state = getattr(event, "new_state", None)
        if new_state == "speaking":
            if self._turn_at is not None:
                logger.info(
                    "turn -> first audio in %.2fs",
                    time.monotonic() - self._turn_at,
                )
                self._turn_at = None
            self.floor_controller.state = FloorState.SPEAKING
        elif new_state in ("listening", "idle"):
            self.floor_controller.state = FloorState.LISTENING
            self.bus.publish(
                "tts_completed",
                {"caller_identity": self._caller_identity or "unknown"},
            )

    def build_post_call_report(self) -> dict[str, object]:
        """Generate the REA post-call audit report from StreamBus events."""
        return generate_post_call_report(self.bus)

    async def hangup(self) -> None:
        """End the call: disconnect the agent from the room."""
        for task in self._audio_tasks:
            task.cancel()
        if self._room is not None:
            logger.info("Hanging up call in room %s", self._room.name)
            await self._room.disconnect()

    async def transfer_to_sip(self, phone_number: str) -> None:
        """Transfer the active call to a human specialist via LiveKit SIP."""
        if not self._sip_phone or not self._room:
            logger.warning(
                "SIPPhone or room not configured; cannot transfer to %s",
                phone_number,
            )
            return
        await self._sip_phone.transfer_to_human_console(
            phone_number,
            self._room.name,
        )


async def _prewarm_plugins(agent: "CallingAgent") -> None:
    """Warm STT/LLM/TTS backends so the first reply is not cold-start delayed."""
    import asyncio as _asyncio

    for name, plugin in (("stt", agent.stt), ("llm", agent.llm), ("tts", agent.tts)):
        prewarm = getattr(plugin, "prewarm", None)
        if prewarm is None:
            continue
        try:
            if _asyncio.iscoroutinefunction(prewarm):
                await prewarm()
            else:
                prewarm()
            logger.info("prewarmed %s plugin", name)
        except Exception:
            logger.debug("prewarm failed for %s plugin", name, exc_info=True)


async def entrypoint(ctx: agents.JobContext) -> None:
    """LiveKit agent entry point — called by the worker for each job."""
    settings = Settings()
    logger.info(
        "Starting Global + Indic Collections calling agent (SIP configured=%s)",
        bool(settings.sip.trunk_id),
    )

    sip_phone = (
        SIPPhone(
            trunk_id=settings.sip.trunk_id,
            livekit_url=settings.livekit.url,
            api_key=settings.livekit.api_key,
            api_secret=settings.livekit.api_secret,
            auth_username=settings.sip.auth_username,
            auth_password=settings.sip.auth_password,
            outbound_proxy=settings.sip.outbound_proxy,
        )
        if settings.sip.trunk_id
        else None
    )

    agent = CallingAgent(
        stt=build_stt(
            settings.stt,
            provider=settings.agent.stt_provider,
            use_inference=settings.agent.use_livekit_inference,
            livekit_api_key=settings.livekit.api_key,
            livekit_api_secret=settings.livekit.api_secret,
            groq=settings.groq,
        ),  # type: ignore[arg-type]
        llm=build_llm(
            settings.llm,
            provider=settings.agent.llm_provider,
            use_inference=settings.agent.use_livekit_inference,
            livekit_api_key=settings.livekit.api_key,
            livekit_api_secret=settings.livekit.api_secret,
            groq=settings.groq,
            openrouter=settings.openrouter,
        ),  # type: ignore[arg-type]
        tts=build_tts(
            settings.tts,
            provider=settings.agent.tts_provider,
            voice=settings.agent.edge_tts_voice,
            use_inference=settings.agent.use_livekit_inference,
            livekit_api_key=settings.livekit.api_key,
            livekit_api_secret=settings.livekit.api_secret,
            fish=settings.fish,
        ),  # type: ignore[arg-type]
        vad=build_vad(),  # type: ignore[arg-type]
        instructions=settings.agent.instructions,
        sip_phone_number=settings.sip.agent_phone_number,
        sip_trunk_id=settings.sip.trunk_id,
        sip_handoff_number=settings.sip.handoff_number,
        sip_phone=sip_phone,
        distress_threshold=settings.affect.distress_threshold,
        store_raw_audio=settings.affect.store_raw_audio,
        event_store_dir=settings.storage.event_store_dir,
        memory=CallMemory(base_dir=settings.storage.memory_dir),
    )

    session = AgentSession(
        # The Groq Whisper call takes about a second after the caller stops, so
        # committing the turn at 0.3 s split one complaint into three and made
        # the agent answer the first clause while the caller was still talking.
        # 0.85 s covers a normal breath between sentences and the detector then
        # learns callers who pause longer.
        turn_handling=TurnHandlingOptions(
            turn_detection="vad",
            endpointing=EndpointingOptions(mode="dynamic", min_delay=0.6, max_delay=2.5, alpha=0.85),
        ),
    )
    agent._session = session

    # Warm the TTS (and LLM/STT) connections *before* the agent joins the
    # room. Edge-TTS's first websocket costs ~0.8-1.2 s; warming it here means
    # the greeting in on_enter() starts speaking immediately instead of after
    # a cold-start delay. One-time startup cost, never blocks callers.
    await _prewarm_plugins(agent)

    @session.on("metrics_collected")
    def _on_metrics(event: object) -> None:
        """One log line per stage, mirroring LiveKit's latency view."""
        metric = getattr(event, "metrics", None)
        if metric is None:
            return
        kind = type(metric).__name__
        if kind == "EOUMetrics":
            logger.info(
                "latency eou=%.2fs stt_final=%.2fs turn_hook=%.2fs",
                metric.end_of_utterance_delay,
                metric.transcription_delay,
                metric.on_user_turn_completed_delay,
            )
        elif kind == "LLMMetrics":
            logger.info(
                "latency llm ttft=%.2fs total=%.2fs tokens=%d",
                metric.ttft,
                metric.duration,
                metric.completion_tokens,
            )
        elif kind == "TTSMetrics":
            logger.info(
                "latency tts ttfb=%.2fs total=%.2fs audio=%.2fs",
                metric.ttfb,
                metric.duration,
                metric.audio_duration,
            )
        elif kind == "STTMetrics":
            logger.info(
                "latency stt total=%.2fs audio=%.2fs", metric.duration, metric.audio_duration
            )

    @session.on("user_input_transcribed")
    def _on_user_input_transcribed(event: object) -> None:
        """Retain recognizer language metadata for the matching final turn."""
        if not getattr(event, "is_final", False):
            return
        item_id = getattr(event, "item_id", None)
        language = getattr(event, "language", None)
        transcript = getattr(event, "transcript", "")
        if item_id and language:
            agent._stt_languages[item_id] = str(language)
        if transcript:
            logger.info(
                "Final STT transcript | detected_language=%s | text=%r",
                language or "not-provided",
                transcript[:100],
            )

    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(),
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )
    logger.info("AgentSession started in room %s", ctx.room.name)
