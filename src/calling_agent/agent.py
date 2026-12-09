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

logger = logging.getLogger(__name__)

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
        self._session: Optional[AgentSession] = None
        self._memory = memory or CallMemory()
        self._memory_key: Optional[str] = None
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
                "conversation on record, so shall we pick up where we left off?"
                if returning
                else (
                    "Hello, this is the collections team. Just so you know, this "
                    "call is handled by an AI, and you can ask for a human any "
                    "time. How may I help you?"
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
        if recalled:
            await self.update_instructions(f"{self._base_instructions}\n\n{recalled}")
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
        if not transcript.strip():
            return

        self._remember("caller", transcript)
        self._turn_at = time.monotonic()
        self.floor_controller.state = FloorState.THINKING
        frame = self.audio_buffer.drain_frame(sample_rate_hz=8000)
        turn_result = self.evaluate_turn(transcript, frame)

        logger.info(
            "Turn from %s | heard=%r | lang=%s | action=%s | handoff=%s | silence=%.1fs | cited=%s",
            self._caller_identity or "unknown",
            transcript[:120],
            turn_result.language_id,
            turn_result.action.value,
            turn_result.handoff_required,
            turn_result.silence_timeout_s,
            turn_result.cited_clauses,
        )

        if turn_result.handoff_required and self._sip_handoff_number:
            await self.transfer_to_sip(self._sip_handoff_number)

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: object,
    ):
        """Buffer the LLM draft, then enforce the pre-TTS reply guardrail."""
        t0 = time.monotonic()
        parts: list[str] = []
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):  # type: ignore[arg-type]
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, llm.ChatChunk) and chunk.delta:
                parts.append(chunk.delta.content or "")
        logger.info("LLM draft ready in %.2fs", time.monotonic() - t0)

        safety = self._latest_safety
        if safety is not None and safety.action == SafetyAction.HAND_OFF:
            # Do not let the LLM improvise during a latched handoff.
            yield (
                "I hear that this is stressful, and I am connecting you to a "
                "human specialist right now."
            )
            return

        draft = "".join(parts)
        if safety is None:
            self._remember("agent", draft)
            yield draft
            return

        reply, allowed, reason = enforce_reply_guardrail(
            draft, self._latest_cited_clauses, safety
        )
        self._remember("agent", reply)
        self.bus.publish(
            "reply_guardrail.out",
            {
                "passed": allowed,
                "reason": reason,
                "cited_clauses": self._latest_cited_clauses,
            },
        )
        yield reply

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
        ),  # type: ignore[arg-type]
        tts=build_tts(
            settings.tts,
            provider=settings.agent.tts_provider,
            voice=settings.agent.edge_tts_voice,
            use_inference=settings.agent.use_livekit_inference,
            livekit_api_key=settings.livekit.api_key,
            livekit_api_secret=settings.livekit.api_secret,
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
        # Whisper needs the whole sentence, so ending the turn on the first
        # 0.5 s gap split one complaint into three fragments and made the agent
        # look slow and confused. "dynamic" starts at a natural 0.85 s (enough
        # for a breath between sentences) and learns the caller's real pause
        # length, so people who pause longer are not cut off.
        turn_handling=TurnHandlingOptions(
            turn_detection="vad",
            endpointing=EndpointingOptions(mode="dynamic", min_delay=0.85, max_delay=2.5, alpha=0.85),
        ),
    )
    agent._session = session

    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(),
        room_output_options=RoomOutputOptions(transcription_enabled=True),
    )
    logger.info("AgentSession started in room %s", ctx.room.name)
