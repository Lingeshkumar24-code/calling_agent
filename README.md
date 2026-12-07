# Voice-Aware Collections Assistant (LiveKit + REA)

A **LiveKit calling agent** for **Problem 1 (Debt Collections): Paralinguistic State Detection from Voice**, built with the [LiveKit Agents](https://docs.livekit.io/agents) 1.x framework following REA's **Investigate → Evidence → Reconstruct** workflow.

## Architecture: Two Lanes, One Meeting Point

1. **Ingress & Consent Gateway** (`CallingAgent.on_enter`): Joins the LiveKit room / SIP call, discloses AI identity, and logs DPDP Act 2023 consent (raw audio off by default).
2. **Left Lane — Words (Content)**:
   - **VAD & Endpointing**: Silero VAD with adaptive silence (`0.7s` default, extended to `1.8s` on distress/hesitation).
   - **Streaming ASR**: Deepgram / faster-whisper.
   - **NLP Analysis** (`SimpleNLPAnalyzer`): Language ID, intent, hardship disclosure, promise-to-pay, and request-for-human.
3. **Right Lane — Voice (Content-Invariant, ≤500 ms CPU budget)**:
   - **Acoustic Affect Model** (`AcousticAffectModel` / `BaselineAcousticAffectModel`): Consumes **only raw audio frames** (`AcousticFrame`) — no words or transcripts ever enter this lane.
   - **Smoothing & Uncertainty** (`AffectSmoother`): Per-call EMA baseline and entropy tracking.
   - **Safety Engine (Latched)** (`SafetyEngine`): Picks one of 4 bounded actions (`continue`, `slow_down_and_empathise`, `offer_restructuring`, `hand_off`). Once distress is latched, it stays latched for the rest of the call and no pressure action can be produced.
4. **Meeting Point & Grounded Response** (`dialogue.py`):
   - **Dialogue Manager** (`DialogueManager`): Combines Left Lane (`NLPAnalysis`) + Right Lane (`SafetyDecision`) + turn state.
   - **Policy KB & Hybrid RAG** (`PolicyKB`): Versioned compliance clauses; abstains when retrieval confidence is low.
   - **Reply Guardrail** (`ReplyGuardrail`): Blocks coercive/pressure wording and verifies policy citations.
   - **Floor Controller** (`FloorController`): Manages `LISTENING → THINKING → SPEAKING`, adaptive pause, and `<200 ms` barge-in.
5. **REA Evidence & Post-Call Report** (`StreamBus`, `generate_post_call_report`):
   - Every stage publishes ordered, replayable `CallEvent`s to `StreamBus`, feeding the post-call audit report.

## Project Structure

```
livekit-calling-agent-clone/
├── pyproject.toml
├── .env.example
├── ARCHITECTURE.mmd            # Mermaid architecture source
├── ARCHITECTURE.png            # Non-overlapping architecture diagram
├── ARCHITECTURE_DIAGRAM.pdf    # Printable architecture diagram
├── make_architecture_diagram.py
├── src/calling_agent/
│   ├── __init__.py
│   ├── config.py               # LiveKit, LLM/STT/TTS, SIP, Affect & DPDP settings
│   ├── plugins.py              # STT/LLM/TTS/VAD plugin builders
│   ├── paralinguistics.py      # Right Lane: AcousticAffectModel, AffectSmoother, SafetyEngine
│   ├── dialogue.py             # Meeting Point: NLP, PolicyKB, Guardrail, FloorController, StreamBus
│   ├── agent.py                # CallingAgent (livekit-agents 1.x) + entrypoint
│   ├── phone.py                # SIP / PSTN call routing interface
│   └── entrypoint.py           # CLI worker (cli.run_app)
└── tests/
    └── test_workflow.py        # Unit tests for two-lane, safety latching, guardrails, turn-taking
```

## Testing

```bash
python -m unittest discover -s tests -v
```
