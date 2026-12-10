# Voice-Aware Collections Assistant (LiveKit + REA)

> **Free-tier, multilingual, human-sounding voice agent for debt collections.**  
> Powered by LiveKit Agents 1.x, Groq free tier (LLM + Whisper STT), keyless Edge-TTS (Indian neural voices), and cross-call memory. Works on Discord, SIP, and web — no carrier, no KYC, no credit card.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![LiveKit Agents 1.x](https://img.shields.io/badge/livekit-agents%201.x-green.svg)](https://docs.livekit.io/agents)
[![Tests](https://img.shields.io/badge/tests-20%20passing-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

---

## The idea

Most collection bots sound robotic, cut you off mid-sentence, and only speak English. This agent:

- **Speaks like a real Indian customer-care agent** — warm, polite, uses natural fillers ("hmm", "ok", "acha", "haan", "ji", "sarī") in the caller's own language.
- **Understands Indian languages** — Tamil, Telugu, Kannada, Hindi, Marathi, Bengali, Gujarati, Malayalam, and Hinglish, transcribed in native script by Whisper `large-v3`.
- **Never interrupts** — dynamic endpointing waits for a real breath between sentences, so one complaint isn't sliced into three turns.
- **Remembers earlier calls** — cross-call memory replayed into the system prompt; returning callers pick up where they left off.
- **Free only** — TTS is keyless Edge-TTS (Microsoft Edge neural voices); LLM + STT run on Groq's free tier. No carrier, no KYC, no credit card.
- **Discord-native** — joins a voice channel like a phone line; anyone in General can talk to it.

---

## Architecture

```
┌─────────────────┐     ┌─────────────────────────────────────┐
│   Caller        │────▶│  Discord voice / SIP / WebRTC       │
│  (any language) │     │  (LiveKit room, explicit dispatch)   │
└─────────────────┘     └─────────────────────────────────────┘
                                              │
                                              ▼
┌─────────────────┐     ┌─────────────────────────────────────┐
│   STT           │────▶│  Groq Whisper large-v3              │
│  (auto-detect)  │     │  free tier, native-script output    │
└─────────────────┘     └─────────────────────────────────────┘
                                              │
                                              ▼
┌─────────────────┐     ┌─────────────────────────────────────┐
│   LLM           │────▶│  Groq qwen/qwen3.8-27b (~0.2 s ttft)│
│  (buffered reply│     │  warm Indian customer-care register │
│   as one msg)   │     └─────────────────────────────────────┘
└─────────────────┘
                                              │
                                              ▼
┌─────────────────┐     ┌─────────────────────────────────────┐
│   TTS           │────▶│  Edge-TTS (keyless, Indian voices)  │
│  (progressive   │     │  per-script: en-IN-Neerja,          │
│   MP3 decode)   │     │  hi-IN-Swara, ta-IN-Pallavi, ...    │
└─────────────────┘     └─────────────────────────────────────┘
                                              │
                                              ▼
┌─────────────────┐     ┌─────────────────────────────────────┐
│   Caller hears  │─────│  full sentence, Indian accent,      │
│  (natural flow) │     │  human fillers, no robot voice      │
└─────────────────┘     └─────────────────────────────────────┘
```

**Two lanes preserved:**
- **Words lane** — STT → LLM (policy-cited, no invented balances)
- **Voice lane** — content-invariant acoustic safety + turn-taking

### Why the language is locked, not guessed

Whisper's own language detector cannot separate Indian languages on the short
turns a phone call produces. Measured against the Groq endpoint with the exact
Edge voices this bot speaks:

| Audio | Detector says | Same audio forced to `kn` / `te` / `hi` (avg_logprob) |
|-------|---------------|-----------------------------------|
| Kannada, 5 s | Kannada ✅ | `kn -0.068` · `te -0.079` · `hi -0.094` |
| Kannada, 1.5 s | **Telugu** ❌ | wrong script, similar score |
| Tamil, 5 s | Tamil ✅ | `ml -0.069` · `ta -0.103` ❌ |
| Kannada, 0.8 s | **English** ❌ | `"Namaskara."` |

Two conclusions drive the design:

1. **Scoring hypotheses does not work.** The wrong language scores as well as
   the right one, so picking the highest score still picks wrong.
2. **Forcing a language does work.** With `language=kn`, Whisper writes proper
   Kannada script. Only *choosing* the language is unreliable.

So the agent locks the language once, then forces every stage into it:

```
greeting asks  ──▶  caller says "Kannada" / "ಕನ್ನಡ"       ┐
                    (or a full sentence of ≥24 chars)     │ lock
                          │                               ┘
                          ▼
      STT: update_options(language="kn")   ← transcripts in the right script
      LLM: per-turn "reply only in Kannada" ← no drift to English
      TTS: voice pinned to kn-IN-SapnaNeural ← no voice flapping mid-reply
```

`src/calling_agent/language.py` holds the pure logic (language names in every
script, common misspellings such as Whisper's `"Canada"`, truncations such as
`"Kann"`, reply-script checking); `agent.py` applies it per turn. If the model
still answers in the wrong language, the reply is regenerated with a strict
directive, then translated, and only then replaced by a short localised line —
the caller never hears a confident answer in someone else's language.

---

## Measured latency (live room, free tier)

| Stage | Time |
|-------|------|
| End-of-turn (VAD + dynamic endpointing) | 0.9–1.1 s |
| STT final transcript (Whisper large-v3) | 0.3–0.5 s |
| LLM first token (qwen3.8-27b) | 0.15–0.25 s |
| TTS first audio (Edge-TTS, progressive) | 0.5–1.2 s |
| **Dead air after caller's last word** | **~2 s** |

That's about 2–3× a paid ChatGPT voice pipeline, but every component is free. The largest remaining cost is Edge-TTS cold-start (~1 s) — mitigated by a background `prewarm()` on session start.

---

## Quick start

### 1. Clone & install

```bash
git clone https://github.com/Lingeshkumar24-code/calling_agent.git
cd calling_agent/calling_agent_repo
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[discord]"
```

### 2. Configure

Copy `.env.example` to `.env` and fill in:

```bash
cp .env.example .env
```

Required:
| Variable | Purpose |
|----------|---------|
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | LiveKit Cloud project (free tier) |
| `GROQ_API_KEY` | Groq free tier (LLM + Whisper) — https://console.groq.com/keys |
| `DISCORD_VOICE_CHANNEL_ID` | Discord voice channel id |
| `DISCORD_BOT_TOKEN` | Discord bot token |

Optional:
| Variable | Default | Purpose |
|----------|---------|---------|
| `AGENT_TTS_PROVIDER` | `edge` | `edge` (keyless) or `fish` (Fish Audio free key) |
| `AGENT_EDGE_TTS_VOICE` | `en-IN-NeerjaExpressiveNeural` | Base voice for Latin-script replies |
| `GROQ_LLM_MODEL` | `qwen/qwen3.8-27b` | Chat model (fastest free option) |
| `GROQ_STT_MODEL` | `whisper-large-v3` | Do **not** use turbo — it garbles Indian languages |
| `FISH_API_KEY`, `FISH_REFERENCE_ID` | — | Optional cloned voice (e.g. Sarah) |
| `AGENT_DISPATCH_NAME` | `policy-line` | Explicit dispatch worker name |

### 3. Run

**Dashboard (web control + bridge):**
```bash
PYTHONPATH=src python -m uvicorn calling_agent.dashboard:app --host 127.0.0.1 --port 8010
```
Open `http://127.0.0.1:8010`, click **Start Discord**, join **General** on Discord.

**Worker (agent):**
```bash
PYTHONPATH=src python -m calling_agent.entrypoint start
```

Or run both together via the dashboard (`POST /api/bridge/start` spawns the worker automatically).

---

## Configuration reference

### `src/calling_agent/config.py`

| Setting | Env var | Default | Notes |
|---------|---------|---------|-------|
| `agent.instructions` | — | Warm Indian customer-care | System prompt; rewritten for human-like talk with fillers |
| `agent.tts_provider` | `AGENT_TTS_PROVIDER` | `edge` | `edge` \| `fish` \| `livekit` \| `cartesia` |
| `agent.edge_tts_voice` | `AGENT_EDGE_TTS_VOICE` | `en-IN-NeerjaExpressiveNeural` | Base voice; Indic sentences auto-switch |
| `llm.llm_model` | `GROQ_LLM_MODEL` | `qwen/qwen3.8-27b` | Fastest free chat model |
| `stt.stt_model` | `GROQ_STT_MODEL` | `whisper-large-v3` | **Never** `whisper-large-v3-turbo` |
| `agent.endpointing.min_delay` | — | `0.55` | Breath between sentences |
| `agent.endpointing.max_delay` | — | `2.5` | Ceiling |

### Voice map (Edge-TTS, per script)

| Script | Female | Male |
|--------|--------|------|
| Latin (English / Hinglish) | `en-IN-NeerjaExpressiveNeural` | `en-IN-PrabhatNeural` |
| Devanagari (Hindi / Marathi) | `hi-IN-SwaraNeural` | `hi-IN-MadhurNeural` |
| Tamil | `ta-IN-PallaviNeural` | `ta-IN-ValluvarNeural` |
| Telugu | `te-IN-ShrutiNeural` | `te-IN-MohanNeural` |
| Kannada | `kn-IN-SapnaNeural` | `kn-IN-GaganNeural` |
| Malayalam | `ml-IN-SobhanaNeural` | `ml-IN-MidhunNeural` |
| Bengali | `bn-IN-TanishaaNeural` | `bn-IN-BashkarNeural` |
| Gujarati | `gu-IN-DhwaniNeural` | `gu-IN-NiranjanNeural` |
| Urdu (Arabic script) | `ur-IN-GulNeural` | `ur-IN-SalmanNeural` |

The speaker's gender is preserved across languages — an English reply in `Neerja` stays female even when switching to Hindi `Swara`.

---

## How it sounds

The agent uses a **warm Indian customer-care register**:
- Natural fillers: "hmm", "ok", "alright", "let me see", "acha", "haan", "ji", "sarī"
- One or two short sentences (~25 words), at most one question
- Says "I'm an AI" **once** at call start, never repeated
- Never pressure wording, never invents balances
- Cites only approved policy clauses (e.g. `POL-PTP-04`, `POL-BAL-05`)
- Offers human handoff immediately if distressed

**Example exchange:**

| Caller (Tamil) | Agent (Tamil) |
|----------------|---------------|
| "கடந்த மாதம் வேலை போய்விட்டது, முழு பணம் கட்ட முடியாது." | "ரமேஷ் ஜி, வேலை இழந்ததுக்கு வருந்துகிறேன். சிறிய தவணைகள் செய்யலாம்—ஒவ்வொரு மாதமும் எவ்வளவு எளிதாகப் பணம் வழங்க முடியும்?" |

| Caller (Hinglish) | Agent (Hinglish) |
|-------------------|------------------|
| "Sir, meri naukri chhuti hai, full payment nahi kar paunga." | "Hmm, samajh sakta hoon, Ramesh ji. Chhoti kistiyon mein baat kar sakte hain—mahine mein kitna de paoge?" |

---

## Testing

```bash
# Lint / compile
python -m compileall -q src

# Unit tests (voice script mapping, sentence splitting, Fish fallback)
python -m pytest tests -q
```

Current: **20 passing.**

### Live probes

```bash
# English speed probe
PROBE_CALLER_TEXT="Hi I am Ramesh and I lost my job last month" \
PROBE_SECONDS=25 \
python probe_turn.py

# Hindi probe
PROBE_CALLER_TEXT="मैं रमेश बोल रहा हूँ, पिछले महीने नौकरी छूट गई है" \
PROBE_VOICE=hi-IN-SwaraNeural \
PROBE_SECONDS=25 \
python probe_turn.py

# Tamil probe
PROBE_CALLER_TEXT="நான் ரமேஷ், கடந்த மாதம் வேலை போய்விட்டது" \
PROBE_VOICE=ta-IN-PallaviNeural \
PROBE_SECONDS=25 \
python probe_turn.py
```

Watch the logs for per-turn latency:
```
latency eou=1.05s stt_final=1.05s turn_hook=0.07s
latency llm ttft=0.25s total=0.34s tokens=39
latency tts ttfb=0.93s total=1.24s audio=4.26s
```

---

## Deployment

### Render

`render.yaml` is preconfigured. Set these environment variables in the Render dashboard:

```
LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET
GROQ_API_KEY            (required — free tier)
AGENT_TTS_PROVIDER=edge
GROQ_LLM_MODEL=qwen/qwen3.8-27b
GROQ_STT_MODEL=whisper-large-v3
```

Then redeploy the latest commit. The worker registers as `policy-line` and only answers rooms created with explicit `RoomAgentDispatch`, so stale workers can't grab calls.

### Important: rotate keys

The Discord bot token and Groq key were previously exposed in chat. **Rotate both** before production use:
- Discord: https://discord.com/developers/applications → Bot → Reset Token
- Groq: https://console.groq.com/keys → Regenerate API key

---

## Roadmap (toward ChatGPT-voice parity)

| Gap | Free-tier option | Paid option |
|-----|-----------------|-------------|
| TTS first byte ~1 s | Edge-TTS prewarm (done) | Cartesia Sonic (~0.4 s) |
| STT ~0.5 s | Whisper large-v3 (done) | Deepgram Nova-2 (~0.3 s) |
| LLM ~0.2 s | qwen3.8-27b (done) | gpt-4o-realtime (~0.1 s) |
| End-to-end ~2 s | — | LiveKit Realtime API |

The biggest win would be a streaming speech-to-speech model (GPT-4o-Realtime / LiveKit realtime), which removes the STT→LLM→TTS pipeline entirely. That requires paid inference — outside the free-tier constraint of this project.

---

## Security

- `*.json` in `memory_store/` contains call transcripts — exclude from backups if sensitive.
- `.env` is not committed; `.env.example` has placeholder values.
- Rotate Discord bot token + Groq key after any public exposure.

---

## Credits

Built with [LiveKit Agents](https://docs.livekit.io/agents) 1.x, following REA's **Investigate → Evidence → Reconstruct** workflow. Voice samples in `voice_samples/`.
