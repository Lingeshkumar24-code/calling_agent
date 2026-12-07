# Browser / phone demo

Turns the agent into something you can talk to from any device, including a
phone, for free. No PSTN carrier and no phone minutes are involved: your phone
opens an HTTPS page and its microphone streams to LiveKit.

## Why a tunnel is needed

Phone browsers only grant microphone access in a *secure context*. `http://`
on a LAN IP is not secure, so `getUserMedia` is blocked. An HTTPS tunnel
(Cloudflare quick tunnel, free, no account) fixes that.

## Run it

Three processes. All of them read the same `LIVEKIT_*` credentials.

```bash
# 1) Agent worker (auto-dispatches into every new room)
PYTHONPATH=src AGENT_USE_LIVEKIT_INFERENCE=1 \
  python -m calling_agent.entrypoint start

# 2) Page + token server (mints one token per device)
LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... \
  python demo/server.py --port 8000

# 3) HTTPS tunnel
cloudflared tunnel --url http://127.0.0.1:8000
```

Open the printed `https://<name>.trycloudflare.com` link on the phone, tap
**Connect**, then **Enable mic**, and allow the mic prompt.

## Design notes

- `demo/server.py` mints a 12 h token per request so the page ships no secret
  and two devices never share an identity.
- Every page load gets its own room (`demo-<random>`, or `?room=`). RoomIO binds
  an agent session to a single caller, so sharing one room would make the second
  caller look ignored.
- `?auto=1` connects and enables the mic automatically (used for automated
  verification with Chrome's fake audio device).

## Verify locally without a phone

```bash
chrome --use-fake-ui-for-media-stream \
       --use-fake-device-for-media-stream \
       --use-file-for-fake-audio-capture=tester.wav \
       "http://127.0.0.1:8000/?auto=1&room=demo-e2e"
```

Then check `evidence_store/<job>.jsonl` for `ingress_gateway.room_name` and a
`reply_guardrail` entry with `passed: true`.

## Discord voice (free "phone call")

A bot joins a voice channel, publishes your audio into LiveKit, and plays the
agent's TTS back into the channel. No carrier, no phone number.

1. Install the project with Discord voice support (`pip install -e '.[discord]'`).
   The optional dependencies include a pinned DAVE-aware voice receiver, which
   is required for encrypted Discord voice channels.
2. Create an app at https://discord.com/developers/applications, copy the **Bot
   token** and the **Client ID**.
3. Invite it with Connect + Speak + View Channel:
   `https://discord.com/oauth2/authorize?client_id=<CLIENT_ID>&scope=bot&permissions=3146752`
4. In one terminal, start the LiveKit agent worker. This step is required; the
   Discord bridge only forwards audio and does not start the agent:

```bash
AGENT_USE_LIVEKIT_INFERENCE=true python -m calling_agent.entrypoint start
```

5. Join a Discord voice channel, then in another terminal run:

```bash
DISCORD_BOT_TOKEN=... LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... \
  python -m calling_agent.discord_bridge --discover     # list channels
  python -m calling_agent.discord_bridge --channel 123 # or omit to auto-join
```

On Windows PowerShell, set the values in `.env` (including `DISCORD_BOT_TOKEN`
and optionally `DISCORD_VOICE_CHANNEL_ID`) and run
`python -m calling_agent.discord_bridge --discover`, then start the bridge with
`python -m calling_agent.discord_bridge` or pass `--channel <id>`. The bot
must be invited to the server and have View Channel, Connect, and Speak
permissions. If Discord shows the bot online but no channels are listed, verify
it is in the expected server and that it can view the voice channel.

Audio path: Discord 48 kHz stereo -> mono -> LiveKit 48 kHz -> agent
(24 kHz mono out) -> 48 kHz stereo -> Discord. Raw PCM throughout, so ffmpeg is
not required.

## Real phone calls (PSTN)

`src/calling_agent/dial.py` places real calls through a carrier, and
`src/calling_agent/twilio_setup.py` provisions the carrier side for you:

```bash
export TWILIO_ACCOUNT_SID=AC... TWILIO_AUTH_TOKEN=...
python -m calling_agent.twilio_setup provision --destination-country IN
python -m calling_agent.twilio_setup verify +919611074891   # code arrives by call
python -m calling_agent.twilio_setup confirm +919611074891 123456
python -m calling_agent.dial call +919611074891
```

`provision` buys a caller-ID number, creates the Elastic SIP trunk, attaches the
number, enables outbound dialing to the destination country, and writes the
`SIP_*` values into `.env`. LiveKit then creates its outbound trunk on first
dial and caches the id in `evidence_store/sip_trunk.json`.

Carriers bill per minute; only trial credit is free, and Indian trunks require
KYC (so the demo uses a US caller ID). Telnyx and Vobiz work the same way: set
`SIP_ADDRESS`, `SIP_AGENT_PHONE_NUMBER`, `SIP_AUTH_USERNAME`,
`SIP_AUTH_PASSWORD`, `SIP_TRANSPORT` and skip `twilio_setup`.

