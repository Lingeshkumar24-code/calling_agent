"""Place a real phone call with Twilio Programmable Voice, bridged into LiveKit.

Elastic SIP Trunking is unavailable on Twilio trial accounts, so this module
takes the other direction: Twilio originates the call to the mobile number and
then hands the audio to LiveKit's inbound SIP endpoint with ``<Dial><Sip>``.
The agent auto-dispatches into the room the call lands in.

    python -m calling_agent.twilio_voice setup --number +1XXXXXXXXXX
    python -m calling_agent.twilio_voice call +919611074891 --from +1XXXXXXXXXX

Requires ``TWILIO_ACCOUNT_SID``/``TWILIO_AUTH_TOKEN`` and the usual
``LIVEKIT_*`` settings. The LiveKit SIP host is derived from ``LIVEKIT_URL``
(``calling-agent-demo-i3i5ml20.livekit.cloud`` ->
``calling-agent-demo-i3i5ml20.sip.livekit.cloud``) and can be overridden with
``SIP_URI_HOST``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import httpx

from .config import LiveKitSettings

ROOM_PREFIX = "pstn-"
TRUNK_NAME = "twilio-inbound"
RULE_NAME = "twilio-inbound-rule"
CACHE = Path(__file__).resolve().parents[2] / "evidence_store" / "twilio_inbound.json"


def _twilio() -> tuple[str, httpx.Client]:
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    if not sid or not token:
        raise SystemExit("Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN first.")
    return sid, httpx.Client(auth=(sid, token), timeout=45.0)


def sip_host() -> str:
    """LiveKit SIP hostname for this project."""
    override = os.environ.get("SIP_URI_HOST", "").strip()
    if override:
        return override
    url = LiveKitSettings().url
    host = url.split("://", 1)[-1].split(":", 1)[0]
    if host.endswith(".livekit.cloud"):
        subdomain = host[: -len(".livekit.cloud")]
        return f"{subdomain}.sip.livekit.cloud"
    return host


def _cache_read() -> dict:
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _cache_write(data: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data, indent=2), encoding="utf-8")


async def ensure_livekit_inbound(number: str) -> dict[str, str]:
    """Create (once) the LiveKit inbound trunk and dispatch rule for ``number``."""
    from livekit import api

    cached = _cache_read()
    if cached.get("number") == number and cached.get("trunk_id") and cached.get("rule_id"):
        return cached

    async with api.LiveKitAPI() as lk:
        existing = await lk.sip.list_inbound_trunk(api.ListSIPInboundTrunkRequest())
        trunk = next((t for t in existing.items if number in t.numbers), None)
        if trunk is None:
            trunk = await lk.sip.create_inbound_trunk(
                api.CreateSIPInboundTrunkRequest(
                    trunk=api.SIPInboundTrunkInfo(
                        name=TRUNK_NAME,
                        numbers=[number],
                        krisp_enabled=True,
                    )
                )
            )

        rules = await lk.sip.list_dispatch_rule(api.ListSIPDispatchRuleRequest())
        rule = next((r for r in rules.items if TRUNK_NAME in (r.name or "")), None)
        if rule is None:
            # The worker registers under a name, so an inbound call must ask for
            # it explicitly; otherwise automatic dispatch has nobody to pick.
            agent_name = os.getenv("AGENT_DISPATCH_NAME", "policy-line").strip()
            rule_kwargs: dict[str, object] = {}
            if agent_name and hasattr(api, "RoomConfiguration"):
                rule_kwargs["room_config"] = api.RoomConfiguration(
                    agents=[api.RoomAgentDispatch(agent_name=agent_name)]
                )
            rule = await lk.sip.create_dispatch_rule(
                api.CreateSIPDispatchRuleRequest(
                    rule=api.SIPDispatchRule(
                        dispatch_rule_individual=api.SIPDispatchRuleIndividual(
                            room_prefix=ROOM_PREFIX
                        )
                    ),
                    name=RULE_NAME,
                    trunk_ids=[trunk.sip_trunk_id],
                    **rule_kwargs,
                )
            )

    data = {
        "number": number,
        "trunk_id": trunk.sip_trunk_id,
        "rule_id": rule.sip_dispatch_rule_id,
    }
    _cache_write(data)
    return data


def twiml(number: str, *, transport: str = "tcp") -> str:
    """TwiML that bridges the PSTN leg to LiveKit's SIP endpoint."""
    uri = f"sip:{number}@{sip_host()}"
    if transport:
        uri += f";transport={transport}"
    return (
        "<Response><Dial answerOnBridge=\"true\" timeout=\"45\">"
        f"<Sip>{escape(uri)}</Sip>"
        "</Dial></Response>"
    )


def place_call(
    *,
    to: str,
    from_: str,
    number: str,
    transport: str = "tcp",
    record: bool = False,
) -> dict:
    sid, client = _twilio()
    api = f"https://api.twilio.com/2010-04-01/Accounts/{sid}"
    payload = {"To": to, "From": from_, "Twiml": twiml(number, transport=transport)}
    if record:
        payload["Record"] = "true"
    resp = client.post(f"{api}/Calls.json", data=payload)
    if resp.status_code >= 400:
        raise SystemExit(f"call failed ({resp.status_code}): {resp.text[:400]}")
    data = resp.json()
    return {"call_sid": data.get("sid"), "status": data.get("status"), "to": to}


def call_status(call_sid: str) -> dict:
    sid, client = _twilio()
    api = f"https://api.twilio.com/2010-04-01/Accounts/{sid}"
    resp = client.get(f"{api}/Calls/{call_sid}.json")
    if resp.status_code >= 400:
        raise SystemExit(f"status failed ({resp.status_code}): {resp.text[:300]}")
    d = resp.json()
    return {
        "status": d.get("status"),
        "duration": d.get("duration"),
        "start_time": d.get("start_time"),
        "end_time": d.get("end_time"),
    }


def wait_for_answer(call_sid: str, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    last: dict = {}
    while time.time() < deadline:
        last = call_status(call_sid)
        if last["status"] in {"in-progress", "completed", "busy", "failed", "no-answer", "canceled"}:
            return last
        time.sleep(2.0)
    return last


def cmd_setup(args: argparse.Namespace) -> int:
    info = asyncio.run(ensure_livekit_inbound(args.number))
    print(json.dumps({**info, "sip_host": sip_host()}, indent=2))
    print("\nTwiML preview:\n" + twiml(args.number, transport=args.transport))
    return 0


def cmd_call(args: argparse.Namespace) -> int:
    info = asyncio.run(ensure_livekit_inbound(args.number))
    print(f"livekit trunk {info['trunk_id']} rule {info['rule_id']} via {sip_host()}", file=sys.stderr)
    result = place_call(
        to=args.to,
        from_=args.from_,
        number=args.number,
        transport=args.transport,
        record=args.record,
    )
    print(json.dumps(result, indent=2))
    final = wait_for_answer(result["call_sid"], args.wait)
    print(json.dumps(final, indent=2))
    return 0


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="calling_agent.twilio_voice",
        description="Call a phone with Twilio Programmable Voice, bridged to LiveKit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="create the LiveKit inbound trunk + dispatch rule")
    setup.add_argument("--number", required=True, help="your Twilio number, E.164")
    setup.add_argument("--transport", choices=["tcp", "tls", "udp", ""], default="tcp")
    setup.set_defaults(func=cmd_setup)

    call = sub.add_parser("call", help="place the call")
    call.add_argument("to", help="destination E.164, e.g. +919611074891")
    call.add_argument("--from", dest="from_", required=True, help="Twilio caller-ID number")
    call.add_argument("--number", required=True, help="Twilio number registered on the LiveKit trunk")
    call.add_argument("--transport", choices=["tcp", "tls", "udp", ""], default="tcp")
    call.add_argument("--record", action="store_true")
    call.add_argument("--wait", type=float, default=60.0)
    call.set_defaults(func=cmd_call)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
