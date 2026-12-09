"""Outbound PSTN dialing and LiveKit SIP trunk setup.

LiveKit cannot reach the phone network by itself: a carrier SIP trunk is the
leg to the PSTN. This module owns both halves of that.

Configure once, in ``.env``::

    SIP_ADDRESS=sip.example.com        # carrier termination host
    SIP_AGENT_PHONE_NUMBER=+911234567890   # your caller ID number
    SIP_AUTH_USERNAME=...              # trunk credentials
    SIP_AUTH_PASSWORD=...
    SIP_TRANSPORT=tls                  # tls | tcp | udp | auto

Then create the LiveKit trunk and dial in one command::

    python -m calling_agent.dial call +919611074891

The trunk is created on first use and its id is cached in
``evidence_store/sip_trunk.json`` so later calls reuse it. You can also create
it explicitly::

    python -m calling_agent.dial trunk --address sip.example.com \\
        --number +911234567890 --username ... --password ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from .config import LiveKitSettings, SIPProviderSettings
from .dispatch import create_room_with_agent
from .phone import SIPPhone, validate_e164

_TRANSPORTS = {"auto": 0, "udp": 1, "tcp": 2, "tls": 3}
_CACHE = Path(__file__).resolve().parents[2] / "evidence_store" / "sip_trunk.json"


def _transport_value(name: str) -> int:
    key = (name or "tls").strip().lower()
    if key not in _TRANSPORTS:
        raise ValueError(f"unknown SIP transport {name!r}")
    return _TRANSPORTS[key]


def _cached_trunk_id() -> str | None:
    try:
        return json.loads(_CACHE.read_text(encoding="utf-8")).get("sip_trunk_id")
    except (OSError, ValueError):
        return None


def _cache_trunk_id(trunk_id: str) -> None:
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE.write_text(json.dumps({"sip_trunk_id": trunk_id}, indent=2), encoding="utf-8")


async def create_outbound_trunk(
    *,
    address: str,
    numbers: list[str],
    username: str = "",
    password: str = "",
    name: str = "calling-agent-outbound",
    transport: str = "tls",
    destination_country: str = "",
) -> str:
    """Create a LiveKit SIP outbound trunk and return its trunk id."""
    from livekit import api

    async with api.LiveKitAPI() as lk:
        trunk = api.SIPOutboundTrunkInfo(
            name=name,
            address=address,
            numbers=numbers,
            auth_username=username,
            auth_password=password,
            transport=_transport_value(transport),
            destination_country=destination_country,
        )
        info = await lk.sip.create_outbound_trunk(
            api.CreateSIPOutboundTrunkRequest(trunk=trunk)
        )
        return info.sip_trunk_id


async def ensure_trunk(sip: SIPProviderSettings) -> str:
    """Return a usable trunk id, creating one from env settings if needed."""
    existing = sip.trunk_id or _cached_trunk_id()
    if existing:
        return existing

    if not sip.address or not sip.agent_phone_number:
        raise SystemExit(
            "No SIP trunk configured.\n\n"
            "Add these to .env (values from your carrier console):\n"
            "  SIP_ADDRESS=sip.example.com\n"
            "  SIP_AGENT_PHONE_NUMBER=+91XXXXXXXXXX\n"
            "  SIP_AUTH_USERNAME=...\n"
            "  SIP_AUTH_PASSWORD=...\n"
            "  SIP_TRANSPORT=tls\n\n"
            "Or create the trunk explicitly:\n"
            "  python -m calling_agent.dial trunk --address ... --number ... "
            "--username ... --password ..."
        )

    trunk_id = await create_outbound_trunk(
        address=sip.address,
        numbers=[validate_e164(sip.agent_phone_number)],
        username=sip.auth_username or "",
        password=sip.auth_password or "",
        transport=sip.transport,
        destination_country=sip.destination_country or "",
    )
    _cache_trunk_id(trunk_id)
    print(f"created SIP trunk {trunk_id}", file=sys.stderr)
    return trunk_id


async def dial(
    number: str,
    *,
    trunk_id: str,
    livekit: LiveKitSettings,
    room: str | None = None,
    wait_seconds: float = 45.0,
) -> dict[str, str]:
    """Place an outbound call; the worker is dispatched into its room."""
    target = validate_e164(number)
    room_name = room or f"outbound-{target.lstrip('+')}-{int(time.time())}"

    # Create the room and dispatch explicitly before dialing: the worker is
    # registered under a name, so it does not answer automatic dispatch.
    await create_room_with_agent(
        room_name,
        empty_timeout=120,
        url=livekit.url,
        api_key=livekit.api_key,
        api_secret=livekit.api_secret,
    )

    phone = SIPPhone(
        trunk_id,
        livekit_url=livekit.url,
        api_key=livekit.api_key,
        api_secret=livekit.api_secret,
    )
    call = await phone.place_outbound_call(target, room_name)

    result = {
        "phone_number": call.phone_number,
        "room_name": call.room_name or room_name,
        "call_id": call.call_id,
    }

    # Report whether the carrier actually answered, so a silent failure is not
    # mistaken for a call in progress.
    try:
        from livekit import api

        async with api.LiveKitAPI() as lk:
            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                participants = await lk.room.list_participants(
                    api.ListParticipantsRequest(room=result["room_name"])
                )
                identities = [p.identity for p in participants.participants]
                pstn = [i for i in identities if i.startswith("sip-")]
                if pstn:
                    result["status"] = "answered"
                    result["participants"] = ",".join(identities)
                    return result
                await asyncio.sleep(1.0)
        result["status"] = "no-answer"
    except Exception as exc:  # status is best-effort, never fail the dial
        result["status"] = f"unknown ({type(exc).__name__})"

    return result


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="calling_agent.dial",
        description="Outbound PSTN dialing for the collections agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    trunk = sub.add_parser("trunk", help="create a LiveKit SIP outbound trunk")
    trunk.add_argument("--address", required=True, help="carrier SIP host, e.g. sip.telnyx.com")
    trunk.add_argument(
        "--number",
        action="append",
        required=True,
        dest="numbers",
        help="caller-id E.164 number (repeatable)",
    )
    trunk.add_argument("--username", default="")
    trunk.add_argument("--password", default="")
    trunk.add_argument("--name", default="calling-agent-outbound")
    trunk.add_argument("--transport", choices=sorted(_TRANSPORTS), default="tls")
    trunk.add_argument("--country", default="", help="destination country hint, e.g. IN")

    call = sub.add_parser("call", help="dial a mobile number")
    call.add_argument("number", help="destination in E.164 form, e.g. +919611074891")
    call.add_argument("--room", default=None, help="override the generated room name")
    call.add_argument(
        "--wait",
        type=float,
        default=45.0,
        help="seconds to wait for the phone to answer (0 disables)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    if args.command == "trunk":
        for number in args.numbers:
            validate_e164(number)
        trunk_id = asyncio.run(
            create_outbound_trunk(
                address=args.address,
                numbers=args.numbers,
                username=args.username,
                password=args.password,
                name=args.name,
                transport=args.transport,
                destination_country=args.country,
            )
        )
        _cache_trunk_id(trunk_id)
        print(json.dumps({"sip_trunk_id": trunk_id}, indent=2))
        print("\nAdd this to .env:\nSIP_TRUNK_ID=" + trunk_id)
        return 0

    livekit = LiveKitSettings()
    sip = SIPProviderSettings()
    trunk_id = asyncio.run(ensure_trunk(sip))

    result = asyncio.run(
        dial(
            args.number,
            trunk_id=trunk_id,
            livekit=livekit,
            room=args.room,
            wait_seconds=args.wait,
        )
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") != "no-answer" else 3


if __name__ == "__main__":
    raise SystemExit(main())
