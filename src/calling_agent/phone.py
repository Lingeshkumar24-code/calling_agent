"""Global SIP / PSTN phone handling via LiveKit SIP API.

Supports outbound calls, inbound room bridging, and warm/cold human-console
transfers across global & Indian SIP trunks (Twilio, Vonage, Telnyx, Exotel, Plivo).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

_E164_RE = re.compile(r"^\+[1-9]\d{6,14}$")


def validate_e164(phone_number: str) -> str:
    """Validate E.164 phone number format (e.g., +919876543210, +14155550100)."""
    cleaned = phone_number.strip()
    if not _E164_RE.match(cleaned):
        raise ValueError(
            f"Invalid E.164 phone number: {phone_number!r}. Expected +<country><number>."
        )
    return cleaned


@dataclass
class SIPCall:
    """Represents an inbound or outbound SIP call bridged to a LiveKit room."""

    call_id: str
    phone_number: str  # E.164
    direction: str  # "inbound", "outbound", or "transfer"
    trunk_id: str
    room_name: Optional[str] = None
    sip_participant_identity: Optional[str] = None


class SIPPhone:
    """Production LiveKit SIP adapter using livekit.api.LiveKitAPI."""

    def __init__(
        self,
        trunk_id: str,
        *,
        livekit_url: str = "",
        api_key: str = "",
        api_secret: str = "",
        auth_username: Optional[str] = None,
        auth_password: Optional[str] = None,
        outbound_proxy: Optional[str] = None,
    ) -> None:
        self.trunk_id = trunk_id
        self.livekit_url = livekit_url
        self.api_key = api_key
        self.api_secret = api_secret
        self.auth_username = auth_username
        self.auth_password = auth_password
        self.outbound_proxy = outbound_proxy

    async def route_inbound_to_room(self, call: SIPCall, room_name: str) -> SIPCall:
        """Bind an inbound SIP call (dispatched by LiveKit SIP rule) to a room."""
        validate_e164(call.phone_number)
        call.room_name = room_name
        logger.info(
            "Inbound SIP call %s from %s routed to room %s",
            call.call_id,
            call.phone_number,
            room_name,
        )
        return call

    async def place_outbound_call(
        self,
        phone_number: str,
        room_name: str,
        *,
        participant_identity: Optional[str] = None,
        participant_name: str = "PSTN Caller",
        direction: str = "outbound",
    ) -> SIPCall:
        """Dial an E.164 number via LiveKit SIP CreateSIPParticipant and bridge to room."""
        target = validate_e164(phone_number)
        identity = participant_identity or f"sip-{target.lstrip('+')}"

        from livekit import api  # lazy import so offline unit tests stay fast

        lk_api = api.LiveKitAPI(
            url=self.livekit_url,
            api_key=self.api_key,
            api_secret=self.api_secret,
        )
        try:
            req = api.CreateSIPParticipantRequest(
                sip_trunk_id=self.trunk_id,
                sip_call_to=target,
                room_name=room_name,
                participant_identity=identity,
                participant_name=participant_name,
                play_ringtone=True,
            )
            resp = await lk_api.sip.create_sip_participant(req)
            logger.info(
                "Placed SIP %s call to %s in room %s (sip_call_id=%s)",
                direction,
                target,
                room_name,
                getattr(resp, "sip_call_id", ""),
            )
            return SIPCall(
                call_id=getattr(resp, "sip_call_id", identity),
                phone_number=target,
                direction=direction,
                trunk_id=self.trunk_id,
                room_name=room_name,
                sip_participant_identity=identity,
            )
        finally:
            await lk_api.aclose()

    async def transfer_to_human_console(
        self,
        handoff_number: str,
        room_name: str,
    ) -> SIPCall:
        """Dial a human collections specialist into the active LiveKit room."""
        return await self.place_outbound_call(
            handoff_number,
            room_name,
            participant_identity="human-specialist",
            participant_name="Human Specialist",
            direction="transfer",
        )

    async def hangup_call(self, call: SIPCall) -> None:
        """Remove the SIP participant from the LiveKit room to end the PSTN leg."""
        if not call.room_name or not call.sip_participant_identity:
            return
        from livekit import api

        lk_api = api.LiveKitAPI(
            url=self.livekit_url,
            api_key=self.api_key,
            api_secret=self.api_secret,
        )
        try:
            await lk_api.room.remove_participant(
                api.RoomParticipantIdentity(
                    room=call.room_name,
                    identity=call.sip_participant_identity,
                )
            )
            logger.info(
                "Hung up SIP participant %s in room %s",
                call.sip_participant_identity,
                call.room_name,
            )
        finally:
            await lk_api.aclose()
