"""Provision a Twilio Elastic SIP trunk so ``calling_agent.dial`` can call a phone.

Twilio's free trial gives credit, so this path costs nothing out of pocket. The
only things a human must do are create the account and verify the destination
number; everything below runs from the Account SID + Auth Token.

    export TWILIO_ACCOUNT_SID=AC...
    export TWILIO_AUTH_TOKEN=...

    python -m calling_agent.twilio_setup check
    python -m calling_agent.twilio_setup provision --country-code US
    python -m calling_agent.twilio_setup verify +919611074891
    python -m calling_agent.twilio_setup confirm +919611074891 123456

``provision`` buys a caller-ID number, creates an Elastic SIP trunk, attaches
the number, enables outbound dialing to the destination country, and writes the
``SIP_*`` settings into ``.env``. After that:

    python -m calling_agent.dial call +919611074891
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

API = "https://api.twilio.com/2010-04-01"
VOICE = "https://voice.twilio.com/v1"
TRUNKING = "https://trunking.twilio.com/v1"
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
TRUNK_NAME = "calling-agent-outbound"


def _creds() -> tuple[str, str]:
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    if not sid or not token:
        raise SystemExit(
            "Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN first.\n"
            "Find both on https://console.twilio.com (Account Info panel)."
        )
    return sid, token


def _client() -> httpx.Client:
    sid, token = _creds()
    return httpx.Client(auth=(sid, token), timeout=45.0)


def _acct() -> str:
    """Account-scoped REST base for the 2010-04-01 API."""
    sid, _token = _creds()
    return f"{API}/Accounts/{sid}"


def _ok(resp: httpx.Response, what: str) -> dict:
    if resp.status_code >= 400:
        detail = resp.text[:400]
        raise SystemExit(f"{what} failed ({resp.status_code}): {detail}")
    return resp.json()


def account_summary(client: httpx.Client, sid: str) -> dict:
    data = _ok(client.get(f"{API}/Accounts/{sid}.json"), "account lookup")
    return {
        "friendly_name": data.get("friendly_name"),
        "type": data.get("type"),
        "status": data.get("status"),
        "balance": data.get("balance"),
        "currency": data.get("balance_currency") or "USD",
    }


def find_trunk(client: httpx.Client, name: str = TRUNK_NAME) -> dict | None:
    data = _ok(client.get(f"{TRUNKING}/Trunks", params={"PageSize": 100}), "trunk list")
    for trunk in data.get("trunks", []):
        if trunk.get("friendly_name") == name:
            return trunk
    return None


def create_trunk(
    client: httpx.Client, name: str = TRUNK_NAME, domain: str | None = None
) -> dict:
    payload = {"FriendlyName": name}
    if domain:
        payload["DomainName"] = domain
    return _ok(client.post(f"{TRUNKING}/Trunks", data=payload), "trunk create")


def ensure_termination_domain(client: httpx.Client, trunk: dict, domain: str) -> str:
    """Return the trunk's termination URI, setting the domain if it has none."""
    current = trunk.get("domain_name")
    if current:
        return f"{current}.pstn.twilio.com"
    updated = _ok(
        client.post(f"{TRUNKING}/Trunks/{trunk['sid']}", data={"DomainName": domain}),
        "set trunk domain",
    )
    return f"{updated['domain_name']}.pstn.twilio.com"


def buy_number(
    client: httpx.Client, *, country_code: str = "US", area_code: str | None = None
) -> dict:
    """Buy the cheapest available voice-capable local number."""
    params = {"VoiceEnabled": "true", "SmsEnabled": "false", "PageSize": 1}
    if area_code:
        params["AreaCode"] = area_code
    available = _ok(
        client.get(
            f"{_acct()}/AvailablePhoneNumbers/{country_code}/Local.json", params=params
        ),
        "number search",
    )
    candidates = available.get("available_phone_numbers", [])
    if not candidates:
        raise SystemExit(
            f"no numbers available for {country_code}"
            + (f" area code {area_code}" if area_code else "")
        )
    chosen = candidates[0]["phone_number"]
    return _ok(
        client.post(
            f"{_acct()}/IncomingPhoneNumbers.json",
            data={"PhoneNumber": chosen, "VoiceEnabled": "true", "SmsEnabled": "false"},
        ),
        "number purchase",
    )


def trunk_numbers(client: httpx.Client, trunk_sid: str) -> list[str]:
    data = _ok(
        client.get(f"{TRUNKING}/Trunks/{trunk_sid}/PhoneNumbers"), "trunk numbers"
    )
    return [n["phone_number"] for n in data.get("phone_numbers", [])]


def attach_number(client: httpx.Client, trunk_sid: str, number_sid: str) -> None:
    _ok(
        client.post(
            f"{TRUNKING}/Trunks/{trunk_sid}/PhoneNumbers",
            data={"PhoneNumberSid": number_sid},
        ),
        "attach number",
    )


def enable_geo_permissions(client: httpx.Client, iso_codes: list[str]) -> dict:
    update = json.dumps(
        [{"IsoCode": code.upper(), "LowRisk": True, "HighRisk": True} for code in iso_codes]
    )
    return _ok(
        client.post(
            f"{VOICE}/DialingPermissions/BulkCountryUpdates.json", data={"Update": update}
        ),
        "geo permissions",
    )


def request_caller_id_verification(client: httpx.Client, number: str) -> dict:
    return _ok(
        client.post(
            f"{API}/OutgoingCallerIds.json",
            data={"PhoneNumber": number, "FriendlyName": "collections demo target"},
        ),
        "verification request",
    )


def confirm_caller_id(client: httpx.Client, number: str, code: str) -> dict:
    return _ok(
        client.post(
            f"{API}/OutgoingCallerIds.json",
            data={"PhoneNumber": number, "VerificationCode": code},
        ),
        "verification confirm",
    )


def _write_env(values: dict[str, str], path: Path = ENV_PATH) -> None:
    """Merge keys into .env without disturbing anything else."""
    existing: list[str] = []
    if path.exists():
        existing = path.read_text(encoding="utf-8").splitlines()

    seen: set[str] = set()
    updated: list[str] = []
    for line in existing:
        key = line.split("=", 1)[0].strip()
        if key in values and "=" in line:
            updated.append(f"{key}={values[key]}")
            seen.add(key)
        else:
            updated.append(line)
    for key, value in values.items():
        if key not in seen:
            updated.append(f"{key}={value}")

    path.write_text("\n".join(updated).rstrip() + "\n", encoding="utf-8")


def cmd_check(_: argparse.Namespace) -> int:
    sid, _token = _creds()
    with _client() as client:
        print(json.dumps(account_summary(client, sid), indent=2))
        trunk = find_trunk(client)
        print(json.dumps({"trunk": trunk["sid"] if trunk else None}, indent=2))
    return 0


def cmd_provision(args: argparse.Namespace) -> int:
    sid, _token = _creds()
    with _client() as client:
        summary = account_summary(client, sid)
        print(json.dumps(summary, indent=2))

        trunk = find_trunk(client) or create_trunk(
            client, domain=args.domain or f"calling-agent-{sid[-6:].lower()}"
        )
        print(f"trunk {trunk['sid']}")
        domain = args.domain or f"calling-agent-{sid[-6:].lower()}"
        uri = ensure_termination_domain(client, trunk, domain)
        print(f"termination uri {uri}")

        numbers = trunk_numbers(client, trunk["sid"])
        if numbers:
            caller_id = numbers[0]
            print(f"reusing caller id {caller_id}")
            number_sid = None
        else:
            bought = buy_number(client, country_code=args.country_code, area_code=args.area_code)
            caller_id = bought["phone_number"]
            number_sid = bought["sid"]
            print(f"bought caller id {caller_id}")
            attach_number(client, trunk["sid"], number_sid)

        if args.destination_country:
            enable_geo_permissions(client, [args.destination_country])
            print(f"enabled outbound dialing to {args.destination_country.upper()}")

        _write_env(
            {
                "SIP_ADDRESS": uri,
                "SIP_AGENT_PHONE_NUMBER": caller_id,
                "SIP_TRANSPORT": "tls",
                "SIP_TRUNK_ID": "",
            }
        )
        print(f"wrote SIP_* settings to {ENV_PATH}")
    print("\nNext:\n  python -m calling_agent.twilio_setup verify +91XXXXXXXXXX")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    with _client() as client:
        data = request_caller_id_verification(client, args.number)
        print(json.dumps({"phone_number": data.get("phone_number"), "status": "code sent"}, indent=2))
    print("\nTwilio is calling that number with a 6-digit code. Then:\n"
          f"  python -m calling_agent.twilio_setup confirm {args.number} <code>")
    return 0


def cmd_confirm(args: argparse.Namespace) -> int:
    with _client() as client:
        data = confirm_caller_id(client, args.number, args.code)
        print(json.dumps({"phone_number": data.get("phone_number"), "sid": data.get("sid")}, indent=2))
    return 0


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="calling_agent.twilio_setup",
        description="Provision Twilio SIP so the agent can place real calls.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="show account type, balance, and trunk")
    check.set_defaults(func=cmd_check)

    prov = sub.add_parser("provision", help="create trunk, number, and .env settings")
    prov.add_argument("--country-code", default="US", help="country to buy the caller ID from")
    prov.add_argument("--area-code", default=None)
    prov.add_argument("--domain", default=None, help="trunk domain label (must be unique)")
    prov.add_argument(
        "--destination-country",
        default="IN",
        help="ISO code to enable outbound dialing to (default IN)",
    )
    prov.set_defaults(func=cmd_provision)

    ver = sub.add_parser("verify", help="send the verification code to a trial number")
    ver.add_argument("number", help="E.164 number, e.g. +919611074891")
    ver.set_defaults(func=cmd_verify)

    con = sub.add_parser("confirm", help="finish trial-number verification")
    con.add_argument("number")
    con.add_argument("code")
    con.set_defaults(func=cmd_confirm)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
