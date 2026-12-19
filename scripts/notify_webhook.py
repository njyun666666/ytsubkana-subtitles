"""HMAC-SHA256 signed webhook notifier for YTSubKana Path B status callbacks.

Computes:
- X-YTSubKana-Timestamp: Unix epoch seconds (string)
- X-YTSubKana-Signature: sha256=<HMAC-SHA256 hex of "{timestamp}.{raw_body}">
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schema_validator import subtitle_relpath, validate_video_id  # noqa: E402

VALID_STATUSES = frozenset({"READY", "FAILED"})
DEFAULT_MAX_SKEW_SECONDS = 300


def sign_webhook_payload(secret: str, raw_body: str, timestamp: int | str) -> str:
    """Compute `sha256=<hex>` HMAC-SHA256 signature over `{timestamp}.{raw_body}`."""
    if not isinstance(secret, str) or not secret:
        raise ValueError("WEBHOOK_SECRET must be a non-empty string")
    ts_str = str(int(timestamp))
    message = f"{ts_str}.{raw_body}".encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(
    secret: str,
    raw_body: str,
    timestamp: int | str,
    signature: str,
    *,
    now: int | None = None,
    max_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS,
) -> bool:
    """Verify HMAC-SHA256 signature and ±300s timestamp replay window in constant time."""
    if not secret or not signature or not isinstance(signature, str):
        return False
    try:
        ts_int = int(timestamp)
    except (TypeError, ValueError):
        return False

    current_ts = int(time.time()) if now is None else int(now)
    if abs(current_ts - ts_int) > max_skew_seconds:
        return False

    expected = sign_webhook_payload(secret, raw_body, ts_int)
    return hmac.compare_digest(expected, signature)


def build_webhook_payload(
    video_id: str,
    status: str,
    subtitle_path: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a validated JSON payload for `/api/webhooks/transcription`."""
    vid = validate_video_id(video_id)
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid webhook status {status!r}; expected one of {sorted(VALID_STATUSES)}")

    payload: dict[str, Any] = {
        "videoId": vid,
        "status": status,
        "subtitlePath": subtitle_path or subtitle_relpath(vid),
    }
    if error:
        payload["error"] = str(error)[:1000]
    return payload


def send_webhook(
    *,
    callback_url: str,
    secret: str,
    video_id: str,
    status: str,
    subtitle_path: str | None = None,
    error: str | None = None,
    timestamp: int | None = None,
    timeout: float = 20.0,
    allow_insecure_http: bool = False,
) -> dict[str, Any]:
    """Sign and POST the transcription status payload to `callback_url`."""
    import requests

    if allow_insecure_http:
        if not callback_url.startswith(("https://", "http://")):
            raise ValueError("callback_url must start with http:// or https://")
    elif not callback_url.startswith("https://"):
        raise ValueError("callback_url must start with https://")

    payload = build_webhook_payload(
        video_id=video_id,
        status=status,
        subtitle_path=subtitle_path,
        error=error,
    )
    raw_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    ts = int(time.time()) if timestamp is None else int(timestamp)
    signature = sign_webhook_payload(secret, raw_body, ts)

    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-YTSubKana-Timestamp": str(ts),
        "X-YTSubKana-Signature": signature,
    }
    response = requests.post(
        callback_url,
        data=raw_body.encode("utf-8"),
        headers=headers,
        timeout=timeout,
        allow_redirects=False,
    )
    response.raise_for_status()
    return {
        "status_code": response.status_code,
        "timestamp": str(ts),
        "payload": payload,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send an HMAC-SHA256 signed transcription status webhook to YTSubKana."
    )
    parser.add_argument("--video-id", required=True, help="11-character YouTube videoId")
    parser.add_argument("--status", required=True, choices=sorted(VALID_STATUSES))
    parser.add_argument("--callback-url", required=True, help="Destination webhook URL")
    parser.add_argument("--subtitle-path", default=None, help="Optional override subtitle path")
    parser.add_argument("--error", default=None, help="Optional error summary when status=FAILED")
    args = parser.parse_args(argv)

    secret = os.environ.get("WEBHOOK_SECRET", "")
    if not secret:
        print("ERROR: WEBHOOK_SECRET environment variable is required.", file=sys.stderr)
        return 1

    result = send_webhook(
        callback_url=args.callback_url,
        secret=secret,
        video_id=args.video_id,
        status=args.status,
        subtitle_path=args.subtitle_path,
        error=args.error,
    )
    print(
        f"Webhook delivered: status={result['payload']['status']} "
        f"videoId={result['payload']['videoId']} http={result['status_code']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
