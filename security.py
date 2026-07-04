from datetime import datetime, timedelta, timezone
from hashlib import sha256
import hmac
import json
from typing import Any, Dict

from .settings import settings


def hash_text(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def verify_text(value: str, expected_hash: str) -> bool:
    return hmac.compare_digest(hash_text(value), expected_hash)


def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    expiry = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload: Dict[str, Any] = {
        "sub": subject,
        "exp": expiry.isoformat(),
        "alg": settings.algorithm,
    }
    token_body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    signature = hmac.new(
        settings.secret_key.encode("utf-8"),
        token_body.encode("utf-8"),
        sha256,
    ).hexdigest()
    return f"{token_body}.{signature}"


def decode_access_token(token: str) -> Dict[str, Any]:
    token_body, signature = token.rsplit(".", 1)
    expected_signature = hmac.new(
        settings.secret_key.encode("utf-8"),
        token_body.encode("utf-8"),
        sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise ValueError("Invalid token signature.")

    payload = json.loads(token_body)
    if datetime.fromisoformat(payload["exp"]) < datetime.now(timezone.utc):
        raise ValueError("Token has expired.")
    return payload
