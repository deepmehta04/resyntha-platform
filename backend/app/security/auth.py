"""Authentication and investigation-scoped authorization helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings
from app.modules.investigation.domain.models import Investigation
from app.observability.logger import get_logger

logger = get_logger(__name__)

_bearer_scheme = HTTPBearer(auto_error=False)
_DEV_EPHEMERAL_SECRET: str | None = None


@dataclass(frozen=True)
class AuthenticatedActor:
    """Verified principal extracted from a signed bearer token."""

    user_id: str
    roles: tuple[str, ...] = ()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def resolve_signing_secret() -> str:
    """Return the active HMAC signing secret for JWT verification/signing."""
    global _DEV_EPHEMERAL_SECRET
    settings = get_settings()
    secret = settings.SECRET_KEY.strip()
    if secret:
        return secret
    if settings.ENVIRONMENT.is_production:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication signing key is not configured",
        )
    if _DEV_EPHEMERAL_SECRET is None:
        _DEV_EPHEMERAL_SECRET = os.environ.get(
            "RESYNTHA_DEV_AUTH_SECRET",
            secrets.token_urlsafe(32),
        )
    return _DEV_EPHEMERAL_SECRET


def create_access_token(
    user_id: str,
    *,
    roles: tuple[str, ...] = (),
    expires_seconds: int = 3600,
    secret: str | None = None,
) -> str:
    """Create a compact HS256 JWT carrying ``sub``, ``roles``, ``iat``, and ``exp``."""
    signing_secret = secret if secret is not None else resolve_signing_secret()
    now = int(time.time())
    header = _b64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": user_id,
                "roles": list(roles),
                "iat": now,
                "exp": now + expires_seconds,
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url_encode(
        hmac.new(signing_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    )
    return f"{header}.{payload}.{sig}"


def decode_access_token(token: str, *, secret: str | None = None) -> AuthenticatedActor:
    """Verify an HS256 bearer token and return the authenticated principal."""
    signing_secret = secret if secret is not None else resolve_signing_secret()
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token format",
            headers={"WWW-Authenticate": "Bearer"},
        )

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64))
        if not isinstance(header, dict) or header.get("alg") != "HS256":
            raise ValueError("Unsupported JWT algorithm")
        expected_sig = _b64url_encode(
            hmac.new(
                signing_secret.encode("utf-8"),
                f"{header_b64}.{payload_b64}".encode("ascii"),
                hashlib.sha256,
            ).digest()
        )
        if not hmac.compare_digest(expected_sig, sig_b64):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(payload_b64))
        if not isinstance(payload, dict):
            raise ValueError("Invalid JWT payload")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool) or exp <= time.time():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )

    sub = payload.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing subject",
            headers={"WWW-Authenticate": "Bearer"},
        )

    raw_roles = payload.get("roles") or []
    roles = tuple(str(r) for r in raw_roles if isinstance(r, str) and r.strip())
    return AuthenticatedActor(user_id=sub.strip(), roles=roles)


def get_optional_authenticated_actor(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedActor | None:
    """Validate optional bearer credentials if provided."""
    if credentials is None or not credentials.credentials:
        return None
    if credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer authentication scheme required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)


def require_authenticated_actor(
    actor: AuthenticatedActor | None = Depends(get_optional_authenticated_actor),
) -> AuthenticatedActor:
    """Enforce bearer authentication for protected endpoints."""
    if actor is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return actor


def authorize_investigation_access(
    investigation: Investigation,
    actor: AuthenticatedActor,
) -> None:
    """Enforce investigation-scoped authorization to prevent cross-user access."""
    if "admin" in actor.roles:
        return
    if investigation.owner_id is not None and investigation.owner_id != actor.user_id:
        logger.warning(
            "investigation_authorization_denied",
            investigation_id=str(investigation.id),
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not authorized to access approvals for this investigation",
        )
