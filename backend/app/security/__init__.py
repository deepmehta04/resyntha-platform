"""Security hardening — auth helpers, headers, CSP, and middleware-level protections."""

from app.security.auth import (
    AuthenticatedActor,
    authorize_investigation_access,
    create_access_token,
    decode_access_token,
    get_optional_authenticated_actor,
    require_authenticated_actor,
)
from app.security.headers import DEFAULT_SECURITY_HEADERS
from app.security.middleware import SecurityHeadersMiddleware

__all__ = [
    "AuthenticatedActor",
    "DEFAULT_SECURITY_HEADERS",
    "SecurityHeadersMiddleware",
    "authorize_investigation_access",
    "create_access_token",
    "decode_access_token",
    "get_optional_authenticated_actor",
    "require_authenticated_actor",
]
