"""Verify Backend-issued liveness tokens after Backend has checked platform attestation."""
from __future__ import annotations

import json
from pathlib import Path

import jwt

from liveness_service.security.auth import AuthError


class SessionTokenVerifier:
    def __init__(self, issuer: str, audience: str, jwks_url: str, jwks_path: Path | None):
        self.issuer = issuer
        self.audience = audience
        self.jwks_path = jwks_path
        self.client = jwt.PyJWKClient(jwks_url, timeout=3) if jwks_url else None

    def verify(self, authorization: str | None) -> dict:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token or len(token) > 8192:
            raise AuthError(401, "A liveness bearer token is required")
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "ES256" or not isinstance(kid, str) or not kid:
                raise jwt.InvalidTokenError("Invalid signing header")
            if self.jwks_path:
                keys = json.loads(self.jwks_path.read_text(encoding="utf-8"))["keys"]
                key = jwt.PyJWK.from_dict(next(key for key in keys if key.get("kid") == kid))
            elif self.client:
                key = self.client.get_signing_key(kid)
            else:
                raise AuthError(503, "Backend token verification is not configured")
            claims = jwt.decode(
                token, key, algorithms=["ES256"], issuer=self.issuer, audience=self.audience,
                options={"require": ["exp", "iat", "iss", "aud", "jti", "kyc_session_id"]},
            )
            if any(not isinstance(claims[name], str) or not 1 <= len(claims[name]) <= 128
                   for name in ("jti", "kyc_session_id")) or type(claims["exp"]) is not int:
                raise jwt.InvalidTokenError("Invalid liveness claims")
            return claims
        except jwt.exceptions.PyJWKClientConnectionError as exc:
            raise AuthError(503, "Backend signing keys are unavailable") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise AuthError(503, "Backend signing keys are unavailable") from exc
        except (jwt.PyJWTError, KeyError, StopIteration, TypeError, ValueError) as exc:
            raise AuthError(401, "Invalid or expired liveness token") from exc
