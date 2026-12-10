"""Signs results so the Backend can trust them regardless of the transport.

ES256 (default): private key from RESULT_SIGNING_PRIVATE_KEY (PEM text) or RESULT_SIGNING_KEY_PATH; the public key is served at /.well-known/jwks.json.
HS256: shared secret, simpler to set up but both sides hold the signing key.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Optional

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

logger = logging.getLogger(__name__)


class ResultSigner:
    def __init__(self, alg: str, kid: str, private_pem: Optional[bytes] = None, secret: Optional[str] = None):
        self.alg = alg
        self.kid = kid
        if alg == "ES256":
            if private_pem is None:
                raise ValueError("ES256 signing needs a private key")
            self._key = serialization.load_pem_private_key(private_pem, password=None)
            if not isinstance(self._key, ec.EllipticCurvePrivateKey) or not isinstance(self._key.curve, ec.SECP256R1):
                raise ValueError("ES256 signing key must be an EC P-256 private key")
        elif alg == "HS256":
            if not secret:
                raise ValueError("HS256 signing needs a shared secret")
            self._key = secret
        else:
            raise ValueError(f"Unsupported signing algorithm: {alg}")

    @staticmethod
    def generate_dev_key() -> bytes:
        key = ec.generate_private_key(ec.SECP256R1())
        return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                 serialization.NoEncryption())

    def sign(self, payload: Dict[str, Any], *, issued_at: int | None = None) -> str:
        claims = {"iat": int(time.time()) if issued_at is None else issued_at, "iss": "liveness-ai",
                  "result": payload}
        return jwt.encode(claims, self._key, algorithm=self.alg, headers={"kid": self.kid})

    def verify(self, token: str) -> Dict[str, Any]:
        """Return the signed result payload, or raise jwt.InvalidTokenError."""
        key = self._key.public_key() if self.alg == "ES256" else self._key
        return jwt.decode(token, key, algorithms=[self.alg])["result"]

    def jwks(self) -> Dict[str, Any]:
        if self.alg != "ES256":
            return {"keys": []}
        jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(self._key.public_key()))
        jwk.update({"kid": self.kid, "use": "sig", "alg": "ES256"})
        return {"keys": [jwk]}


def build_signer(settings) -> ResultSigner:
    alg, kid = settings.RESULT_SIGNING_ALG, settings.RESULT_SIGNING_KID
    if alg == "HS256":
        return ResultSigner(alg, kid, secret=settings.RESULT_SIGNING_SECRET.get_secret_value())
    pem = settings.RESULT_SIGNING_PRIVATE_KEY.get_secret_value().strip()
    if pem:
        return ResultSigner(alg, kid, private_pem=pem.replace("\\n", "\n").encode())
    path = settings.RESULT_SIGNING_KEY_PATH
    if path and path.is_file():
        return ResultSigner(alg, kid, private_pem=path.read_bytes())
    if settings.is_production:
        raise RuntimeError("Set RESULT_SIGNING_PRIVATE_KEY or RESULT_SIGNING_KEY_PATH in production")
    logger.warning("signing.ephemeral_dev_key: results are signed with a throwaway key")
    return ResultSigner(alg, kid + "-dev", private_pem=ResultSigner.generate_dev_key())
