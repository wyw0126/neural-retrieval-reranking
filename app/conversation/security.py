"""JWT access tokens and Argon2id password hashes; no plaintext storage."""
from datetime import datetime, timedelta, timezone
from uuid import UUID

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

ISSUER = "neural-retrieval-conversation"
AUDIENCE = "conversation-api"
_hasher = PasswordHasher()
# Perform comparable verification work for nonexistent users.
_dummy = _hasher.hash("not-a-real-user-password")


def hash_password(password):
    return _hasher.hash(password)


def verify_password(password, encoded):
    try:
        valid = _hasher.verify(encoded or _dummy, password)
        return valid and encoded is not None
    except (VerificationError, InvalidHashError):
        return False


def issue_token(user_id, settings):
    now = datetime.now(timezone.utc)
    return jwt.encode({"sub": str(user_id), "iss": ISSUER, "aud": AUDIENCE,
                       "iat": now, "exp": now + timedelta(minutes=settings.business_token_minutes)},
                      settings.business_jwt_secret.get_secret_value(), algorithm="HS256")


def token_user(token, settings):
    payload = jwt.decode(token, settings.business_jwt_secret.get_secret_value(),
                         algorithms=["HS256"], issuer=ISSUER, audience=AUDIENCE,
                         options={"require": ["sub", "iss", "aud", "iat", "exp"]})
    return UUID(payload["sub"])
