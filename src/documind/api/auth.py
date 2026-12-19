"""JWT authentication; development token issuance is explicitly environment-gated."""

import time
import uuid

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from documind.config import get_settings
from documind.orchestrator.state import UserCtx

_bearer = HTTPBearer(auto_error=True)


async def current_user(
    creds: HTTPAuthorizationCredentials = Depends(_bearer),  # noqa: B008 - FastAPI dependency
) -> UserCtx:
    settings = get_settings()
    try:
        payload = jwt.decode(
            creds.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "iat", "teams"]},
        )
        if not isinstance(payload["sub"], str) or not payload["sub"]:
            raise jwt.InvalidTokenError("Missing subject")
        teams = payload["teams"]
        if not isinstance(teams, list) or not all(isinstance(team, str) and team for team in teams):
            raise jwt.InvalidTokenError("Invalid team claims")
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid authentication token") from exc
    return UserCtx(user_id=payload["sub"], teams=teams)


def issue_dev_token(user_id: str, teams: list[str], ttl_seconds: int = 3600) -> str:
    """Issue a local development token; never available in production."""
    settings = get_settings()
    if settings.environment != "development":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    payload = {
        "sub": user_id,
        "teams": teams,
        "jti": str(uuid.uuid4()),
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
