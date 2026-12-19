import time

import jwt
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from documind.api.auth import current_user, issue_dev_token
from documind.config import get_settings


def test_dev_token_decodes():
    token = issue_dev_token("u1", ["platform", "data"])
    payload = jwt.decode(token, get_settings().jwt_secret, algorithms=["HS256"])
    assert payload["sub"] == "u1"
    assert set(payload["teams"]) == {"platform", "data"}


def test_wrong_signature_is_rejected():
    token = issue_dev_token("u1", ["platform"])
    with pytest.raises(jwt.PyJWTError):
        jwt.decode(token, "a-different-secret-with-at-least-32-bytes", algorithms=["HS256"])


async def test_current_user_uses_signed_teams():
    token = issue_dev_token("u1", ["platform"])
    user = await current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials=token))
    assert user == {"user_id": "u1", "teams": ["platform"]}


@pytest.mark.parametrize(
    "claims",
    [
        {"sub": "u1", "teams": "platform"},
        {"sub": "u1", "teams": [42]},
        {"sub": "", "teams": []},
        {"teams": ["platform"]},
    ],
)
async def test_invalid_claims_are_rejected(claims):
    payload = {"iat": int(time.time()), "exp": int(time.time()) + 60, **claims}
    token = jwt.encode(payload, get_settings().jwt_secret, algorithm="HS256")
    with pytest.raises(HTTPException) as error:
        await current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials=token))
    assert error.value.status_code == 401


def test_production_cannot_issue_tokens(monkeypatch):
    monkeypatch.setattr(get_settings(), "environment", "production")
    with pytest.raises(HTTPException) as error:
        issue_dev_token("u1", ["admin"])
    assert error.value.status_code == 404
