from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from pwdlib.hashers.bcrypt import BcryptHasher
from sqlalchemy import select

from app.core.config import settings
from app.infra.database import AsyncSessionFactory
from .models import User

password_hash = PasswordHash((Argon2Hasher(), BcryptHasher()))
bearer = HTTPBearer(auto_error=False)

TOKEN_ALGORITHM = "HS256"
TOKEN_ISSUER = "hm-insurance"
TOKEN_AUDIENCE = "hm-insurance-api"
TOKEN_LIFETIME = timedelta(minutes=30)


def create_access_token(user_id: int) -> str:
    #登录时签发令牌
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "sub": str(user_id),
            "iat": now,
            "exp": now + TOKEN_LIFETIME,
            "iss": TOKEN_ISSUER,
            "aud": TOKEN_AUDIENCE,
        },
        settings.auth.jwt_secret.get_secret_value(),
        algorithm=TOKEN_ALGORITHM,
    )


async def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> int:
    unauthorized = HTTPException(
        status_code=401,
        detail="请重新登录",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None:
        raise unauthorized
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.auth.jwt_secret.get_secret_value(),
            algorithms=[TOKEN_ALGORITHM],
            issuer=TOKEN_ISSUER,
            audience=TOKEN_AUDIENCE,
            options={"require": ["sub", "iat", "exp", "iss", "aud"]},
        )
        user_id = int(claims["sub"])
        if not 0 < user_id < 2**63:
            raise ValueError("Invalid user ID")
    except (jwt.InvalidTokenError, TypeError, ValueError):
        raise unauthorized from None

    async with AsyncSessionFactory() as session:
        status = await session.scalar(select(User.status).where(User.id == user_id))
    if status != "active":
        raise unauthorized
    return user_id


CurrentUserId = Annotated[int, Depends(get_current_user_id)]
