from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pwdlib.exceptions import HashVerificationError, UnknownHashError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import ApplicationError
from app.infra.database import get_session
from .models import User
from .schemas import AuthResponse, LoginRequest, RegisterRequest, UserResponse
from .security import create_access_token, password_hash


class InvalidRegisterRequest(ApplicationError):
    status_code = 400
    code = "INVALID_REGISTER_REQUEST"
    message = "请输入有效的用户名、邮箱和密码，密码至少 6 位"


class InvalidCredentials(ApplicationError):
    status_code = 400
    code = "INVALID_CREDENTIALS"
    message = "用户名/邮箱或密码错误"


class UserExists(ApplicationError):
    status_code = 409
    code = "USER_EXISTS"
    message = "用户名或邮箱已存在"


class AuthRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        validation_error = InvalidRegisterRequest if self.name == "register" else InvalidCredentials

        async def handle_auth(request: Request):
            try:
                return await handle(request)
            except RequestValidationError:
                raise validation_error from None

        return handle_auth


router = APIRouter(prefix="/api/v1/auth", tags=["认证"], route_class=AuthRoute)
Session = Annotated[AsyncSession, Depends(get_session)]
DUMMY_PASSWORD_HASH = password_hash.hash("unused-login-placeholder")


def auth_response(user: User) -> AuthResponse:
    return AuthResponse(
        access_token=create_access_token(user.id),
        user=UserResponse.model_validate(user),
    )


@router.post("/register", response_model=AuthResponse)
async def register(request: RegisterRequest, session: Session) -> AuthResponse:
    hashed_password = await run_in_threadpool(password_hash.hash, request.password.get_secret_value())
    user = User(
        username=request.username,
        email=request.email,
        password_hash=hashed_password,
        display_name=request.username,
    )
    session.add(user)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if getattr(exc.orig, "sqlstate", None) == "23505":
            raise UserExists from None
        raise
    return auth_response(user)


@router.post("/login", response_model=AuthResponse)
async def login(request: LoginRequest, session: Session) -> AuthResponse:
    field = User.email if "@" in request.username else User.username
    user = await session.scalar(select(User).where(field == request.username))
    stored_hash = user.password_hash if user else DUMMY_PASSWORD_HASH
    try:
        valid = await run_in_threadpool(
            password_hash.verify, request.password.get_secret_value(), stored_hash
        )
    except (HashVerificationError, UnknownHashError):
        valid = False

    if user is None or user.status != "active" or not valid:
        raise InvalidCredentials
    return auth_response(user)
