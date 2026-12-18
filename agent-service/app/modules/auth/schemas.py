import re

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class LoginRequest(BaseModel):
    username: str = Field(max_length=160)
    password: SecretStr = Field(min_length=1, max_length=128)

    @field_validator("username")
    @classmethod
    def strip_username(cls, value: str) -> str:
        if not (value := value.strip()):
            raise ValueError("用户名或邮箱不能为空")
        return value


class RegisterRequest(LoginRequest):
    email: str = Field(max_length=160)
    username: str = Field(max_length=80)
    password: SecretStr = Field(min_length=6, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        if "@" in value:
            raise ValueError("用户名不能包含 @")
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+", value):
            raise ValueError("邮箱格式错误")
        return value


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    display_name: str | None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    user: UserResponse
