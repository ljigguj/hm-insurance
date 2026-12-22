from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Category = Literal["medical", "critical_illness", "life", "accident"]
Subject = Annotated[str, Field(
    pattern=r"^(本人|父亲|母亲|配偶|[大小二三四五]?(儿子|女儿|孩子)[1-9]?)$",
    description="本人、父亲、母亲、配偶、儿子、女儿、孩子，可用大女儿、儿子2等区分多人",
)]


class ProfileFields(BaseModel):
    """可长期保留的字段白名单，不存原话、病史、姓名、证件或联系方式。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    age: int | None = Field(None, ge=0, le=120, strict=True)
    occupation: str | None = Field(None, min_length=1, max_length=24,
                                  pattern=r"^[\p{Han}a-zA-Z /·+-]+$")
    has_social_security: bool | None = Field(None, strict=True)
    annual_budget: int | None = Field(None, ge=0, le=100000000, strict=True, description="年预算，元")
    preferences: list[Category] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def check_fields(self):
        if len(set(self.preferences)) != len(self.preferences):
            raise ValueError("关注险种重复")
        if not self.values_for_storage():
            raise ValueError("至少填写一项画像信息")
        return self

    def values_for_storage(self) -> dict:
        values = self.model_dump(exclude_none=True)
        if not self.preferences:
            values.pop("preferences", None)
        return values


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)
    subject: Subject
    fields: ProfileFields


class SavedProfile(Profile):
    revision: UUID
    updated_at: datetime


class ConfirmProfile(Profile):
    confirmed: Literal[True]
    # 新建时不传。更新必须提交页面上看到的版本，过期的确认卡不能覆盖新资料。
    revision: UUID | None = None

    @field_validator("confirmed", mode="before")
    @classmethod
    def require_explicit_confirmation(cls, value):
        if value is not True:
            raise ValueError("请明确确认保存资料")
        return value


class Suggestion(Profile):
    revision: UUID | None = None
