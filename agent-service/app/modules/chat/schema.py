from uuid import UUID

from pydantic import BaseModel, Field, model_validator
from typing import Any

class ChatRequest(BaseModel):
    """基础对话请求"""

    thread_id: UUID
    message: str | None = Field(default=None, min_length=1)
    decision: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_input(self):
        if (self.message is None) == (self.decision is None):
            raise ValueError("请提交聊天消息或方案审批结果，二者只能选一个")
        if self.message is not None and not self.message.strip():
            raise ValueError("消息不能为空")
        if self.decision is not None and self.decision.get("action") not in ("approve", "reject"):
            raise ValueError("无效的方案审批结果")
        return self
