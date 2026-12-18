from dataclasses import dataclass
from typing import Literal
from typing import Annotated, Any
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

@dataclass
class InsuranceAgentContext:
    """一次请求中共享的用户信息"""

    user_id: int

# 路由意图常量
Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "claim",
    "human_handoff",
    "fallback",
]

AdditionalInfo = dict[str, Any]

def merge_additional_info(
    left: dict[str, AdditionalInfo],
    right: dict[str, AdditionalInfo],
) -> dict[str, AdditionalInfo]:
    """按照 AI 消息 ID 合并引用信息"""
    return {**left, **right}

class RouteResult(BaseModel):
    """意图识别结果"""

    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


class InsuranceAgentState(MessagesState):
    """保险顾问主Graph状态"""

    previous_workflow: Intent
    active_workflow: Intent
    additional_info: Annotated[  # 记录AI回答中的引用来源信息
        dict[str, AdditionalInfo],
        merge_additional_info
    ]