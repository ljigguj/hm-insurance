import json
from collections import defaultdict
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from langgraph.graph.state import CompiledStateGraph
from .exceptions import ChatThreadNotFoundError
from .repository import ChatThreadRepository
from .models import ChatThread
from uuid import UUID
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.chat_threads.schemas import (
    ChatHistoryResponse,
    ChatMessageResponse,
)

class ChatThreadService:

    def __init__(self, session: AsyncSession,agent: CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.plans = InsurancePlanRepository(session)
        self.agent = agent

    async def add(self, user_id: int , title: str):
        # 用上下文管理，开启事务，运行完成，自动commit，出现异常，自动rollback
        async with self.session.begin():
            # 创建对象，对象 映射 到数据库 一条数据
            chat_thread = ChatThread(user_id = user_id, title = title)
            # 新增对象，就是插入一条数据
            await self.repository.add(chat_thread)

            return chat_thread

    async def list_by_user(self, user_id: int):
        return await self.repository.list_by_user_id(user_id)

    async def rename(
            self,
            thread_id: UUID,
            user_id: int,
            title: str
    ) -> ChatThread:
        async with self.session.begin():
            # 1.根据thread_id和user_id查询，判断是否匹配
            thread = await self.repository.find_owned(thread_id, user_id)
            if thread is None:
                # 为None，说明不存在，或者不属于当前用户，抛出异常
                # raise: 就是指扔出去一个异常，代码会立刻终止，结束运行，把异常扔给调用者
                raise ChatThreadNotFoundError

            # 2.查询后直接修改字段，触发数据库更新
            thread.title = title

            # 3.刷新数据，重新从数据库中查出最新值
            await self.session.flush()
            await self.session.refresh(thread)

        return thread

    async def delete(
            self,
            thread_id: UUID,
            user_id: int,
    ) -> None:
        async with self.session.begin():
            thread = await self.repository.find_owned(thread_id, user_id)
            if thread is None:
                raise ChatThreadNotFoundError

            # 2.删除Checkpointer中的会话状态
            await self.agent.checkpointer.adelete_thread(str(thread_id))

            # 3.删除会话元数据
            await self.repository.delete(thread)


    async def get_history(
        self,
        thread_id: UUID,
        user_id: int,
    ) -> ChatHistoryResponse:
        # 1.校验会话归属
        thread = await self.repository.find_owned(thread_id, user_id)
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.读取Agent最新状态
        config = {"configurable": {"thread_id": str(thread_id)}}
        snapshot = await self.agent.aget_state(config)

        # 3.读取additional_info
        additional_infos = snapshot.values.get("additional_info", {})

        messages = await self._history_messages(
            user_id, snapshot.values.get("messages", []), additional_infos
        )
        # 5.处理interrupt
        interrupts = None
        if hasattr(snapshot, 'interrupts') and snapshot.interrupts:
            interrupts = snapshot.interrupts
        elif hasattr(snapshot, 'tasks') and snapshot.tasks:
            for task in snapshot.tasks:
                if hasattr(task, 'interrupts') and task.interrupts:
                    interrupts = task.interrupts
                    break

        return ChatHistoryResponse(
            thread_id=thread_id,
            messages=messages,
            interrupt=interrupts[0].value if interrupts else None
        )

    async def _history_messages(
        self, user_id: int, history: list[BaseMessage], additional_infos: dict[str, dict]
    ) -> list[ChatMessageResponse]:
        # 工具结果里的 plan_id 随对话持久化，旧会话也可以按当前数据库状态恢复卡片。
        saved_ids: dict[int, UUID] = {}
        for index, message in enumerate(history):
            if isinstance(message, ToolMessage) and message.name == "save_insurance_plan":
                try:
                    result = json.loads(message.text)
                    if isinstance(result, dict) and isinstance(result.get("plan_id"), str):
                        saved_ids[index] = UUID(result["plan_id"])
                except ValueError:
                    continue  # 拒绝、工具错误等结果没有有效的方案 ID

        items_by_plan = defaultdict(list)
        for item in await self.plans.list_items(user_id, set(saved_ids.values())):
            items_by_plan[item.plan_id].append(item.model_dump(mode="json"))

        messages = []
        pending_items = []
        for index, message in enumerate(history):
            if index in saved_ids:
                pending_items.extend(items_by_plan[saved_ids[index]])
            elif isinstance(message, HumanMessage):
                if pending_items:
                    messages.append(saved_plan_reply(pending_items))
                    pending_items = []
                if message.text:
                    messages.append(ChatMessageResponse(
                        role="user", content=message.text, additional_info=additional_infos.get(message.id)
                    ))
            elif isinstance(message, AIMessage):
                info = additional_infos.get(message.id)
                if pending_items and not message.tool_calls:
                    messages.append(saved_plan_reply(pending_items, message.text, info))
                    pending_items = []
                elif message.text:
                    messages.append(ChatMessageResponse(
                        role="assistant", content=message.text, additional_info=info
                    ))
        if pending_items:
            # 已经落库但最后一条模型回复缺失时，仍展示本轮已保存的方案。
            messages.append(saved_plan_reply(pending_items))
        return messages


def saved_plan_reply(
    items: list[dict], text: str = "", sources: dict | None = None
) -> ChatMessageResponse:
    info: dict[str, Any] = {"plan_items": items}
    if sources:
        info["clause_sources"] = sources
    return ChatMessageResponse(
        role="assistant", content=text or "保险方案已保存。", additional_info=info
    )
