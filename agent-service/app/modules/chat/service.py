import asyncio
from collections.abc import AsyncIterator
from uuid import UUID

from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from langgraph.types import Command
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import AdditionalInfo, InsuranceAgentContext
from app.modules.chat.schema import ChatRequest
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.chat_threads.repository import ChatThreadRepository
from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.memory.extraction import suggest_profiles
from app.modules.memory.service import ProfileService


class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.plans = InsurancePlanRepository(session)
        self.profiles = ProfileService(session)
        self.agent = agent

    async def stream_chat(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        # 在调用模型前释放数据库连接，身份始终来自认证依赖。
        async with self.session.begin():
            thread = await self.repository.find_owned(request.thread_id, user_id)
            if thread is None:
                raise ChatThreadNotFoundError
            context = InsuranceAgentContext(
                user_id=user_id,
                profiles=tuple(await self.profiles.list_owned(user_id)),
                saved_plan_count=await self.plans.count_owned(user_id),
            )

        # 候选只发给当前页面，确认画像走单独的 PUT，不触发或恢复方案审批。
        draft = None
        if request.message:
            draft = asyncio.create_task(suggest_profiles(request.message, context.profiles))
        try:
            async for event in self._stream_reply(context, request):
                yield event
            if draft is not None and (suggestions := await draft):
                yield ServerSentEvent(
                    event="memory_suggestion",
                    data=[item.model_dump(mode="json", exclude_none=True) for item in suggestions],
                )
        finally:
            if draft is not None and not draft.done():
                draft.cancel()
                await asyncio.gather(draft, return_exceptions=True)
        yield ServerSentEvent(data="[DONE]", event="done")

    async def _stream_reply(
        self, context: InsuranceAgentContext, request: ChatRequest
    ) -> AsyncIterator[ServerSentEvent]:
        if request.decision:
            _input = Command(resume=request.decision)
        else:
            _input = {"messages": [HumanMessage(content=request.message)]}

        config = {"configurable": {"thread_id": str(request.thread_id)}}
        stream = await self.agent.astream_events(
            _input,
            config,
            version="v3",
            transformers=[CustomTransformer],
            context=context,
        )
        final_message_id: str | None = None
        additional_info: AdditionalInfo = {}
        saved_plan_ids: set[UUID] = set()

        async for event in stream:
            method = event["method"]
            if method == "messages":
                data, metadata = event["params"]["data"]
                if isinstance(data, AIMessage):
                    if data.text and not data.tool_calls:
                        final_message_id = data.id
                        yield ServerSentEvent(data=data.text, event="message")
                elif isinstance(data, dict) and metadata.get("langgraph_node") != "route":
                    if data.get("event") == "message-start":
                        final_message_id = data.get("id")
                    elif text := (data.get("delta") or {}).get("text"):
                        yield ServerSentEvent(data=text, event="message")

            if method == 'custom':
                data = event["params"]["data"]
                if isinstance(data, dict) and data.get("type") == "additional_info":
                    additional_info = data.get("data", {})
                    yield ServerSentEvent(data=additional_info, event="additional_info")
                elif isinstance(data, dict) and data.get("type") == "plan_saved":
                    saved_plan_ids.add(UUID(data["plan_id"]))
        # 等本轮图执行完成再展示卡片，此时刷新可以从历史工具消息恢复同一份方案。
        if saved_plan_ids:
            async with self.session.begin():
                items = await self.plans.list_items(context.user_id, saved_plan_ids)
            yield ServerSentEvent(
                event="additional_info",
                data={"plan_items": [item.model_dump(mode="json") for item in items]},
            )
        #处理interrupt事件
        interrupts = await stream.interrupts()
        for item in interrupts:
            yield ServerSentEvent(data=item.value, event="interrupt")

        if final_message_id and additional_info and not interrupts:
            # 将additional_info更新到state中
            await self.agent.aupdate_state(
                config,
                {"additional_info": {final_message_id: additional_info}}
            )
