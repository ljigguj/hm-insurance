from collections.abc import AsyncIterator
from uuid import UUID
from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.stream import CustomTransformer
from sqlalchemy.ext.asyncio import AsyncSession
from langgraph.types import Command
from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.chat.schema import ChatRequest
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.chat_threads.repository import ChatThreadRepository
from app.core.logging import get_logger
from app.agents.schemas import AdditionalInfo, InsuranceAgentContext
logger = get_logger(__name__)
#展示ai的对话到该用户对话框
class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.plans = InsurancePlanRepository(session)
        self.agent = agent

    async def stream_chat(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.校验通过后，调用Agent

        # 2.1.准备Agent输入
        if request.decision:
            _input = Command(resume=request.decision)
        else:
            _input = {"messages": [HumanMessage(content=request.message)]}

        config = {"configurable": {"thread_id": str(request.thread_id)}}

        # 2.2.使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config,
            version="v3",
            transformers=[CustomTransformer],
            context=InsuranceAgentContext(user_id=user_id),
        )

        # 2.2.1.记录AIMessage的ID和引用信息
        final_message_id: str | None = None
        additional_info: AdditionalInfo = {}
        saved_plan_ids: set[UUID] = set()

        '''
   数据类型
   # messages类型event
{
"method": "messages",
"params": {
   "namespace":"chitchat",
   "timestamp": 1787117130112, 
   "data": ( # message类型事件，data是tuple格式
       # tuple的第一个位置可能是dict，也可能是AIMessage（手动返回AIMessage的情况）
       {"event": "content-block-delta", "delta": {"type": "text-delta", "text": "你好"}},
       {"thread_id": "973773a6-4e67-48f1-973a-6592bbff464b", ...}
   ),
},
"seq": 416,
"type": "event"
}

# custom类型event
{
"method": "custom",
"params": {
   "namespace":"chitchat",
   "timestamp": 1787117130112, 
   "data": {}, # custom类型事件，data格式由事件发起者决定，不确定类型
},
"seq": 416,
"type": "event"'''


        async for event in stream:
            logger.info(event)
            method = event['method']
            # 判断事件类型，可以是messages、interrupts等等
            if method == 'messages':
                data = event['params']['data'][0]
                if isinstance(data, AIMessage):
                    yield ServerSentEvent(data=data.content, event="message")
                elif data.get('delta') and data['delta'].get('text'):
                    yield ServerSentEvent(data=data['delta'].get('text'), event="message")
                elif data.get('event') == 'message-start' and data.get('id'):
                    # 第一个消息片段会传递Message的id
                    final_message_id = data.get('id')

            if method == 'custom':
                data = event["params"]["data"]
                if isinstance(data, dict) and data.get("type") == "additional_info":
                    additional_info = data.get("data", {})
                    yield ServerSentEvent(data=additional_info, event="additional_info")
                elif isinstance(data, dict) and data.get("type") == "plan_saved":
                    saved_plan_ids.add(UUID(data["plan_id"]))
        # 等本轮图执行完成再展示卡片，此时刷新可以从历史工具消息恢复同一份方案。
        if saved_plan_ids:
            items = await self.plans.list_items(user_id, saved_plan_ids)
            yield ServerSentEvent(
                event="additional_info",
                data={"plan_items": [item.model_dump(mode="json") for item in items]},
            )
        #处理interrupt事件
        interrupts = await stream.interrupts()
        for item in interrupts:
            yield ServerSentEvent(data=item.value, event="interrupt")

        if final_message_id and additional_info:
            # 将additional_info更新到state中
            await self.agent.aupdate_state(
                config,
                {"additional_info": {final_message_id: additional_info}}
            )
        # 2.6.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")
