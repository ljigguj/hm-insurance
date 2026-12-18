from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from uuid import UUID
from .models import ChatThread


class ChatThreadRepository:

    def __init__(self, session:AsyncSession):
        self.session = session
    #添加对话
    async def add(self, chat_thread: ChatThread):
        self.session.add(chat_thread)


    #根据user_id 查询会话
    async def find_owned(
            self,
            thread_id: UUID,
            user_id: int,
    ) -> ChatThread | None:
        return await self.session.scalar(
            select(ChatThread).where(
                ChatThread.id == thread_id,
                ChatThread.user_id == user_id,
            )
        )

    #列出对话
    async def list_by_user_id(self, user_id: int):
        threads = await self.session.scalars(
            select(ChatThread)
            .where(ChatThread.user_id == user_id)
            .order_by(
                ChatThread.updated_at.desc(),
                ChatThread.created_at.desc()
            ) #按照更新时间降序，如果相同则按照创建时间降序
        )
        #返回列表
        return threads.all()

    #删除会话
    async def delete(self, thread: ChatThread) -> None:
        await self.session.delete(thread)

