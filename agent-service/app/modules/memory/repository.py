from uuid import UUID, uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from .models import UserProfile
from .schemas import ConfirmProfile


class ProfileRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_owned(self, user_id: int):
        rows = await self.session.scalars(
            select(UserProfile).where(UserProfile.user_id == user_id)
            .order_by((UserProfile.subject == "本人").desc(), UserProfile.updated_at.desc())
        )
        return rows.all()

    async def save(self, user_id: int, data: ConfirmProfile) -> UserProfile | None:
        values = data.fields.values_for_storage()
        if data.revision is None:
            stmt = insert(UserProfile).values(
                user_id=user_id, subject=data.subject, fields=values
            ).on_conflict_do_nothing()
        else:
            stmt = update(UserProfile).where(
                UserProfile.user_id == user_id,
                UserProfile.subject == data.subject,
                UserProfile.revision == data.revision,
            ).values(fields=values, revision=uuid4())
        return await self.session.scalar(stmt.returning(UserProfile), execution_options={"populate_existing": True})

    async def remove(self, user_id: int, subject: str, revision: UUID) -> bool:
        stmt = delete(UserProfile).where(
            UserProfile.user_id == user_id,
            UserProfile.subject == subject,
            UserProfile.revision == revision,
        ).returning(UserProfile.revision)
        return await self.session.scalar(stmt) is not None
