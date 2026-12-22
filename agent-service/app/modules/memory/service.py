from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ApplicationError
from .repository import ProfileRepository
from .schemas import ConfirmProfile, SavedProfile


class ProfileConflict(ApplicationError):
    status_code = 409
    code = "PROFILE_CONFLICT"
    message = "该成员的资料已变化，请在记忆管理中刷新后重试"


class ProfileService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = ProfileRepository(session)

    async def list_owned(self, user_id: int) -> list[SavedProfile]:
        return [SavedProfile.model_validate(row) for row in await self.repository.list_owned(user_id)]

    async def confirm(self, user_id: int, data: ConfirmProfile) -> SavedProfile:
        async with self.session.begin():
            saved = await self.repository.save(user_id, data)
            if saved is None:
                raise ProfileConflict
            return SavedProfile.model_validate(saved)

    async def remove(self, user_id: int, subject: str, revision: UUID) -> None:
        async with self.session.begin():
            if not await self.repository.remove(user_id, subject, revision):
                raise ProfileConflict
