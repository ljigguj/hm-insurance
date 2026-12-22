from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.auth.security import CurrentUserId
from .schemas import ConfirmProfile, SavedProfile, Subject
from .service import ProfileService

router = APIRouter(prefix="/api/v1/memories", tags=["跨会话记忆"])
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get("")
async def list_profiles(user_id: CurrentUserId, session: Session) -> list[SavedProfile]:
    return await ProfileService(session).list_owned(user_id)


@router.put("")
async def confirm_profile(
    data: ConfirmProfile, user_id: CurrentUserId, session: Session
) -> SavedProfile:
    """确认当前展示的完整画像。未提交的旧字段将被清除。"""
    return await ProfileService(session).confirm(user_id, data)


@router.delete("/{subject}", status_code=204)
async def delete_profile(subject: Subject, revision: UUID, user_id: CurrentUserId, session: Session):
    await ProfileService(session).remove(user_id, subject, revision)
