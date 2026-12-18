from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.modules.auth.security import CurrentUserId
from .schemas import InsurancePlanDetail
from .service import InsurancePlanService

router = APIRouter(prefix="/api/v1/insurance-plans", tags=["保险方案"])
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get("/{plan_id}")
async def get_insurance_plan(
    plan_id: UUID, user_id: CurrentUserId, session: Session
) -> InsurancePlanDetail:
    return await InsurancePlanService(session).get_plan(user_id, plan_id)


@router.patch("/{plan_id}/items/{item_id}/insured")
async def mark_plan_item_insured(
    plan_id: UUID, item_id: UUID, user_id: CurrentUserId, session: Session
) -> InsurancePlanDetail:
    return await InsurancePlanService(session).mark_item_insured(user_id, plan_id, item_id)
