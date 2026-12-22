from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ApplicationError
from app.modules.insurance_plan.models import InsurancePlan
from app.modules.insurance_plan.repository import InsurancePlanRepository
from app.modules.insurance_plan.schemas import InsurancePlanCreate, InsurancePlanDetail


class PlanNotFound(ApplicationError):
    status_code = 404
    code = "PLAN_NOT_FOUND"
    message = "保险方案不存在"


class PlanItemNotFound(ApplicationError):
    status_code = 404
    code = "PLAN_ITEM_NOT_FOUND"
    message = "方案明细不存在"


class InsurancePlanService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = InsurancePlanRepository(session)

    async def create_plan(
        self,
        user_id: int,
        data: InsurancePlanCreate,
    ) -> UUID:
        try:
            plan = await self.repository.create(
                user_id=user_id,
                data=data,
            )
            await self.session.commit()
            return plan.id
        except Exception:
            await self.session.rollback()
            raise

    async def get_plan(self, user_id: int, plan_id: UUID) -> InsurancePlanDetail:
        plan = await self.repository.find_owned(user_id, plan_id)
        if plan is None:
            raise PlanNotFound
        return await self._detail(plan)

    async def list_for_advisor(self, user_id: int, offset: int = 0) -> dict:
        """只返回本次答复需要的方案字段，不复制旧画像和投保人信息。"""
        limit = 5
        plans = await self.repository.page_owned(user_id, offset, limit + 1)
        items = await self.repository.list_items(user_id, {p.id for p in plans[:limit]})
        return {
            "next_offset": offset + limit if len(plans) > limit else None,
            "plans": [
                {
                    "plan_name": plan.plan_name,
                    "created_at": plan.created_at.isoformat(),
                    "status": plan.status,
                    "annual_premium_budget": plan.annual_premium_budget,
                    "items": [
                        item.model_dump(include={
                            "product_name", "product_id", "category", "annual_premium_budget", "status"
                        }, mode="json")
                        for item in items if item.plan_id == plan.id
                    ],
                }
                for plan in plans[:limit]
            ],
        }

    async def mark_item_insured(
        self, user_id: int, plan_id: UUID, item_id: UUID
    ) -> InsurancePlanDetail:
        async with self.session.begin():
            # 同一方案的两个明细可能同时提交，先锁定方案再计算整体状态。
            plan = await self.repository.find_owned(user_id, plan_id, lock=True)
            if plan is None:
                raise PlanNotFound
            item = await self.repository.find_item(plan_id, item_id)
            if item is None:
                raise PlanItemNotFound
            if item.status != "insured":
                item.status = "insured"
                await self.session.flush()
            detail = await self._detail(plan)
            plan.status = "insured" if all(i.status == "insured" for i in detail.items) else "applying"
            detail.status = plan.status
        return detail

    async def _detail(self, plan: InsurancePlan) -> InsurancePlanDetail:
        return InsurancePlanDetail(
            id=plan.id,
            plan_name=plan.plan_name,
            summary=plan.summary,
            annual_premium_budget=plan.annual_premium_budget,
            status=plan.status,
            items=await self.repository.list_items(plan.user_id, {plan.id}),
        )
