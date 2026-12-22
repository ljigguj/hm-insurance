from decimal import Decimal
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.insurance_plan.models import (
    InsurancePlan,
    InsurancePlanItem,
)
from app.modules.insurance_plan.schemas import InsurancePlanCreate, InsurancePlanItemDetail
from app.modules.product.models import Product


class InsurancePlanRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def count_owned(self, user_id: int) -> int:
        return await self.session.scalar(
            select(func.count()).select_from(InsurancePlan).where(InsurancePlan.user_id == user_id)
        )

    async def page_owned(self, user_id: int, offset: int, limit: int):
        rows = await self.session.execute(
            select(
                InsurancePlan.id, InsurancePlan.plan_name, InsurancePlan.status,
                InsurancePlan.annual_premium_budget, InsurancePlan.created_at,
            )
            .where(InsurancePlan.user_id == user_id)
            .order_by(InsurancePlan.created_at.desc(), InsurancePlan.id.desc())
            .offset(offset).limit(limit)
        )
        return rows.all()

    async def create(
        self,
        user_id: int,
        data: InsurancePlanCreate,
    ) -> InsurancePlan:
        # 1.计算方案年缴总预算
        item_budgets = [
            item.annual_premium_budget
            for item in data.items
            if item.annual_premium_budget is not None
        ]
        annual_premium_budget = (
            sum(item_budgets, Decimal("0"))
            if item_budgets
            else None
        )

        # 2.保存保险方案
        plan = InsurancePlan(
            user_id=user_id,
            plan_name=data.plan_name,
            summary=data.summary,
            insured_profile=data.insured_profile,
            annual_premium_budget=annual_premium_budget,
        )
        self.session.add(plan)
        await self.session.flush()

        # 3.保存方案项
        plan_items = [
            InsurancePlanItem(
                plan_id=plan.id,
                product_id=item.product_id,
                priority=item.priority,
                recommendation_reason=item.recommendation_reason,
                annual_premium_budget=item.annual_premium_budget,
            )
            for item in data.items
        ]
        self.session.add_all(plan_items)
        return plan

    async def find_owned(
        self, user_id: int, plan_id: UUID, *, lock: bool = False
    ) -> InsurancePlan | None:
        stmt = select(InsurancePlan).where(
            InsurancePlan.user_id == user_id, InsurancePlan.id == plan_id
        )
        if lock:
            stmt = stmt.with_for_update()
        return await self.session.scalar(stmt)

    async def list_items(
        self, user_id: int, plan_ids: set[UUID]
    ) -> list[InsurancePlanItemDetail]:
        if not plan_ids:
            return []
        item = InsurancePlanItem
        stmt = (
            select(
                item.id, item.plan_id, InsurancePlan.plan_name, item.product_id,
                Product.name.label("product_name"), Product.category, Product.image_url,
                item.priority, item.recommendation_reason, item.annual_premium_budget, item.status,
            )
            .select_from(item)
            .join(InsurancePlan, InsurancePlan.id == item.plan_id)
            .join(Product, Product.id == item.product_id)
            .where(InsurancePlan.user_id == user_id, item.plan_id.in_(plan_ids))
            .order_by(item.plan_id, item.priority, item.created_at, item.id)
        )
        rows = (await self.session.execute(stmt)).mappings()
        return [InsurancePlanItemDetail.model_validate(row) for row in rows]

    async def find_item(self, plan_id: UUID, item_id: UUID) -> InsurancePlanItem | None:
        return await self.session.scalar(
            select(InsurancePlanItem).where(
                InsurancePlanItem.plan_id == plan_id, InsurancePlanItem.id == item_id
            )
        )
