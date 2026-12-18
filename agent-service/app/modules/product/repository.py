from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.modules.product.models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_active_names(self) -> list[Product]:
        """名称匹配只需产品标识和名称，不加载详情、图片和保障亮点。"""
        products = await self.session.scalars(
            select(Product)
            .options(load_only(
                Product.id, Product.name, Product.insurer, Product.category, Product.clause_name
            ))
            .where(Product.status == "active")
            .order_by(Product.id)
        )
        return list(products)

    async def query_by_category(
        self,
        category: str | None,
    ) -> list[Product]:
        # 1. 组装查询条件
        # 1.1. 默认只查询 active 状态的产品
        conditions = [Product.status == "active"]
        # 1.2. 如果有 category，则追加 category 过滤
        if category:
            conditions.append(Product.category == category)

        # 2. 查询产品列表
        products = await self.session.scalars(
            select(Product)
            .where(*conditions) #*代表解包操作
            .order_by(Product.id.asc())
        )
        return products.all()

    async def find_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int,
    ) -> list[Product]:
        conditions = [
            Product.status == "active",
            Product.category == category,
        ]
        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)

        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )
        return products.all()
