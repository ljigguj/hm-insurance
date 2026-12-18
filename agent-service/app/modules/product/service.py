from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.matching import find_product_matches
from app.modules.product.models import Product
from app.modules.product.repository import ProductRepository


class ProductService:

    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = ProductRepository(session)

    async def list_products(self, category: str | None = None) -> list[Product]:
        return await self.repository.query_by_category(category)

    async def match_product_name(self, product_name: str) -> list[Product]:
        products = await self.repository.list_active_names()
        return find_product_matches(product_name, products)

    async def list_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category: int,
    ) -> list[Product]:
        candidate_products: list[Product] = []

        for category in dict.fromkeys(categories): #fromkeys() 对险种去重
            products = await self.repository.find_limited_by_category(
                category=category,
                premium_min=premium_min,
                limit=limit_per_category,
            )
            candidate_products.extend(products)

        return candidate_products
