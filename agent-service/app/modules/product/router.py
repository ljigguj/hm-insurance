from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from decimal import Decimal
from typing import Annotated
from app.modules.product.schemas import ProductResponse
from app.modules.product.service import ProductService
from app.infra.database import get_session
router = APIRouter(prefix="/api/v1/products", tags=["产品管理的相关接口"])

#依赖注入写法
async def get_product_service(
    session: AsyncSession = Depends(get_session),
) -> ProductService:
    return ProductService(session)


@router.get("", response_model=list[ProductResponse])
async def list_products(
    category: str | None = None,
    service: ProductService = Depends(get_product_service),
) -> list[ProductResponse]:
    return await service.list_products(category)
'''
@router.get("",response_model=list[ProductResponse]) #响应格式为之前定义的ProductResponse schema中
async def list_products(
        category: str | None = None,
        session: AsyncSession = Depends(get_session) #直接调用infra里面的getsession函数得到一个session给左边
) -> list[ProductResponse]:
    #1.创建service
    service = ProductService(session)
    #2.执行查询
    return await service.list_products(category) #fastapi自动将list【product】 转为list【productResponse】


'''

@router.get("/candidates", response_model=list[ProductResponse])
async def list_candidates(
    categories: list[str] = Query(min_length=1),
    premium_min: Decimal | None = None,
    limit_per_category: int = 5,
    service: ProductService = Depends(get_product_service),
) -> list[ProductResponse]:
    return await service.list_candidates(
        categories=categories,
        premium_min=premium_min,
        limit_per_category=limit_per_category,
    )
