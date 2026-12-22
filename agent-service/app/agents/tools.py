import json
from decimal import Decimal
from typing import Annotated

from fastapi.encoders import jsonable_encoder
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import Field

from app.agents.schemas import InsuranceAgentContext
from app.infra.database import AsyncSessionFactory
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService
from app.modules.product.models import Product
from app.modules.product.service import ProductService


@tool(response_format="content_and_artifact")
async def match_product_name(product_name: str) -> tuple[dict, int | None]:
    """按用户提供的产品全名或简称查找在售产品。查询条款前必须先调用。

    Args:
        product_name: 用户提到的产品名称，保留编号、年份和版本，不要传入问题全文或猜测的 ID。
    """
    async with AsyncSessionFactory() as session:
        matches = await ProductService(session).match_product_name(product_name)
        if not matches:
            return {
                "status": "not_found",
                "message": "未匹配到在售产品，请用户补充准确的产品名称。",
            }, None
        if len(matches) > 1:
            return {
                "status": "ambiguous",
                "candidates": [p.name for p in matches],
                "message": "请列出候选产品名，等待用户确认具体产品或版本。",
            }, None

        product = matches[0]
        # content 给模型看，artifact 保存数据库 ID，供条款工具独立校验。
        return {
            "status": "matched",
            "product_id": product.id,
            "product_name": product.name,
            "clause_name": product.clause_name,
            "category": product.category,
        }, product.id


def _current_product(runtime: ToolRuntime[InsuranceAgentContext]) -> dict | None:
    """仅使用本轮最近一次成功匹配的目录记录，ID 仍由工具 artifact 校验。"""
    for message in reversed(runtime.state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.name == match_product_name.name:
            if message.status != "success" or type(message.artifact) is not int:
                return None
            try:
                result = json.loads(message.text)
            except ValueError:
                return None
            if (
                isinstance(result, dict) and result.get("status") == "matched"
                and type(result.get("product_id")) is int and result["product_id"] == message.artifact
                and isinstance(result.get("product_name"), str) and result["product_name"].strip()
            ):
                return result
            return None
    return None


@tool
async def query_candidate_products(
    categories: list[str],
    premium_min: Decimal | None = None,
    limit_per_category: int = 5
):
    """
    根据险种和保费条件查询可用于推荐的候选保险产品。具体产品条款问题先用 match_product_name。

    Args:
        categories: 产品分类列表，可选值为 medical、critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """

    async with AsyncSessionFactory() as session:
        # 1.初始化Service
        service = ProductService(session)
        # 2.调用Service，得到候选产品
        products: list[Product] = await service.list_candidates(
            categories,
            premium_min,
            limit_per_category
        )
        # 3.返回给AI，最好把Product处理成json返回
        return jsonable_encoder(products)


@tool
async def query_user_plans(
    runtime: ToolRuntime[InsuranceAgentContext],
    offset: Annotated[int, Field(ge=0, le=100000)] = 0,
) -> dict:
    """查询当前用户已保存的方案、预算、产品和实时状态。按时间倒序每页 5 份，下一页传 next_offset。"""
    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        return jsonable_encoder(await service.list_for_advisor(runtime.context.user_id, offset))


@tool
async def save_insurance_plan(
    plan: InsurancePlanCreate,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> dict[str, str]:
    """
   推荐或调整方案后，直接向用户展示方案。仅当用户明确表达保存意愿（例如“保存这套方案”）时，才调用 save_insurance_plan。用户仅表示满意时，继续正常对话。
    """

    decision = interrupt(  # 中断执行，把方案发给用户看看
        {
            "plan": plan.model_dump(mode="json"),
            "confirm_info": "是否确认保存这份保险推荐方案？",
            "action": ["approve", "reject"],
        }
    )
    # 如果用户拒绝，则拒绝向下执行
    if decision.get("action") != "approve":
        return {"message": f"用户取消保存保险方案, 原因:{decision.get('reject_reason')}"}

    async with AsyncSessionFactory() as session:
        service = InsurancePlanService(session)
        plan_id = await service.create_plan(
            user_id=runtime.context.user_id,
            data=plan,
        )

    runtime.stream_writer({"type": "plan_saved", "plan_id": str(plan_id)})
    return {
        "plan_id": str(plan_id),
        "message": "保险方案保存成功",
    }


@tool
async def query_product_clause(
    query: str,
    k: int,
    product_id: int,
    runtime: ToolRuntime[InsuranceAgentContext],
) -> str | ToolMessage:
    """等本轮 match_product_name 唯一匹配后，按其返回的 product_id 查询条款。

    Args:
        query: 需要从保险条款中查询的问题。
        k: 返回的文档数量。
        product_id: 本轮匹配结果中的 product_id，禁止从产品名称推测。
    """
    product = _current_product(runtime)
    if product is None or type(product_id) is not int or product["product_id"] != product_id:
        return ToolMessage(
            name="query_product_clause",
            tool_call_id=runtime.tool_call_id,
            status="error",
            content="产品 ID 未通过校验。请先调用 match_product_name 并使用其唯一匹配的 ID。若有歧义，请用户确认版本。",
        )

    from app.rag import retriever

    chunks = await retriever.retrieve(query, k, product_id)
    # 父块可能来自旧索引。目录中的文件名可以不同于销售名，但必须对应当前产品。
    chunks = [
        chunk for chunk in chunks
        if type(chunk.product_id) is int and chunk.product_id == product_id
        and (not product.get("clause_name") or chunk.clause_name == product["clause_name"])
    ]
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
            "product_name": product["product_name"],
            "clause_name": chunk.clause_name,
            "section_path": chunk.section_path,
            "content": chunk.content,
        }
        for i, chunk in enumerate(chunks, start=1)
    }

    # 把sources写到自定义事件中
    runtime.stream_writer({"type": "additional_info", "data": sources})

    # 以JSON格式返回
    return json.dumps(sources, ensure_ascii=False)
