import json
from decimal import Decimal

from fastapi.encoders import jsonable_encoder
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import interrupt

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
            "category": product.category,
        }, product.id


def _current_product_id(runtime: ToolRuntime[InsuranceAgentContext]) -> int | None:
    """只取本轮最近一次匹配结果。匹配失败时不能沿用上次的 ID。"""
    for message in reversed(runtime.state["messages"]):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and message.name == match_product_name.name:
            if message.status == "success" and type(message.artifact) is int:
                return message.artifact
            break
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
    matched_id = _current_product_id(runtime)
    if matched_id is None or matched_id != product_id:
        return ToolMessage(
            name="query_product_clause",
            tool_call_id=runtime.tool_call_id,
            status="error",
            content="产品 ID 未通过校验。请先调用 match_product_name 并使用其唯一匹配的 ID。若有歧义，请用户确认版本。",
        )

    from app.rag import retriever

    chunks = await retriever.retrieve(query, k, matched_id)
    if not chunks:
        return "没有查询到相关保险条款。"

    # 把model转换字典数据
    sources = {
        # 给文档编号，最终格式 {"ref-001": {"content": ""}}
        f"ref-{i:03d}": {
            "product_id": chunk.product_id,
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
