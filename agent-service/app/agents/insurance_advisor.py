from langchain.agents import create_agent

from app.agents.schemas import InsuranceAgentContext
from app.agents.tools import (
    match_product_name,
    query_candidate_products,
    query_product_clause,
    save_insurance_plan,
)
from app.core.llm import create_chat_model
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先查询候选产品，根据用户画像，推荐合适的保险组合。生成方案后先展示给用户，仅当用户明确要求保存当前方案时，才调用 save_insurance_plan。
- 每轮查询条款都按以下步骤依次执行，不要并行调用两个工具。
  1. 先调用 match_product_name，原样保留用户提供的产品名称、数字和版本。追问同一产品时可从上下文取已确认的名称。名称中的数字不是产品 ID。
  2. 返回 ambiguous 时列出候选名称，询问用户具体版本。返回 not_found 时请用户补充全名。两种情况都应停止本轮查询，不要自行补全名称或选择版本。
  3. 只有返回 matched，才用该结果的 product_id 调用 query_product_clause，传入本轮条款问题，通常取 k=5。即使历史对话讨论过同一问题，也必须重新匹配和检索。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- query_product_clause返回的JSON对象中，每个键就是对应条款的引用编号。引用条款事实时，在相关语句后用英文方括号包裹该键。
- 只允许使用本轮query_product_clause实际返回的引用编号，不能自行编造编号，也不能直接沿用历史回答中的编号。本轮没有检索到条款时，应如实说明，不能输出无来源的引用标记。
- 回答要简短、精确，不要长篇大论。
"""


def init_insurance_agent():
    """初始化保险顾问Agent"""

    # 1.初始化模型
    model = create_chat_model()

    # 2.创建Agent
    agent = create_agent(
        model=model,
        tools=[match_product_name, query_product_clause, query_candidate_products, save_insurance_plan],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=True,
        context_schema=InsuranceAgentContext,  # Context约束
    )
    logger.info("保险顾问Agent初始化成功~✅️")
    return agent
