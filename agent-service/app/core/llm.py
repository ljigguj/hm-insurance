"""项目中所有对话模型共用百炼的 OpenAI 兼容接口。"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import settings


def create_chat_model(
    *, model_name: str | None = None, max_tokens: int | None = None, temperature: float | None = None
) -> BaseChatModel:
    """默认使用 CHAT_MODEL，评审任务可单独指定模型。"""
    model = model_name or settings.llm.chat_model
    # Qwen3.8-Omni 使用 reasoning_effort 关闭思考，其他模型保留原有参数。
    thinking_options = (
        {"reasoning_effort": "none"} if model == "qwen3.8-omni-flash"
        else {"extra_body": {"enable_thinking": False}}
    )
    return init_chat_model(
        model=model,
        model_provider="openai",
        api_key=settings.llm.api_key.get_secret_value(),
        base_url=settings.llm.base_url,
        **thinking_options,
        max_tokens=max_tokens,
        **({"temperature": temperature} if temperature is not None else {}),
    )
