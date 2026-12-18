"""模型工厂：把配置翻译成一个 OpenAI 协议客户端。

全章只接一个上游，统一说 OpenAI 协议，所以这里只有一个函数。
换 GPT / Claude / DeepSeek / Ollama 只改 .env，代码不动。
"""

import json

from langchain_openai import ChatOpenAI

from app.config import settings

# 配置字段 → 环境变量名。仅用于报错时指出缺哪个变量。
_REQUIRED: tuple[tuple[str, str], ...] = (
    ("llm_base_url", "LLM_BASE_URL"),
    ("llm_api_key", "LLM_API_KEY"),
    ("llm_model", "LLM_MODEL"),
)


def get_chat_model(model: str | None = None) -> ChatOpenAI:
    """构造上游客户端。配置有缺就抛，不返回半残的实例。

    `model` 只覆盖模型名（ch06 的意图降级路用它拿小模型）；base_url /
    api_key / temperature / extra_body 仍来自同一份配置。校验放在这里而
    不是 Settings 里：Settings 必须能在没有 .env 的干净环境被 import
    （否则测试收集阶段就炸），真正的非空检查由本函数承担——这里出错时
    错误信息能直指缺哪个变量。
    """
    missing = [env for attr, env in _REQUIRED if not getattr(settings, attr)]
    if missing:
        raise RuntimeError(
            f"模型配置缺失：{', '.join(missing)} 未设置。"
            "请复制 .env.example 为 .env 并填写。"
        )

    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=model or settings.llm_model,
        temperature=settings.llm_temperature,
        stream_usage=True,
        **_extra_body(),
    )


def _extra_body() -> dict[str, object]:
    """解析厂商私有参数。留空则一个字段都不发，保持请求是纯 OpenAI 协议。

    非 JSON、或 JSON 但不是一个对象（比如 `["thinking"]`）都在这里拦下：
    放过去的话上游只会回一个看不懂的 400，排查要绕一大圈。
    """
    raw = settings.llm_extra_body.strip()
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"LLM_EXTRA_BODY 不是合法 JSON：{exc}。"
            '格式形如 {"thinking": {"type": "disabled"}}。'
        ) from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"LLM_EXTRA_BODY 必须是一个 JSON 对象，收到 {type(parsed).__name__}。"
        )

    return {"extra_body": parsed}
