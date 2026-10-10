"""全部运行时配置的唯一来源。

字段名小写即自动映射到同名大写环境变量（llm_api_key ← LLM_API_KEY）。
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置。优先级：init 参数 > 环境变量 / .env > 字段默认值。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── 上游模型 ──
    # 默认空串是刻意的：本模块必须能在完全没有 .env 的环境里被 import，
    # 否则单元测试一进干净环境就无法收集。非空的真正校验放在
    # get_chat_model()——那里才是配置错误应该暴露的地方。
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float = 0.3

    # 厂商私有参数的逃生口，写成一坨 JSON。留空 = 请求体里不带任何
    # 非 OpenAI 字段，这是「换 .env 即可换上游」的前提。
    # 目前唯一的用途是关 DeepSeek V4 的 thinking：实测首 token 5.0s → 1.1s，
    # 而思维链走 reasoning_content 字段，LangChain 的 ChatOpenAI 会把它丢掉，
    # 开着它用户一点也看不到，纯等。
    llm_extra_body: str = ""

    # ── 多轮上下文 ──
    context_token_budget: int = 4000
    min_keep_turns: int = 2

    # 会话内存的两道上限，缺一不可（spec §6.4）：前者挡"同一个会话聊太久"，
    # 后两者挡"调用方不停传新的 session_id"。按 50KB/会话估算，
    # 1000 个会话 ≈ 50MB，是单进程能稳住的量级。
    session_max_turns: int = 50
    max_sessions: int = 1000
    session_ttl_seconds: int = 3600


settings = Settings()
