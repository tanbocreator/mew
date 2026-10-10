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

    # ── 多轮上下文 ──
    context_token_budget: int = 4000
    min_keep_turns: int = 2
    session_max_turns: int = 50


settings = Settings()
