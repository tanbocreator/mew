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

    # ── 嵌入模型（Ollama 本地 BGE-M3，OpenAI 兼容端点）──
    # 和聊天模型分开配：DeepSeek 不提供 embeddings，嵌入走本机 Ollama。
    # api_key 是 OpenAI SDK 的必填项，Ollama 忽略它的值；它不承载任何密钥。
    # embed_dim 会被写进 Milvus 集合 schema，集合建好后改不了——所以冒烟脚本
    # 必须先把「上游真实维度 = 1024」验掉，别等建完库灌了一半才发现对不上。
    embed_base_url: str = "http://localhost:11434/v1"
    embed_api_key: str = "ollama"
    embed_model: str = "bge-m3"
    embed_dim: int = 1024

    # ── 多轮上下文 ──
    context_token_budget: int = 4000
    min_keep_turns: int = 2

    # 会话内存的两道上限，缺一不可（spec §6.4）：前者挡"调用方不停传新的
    # session_id"，后者挡"会话建了就再也不回来"。按 50KB/会话估算，
    # 1000 个会话 ≈ 50MB，是单进程能稳住的量级。
    #
    # ch01 还有第三道 SESSION_MAX_TURNS（单会话历史在内存里的条数上限），
    # ch02 起历史搬进了 messages 表、内存里只留一个 conversation_id，
    # 那道上限改由 history_read_limit 在 SQL 侧管——同一个攻击面，换了地方设防。
    max_sessions: int = 1000
    session_ttl_seconds: int = 3600

    # ── 数据库（Docker 里的 MySQL，spec §13）──
    # db_password 默认空串是刻意的：不给假默认。没配就是连不上，
    # 配置错误应该当场暴露成连接失败，而不是拿一个假口令去撞库。
    db_host: str = "192.168.172.130"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "mew"

    # ── 工具 ──
    # 只对超时和工具内部异常重试（spec §6.3）。mock 工具不会超时，
    # 这条是给将来接真实系统 API 留的位置——真实接口才是会抖的那个。
    tool_timeout_seconds: float = 5
    tool_max_retries: int = 1

    # ── 会话历史 ──
    # 从库里读回多少条参与裁剪（spec §7.5）。条数必须在 SQL 侧限死：
    # 内存版的历史本来就有上限，全量读回等于把这个上限搬到了 DB 侧。
    history_read_limit: int = 40


settings = Settings()
