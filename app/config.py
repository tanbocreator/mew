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

    # 单次请求带几条文本、等多久。离线构建时按批送，在线检索一条也走同一客户端。
    # 超时按秒给：空闲后首条实测 4.1s（Ollama 卸载了模型），30s 足够覆盖冷启动。
    embed_batch_size: int = 16
    embed_timeout_seconds: float = 30

    # 启动预热：在 lifespan 里先嵌入一条，把模型加载进显存。失败只 warning
    # 不阻断启动——预热是优化，不是服务能起来的前提。
    embed_warmup: bool = True
    embed_warmup_timeout_seconds: float = 60

    # ── 向量库（Milvus，与 MySQL 同机）──
    # 只存 id + vector，正文与元数据以 MySQL 为权威。milvus_token 默认空串：
    # 本地 standalone 不开认证；不给任何"看起来能用"的假凭据。
    milvus_uri: str = "http://192.168.172.130:19530"
    milvus_token: str = ""
    milvus_collection: str = "knowledge"
    # Strong：写完立刻可搜。验收流程是「构建完马上检索」，最终一致会读出空结果。
    milvus_consistency_level: str = "Strong"

    # ── 在线检索（ch04 混合检索）──
    # dense / BM25 各召回 50 条，RRF 融合后再重排到 10 条。四个数字一起
    # 决定证据池的宽度：只收窄 `rag_rerank_top_n` 不会让检索更准，只会让
    # 重排模型少看几条。
    rag_dense_top_k: int = 50
    rag_sparse_top_k: int = 50
    rag_fusion_top_k: int = 50
    rag_rerank_top_n: int = 10
    rag_rrf_k: int = 60
    # top-1 重排分下限；低于它按「证据不足」拒答。分数是 sigmoid 后的
    # 0–1。2026-11-18 最终标定（`eval.run_rag_bench --case calibrate-rerank`）：
    # 正例最低 0.0378 < 负例最高 0.1385，分布不可分，阈值设 0 关闭短路，
    # 全部交给 LLM 自评判定。
    rag_rerank_min_score: float = 0.0
    # 查询改写、证据自评、低置信度入池各自的 deadline。工具整体另有
    # `rag_tool_timeout_seconds`，这三个必须显著更小，否则慢上游会把
    # 「检索成功 + 增强步骤慢」拖成工具超时。
    rag_rewrite_timeout_seconds: float = 3
    rag_self_check_timeout_seconds: float = 3
    rag_pool_timeout_seconds: float = 2
    # query_faq 一次包含改写 + 嵌入 + 混合检索 + 重排 + 自评，
    # 15s 覆盖 Ollama 冷启动；仍超时就按故障回灌，不重试。
    rag_tool_timeout_seconds: float = 15

    # legacy：只给 `search_faq` 兼容包装用，不再是 `query_faq` 的门槛。
    rag_top_k: int = 3
    rag_score_threshold: float = 0.4

    # ── 重排（本地 CrossEncoder，bge-reranker-v2-m3）──
    # 路径为空表示没装模型；调用重排时抛 RagConfigError，不静默退化。
    rerank_model_path: str = ""
    rerank_device: str = "cuda"
    rerank_max_length: int = 512
    rerank_batch_size: int = 16
    rerank_warmup: bool = True
    rerank_warmup_timeout_seconds: float = 60

    # ── 知识库构建 ──
    knowledge_dir: str = "knowledge"
    chunk_max_chars: int = 500
    chunk_overlap_chars: int = 80

    # ── 对话挖掘 ──
    # 语义去重阈值：问题向量的余弦 ≥ 该值视为重复，只留一条。
    qa_dedup_threshold: float = 0.95
    qa_mining_batch_size: int = 8
    qa_mining_conversation_limit: int = 200
    # 单个会话拼成转写文本的字符上限，超了截断——防止一次塞爆上下文。
    qa_transcript_max_chars: int = 4000

    # 会话内存的两道上限，缺一不可（spec §6.4）：前者挡"调用方不停传新的
    # session_id"，后者挡"会话建了就再也不回来"。按 50KB/会话估算，
    # 1000 个会话 ≈ 50MB，是单进程能稳住的量级。
    #
    # ch01 还有第三道 SESSION_MAX_TURNS（单会话历史在内存里的条数上限），
    # ch02 起历史搬进了 messages 表、内存里只留一个 conversation_id，
    # 那道上限改由 SQL 侧的 CONVERSATION_HISTORY_LIMIT 管（ch07）。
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
    # 只对超时和网络连接类暂时性故障重试（ch08 spec §6.2）。业务空结果、
    # 校验失败、权限拒绝、写操作一律不重试。
    tool_timeout_seconds: float = 5
    tool_max_retries: int = 1
    # MCP 工具一次调用含一次网络往返，超时比内置工具宽；发现超时见下面的
    # mcp_discovery_timeout_seconds。
    mcp_tool_timeout_seconds: float = 10
    # 审计的 result_summary 截断长度；审计是旁路，不存全文。
    tool_audit_summary_chars: int = 500

    # ── ch08 MCP 接入 ──
    # 两个业务 MCP Server 的 Streamable HTTP 端点；服务端默认监听 9101/9102。
    mcp_logistics_url: str = "http://127.0.0.1:9101/mcp"
    mcp_after_sales_url: str = "http://127.0.0.1:9102/mcp"
    # 每轮刷新工具清单的单个 Server 发现超时；失败保留 last-known-good。
    mcp_discovery_timeout_seconds: float = 3

    # ── ch05 LangGraph 编排 ──
    # 检查点落本地 SQLite；MySQL 仍是消息审计与业务事实源。目录不可写
    # 直接报错，不静默退回内存——那会让「重启后状态没了」变成线上偶发。
    checkpoint_db_path: str = "data/checkpoints.sqlite"
    # Agent 的三层停止/预算：步数、循环内**新增** token（近似值，不含初始
    # 上下文）、单次输出。单步工具数上限防止模型一次吐一长串调用把一轮拖成
    # 很多次 IO。
    agent_max_steps: int = 5
    agent_token_budget: int = 12000
    agent_max_output_tokens: int = 1024
    agent_max_tool_calls_per_step: int = 4
    # 意图识别只做一次轻量结构化调用；超过 5s 就 fail-open 到「其他」，
    # 不让分类器把用户卡在入口。
    intent_timeout_seconds: float = 5

    # ── ch06 指代消解 / 意图识别 / 退款子流程 ──
    # 指代消解读最近 N 条纯文本历史；订单号必须在这段历史或当前话里逐字出现。
    coreference_history_messages: int = 10
    coreference_timeout_seconds: float = 6
    # 空 = 直接用主模型；非空 = 小模型先判，低置信度升级主模型重判一次。
    # 默认空是刻意的：先把准确率做上去，成本吃紧时再开降级路。
    intent_model: str = ""
    intent_escalation_model: str = ""
    intent_escalation_threshold: float = 0.6
    intent_escalation_timeout_seconds: float = 5
    # Query 扩写只发生在退款/售后子流程的检索侧；索引侧零改动。
    query_expansion_timeout_seconds: float = 3
    query_expansion_max_queries: int = 4
    # 多查询 hybrid + 一次重排的整体 deadline，比单查询宽。
    refund_retrieval_timeout_seconds: float = 20
    # 订单选择器最多展示几张。
    order_picker_limit: int = 3

    # ── ch07 上下文管理 ──
    # 预算从模型窗口倒推，不写死历史 token 数。ch08 按新工具集（4 内置 +
    # 3 MCP + suggest_actions）与新 Prompt 重新校准 reserve=2640；演示配置
    # （18000/2000/2000/3/1200/5）得到 history=6104、layer1=4272、layer2=1831。
    # 默认窗口按 131072 给；实际模型窗口更大/更小时按真实值改。
    model_context_window: int = 131072
    # 这是预算里的「输出预留」，不是单次生成硬上限；生成上限仍是
    # AGENT_MAX_OUTPUT_TOKENS（见上面的 ch05 段）。
    max_output_tokens: int = 2000
    max_user_input_tokens: int = 2000
    tool_result_max_tokens: int = 1200
    # 0 = 回退到 RAG_RERANK_TOP_N；>0 时检索条数与证据预留都改用它。
    rerank_top_k: int = 0
    # 「想留住的轮数 × 每轮稳态占用」；与窗口实际匀出的取较小值。
    context_keep_turns: int = 60
    context_turn_tokens: int = 1000
    # 静态 system + 工具定义的固定预留（校准值）。ch08 实测 M=2627（7 个
    # 业务工具 + suggest_actions + 静态 Prompt），按 ceil(M/10)*10+10 = 2640。
    # 改 Prompt/工具集要重跑 tests/test_context_budget.py 与 demo-cascade 评估。
    context_system_reserve_tokens: int = 2640
    context_evidence_tokens_per_chunk: int = 200
    context_summary_reserve_tokens: int = 400
    context_safety_margin_tokens: int = 256
    # 层 1 至少保留几个完整轮次；最后一组仍超预算时保留并 log overflow。
    context_min_raw_turns: int = 2
    # 层 2 客服答复保留前多少字（用户原话不压）。
    context_assistant_prefix_chars: int = 40
    summary_timeout_seconds: float = 20
    summary_max_output_tokens: int = 300
    summary_max_chars: int = 400
    write_barrier_timeout_seconds: float = 2
    log_file: str = "log/app.log"
    conversation_list_limit: int = 50
    conversation_history_limit: int = 500

    # ── ch09 可观测性与数据飞轮 ──
    # Langfuse 自部署（三项都非空才启用 tracing；缺任一项全 no-op）。
    langfuse_base_url: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    # 知识类 evidence_confidence 阈值：2026-12-18 用 ch04 评估集校准
    # （scripts.calibrate_evidence_confidence）：阈值 0.41，正例 32/34 通过
    # （A01/A02 被拦），负例 6/6 拦截，Youden J=0.941。改阈值要重跑校准。
    evidence_confidence_threshold: float = 0.41
    # 落池召回快照取 Top 几条（原文 + 得分）。
    low_confidence_snapshot_top_n: int = 5
    # 飞轮后台轮询 worker。
    flywheel_enabled: bool = True
    flywheel_poll_interval_seconds: float = 3.0
    flywheel_batch_size: int = 5
    flywheel_llm_timeout_seconds: float = 15.0
    # 查重候选上限（待审队列每次最多比较多少条）。
    flywheel_dedupe_candidate_limit: int = 100
    # 自动化评估定时任务。
    eval_schedule_enabled: bool = True
    eval_schedule_interval_hours: float = 24.0

    # ── ch10 多标签主题分类器 ──
    # 主应用是否起 TopicWorker：每 poll 秒看未归类问题数，攒够 min_size 才调
    # 独立推理服务（ONNX CPU，默认 127.0.0.1:9103）按批归类并写 topic_classifications。
    # 实时对话主链路不调用分类器。
    topics_enabled: bool = True
    topics_poll_interval_seconds: float = 30.0
    topics_batch_min_size: int = 10
    topics_batch_size: int = 64
    topics_service_url: str = "http://127.0.0.1:9103"
    topics_service_timeout_seconds: float = 15.0
    # 推理服务加载的模型目录（model.onnx + tokenizer/ + labels.json）。
    topic_model_dir: str = "data/topic/model"


settings = Settings()
