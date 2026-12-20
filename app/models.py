"""四张表的 ORM 映射（spec §4.2）。

`Base` 从 `app.db` import——全仓库只此一个 `DeclarativeBase`，本模块
绝不另建：两个基类意味着两张 metadata 树，`create_all` 只会建出其中
一半的表，而报错要等到查表那一刻才炸出来。

列类型刻意用通用 `JSON` / `Enum`（不是 `mysql.JSON` 等方言类型）：
单测跑 SQLite 内存库、生产跑 MySQL，同一套模型必须两边都能落。

跨方言最大的坑是 BIGINT 主键：MySQL 里四张表的主键都是
`BIGINT UNSIGNED AUTO_INCREMENT`，而 SQLite 只有 `INTEGER PRIMARY KEY`
才是 rowid 别名（才自增、才回填 id），声明成 BIGINT 的整数主键插
进去直接炸。`with_variant` 给两个方言各配各的类型，两边都正确。
"""

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base

# MySQL 侧的 BIGINT 对应 DDL 的 BIGINT UNSIGNED；SQLite 侧换成 Integer，
# 只有 INTEGER PRIMARY KEY 才会自增（见模块 docstring）。
BIGINT_ID = BigInteger().with_variant(Integer, "sqlite")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    # 默认值给在 Python 侧，不能只靠 DDL 的 DEFAULT '进行中'：测试库里
    # 这张表是 create_all 建的，只写 server_default 的话 SQLite 侧取回的
    # 可能不是断言的那个字符串；Python 侧 default 会让 INSERT 显式带上值。
    status: Mapped[str] = mapped_column(
        Enum("进行中", "已转人工", "已结束", name="conversation_status"),
        default="进行中",
    )
    # ch07：摘要投影 + 两个层锚点（messages.id，BIGINT）。投影只追加，
    # 事实源是 conversation_summaries；降级只挪 layer1_from，不搬正文。
    summary: Mapped[str | None] = mapped_column(Text)
    summary_upto_msg_id: Mapped[int | None] = mapped_column(BIGINT_ID)
    layer1_from_msg_id: Mapped[int | None] = mapped_column(BIGINT_ID)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    # ON UPDATE CURRENT_TIMESTAMP 的 ORM 对应物：每次 UPDATE 自动刷新。
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class ConversationSummary(Base):
    """分段摘要（ch07 spec §5.4）：一段一行、只追加。

    `from_msg_id`/`upto_msg_id` 是这段覆盖的 messages.id 闭区间；
    `conversations.summary` 是给模型看的投影，可由本表按 seq 重建。
    """

    __tablename__ = "conversation_summaries"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), index=True
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    from_msg_id: Mapped[int] = mapped_column(BIGINT_ID, nullable=False)
    upto_msg_id: Mapped[int] = mapped_column(BIGINT_ID, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), index=True
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", "tool", name="message_role")
    )
    # assistant 纯工具调用时可空；tool_calls 与 content 互斥出现的场景
    # 由编排层保证，模型层不做约束。
    content: Mapped[str | None] = mapped_column(Text)
    # 通用 JSON：SQLite 与 MySQL 都能落。存原样 OpenAI 线格式的 list
    # （function.arguments 是 JSON 字符串，不是对象），见 spec §7.4。
    tool_calls: Mapped[list[dict] | None] = mapped_column(JSON)
    tool_call_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Faq(Base):
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(512))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Ticket(Base):
    __tablename__ = "tickets"

    # 工单号是业务主键（DDL 如此），不是自增列——生成逻辑在 Task 3 的仓储里。
    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), index=True
    )
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(
        Enum("售后", "投诉", "咨询", name="ticket_type")
    )
    # 与 conversations.status 同理：默认值给在 Python 侧，不依赖 DDL。
    status: Mapped[str] = mapped_column(
        Enum("待处理", "已处理", name="ticket_status"), default="待处理"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class KnowledgeChunk(Base):
    """知识库 chunk 的权威原文（spec §6）；Milvus 只存 id + 向量。

    `category/questions/answer` 三列拼成向量化文本，`section_path` 等
    其余列是检索后展示与溯源的元数据，不进向量。`prev/next_chunk_id`
    只对文档切出来的块有意义，FAQ / 挖掘出的 QA 对不设指针。
    """

    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    questions: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    section_path: Mapped[str | None] = mapped_column(String(512))
    content_type: Mapped[str | None] = mapped_column(String(32))
    is_key_clause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # 自引用外键：删除某块时相邻指针自动置 NULL（DDL 的 ON DELETE SET NULL）。
    prev_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT_ID, ForeignKey("knowledge_chunks.id", ondelete="SET NULL")
    )
    next_chunk_id: Mapped[int | None] = mapped_column(
        BIGINT_ID, ForeignKey("knowledge_chunks.id", ondelete="SET NULL")
    )
    # Milvus 主键是字符串形式回填，与集合里的 VARCHAR 主键对齐。
    vector_id: Mapped[str | None] = mapped_column(String(64))
    # 默认值给在 Python 侧：SQLite 测试库由 create_all 建，不信 DDL 默认值。
    vectorize_status: Mapped[str] = mapped_column(
        Enum("pending", "done", name="vectorize_status"),
        nullable=False,
        default="pending",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )
    # 索引名与 DDL 一致；用 index=True 会生成 ix_ 前缀的另一套名字。
    __table_args__ = (
        Index("idx_category", "category"),
        Index("idx_vectorize_status", "vectorize_status"),
    )


class QaExtractionStaging(Base):
    """历史对话抽 QA 的暂存表：分批抽取 → 整体去重 → 保留项入知识库。

    `status` 三个状态就是去重的状态机：抽出来是 `extracted`，去重后
    要么 `kept` 要么 `discarded`。`source_ref` 只在这里用于「这批会话
    挖过没有」的幂等判断，不进最终知识库。
    """

    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64), nullable=False)
    source_ref: Mapped[str | None] = mapped_column(String(255))
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("extracted", "kept", "discarded", name="qa_staging_status"),
        nullable=False,
        default="extracted",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    __table_args__ = (
        Index("idx_batch_no", "batch_no"),
        Index("idx_status", "status"),
    )


class ReviewQueue(Base):
    """ch09 飞轮待审队列：一行一个去重后的知识缺口。"""

    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512), nullable=False)
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text)
    occurrence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    review_status: Mapped[str] = mapped_column(
        Enum("待审", "通过", "驳回", name="review_status"),
        default="待审",
        nullable=False,
    )
    approved_answer: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )
    __table_args__ = (
        # SQLite 索引名全局唯一：别复用别表的 idx_review_status
        Index("idx_review_queue_status", "review_status"),
    )


class EvalRun(Base):
    """ch09 自动化评估流水线：一行一轮，各指标收进 metrics JSON。"""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(
        Enum("定时", "手动", name="eval_triggered_by"), default="定时", nullable=False
    )
    dataset_size: Mapped[int] = mapped_column(Integer, nullable=False)
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    __table_args__ = (
        # SQLite 全局索引名唯一，避开 low_confidence_questions 的 idx_created_at
        Index("idx_eval_runs_created_at", "created_at"),
    )


class LowConfidenceQuestion(Base):
    """低置信度问题池（spec §6.2）：检索无命中/证据不足时的用户原话。

    本章只写不读；`user_feedback` 入口留给 ch09。`conversation_id`
    可空——评估脚本直调工具时没有会话。

    ch09 加两列：`retrieved_chunks` 存落池时 Top 召回片段快照（原文+得分，
    没走检索为 NULL）；`matched_review_id` 记查重后归并到的 review_queue 行。
    """

    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(
        Enum(
            "retrieval_low_conf",
            "self_check",
            "user_feedback",
            name="low_confidence_source",
        ),
        nullable=False,
    )
    reason: Mapped[str | None] = mapped_column(Text)
    retrieved_chunks: Mapped[list | None] = mapped_column(JSON, nullable=True)
    matched_review_id: Mapped[int | None] = mapped_column(
        BIGINT_ID,
        ForeignKey("review_queue.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    __table_args__ = (
        Index("idx_source", "source"),
        Index("idx_created_at", "created_at"),
        Index("idx_lcq_matched_review_id", "matched_review_id"),
    )


class FaithCase(Base):
    """ch04 忠实度编造个案台账（spec §6.2）。

    `eval_id` 唯一，一题一行；`seen_count` 跨轮累计。复发时状态退回
    「未解决」，但 `resolved_at` 保留，用来辨认「同一题又编了」。
    """

    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), nullable=False)
    bucket: Mapped[str] = mapped_column(String(24), nullable=False)
    query: Mapped[str] = mapped_column(String(512), nullable=False)
    strategy: Mapped[str] = mapped_column(
        String(24), nullable=False, default="hybrid_rerank"
    )
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict] | None] = mapped_column(JSON)
    judge_model: Mapped[str | None] = mapped_column(String(64))
    # 默认值给在 Python 侧：SQLite 测试库由 create_all 建，不信 DDL 默认值。
    status: Mapped[str] = mapped_column(
        Enum("未解决", "已解决", "无需解决", name="faith_case_status"),
        nullable=False,
        default="未解决",
    )
    seen_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = (
        Index("uk_eval_id", "eval_id", unique=True),
        # SQLite 的索引名是全库共享的，qa_extraction_staging 已经占了
        # idx_status；MySQL 的索引名按表隔离，DDL 里两表都叫 idx_status。
        # 生产表结构以 sql/04_schema.sql 为准，这里只在 MySQL 侧声明，
        # 避免 SQLite 单测建表时撞名。
        Index("idx_status", "status").ddl_if(dialect="mysql"),
        Index("idx_last_seen_at", "last_seen_at"),
    )


class ToolAuditLog(Base):
    """ch08 工具调用审计（spec §8.1）。

    **不挂外键**：审计是观测，不是业务事实；外键会把审计写入和业务写入
    绑死，业务行删了审计就该跟着没——这恰恰不是审计想要的行为。

    状态是中文 ENUM，与 tickets 表的风格一致；`retries` / `elapsed_ms`
    记录这一次调用（含重试）的真实开销。写入是 best-effort：失败只
    warning，不改变工具结果。
    """

    __tablename__ = "tool_audit_logs"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(BIGINT_ID)
    tool_call_id: Mapped[str | None] = mapped_column(String(64))
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    arguments: Mapped[dict | None] = mapped_column(JSON)
    result_summary: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        Enum(
            "成功",
            "失败",
            "超时",
            "校验拦下",
            "权限拒绝",
            name="tool_audit_status",
        ),
        nullable=False,
    )
    error: Mapped[str | None] = mapped_column(Text)
    retries: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    elapsed_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class TopicClassification(Base):
    """ch10 微调主题分类器旁路批量归类结果：一行 = 一条低置信度问题的多标签。

    `labels` 是 17 类权威类目里命中的若干个（JSON 数组，按 taxonomy 顺序）；
    `question_id` 唯一（uk_question_id），重跑 upsert 幂等。实时对话主链路
    不写这张表。
    """

    __tablename__ = "topic_classifications"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("low_confidence_questions.id"), nullable=False
    )
    labels: Mapped[list] = mapped_column(JSON, nullable=False)
    classified_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    __table_args__ = (
        # MySQL DDL 用 uk_question_id；SQLite 索引名全局唯一，用长名避开撞名
        Index("idx_topic_classifications_question_id", "question_id", unique=True),
    )
