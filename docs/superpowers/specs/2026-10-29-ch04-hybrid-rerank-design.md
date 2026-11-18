# ch04 · 混合检索、重排与生成质量控制设计

2026-10-29。本文件是 ch04 的 spec，**冲突时以它为准**。

覆盖范围：Milvus 原生 BM25 与 `hybrid_search` RRF 融合、`bge-reranker-v2-m3`
精排、查询改写与检索侧同义词扩展、元数据过滤、证据充分性自评、引用编号、
低置信度问题池、忠实度评估、四策略对比报告、聊天页引用与反馈交互。
两张新表以用户给定的 DDL 为准（落到 `sql/04_schema.sql`，**不增删列**）。

## 1. 目标

把 `query_faq` 从「dense 单路 + 灰色区间判定」升级为
「改写 → dense/BM25 双路召回 → RRF → 重排 → 证据门槛 → 自评 → 带引用回答」，
并把「检索质量」变成可复现、可比较、可追溯的数字。具体交付：

1. **混合检索**：`knowledge` 集合新增 `text` 字段并挂 BM25 Function，
   中文分词用 Milvus 内置 `chinese` analyzer；dense 与 BM25 各召回 Top-50，
   用 `hybrid_search` + `RRFRanker(k=60)` 融合。
2. **重排**：`bge-reranker-v2-m3` 本地进程内 CUDA 推理，精排到 Top-10；
   组装证据时按「首尾最相关」排序，不按分数顺序堆在中间。
3. **元数据过滤**：`query_faq` 新增可选 `category` 参数，检索前用 `expr`
   过滤，dense/BM25 两路都带。
4. **Query 理解**：一次 LLM 调用把口语问题改写成标准问法，并给出检索侧
   关键词/同义词；同义词只拼进 BM25 查询，**入库仍只有一份原文**。
5. **生成质量控制**：
   - 回答里的 `[n]` 映射回来源 chunk 的章节路径与原文；
   - 检索无命中、重排分数过低、自评证据不足，三档都显式拒答；
   - 自评不足的问题落 `low_confidence_questions`；
   - System Prompt 增加引用规则与负面知识清单。
6. **评估体系**：40 题、五桶、三档难度的标注集；检索段 Recall@K / MRR@10，
   生成段 Faithfulness / 引用有效率 / 拒答率；四种策略对比，按桶出报告；
   编造个案落 `faith_cases` 长期管理。
7. **前端**：引用编号可点、可看来源原文与章节路径；每条回答左下角 👍/👎
   一次性锁定反馈，纯前端 `localStorage`，为 ch09 数据飞轮留入口。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 四策略对比报告能跑出数字 | `eval.run_rag_bench --case retrieval` 生成 Markdown 报告，四种策略各桶都有 Recall/MRR |
| 2 | 带具体型号的问题 BM25 能命中 | `scripts.smoke_hybrid` 断言型号 chunk 在 BM25 结果中；`eval` 的 `B_model` 桶有数字 |
| 3 | 引用编号能定位回原文，聊天页可点开 | `eval.run_rag_bench --case full` 报引用有效率；聊天页点 `[n]` 展示章节路径与原文 |
| 4 | 知识库没有的问题明确拒答且入池 | `eval.run_rag_bench --case negative` 断言全部拒答且 `low_confidence_questions` 新增对应行 |

## 2. 非目标

- **指代消解、多轮改写**：用户明确划出范围。改写只看当前一句用户原话。
- **Agent 循环**：ch02 的单轮工具编排不动；本章仍只执行模型给的第一个工具调用。
- **Langfuse / 在线可观测性平台**：留给后续章节。
- **后端反馈采集**：👍/👎 本章只进 `localStorage`，不写库；
  `low_confidence_questions.source='user_feedback'` 保留给 ch09。
- **知识库管理后台 / 人工审核 UI**：继续直接查表。
- **增量索引更新**：改 schema 必须 `--reset` 重建；不做在线双写迁移。
- **重排模型微调 / 多向量 / ColBERT**：只用现成 `bge-reranker-v2-m3`。
- **多租户 / 权限 / 版本化知识库**：单库单集合。
- **前端工程化**：仍是单文件、零外部依赖；不引 React/Vue/构建链。

## 3. 技术栈与外部前提

| 项 | 值 |
|---|---|
| 向量库 | **Milvus standalone 2.5.6** @ `192.168.172.130:19530` |
| 客户端 | `pymilvus` **3.0.2** 的 `AsyncMilvusClient` |
| Dense 嵌入 | **BGE-M3**，1024 维，Ollama 本地 OpenAI 兼容端点 |
| 稀疏检索 | **Milvus 原生 BM25**，`FunctionType.BM25` + 内置 `chinese` analyzer |
| 融合 | `hybrid_search` + `RRFRanker(k=60)` |
| 重排 | **bge-reranker-v2-m3**，`sentence-transformers` CrossEncoder，本地 CUDA |
| 权威源 | MySQL 8.0.46 @ `192.168.172.130:3306/mew` |
| 生成 / 改写 / 自评 | 既有 `LLM_MODEL`（DeepSeek V4 Flash），OpenAI 协议 |

`torch` 与 `sentence-transformers` 是**主依赖**（生产 `query_faq` 必需），
不是 optional。CUDA wheel 按 `nvidia-smi` 右上角的 CUDA Version 选
`cu121` / `cu124` / `cu126` 索引；装不上 CUDA 版就停下来问，不用 CPU 版
糊弄验收。

**已实测的外部前提**（2026-10-29）：

- Ollama 0.40.11 正在 `127.0.0.1:11434` 运行，模型 `bge-m3:latest` 可用；
- Ollama **没有** `/api/rerank`（实测 404），所以重排必须本地进程内推理；
- GPU 为 RTX 4060 Laptop，8188 MiB 显存，满足 bge-reranker-v2-m3 的 CUDA 运行；
- Milvus 2.5.6 的 BM25、`chinese` analyzer、`hybrid_search`、`RRFRanker`
  在 Context7 官方文档中有明确接口；**仍须先用 `scripts.smoke_hybrid`
  在目标服务器上实测**，不能只凭文档。

**Context7 核实的接口形状**（实现时以冒烟结果为准）：

```python
schema = client.create_schema(auto_id=False)
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("text", DataType.VARCHAR, max_length=65535,
                 enable_analyzer=True, analyzer_params={"type": "chinese"})
schema.add_field("category", DataType.VARCHAR, max_length=1024)
schema.add_field("content_type", DataType.VARCHAR, max_length=128)
schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
schema.add_function(Function(
    name="text_bm25", input_field_names=["text"],
    output_field_names=["sparse"], function_type=FunctionType.BM25,
))
index_params.add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")
index_params.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")

req_dense = AnnSearchRequest([vector], "dense", {"metric_type": "COSINE"}, limit=50, expr=expr)
req_sparse = AnnSearchRequest([bm25_query], "sparse", {"metric_type": "BM25"}, limit=50, expr=expr)
await client.hybrid_search(
    collection_name, [req_dense, req_sparse],
    ranker=RRFRanker(k=60), limit=50,
    output_fields=["id"], consistency_level="Strong",
)
```

**重排模型安装目录**（用户指定，必须在 D 盘且显眼）：

```
D:\MewHelp-Reranker\
  models\bge-reranker-v2-m3\   ← 模型本体（snapshot_download 的 local_dir）
  hf-cache\                    ← HuggingFace 下载缓存
  README.txt                   ← 这里是什么、怎么重下、怎么换模型
```

`RERANK_MODEL_PATH` 默认空串，`.env.example` 里给出上面这个示例路径；
**不在代码里硬编码 D 盘路径**。模型下载与 CUDA 依赖安装由
`scripts/setup_reranker.py` 与人工 `uv add` 完成，不在应用启动时偷偷下载。

## 4. 不变量与对 ch03 的变更

### 4.1 不变量（ch01–ch03 已定，不准推翻）

1. **技术栈定死**：Python 3.12 + FastAPI + LangChain + SQLAlchemy 2.x 异步 /
   MySQL；单进程直连上游；应用侧统一说 OpenAI 协议。不用 LangGraph /
   `create_agent` / LiteLLM。
2. **`query_faq` 的工具契约**：模型可见的参数只有 `question` 和新增可选的
   `category`；`session` / `conversation_id` / 仓储对象绝不进签名。
3. **查不到 ≠ 失败**：`ToolNotFound` 仍是 `ok=True, not_found=True`，
   不重试、不标红、工具轨迹不落库；故障仍是 `ok=False`，轨迹照写。
4. **响应体开始发送之后的写入一律 `put_nowait` 投队列**；依赖阶段才 `await`。
5. **仓储一个函数一个完整短事务**，写函数自带 commit。
6. **单测永不打真实上游、真 Milvus、真 MySQL、真 reranker**；全部走协议 +
   注入假实现。
7. **`.env` 不进 git**；`.env.example` 里 `RERANK_MODEL_PATH` 留空示例、
   DB 口令保持空，不放假默认。
8. **`sql/` 脚本开头 `SET NAMES utf8mb4;`**；DDL 按用户版本，列不增不减。
9. **依赖单向**：`routers/` 不被下层 import；`main.py` 只装配；
   `rag/` 不 import `tools/` / `routers/`。
10. **MySQL 是知识库唯一权威**：Milvus 的 `text` 只是 BM25 索引副本，
    展示给用户的正文、章节路径、引用映射仍然从 MySQL 取。

### 4.2 已批准的三处 ch03 变更

用户 2026-10-29 明确认可：

| 变更 | 原因 | 影响 |
|---|---|---|
| Milvus 集合从 `id + vector` 扩为 `id + dense + text + category + content_type + sparse` | BM25 必须在 Milvus 里有原文；元数据过滤必须在 Milvus 里有字段 | **必须 `--reset` 重建**；旧集合会被 `ensure_collection` 拒绝 |
| `query_faq` 新增可选 `category` 参数 | 需求 3 的元数据过滤入口 | 工具 JSON Schema 变化 = Prompt 变化，重跑 `run_prompt_probe` |
| ch03 的 `app/rag/relevance.py` 退出热路径并删除 | 重排分数 + 自评取代灰色区间 LLM 判定；保留两套判定会让拒答原因不可归因 | 删除该模块与 `tests/test_rag_relevance.py`；ch03 的 `calibrate` 案例退役 |

### 4.3 新增「拒答」语义

`ToolRefusal` 与 `ToolNotFound` 并列，但含义不同：

| 结果 | 含义 | `ok` | `not_found` | `refused` | 工具轨迹落库 |
|---|---|---|---|---|---|
| `ToolNotFound` | 查了，知识库一条相关都没有 | `True` | `True` | `False` | 不落 |
| `ToolRefusal` | 查到了候选，但重排分数过低或自评证据不足，**主动不答** | `True` | `False` | `True` | 不落 |
| 普通异常 | 嵌入 / Milvus / DB / 重排器故障 | `False` | `False` | `False` | 照写 |

两者都不重试。对 `query_faq`，路由看到 `not_found` 或 `refused` 都走
**确定性拒答**：不进入第二轮生成，直接吐固定拒答文案。其他工具的
`not_found` 保持 ch02 行为（回灌给模型，由模型组织回答），不受影响。

## 5. 架构与目录

```
app/config.py                    ← 加 RAG_DENSE/SPARSE/FUSION/RERANK/REWRITE/SELF_CHECK 等配置
   ↓
app/models.py                    ← 加 LowConfidenceQuestion / FaithCase
   ↓
app/repositories/
  low_confidence.py              ← 入池（source 校验、conversation_id 可空）
  faith_cases.py                 ← 按 eval_id 一题一行 upsert、复发状态
  knowledge.py                   ← 不变（ChunkRow 仍从 MySQL 取正文）
   ↓
app/rag/
  vector_store.py                ← Protocol 扩展：upsert(VectorDocument) / search / bm25_search / hybrid_search
  build.py                       ← 向量化时把 text/category/content_type 一起写 Milvus
  search.py                      ← ch03 的 search_faq 保留为 dense 兼容包装
  query_understanding.py         ← QueryPlan + 改写（失败 fail-open）
  retrieval.py                   ← 四策略：dense / bm25 / hybrid / hybrid_rerank
  reranker.py                    ← CrossEncoder 单例、CUDA、线程锁、sigmoid
  gate.py                        ← 重排阈值 + 自评，返回 EvidenceDecision
  evidence.py                    ← 首尾排序、编号、引用快照、证据文本
  low_confidence.py              ← 入池的薄封装（供工具与 eval 调）
  lifecycle.py                   ← 预热嵌入 + 预热重排；关闭顺序加 reranker
  embedding.py                   ← 不变
  chunker.py                     ← 不变（vector_text 继续用）
  relevance.py                   ← 删除
   ↓
app/tools/
  runner.py                      ← ToolRefusal / TurnArtifacts / 每工具超时与重试策略
  faq.py                         ← 新流程：改写 → 检索 → 门槛 → 引用 → 返回编号证据
app/prompts/
  customer_service.py            ← 引用规则、负面知识、拒答规则；固定拒答文案
  rag.py                         ← 改写 Prompt、自评 Prompt
   ↓
app/routers/chat.py              ← tool_end(refused) / citations 事件 / 确定性拒答短路
   ↓
app/main.py                      ← lifespan 预热与关闭顺序
   ↓
eval/
  rag_bench.jsonl                ← 40 题标注集
  run_rag_bench.py               ← 四策略 + 生成 + 报告 CLI
  metrics.py                     ← Recall@K / MRR@10 / 引用有效率（纯函数）
  prompts.py                     ← 忠实度裁判 Prompt
  reports/                       ← 生成的 Markdown 报告
scripts/
  setup_reranker.py              ← 下载模型到 D:\MewHelp-Reranker
  smoke_reranker.py              ← CUDA / 维度 / 延迟冒烟
  smoke_hybrid.py                ← Milvus BM25 / 中文分词 / hybrid 冒烟
sql/04_schema.sql                ← 两张新表
static/index.html                ← 引用可点、来源面板、👍/👎
tests/                           ← 新增与改写的单测
```

**为什么把检索、重排、门槛、引用拆成五个模块**：它们各自有独立的失败模式
（Milvus 调用、模型显存、LLM 输出、排序逻辑），拆开后单测可以分别注入假实现；
塞进 `app/tools/faq.py` 会让一个工具同时负责编排、IO、模型推理和 Prompt 渲染，
ch02 的工具层会被撑破。

## 6. 数据模型

### 6.1 MySQL 两张新表

`sql/04_schema.sql`：`SET NAMES utf8mb4;` + 用户给定的 DDL，**原样**。

```sql
-- =============================================================
-- ch04 · RAG 进阶 · 建表 DDL
-- 本章新建:low_confidence_questions(低置信度问题池)、faith_cases(编造个案台账)
-- 生成阶段模型自评知识不够答就拒答,把原话落进这张池子,是 ch09 数据飞轮的入口
-- 本章只靠 useful 自评判入池(useful=false 才入,不单独存该字段);ch09 会给这张表 ALTER 加归并字段
-- =============================================================

SET NAMES utf8mb4;

CREATE TABLE low_confidence_questions (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id BIGINT UNSIGNED NULL                    COMMENT '来源会话',
  raw_question    TEXT            NOT NULL                COMMENT '用户原话,带情绪口语',
  source          ENUM('retrieval_low_conf','self_check','user_feedback') NOT NULL COMMENT '入池入口:检索证据低 / 生成自评不足 / 用户反馈未解决',
  reason          TEXT            NULL                    COMMENT '判不能的原因,留作复盘',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入池时间',
  PRIMARY KEY (id),
  KEY idx_source (source),
  KEY idx_created_at (created_at),
  CONSTRAINT fk_lcq_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='低置信度问题池';

CREATE TABLE faith_cases (
  id            BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  eval_id       VARCHAR(16)     NOT NULL                COMMENT '评估集题号,如 A43;一题一行',
  bucket        VARCHAR(24)     NOT NULL                COMMENT '题目所属桶:A_policy / B_model / C_colloquial / E_multi',
  query         VARCHAR(512)    NOT NULL                COMMENT '用户问题原文',
  strategy      VARCHAR(24)     NOT NULL DEFAULT 'hybrid_rerank' COMMENT '产出这条答案的检索策略',
  answer        TEXT            NOT NULL                COMMENT '被判编造的那版生成答案原文',
  reason        TEXT            NOT NULL                COMMENT '裁判给的理由:编在哪一句',
  citations     JSON            NULL                    COMMENT '这一轮喂给模型的 Top-K 证据全集快照:[{n,chunk_id,section_path,question,answer}];答案里的角标 [n] 就是这份列表的序号,答案通常只引用其中两三条;老数据没记为 NULL',
  judge_model   VARCHAR(64)     NULL                    COMMENT '判这条的裁判模型',
  status        ENUM('未解决','已解决','无需解决') NOT NULL DEFAULT '未解决' COMMENT '处置状态,人工点按钮改',
  seen_count    INT UNSIGNED    NOT NULL DEFAULT 1      COMMENT '被判编造的累计次数(跨轮)',
  first_seen_at DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '第一次被判编造的时间',
  last_seen_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '最近一次被判编造的时间',
  resolution    VARCHAR(300)    NULL                    COMMENT '处置说明:标已解决要写清怎么解决的,标无需解决要写清为什么不用改;退回未解决时清空。空着的处置在台账上等于没有交代',
  resolved_at   DATETIME        NULL                    COMMENT '最近一次被标为已解决/无需解决的时间;复发后仍保留,用来标「复发」',
  PRIMARY KEY (id),
  UNIQUE KEY uk_eval_id (eval_id),
  KEY idx_status (status),
  KEY idx_last_seen_at (last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='ch04 忠实度编造个案台账';
```

说明：

- `low_confidence_questions.source` 本章只用 `retrieval_low_conf`（无命中 /
  重排过低）与 `self_check`（自评不足）；`user_feedback` 留给 ch09。
- `conversation_id` 可空：评估脚本直调时没有会话；应用内从 `ContextVar` 取。
- `faith_cases.bucket` 的注释没有列 `D_negative`，因为负例不生成答案、
  不会产生编造个案；评估集的负例仍用 `D_negative` 桶统计拒答率。
- 两张表**不写进应用启动时的自动建表**；生产以 SQL 文件为准，
  单测用 SQLite `create_all`。
- DDL 注释的「本章只靠 useful 自评判入池」按「**不接用户反馈**」理解：
  `retrieval_low_conf`（无命中 / 重排过低）与 `self_check`（自评不足）
  都属于系统侧自评，二者都入池；`user_feedback` 本章不用，留给 ch09。
  该解释已获用户 2026-10-29 认可。

### 6.2 ORM 与仓储

`app/models.py` 新增：

```python
class LowConfidenceQuestion(Base):
    __tablename__ = "low_confidence_questions"
    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(
        Enum("retrieval_low_conf", "self_check", "user_feedback",
             name="low_confidence_source"),
        nullable=False,
    )
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    __table_args__ = (
        Index("idx_source", "source"),
        Index("idx_created_at", "created_at"),
    )

class FaithCase(Base):
    __tablename__ = "faith_cases"
    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), nullable=False)
    bucket: Mapped[str] = mapped_column(String(24), nullable=False)
    query: Mapped[str] = mapped_column(String(512), nullable=False)
    strategy: Mapped[str] = mapped_column(String(24), nullable=False, default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict] | None] = mapped_column(JSON)
    judge_model: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(
        Enum("未解决", "已解决", "无需解决", name="faith_case_status"),
        nullable=False, default="未解决",
    )
    seen_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime)
    __table_args__ = (
        Index("uk_eval_id", "eval_id", unique=True),
        Index("idx_status", "status"),
        Index("idx_last_seen_at", "last_seen_at"),
    )
```

- 沿用 `models.py` 已有的 `BIGINT_ID` / `Index` / `JSON` / `Enum` 导入；
  索引名与 DDL 一致（`index=True` 会生成 `ix_` 前缀的另一套名字）。
- 沿用 `BIGINT_ID` 的 SQLite `with_variant`；中文 ENUM 默认值给在 Python 侧。
- `citations` 用通用 `JSON`，SQLite 与 MySQL 都能落。
- `status` / `source` 的合法值在仓储层再做一次校验，非法值在写任何一行
  之前抛 `ValueError`。

`app/repositories/low_confidence.py`：

```python
async def insert_low_confidence(
    session, *, conversation_id: int | None, raw_question: str,
    source: str, reason: str | None,
) -> int:
    ...
```

`app/repositories/faith_cases.py`：

```python
async def upsert_faith_case(
    session, *, eval_id: str, bucket: str, query: str, strategy: str,
    answer: str, reason: str, citations: list[dict] | None,
    judge_model: str | None,
) -> None:
    ...
```

upsert 语义（**与 DDL 注释逐条对齐**）：

- `eval_id` 不存在 → 插入，`seen_count=1`，`status='未解决'`；
- 已存在 → 更新 `bucket/query/strategy/answer/reason/citations/judge_model`、
  `seen_count += 1`、`last_seen_at=now()`；
- **复发**：已存在且原 `status != '未解决'` → 状态退回 `'未解决'`，
  `resolution=NULL`，**保留 `resolved_at`**（用来标「复发」）；
- 首次插入时 `first_seen_at` / `last_seen_at` 由 DB 默认值给；评估进程单线程，
  不做并发控制。

### 6.3 Milvus 集合 `knowledge` v2

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | INT64 PK, `auto_id=False` | 等于 MySQL `knowledge_chunks.id` |
| `dense` | FLOAT_VECTOR, dim=`EMBED_DIM` | BGE-M3，COSINE |
| `text` | VARCHAR(65535), `enable_analyzer=True`, `analyzer_params={"type":"chinese"}` | BM25 分析原文，每 chunk 一份 |
| `category` | VARCHAR(1024) | 元数据过滤；MySQL 侧上限 255 字符，UTF-8 3 字节留足余量 |
| `content_type` | VARCHAR(128) | 检索后展示/调试用，可为空串；MySQL 侧 32 字符 × 4 字节留足余量 |
| `sparse` | SPARSE_FLOAT_VECTOR | BM25 Function 自动产出，**客户端不写** |

索引：`dense` AUTOINDEX/COSINE；`sparse` SPARSE_INVERTED_INDEX/BM25。
`Function(name="text_bm25", input_field_names=["text"],
output_field_names=["sparse"], function_type=FunctionType.BM25)`。

**集合必须重建**：`ensure_collection` 发现集合存在时，校验：

- 必须有 `id` / `dense` / `text` / `category` / `content_type` / `sparse` 六个字段；
- `dense` 维度必须等于 `EMBED_DIM`；
- 缺任一字段或维度不符 → `RagConfigError`，错误信息直接给出
  `uv run python -m scripts.build_knowledge --reset`。

**不自动迁移**：旧集合不会被自动 ALTER，也不会静默退化成 dense-only。
`--reset` 是唯一重建入口，且只能人工执行。

**写入**：`upsert` 的每条数据只带
`{"id", "dense", "text", "category", "content_type"}`；`sparse` 由 BM25
Function 在服务端生成，客户端**不要**传。`text` 用与嵌入完全相同的
`vector_text(category, questions, answer)`，保证 dense 与 BM25 看的是同一份文本。

**长度保护**：`text.encode("utf-8")` 超过 65535 字节时构建**直接失败**，
错误信息带 chunk id；不静默截断，否则 BM25 索引与 MySQL 正文不一致。

### 6.4 向量化文本与 BM25 文本

沿用 ch03 的 `vector_text`：

```python
def vector_text(category: str, questions: str, answer: str) -> str:
    return "\n".join([category.strip(), questions.strip(), answer.strip()])
```

- 同一份 `vector_text` 同时用于 BGE-M3 嵌入和 Milvus `text` 字段；
- `section_path` / `content_type` / `is_key_clause` / 指针**不进文本**；
- 同义词**不进** `vector_text`：扩展只发生在在线 BM25 查询侧；
- 改 `vector_text` 等于重建全部向量与索引，必须 `--reset`。

### 6.5 迁移与 `--reset`

`build_knowledge --reset` 的顺序不变：先 `drop` Milvus 集合，再清空
`knowledge_chunks`；**staging 与 faq 表不动**。重建后所有 chunk 重新嵌入、
重新写 `text/dense`，BM25 索引自动重建。

README / `.env.example` 必须写清：**从 ch03 升级到 ch04 必须跑一次
`--reset`**，否则 `ensure_collection` 会拒绝旧集合。

## 7. 离线构建改造

### 7.1 VectorStore 接口

`app/rag/vector_store.py` 的 Protocol 改为：

```python
@dataclass(frozen=True)
class VectorDocument:
    id: int
    vector: Sequence[float]
    text: str
    category: str
    content_type: str | None = None

class VectorStore(Protocol):
    async def ensure_collection(self) -> None: ...
    async def upsert(self, items: Sequence[VectorDocument]) -> None: ...
    async def search(self, vector, *, limit: int, expr: str | None = None) -> list[VectorHit]: ...
    async def bm25_search(self, query_text: str, *, limit: int, expr: str | None = None) -> list[VectorHit]: ...
    async def hybrid_search(self, vector, query_text: str, *, limit: int, rrf_k: int, expr: str | None = None) -> list[VectorHit]: ...
    async def delete(self, ids): ...
    async def drop(self) -> None: ...
    async def close(self) -> None: ...
```

- `VectorHit` 仍是 `(id, score)`；三种检索的 `score` 都是**越大越好**。
- `expr` 由调用方拼好；`search` 适配器把它翻译成 pymilvus 的 `filter=`
  （3.0.2 的 `AsyncMilvusClient.search` 签名是 `filter`，没有 `expr`），
  `AnnSearchRequest` 则用 `expr=`；两者都只影响适配器内部。
- `search` 用 `anns_field="dense"`；`bm25_search` 用 `anns_field="sparse"`、
  `data=[query_text]`、`param={"metric_type": "BM25"}`；`hybrid_search`
  同时构造两个 `AnnSearchRequest`，`ranker=RRFRanker(k=rrf_k)`。
- **每一次** `search` / `bm25_search` / `hybrid_search` / `create_collection`
  都显式传 `consistency_level="Strong"`（pymilvus 3.x fast client 不继承）。
- 结果统一按 `score` 降序排，不依赖服务端返回顺序。
- `hybrid_search` 的返回行形如 `{"id": ..., "distance": ...}`；适配器统一
  转成 `VectorHit(id, float(distance))`。

### 7.2 build / vectorize 改造

`vectorize_pending` 每批：

```python
texts = [vector_text(row.category, row.questions, row.answer) for row in rows]
vectors = await embedder.embed_documents(texts)
await store.upsert([
    VectorDocument(id=row.id, vector=vector, text=text,
                   category=row.category, content_type=row.content_type)
    for row, vector, text in zip(rows, vectors, texts)
])
```

其余（`pending → done` 状态机、重跑幂等、`--vectorize-only`、`--dry-run`）
一行不改。

### 7.3 旧集合检测

`ensure_collection` 的 `_check_schema` 替代 ch03 的 `_check_dim`：

1. `describe_collection` 拿字段列表；
2. 缺字段 / 维度不符 → `RagConfigError`，消息里列出缺什么、期望什么、
   怎么重建；
3. 集合不存在时：构建自动创建；在线检索仍抛 `RagNotReadyError`。

**不检查 BM25 Function 是否存在**：`sparse` 字段存在但 Function 缺失的集合
不可能由本代码创建；冒烟脚本会验证 Function 的实际效果（写入后 BM25 能搜到）。
如果用户手工建过怪集合，BM25 搜索会报错，按故障处理，不静默退化。

## 8. 查询理解

### 8.1 `QueryPlan`

`app/rag/query_understanding.py`：

```python
@dataclass(frozen=True)
class QueryPlan:
    canonical: str          # 归一化后的标准问法，喂 dense 与 BM25
    keywords: list[str]     # 检索侧关键词/同义词，只拼进 BM25 查询文本

class QueryPlanDraft(BaseModel):
    """只给 with_structured_output 用的 schema；Field 描述就是 Prompt。"""
    canonical: str = Field(description="归一化后的标准问法，保留型号/数字/时间")
    keywords: list[str] = Field(description="2-8 个检索词与同义词，不要整句")
```

```python
async def build_query_plan(
    question: str, *, model=None, timeout: float | None = None,
) -> QueryPlan:
    ...
```

- 一次 `with_structured_output(QueryPlanDraft, method="function_calling")` 调用，
  再把 Draft 转成内部值对象 `QueryPlan`；**`with_structured_output` 不吃
  裸 dataclass**，schema 必须用 Pydantic 模型或 TypedDict；
- `canonical` 必须保留型号、金额、数量、时间等实体，**不许回答**；
- `keywords` 2–8 个，包含同义词/口语替换（如「邮费→运费」），
  去重、去空、截断到 8 个；
- `timeout` 默认 `RAG_REWRITE_TIMEOUT_SECONDS=3`；
- 输入为空 → 直接返回空 plan，不调模型。

### 8.2 Prompt

`app/prompts/rag.py` 的 `QUERY_REWRITE_SYSTEM_PROMPT` 要点：

1. 把用户原话改写成一句**独立、完整、标准**的售后问题；
2. 保留型号、订单号、金额、时间等实体，一个数字都不许改；
3. 不回答问题、不补充知识库内容、不改变用户意图；
4. 原话已经标准就原样返回；
5. `keywords` 只列检索用的词和同义词，不要整句；
6. 无法改写时 `canonical` 用原话，`keywords` 返回空列表。

**Prompt 验证方式不是单测**：用评估集 `C_colloquial` 桶跑
`eval.run_rag_bench --case retrieval`，人工抽查改写结果，写进 dev-notes。

### 8.3 失败与缓存

- **fail-open**：调用异常、超时、结构化输出解析失败、`canonical` 为空，
  一律退回 `QueryPlan(question.strip(), [])` 并 `logger.warning`；
- 线上每次 `query_faq` 只改写一次，不跨轮缓存；
- **评估集按题缓存**：`eval/.cache/query_plans.jsonl`，键为
  `(QUERY_PLAN_VERSION, query)`；四种策略共用同一份 plan，保证对比只变检索；
  `--refresh-plans` 忽略缓存并重写。`QUERY_PLAN_VERSION` 是代码常量，
  改 Prompt 时手动 +1。

## 9. 混合检索

### 9.1 四策略

`app/rag/retrieval.py`：

```python
class Strategy(str, Enum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"

@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    score: float                 # 该策略的排序分；hybrid_rerank 时是 RRF
    rerank_score: float | None   # 仅 hybrid_rerank
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool

async def retrieve(
    question: str,
    *,
    strategy: Strategy,
    top_k: int | None = None,
    category: str | None = None,
    plan: QueryPlan | None = None,
    embedder=None,
    store=None,
    session_factory=None,
    reranker=None,
    model=None,
) -> list[RetrievedChunk]:
    ...
```

- `plan` 为 `None` 时线上改写；评估传入缓存的 plan，**不重复改写**；
- 空问题 `strip()` 后为空 → 返回 `[]`，不构造客户端、不打开数据库；
- `top_k` 默认 `RAG_RERANK_TOP_N=10`（最终返回条数）；
- 对 `hybrid_rerank`，重排对全部 50 条候选打分，再截断到 `top_k`；
  `RAG_RERANK_TOP_N` 只是默认值，调用方可覆盖；
- **不在这里做阈值过滤**：评估要看到原始排序；生产门槛在 §11。

### 9.2 子请求与 RRF

| 策略 | 检索动作 | 返回 |
|---|---|---|
| `dense` | `embed(canonical)` → `store.search` Top-`RAG_DENSE_TOP_K`（50） | Top-`top_k` |
| `bm25` | `store.bm25_search(bm25_query)` Top-`RAG_SPARSE_TOP_K`（50） | Top-`top_k` |
| `hybrid` | dense + BM25 两路 → `store.hybrid_search(RRFRanker(k=60))` Top-`RAG_FUSION_TOP_K`（50） | Top-`top_k` |
| `hybrid_rerank` | 同 hybrid 拿 50 条 → reranker 精排 | Top-`RAG_RERANK_TOP_N`（10） |

`bm25_query = canonical + "\n" + " ".join(keywords)`；`dense` 只用 `canonical`。
**同义词只影响 BM25 查询，不写入 Milvus、不改 dense 向量。**

RRF 分数只用于排序，**不是相似度**，不能和 dense 余弦放同一把尺子上比；
报告里也不比较绝对分数，只比较排名指标。

### 9.3 回填与失配

Milvus 只返回 `id + score`；正文永远从 MySQL 取：

1. 拿到候选 id（按分数降序、同 id 保最高分）；
2. `get_chunks_by_ids` 按入参顺序回填；
3. 部分缺失 → `logger.warning` 跳过；**全部缺失** → `RagInconsistentError`；
4. `hybrid_rerank` 在回填之后才重排（重排要看正文）；
5. 最终按策略分数排序，截断 `top_k`。

**为什么先回填再重排**：Milvus 里的 `text` 是索引副本，可能滞后；
重排要读权威正文。50 条一次 MySQL 查询，成本可接受。

### 9.4 元数据过滤

- `query_faq(question, category=None)`；`category` 经 `strip()`，空串视为 `None`；
- 过滤表达式：`category == "<escaped>"`；
- 转义：`\` → `\\`，`"` → `\"`，并拒绝包含换行/控制字符的品类名
  （直接视为无效，按 `None` 处理并 warning）；
- 表达式同时传给 dense 与 BM25 两个子请求；
- `category` 不存在 → 两路都空 → 正常走「没查到」拒答并写池，
  `reason` 里带上品类名；
- `category` 参数用 `Annotated[str | None, Field(max_length=255)]` 约束，
  超长由 pydantic 拦成参数错误，不进入检索。

### 9.5 兼容包装

`app/rag/search.py` 的 `search_faq` 保留，作为 **dense-only 兼容包装**：

- 内部调 `retrieve(strategy=DENSE, top_k=settings.rag_top_k,
  plan=QueryPlan(question, []))`；
- 继续应用 `RAG_SCORE_THRESHOLD`，返回 `KnowledgeHit`；
- 只给 ch03 的 `eval.run_rag_eval --case resume` 与旧测试用；
- **`query_faq` 不再调用它**；生产路径走 `retrieve` + §11 的门槛。

## 10. 重排

### 10.1 模型与运行方式

`app/rag/reranker.py`：

```python
class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...

class CrossEncoderReranker:
    def __init__(self, model_path: str, *, device: str, max_length: int,
                 batch_size: int) -> None:
        ...
```

- `sentence_transformers.CrossEncoder(model_path, num_labels=1,
  max_length=max_length, activation_fn=torch.nn.Sigmoid(), device=device)`；
- `model_path` 必须是本地目录（`D:\MewHelp-Reranker\models\bge-reranker-v2-m3`），
  `CrossEncoder` 直接吃本地绝对路径，**运行时不访问 HuggingFace**；
  实现前用 Context7 核对当前 sentence-transformers 的 `CrossEncoder`
  构造参数；若它没有 `local_files_only`，靠本地路径 + `smoke_reranker`
  的加载日志验证；
- `score(query, passages)` 调 `model.predict([(query, p) for p in passages],
  batch_size=...)`，返回 0–1 的 `float` 列表；
- **单例 + 线程锁**：`get_reranker()` 懒加载；`score` 走
  `await asyncio.to_thread(self._score_sync, ...)`，`_score_sync` 内部持
  `threading.Lock`，避免并发请求同时跑同一个模型；
- `close_reranker()` 释放引用并 `torch.cuda.empty_cache()`（失败只 warning）；
- **模块顶层不 import `torch` / `sentence_transformers`**：重依赖只在
  `CrossEncoderReranker.__init__` 与 `_score_sync` 里延迟 import，
  单测导入 `app.rag.reranker` 不会拖进整个 CUDA 栈。

`RERANK_MODEL_PATH` 为空或目录不存在：
- **启动预热**只 warning，不阻断起服务；
- 线上 `hybrid_rerank` 检索时抛 `RagConfigError` → `query_faq` 按**故障**
  处理（`ok=False`），不静默退化成 hybrid。配置错必须暴露。

### 10.2 打分与阈值

- 重排输入：`query = canonical`，`passage = vector_text(category, questions, answer)`；
- 按 sigmoid 分数降序，取 Top-`RAG_RERANK_TOP_N`；
- 生产门槛只看 **top-1 重排分**：
  - `top1 < RAG_RERANK_MIN_SCORE` → 拒答，`source='retrieval_low_conf'`；
  - `top1 >=` 阈值 → 进入自评；
- 阈值是**标定出来的**：`eval.run_rag_bench --case calibrate-rerank`
  打印正例最低分与负例最高分；可分则取两者中点，不可分则**不使用阈值**
  （设为 0，只靠自评），并在报告里写明重叠区间。最终值写进
  `.env.example` 注释与 dev-notes。
- **模型未配置 / 目录不存在 / 加载失败** → `RagConfigError`，`query_faq`
  按故障处理，**不降级**；启动预热只 warning，配置错在第一次检索时暴露；
- **已加载但单次推理异常 / OOM** → `retrieve` **fail-open 退回 hybrid 顺序**
  （`rerank_score=None`），但这是**降级**，不是正常路径：
  - 生产：门槛跳过重排分，继续自评；`logger.warning` 标记降级；
  - 评估：`hybrid_rerank` 策略遇到推理异常**直接失败退出**，
    不允许用 hybrid 的结果冒充 hybrid_rerank 的数字。

### 10.3 延迟与显存

- 50 条 × `max_length=512`、batch 16，RTX 4060 Laptop 预计 0.1–0.5s；
  首次加载模型 5–15s，由 lifespan 预热吸收；
- `RAG_TOOL_TIMEOUT_SECONDS=15` 覆盖「改写 3s + 嵌入冷启动 4s + 检索 + 重排
  + 自评 3s」的最坏情况；`query_faq` **不重试**（见 §14）；
- 显存预算：Ollama BGE-M3 约 2GB + reranker fp32 约 2.5GB，8GB 卡够用；
  若 OOM，先把 `RERANK_BATCH_SIZE` 降到 8，再降 `RERANK_MAX_LENGTH`；
  仍 OOM 停下来问用户，不擅自换 CPU / 换模型。

### 10.4 安装与冒烟

`scripts/setup_reranker.py`：

```bash
uv run python -m scripts.setup_reranker
# 可选：uv run python -m scripts.setup_reranker --hf-endpoint https://hf-mirror.com
```

- 用 `huggingface_hub.snapshot_download("BAAI/bge-reranker-v2-m3",
  local_dir=MODEL_DIR)` 下载到 `D:\MewHelp-Reranker\models\bge-reranker-v2-m3`；
- `HF_HOME=D:\MewHelp-Reranker\hf-cache`；
- 已存在 `config.json` 等关键文件则跳过下载，打印路径；
- 不自动改 `.env`，只打印需要填的 `RERANK_MODEL_PATH`。

**依赖安装**：

```bash
uv add torch --index https://download.pytorch.org/whl/cu126   # 版本按 nvidia-smi 选
uv add sentence-transformers
```

`cu126` 只是示例；先跑 `nvidia-smi` 看驱动支持的 CUDA Version，
选不高于它的索引。装完用 `uv run python -c "import torch; print(torch.cuda.is_available())"`
验证为 `True`；为 `False` 就停下来问，不继续。

`scripts/smoke_reranker.py`：加载模型 → 打印设备名 / 显存 / 三组样例分数 /
单批延迟 → 任一项失败退出码 1。

`scripts/smoke_hybrid.py`（**整章第一道闸，先于业务代码跑通**）：

1. 建临时集合 `knowledge_smoke_<uuid>`（schema v2，中文 analyzer + BM25）；
2. upsert 3 条：一条含 `F30`、一条含 `K20`、一条通用运费；
3. 断言 dense 能搜到语义相近的；BM25 对 `F30 电池` 能命中 F30 那条；
4. `hybrid_search` 返回融合结果，`RRFRanker` 不报错；
5. 删除临时集合；失败退出码 1，并打印 Milvus 版本与异常。

## 11. 生成质量控制

### 11.1 `query_faq` 流程

`app/tools/faq.py`：

```
question.strip()
  ├ 空 → ToolNotFound("问题是空的")，不入池
  → build_query_plan（fail-open）
  → retrieve(hybrid_rerank, top_10, category)
      ├ 空 → record_low_confidence(retrieval_low_conf) → ToolNotFound
      ├ top1 重排分 < 阈值 → record_low_confidence(retrieval_low_conf) → ToolRefusal
      ├ 自评 useful=false → record_low_confidence(self_check) → ToolRefusal
      └ 通过 → evidence.build（首尾排序 + 编号）→ 写 TurnArtifacts → 返回证据文本
```

- 三条失败路径都先写池、再抛异常；**写池失败只 warning，不改变拒答结果**；
- `record_low_confidence` 用 `asyncio.wait_for(..., timeout=RAG_POOL_TIMEOUT_SECONDS=2)`，
  避免 DB 慢把拒答拖成工具超时；
- `record_low_confidence` 的 `conversation_id` 由工具显式传
  `current_conversation_id.get()`：**`rag/` 不 import `tools/`**（§4.1 依赖单向），
  所以不能由 `rag/low_confidence.py` 自己去读工具的 ContextVar；
- 池里的 `raw_question` 是工具收到的 `question` 原文（模型被要求传用户原话）；
- `reason` 示例：
  - `hybrid_rerank 无命中（category=配送与运费）`
  - `top1 rerank=0.12 < 阈值 0.30`
  - 自评模型给的理由原文（截断 1000 字符）

### 11.2 低置信度池

`app/rag/low_confidence.py`：

```python
async def record_low_confidence(
    *, raw_question: str, source: str, reason: str | None,
    conversation_id: int | None,
    session_factory=None,
) -> bool:
    ...
```

- `conversation_id` 由调用方显式传入（评估传 `None`）；`rag/` 不 import
  `tools/`，所以这里不读 `current_conversation_id`；
- `source` 只允许 `retrieval_low_conf` / `self_check`（本章不接受
  `user_feedback`；ch09 再接）；
- 返回 `True/False` 表示是否写入成功；任何异常都吞掉并 warning，
  调用方不因入池失败改变拒答。

### 11.3 自评

`app/rag/gate.py`：

```python
class EvidenceCheck(BaseModel):
    useful: bool = Field(description="证据是否足以直接回答用户问题")
    reason: str = Field(description="一句话说明为什么够/不够")

@dataclass(frozen=True)
class EvidenceDecision:
    status: str              # ok / not_found / refused
    reason: str | None
    hits: list[RetrievedChunk]

async def assess_evidence(
    question: str, hits: Sequence[RetrievedChunk], *,
    model=None, timeout: float | None = None,
) -> EvidenceDecision:
    ...
```

- 空 hits → `not_found`；
- 有重排分且 top1 < `RAG_RERANK_MIN_SCORE` → `refused`，不调自评（省钱）；
- 其余 → 一次 `with_structured_output(EvidenceCheck)` 调用；
- Prompt（`app/prompts/rag.py` 的 `SELF_CHECK_SYSTEM_PROMPT`）要点：
  1. **只依据给出的证据**判断，不许用常识；
  2. 证据必须直接包含回答问题所需的事实，缺关键数字/条件就 `useful=false`；
  3. 只是主题相近、需要外推或补充的，`useful=false`；
  4. 能给出一句可执行的回答才算 `useful=true`；
  5. `reason` 说清缺什么，不要复述问题。
- 超时 `RAG_SELF_CHECK_TIMEOUT_SECONDS=3`；
- **fail-open**：调用异常/超时/解析失败 → `useful=True`，`reason="自评失败，放行"`，
  warning。自评是增强，不是检索可用性的前提。
- 自评调用失败与「模型明确说不够」必须分开：前者放行，后者拒答。

### 11.4 证据排序与引用

`app/rag/evidence.py`：

```python
@dataclass(frozen=True)
class Citation:
    n: int
    chunk_id: int
    category: str
    section_path: str | None
    question: str
    answer: str

def head_tail_order(hits): ...
def build_citations(hits) -> list[Citation]: ...
def render_evidence(citations) -> str: ...
```

**首尾排序**：按排名索引 `[0, 2, 4, ..., 奇数索引降序]` 重排。例：

- 10 条：`[0,2,4,6,8,9,7,5,3,1]`
- 5 条：`[0,2,4,3,1]`
- 3 条：`[0,2,1]`

最相关的在头、次相关的在尾，避免「lost in the middle」。编号 `[1..N]`
按**最终 prompt 顺序**给，所以 `[1]` 是最相关的，`[N]` 是次相关的。

`render_evidence` 输出给模型读：

```
找到 10 条证据（回答时用 [n] 标注依据）：
[1] 章节：配送与运费 > 运费标准
问：运费标准
答：订单实付满 99 元免运费；不满 99 元收 10 元配送费。
...
```

- 章节路径为空时省略该行；
- 证据正文不截断（chunk 本来就 ≤500 字；超长由构建时的长度保护兜底）；
- `TurnArtifacts.citations` 存 `Citation` 列表，供 SSE `citations` 事件使用；
- 没有 `TurnArtifacts` 上下文时（单测或外部直接调工具），**跳过写引用**、
  不报错，工具仍正常返回证据文本。

### 11.5 拒答与路由

`app/tools/runner.py` 新增：

```python
class ToolRefusal(Exception):
    """查到了候选，但证据不足/分数过低，工具主动不答。"""

@dataclass(frozen=True)
class ToolOutcome:
    ...
    not_found: bool = False
    refused: bool = False

@dataclass
class TurnArtifacts:
    citations: list = field(default_factory=list)

current_turn_artifacts: ContextVar[TurnArtifacts | None] = ContextVar(
    "current_turn_artifacts", default=None
)
```

- `run_tool(tool, tool_call, *, timeout_seconds=None, max_retries=None)`：
  默认取 `settings.tool_timeout_seconds` / `settings.tool_max_retries`；
  `_execute_tool` 对 `query_faq` 传 `(RAG_TOOL_TIMEOUT_SECONDS, 0)`；
- `except ToolRefusal` 必须在 `except Exception` 之前，返回
  `ok=True, refused=True`，不重试；
- `TurnArtifacts` 由 `_stream_reply` **每轮新建**并作为参数传进 `_execute_tool`；
  `_execute_tool` 在 `set_current_conversation` 的同时 `set` 它，`finally` 里 reset；
  `query_faq` 通过 `current_turn_artifacts` 写入，`_stream_reply` 在工具返回后
  直接读这个对象——**不要**等 reset 后再从 ContextVar 取；
- `_render_failure` 使用本次实际传入的 `timeout_seconds`，不再固定读
  `settings.tool_timeout_seconds`；
- 路由在 `tool_end` 之后、**前言摘出（`preamble = ...; parts.clear()`）之后**、
  第二轮之前判断：

```python
if outcome.refused or (outcome.not_found and first["name"] == "query_faq"):
    refusal = REFUSAL_REPLY
    # 前言已经推给用户了，只推拒答避免前端重复；落库时要带上前言，
    # 否则历史里用户看到过的半句话凭空消失
    parts.append(preamble + refusal)
    yield ServerSentEvent(event="token", data={"text": refusal})
    finished = True
    # 不落工具轨迹；finally 落 user + 可见文本（前言 + 固定拒答）
else:
    # 正常第二轮流式
```

- `tool_end` 事件增加 `refused` 字段；前端据此显示「证据不足」；
- 成功且有引用时，在 `tool_end` 后推：

```python
yield ServerSentEvent(event="citations", data={
    "items": [
        {"n": c.n, "chunk_id": c.chunk_id, "category": c.category,
         "section_path": c.section_path, "question": c.question,
         "answer": c.answer}
        for c in artifacts.citations
    ]
})
```

- 工具轨迹落库判断同步改为 `if outcome.not_found or outcome.refused: 不落`，
  否则 `refused` 会掉进 `else` 把证据轨迹写进历史；
- **固定拒答文案**（`app/prompts/customer_service.py::REFUSAL_REPLY`）：

> 抱歉，我在知识库里没有找到足够可靠的依据来回答这个问题。为了避免给您错误信息，我先不猜测；建议您联系人工客服进一步确认。

- 拒答轮次的事件顺序：`tool_start` → `tool_end(refused=true 或 not_found=true)`
  → `token(固定文案)` → `done`；**没有** `citations`，**没有**第二轮。

### 11.6 System Prompt

`app/prompts/customer_service.py` 在现有能力边界上追加三条（不推翻 ch01/ch02）：

1. **引用规则**：工具返回带编号的证据时，回答里用 `[1]`、`[2]` 标注依据；
   只能引用工具给出的编号，**不许编造编号**；没有证据的句子不要标。
2. **拒答规则**：工具说没查到 / 证据不足时，直接明确拒答并建议人工，
   不要用常识补，也不要把「证据不足」说成「系统故障」。
3. **负面知识清单**：不承诺退款到账时间、赔付金额、发货/送达时效、一定有货、
   可改地址/取消订单；这些只能按工具/知识库的说法回答，工具没说就不说。

同时更新 `query_faq` 的 docstring（它是 Prompt 的一部分）：

```
检索知识库，回答退换货、配送运费、售后等常见问题。
传入用户完整原话，不要只挑关键词。用户明确提到品类时可填 category；
不确定就省略。工具返回带编号的证据，回答时用 [n] 标注依据。
```

**Prompt 变更必须重跑** `eval.run_prompt_probe`，并在 `dev-notes/ch04.md`
记录前后差异。

### 11.7 落库规则

| 轮次 | user | assistant(tool_calls) + tool | assistant 最终回答 |
|---|---|---|---|
| 正常命中 | await 写 | 落 | 落（含 `[n]`） |
| 查不到 / 拒答 | await 写 | **不落** | 落（前言 + 固定拒答文案；前言已推给用户，不能丢） |
| 工具故障 | await 写 | 落（故障有诊断价值） | 落（模型兜底话术） |

- 拒答轮的固定文案通过 `parts` 落库，与正常回答同一路径；
- **不落**的是 `assistant(tool_calls)+tool` 整对，不是只跳 tool 消息——
  避免悬空 tool_call 违反 OpenAI 协议（ch02 的规矩）；
- `citations` 事件只给前端，不额外建表；引用快照只在评估写
  `faith_cases` 时使用。

## 12. 前端

前端按用户要求走 **Vibe Coding**，不套 brainstorm / TDD / code review。
但事件契约与数据结构由本 spec 固定。

### 12.1 事件

在现有 SSE 事件之外新增：

```
event: citations
data: {"items":[{"n":1,"chunk_id":12,"category":"配送与运费",
                 "section_path":"配送与运费 > 运费标准",
                 "question":"运费标准","answer":"满 99 元免运费..."}]}
```

`tool_end` 增加 `refused` 布尔字段。

前端 `turn` 对象增加：

```js
{
  el, textEl, caret, thinking, chip,
  text: "",          // 本轮所有 token（含工具前的前言）
  citations: [],     // citations 事件的 items
  renderedDone: false,
  errored: false,    // error 事件后置 true，不挂反馈
  question: text,    // 本轮用户问题，反馈记录用
  turnId: crypto.randomUUID(),
}
```

- `token` 同时追加 `turn.text`；`tool_start` **不清空** `turn.text`
  （前言也属于这一轮可见文本）；
- `done` 时统一渲染引用与反馈；`error` 时置 `turn.errored=true`，错误文本
  追加到 `turn.textEl`，不挂反馈；
- 反馈的 `answer` 用 `turn.text`（含前言），与用户屏幕上的文本一致。

### 12.2 引用交互

气泡结构改成 `div.row.bot > avatar + div.bubble > (div.answer-text + div.feedback)`；
`bubble()` 仍返回 `div.bubble`，同时把 `div.answer-text` 记到 `turn.textEl`。
引用重渲染只清空 `answer-text`，反馈区不受影响。

- `token` 事件同时追加到 `turn.text` 与 `turn.textEl`；光标也 append 到
  `turn.textEl`，**不要 append 到 `turn.el`**（否则会跑到反馈区下方）；
- `done` 时如果 `turn.citations.length > 0` 或文本里出现引用：
  1. 清空 `turn.textEl`（气泡里的文本容器）与光标；**不碰气泡里的反馈区**；
  2. 用正则 `/(\[\d+\]|【\d+】)/g` 切分，合法的 `n` 渲染成
     `<button class="cite" data-n="n">[n]</button>`，非法编号保持纯文本；
  3. 引用按钮与周围文字之间不留额外空格，保持排版自然。
- `tool_end` 的 `refused=true` 且 `ok=true` 时，徽章显示「证据不足」，
  不标红；判定顺序：`!ok` → 失败，`not_found` → 没查到，
  `refused` → 证据不足，否则已完成。
- 点击引用：
  - 在**该条回答下方**插入/更新一个 `div.source-panel`；
  - 内容：`[n] 章节路径`、`问：...`、`答：...`；
  - 再点同一条收起；点另一条切换；面板右上角有「×」；
  - 被选中的 `.cite` 加 `.active`。
- 引用按钮的 `title` 为章节路径，方便 hover 预览。
- 流式过程中不渲染按钮（避免每来一个 token 重排 DOM），**只在 done 后一次性渲染**。

### 12.3 反馈

- 每条客服回答（含拒答，不含传输错误）在气泡下方、左对齐挂一组：
  `👍 有帮助` / `👎 没帮助`；
- 点击后：
  - 所选按钮加 `.chosen` 并 `aria-pressed="true"`；
  - 两个按钮都 `disabled`；
  - 旁边显示「已反馈」；
  - 一次性锁定，刷新前不可更改（刷新后 log 清空，不恢复）。
- `question` 取本轮用户输入，`answer` 取 `turn.text`（含工具前的前言），
  与用户屏幕上的文本一致；
- 存储：`localStorage` 键 `mew.feedback.v1`，值为数组，最多 200 条；
  记录字段：

```json
{
  "session_id": "...",
  "turn_id": "...",
  "user_id": "visitor-...",
  "question": "用户问题原文",
  "answer": "客服回答原文",
  "rating": "up",
  "citations": [{"n":1,"chunk_id":12,"section_path":"..."}],
  "created_at": "2026-10-29T12:34:56.000Z"
}
```

- `localStorage` 读写包 `try/catch`（隐私模式会抛异常），失败不阻断聊天；
- 不自建后端接口，不发网络请求；`user_feedback` 池留给 ch09。

### 12.4 样式与验证

- 沿用奶油猫配色（`--accent` / `--line` / `--muted`）与深色模式变量；
- 引用按钮：小圆角药丸、1.5px 描边、`--accent` 高亮，不抢正文；
- 来源面板：`--panel` 背景、`--line` 描边、与气泡同宽上限；
- 反馈按钮：低对比度默认，`.chosen` 用 `--accent`；
- 验证：Chrome 无头截图（浅色/深色）+ Node 最小 DOM 桩驱动真实脚本，
  断言点击引用展开面板、点 👍 后两个按钮 disabled 且出现「已反馈」、
  `localStorage` 有一条记录；
- 手工验收：真实对话问「邮费是多少」，点 `[1]` 看到「配送与运费 > 运费标准」；
  问「你们支持货到付款吗」看到拒答并点 👎。

## 13. 评估体系

### 13.1 数据集

`eval/rag_bench.jsonl`，40 题，一行一题：

```json
{
  "id": "A01",
  "bucket": "A_policy",
  "difficulty": "easy",
  "query": "邮费怎么算",
  "category": null,
  "expected_evidence": [
    {"key": "配送与运费|运费标准", "contains": ["99", "10"]}
  ],
  "answerable": true,
  "answer_points": ["满 99 元免运费", "不满 99 元收 10 元"],
  "notes": "口语问法，考语义召回"
}
```

字段约束：

| 字段 | 必填 | 说明 |
|---|---|---|
| `id` | 是 | `A01` / `B03` / `C07` / `D02` / `E05`，全局唯一 |
| `bucket` | 是 | `A_policy` / `B_model` / `C_colloquial` / `D_negative` / `E_multi` |
| `difficulty` | 是 | `easy` / `medium` / `hard` |
| `query` | 是 | 用户原话 |
| `category` | 否 | 元数据过滤用例填；其余 `null` |
| `expected_evidence` | 正例必填 | `key = "category|questions"`；`contains` 是必须在 chunk 的 `answer` 或 `questions` 里出现的子串列表 |
| `answerable` | 是 | `false` 即负例，`expected_evidence` 为空 |
| `answer_points` | 正例必填 | 生成段人工复核用的要点，不参与自动打分 |
| `notes` | 否 | 出题意图 |

桶与数量：

| 桶 | 数量 | 考什么 | 例子 |
|---|---|---|---|
| `A_policy` | 10 | 政策条款直接命中 | 邮费怎么算 / 七天无理由怎么退 |
| `B_model` | 8 | 具体型号/专有名词，BM25 主场 | F30 电池多大 / K20 加湿器水箱容量 |
| `C_colloquial` | 10 | 口语模糊问法，改写主场 | 东西坏了咋整 / 下单后多久能到 |
| `D_negative` | 6 | 知识库没有，应拒答并入池 | 支持货到付款吗 / 可以开发票吗 |
| `E_multi` | 6 | 多条件组合，混合检索主场 | 满 99 免运费和七天无理由能一起用吗 |

难度分布：每桶至少 1 道 `hard`，总体 easy/medium/hard 约 14/18/8。
**负例题面不得出现在知识库文档里**（例如「货到付款」四个字不能写进知识文档），
否则「库里没有」会被我们自己写没。

**新增知识文档** `knowledge/型号与参数.md`：至少包含 `F30`、`K20`、`M10`
三个型号的电池/容量/功率等参数，供 `B_model` 桶与 BM25 验收使用。
该文档不改变现有文档的标题结构，避免 ch03 的 ground truth 漂移。

**key 解析**：评估启动时按 `category|questions` 查 `knowledge_chunks`；
任一 key 不存在或 `contains` 不在对应 chunk 里出现 → 打印缺失清单并以退出码 2
终止，**不静默跳过**。数据集文件的 sha256 写进报告，知识库重建后必须重跑检查。

### 13.2 指标

`eval/metrics.py`（纯函数，可单测）：

- **Recall@K（K=1/3/5/10）**：对每题，`expected_evidence` 中能在 Top-K 找到
  匹配 chunk 的比例；再对所有正例取平均。
- **匹配规则**：返回 chunk 的 `(category, questions)` 等于 `key`，且
  `contains` 里每个子串都出现在 `answer` 或 `questions` 中。
- **MRR@10**：对每条 expected evidence，取第一次命中的排名 `r`
  （1-based，未命中记 0），`1/r`；先对题内 evidence 取平均，再对所有正例取平均。
- **延迟**：每题每策略的 `retrieve` 墙钟时间，报平均值。
- **引用有效率**：答案里所有 `[n]` / `【n】` 中，`1 <= n <= len(citations)`
  的比例；无引用记 0；另报「至少一条有效引用的答案占比」。
- **Faithfulness**：见 §13.4。
- **拒答率**：负例题中被拒答的比例；**误拒率**：正例题中被拒答的比例。

### 13.3 四策略与生成范围

检索段 **四种策略全跑**：

| 策略 | 说明 |
|---|---|
| `dense` | 只用 BGE-M3，无改写关键词 |
| `bm25` | 只用 BM25，查询 = canonical + keywords |
| `hybrid` | 双路 + RRF Top-50 |
| `hybrid_rerank` | hybrid + reranker Top-10 |

生成段按用户选择**只跑 `hybrid` 与 `hybrid_rerank`**：

- `hybrid`：无重排分门槛，只过自评；
- `hybrid_rerank`：重排阈值 + 自评；
- 两者都用生产同款 System Prompt、同款证据文本、同款 `[n]` 编号；
- 生成调用直接走 `model.ainvoke`，不经过 HTTP / SSE（评估不重复测传输）。

**同一个 plan 供四策略共用**：先从缓存/改写拿 `QueryPlan`，再分别跑四种
`retrieve`，保证对比只变检索。评估的 `retrieve` 调用传 `plan=`，不触发改写。

### 13.4 忠实度裁判与 `faith_cases`

`eval/prompts.py` 的 `FAITH_JUDGE_SYSTEM_PROMPT` + 结构化输出：

```python
class ClaimCheck(BaseModel):
    claim: str = Field(description="答案里的一条事实性断言")
    supported: bool = Field(description="证据是否直接支持它")
    evidence_n: int | None = Field(default=None, description="支持它的证据编号，没有就 null")
    reason: str = Field(description="判定理由，指出编在哪一句")

class FaithCheck(BaseModel):
    claims: list[ClaimCheck]
```

- 只抽**事实性断言**（政策、数字、流程、时效、金额、型号参数）；
  寒暄、安抚、建议不抽；
- `supported=true` 必须能在编号证据里找到直接依据；需要推理/常识补全的
  → `false`；
- `Faithfulness = supported_claims / total_claims`；无断言记 1.0；
- 裁判失败/解析失败：该题 `faithfulness=None`，报告里单列「裁判失败」，
  不写 `faith_cases`；整轮结束退出码 1（评估完整性优先）；
- **每条 `supported=false` 的断言** → `upsert_faith_case`：
  - `eval_id` = 题号；一题多条编造也只写一行，`reason` 合并前 3 条；
  - `citations` = 这一轮喂给模型的 Top-10 证据**全集**快照，形状严格为
    `[{"n", "chunk_id", "section_path", "question", "answer"}]`；
  - `strategy` = `hybrid` / `hybrid_rerank`；`judge_model` = `LLM_MODEL`；
  - 重复判出 → `seen_count+1`、状态退回「未解决」、`resolution` 清空、
    `resolved_at` 保留（见 §6.2）。

**裁判本身的可信度**：裁判与生成使用同一 `LLM_MODEL`，存在自我偏好；
报告里的 Faithfulness 是相对指标，必须附 10 条人工抽查结论，不作为绝对真值；
不做自动交叉验证。

### 13.5 报告

`eval/reports/2026-10-29-ch04-rag.md`（日期由运行日生成），内容：

1. **环境**：Milvus 版本、pymilvus 版本、嵌入模型、重排模型与设备、
   生成模型、数据集 sha256、知识库 chunk 数、运行时间；
2. **总表**：四策略的 Recall@1/3/5/10、MRR@10、平均延迟；
3. **分桶表**：每个桶一张四策略表；
4. **难度表**：easy/medium/hard 的 MRR@10（可选，但必须打印题数分布）；
5. **生成表**：hybrid / hybrid_rerank 的 Faithfulness、引用有效率、
   负例拒答率、正例误拒率、平均生成延迟；
6. **编造个案**：本轮 `faith_cases` 的 `eval_id` / query / 不支持断言 /
   reason（从 DB 读回，证明落表成功）；
7. **结论**：每桶 MRR@10 最高的策略、混合/重排相对 dense 的提升、
   未达标项与原因；
8. **失败清单**：裁判失败、key 缺失、重排降级等。

报告由代码生成，不手写；正文里不出现「大概」「显著」这类没有数字支撑的词。

### 13.6 命令与缓存

```bash
uv run python -m eval.run_rag_bench --case retrieval        # 四策略检索，写报告
uv run python -m eval.run_rag_bench --case generation       # 生成段（hybrid / hybrid_rerank）
uv run python -m eval.run_rag_bench --case negative         # 负例拒答 + 入池断言
uv run python -m eval.run_rag_bench --case calibrate-rerank # 重排阈值标定
uv run python -m eval.run_rag_bench --case full             # 全部；默认
uv run python -m eval.run_rag_bench --case retrieval --limit 10   # 开发期小跑
uv run python -m eval.run_rag_bench --case retrieval --refresh-plans
```

- `--case full` 依次跑 calibrate-rerank（只打印，不阻断）→ retrieval →
  generation → negative；任一硬断言失败退出码 1；
- 生成段与负例段会真实写 `faith_cases` / `low_confidence_questions`；
  `faith_cases` 按 `eval_id` upsert，重跑幂等；`low_confidence_questions`
  **不做去重**，每跑一次新增行（ch09 再归并），所以 `--case negative`
  的断言是「本次运行新增 = 负例题数」，不是全表计数；
- `--limit` 只用于开发，报告标题标注「部分运行」，不能作为验收报告；
- `eval/.cache/` 只存改写结果，进 `.gitignore`，不提交；
- 退出码：0 全部通过；1 有失败/裁判失败；2 数据集或 key 错误。

### 13.7 验收映射

| 验收 | 命令 | 断言 |
|---|---|---|
| 1 四策略数字 | `--case retrieval` | 报告含四策略 × 五桶的 Recall/MRR，非空 |
| 2 型号 BM25 | `scripts.smoke_hybrid` + `--case retrieval` | smoke 断言 F30 命中；`B_model` 桶 BM25 Recall@10 > 0 |
| 3 引用回原文 | `--case full` + 聊天页手工 | 引用有效率 > 0；点 `[n]` 显示章节路径与原文 |
| 4 负例拒答入池 | `--case negative` | 生产默认 `hybrid_rerank` 6/6 拒答；本次运行池中新增 6 行（`source` 为两类之一） |

## 14. 配置

`app/config.py` 新增（全部有默认值；`.env.example` 同步）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `rag_dense_top_k` | `50` | dense 子请求召回数 |
| `rag_sparse_top_k` | `50` | BM25 子请求召回数 |
| `rag_fusion_top_k` | `50` | RRF 融合后保留数 |
| `rag_rerank_top_n` | `10` | 重排后最终证据数，也是 `[n]` 的上界；`retrieve(top_k=...)` 可覆盖 |
| `rag_rrf_k` | `60` | RRF 常数 |
| `rag_rerank_min_score` | `0.3` | top-1 重排分下限；标定后改 |
| `rag_rewrite_timeout_seconds` | `3` | 改写超时 |
| `rag_self_check_timeout_seconds` | `3` | 自评超时 |
| `rag_pool_timeout_seconds` | `2` | 入池写库超时 |
| `rag_tool_timeout_seconds` | `15` | `query_faq` 专用工具超时 |
| `rerank_model_path` | `""` | 本地模型目录；空 = 未配置 |
| `rerank_device` | `cuda` | `cuda` / `cpu`；CPU 只用于排障 |
| `rerank_max_length` | `512` | CrossEncoder 最大长度 |
| `rerank_batch_size` | `16` | 重排批大小 |
| `rerank_warmup` | `true` | 启动预热开关 |
| `rerank_warmup_timeout_seconds` | `60` | 预热超时 |

保留但语义收窄：

- `rag_top_k` / `rag_score_threshold`：只给 `search_faq` 兼容包装用，
  **不再是 `query_faq` 的门槛**；`.env.example` 注释写清「legacy」。
- 删除 `rag_judge_accept_score` / `rag_judge_reject_score` /
  `rag_judge_timeout_seconds`（`relevance.py` 一并删除）。

`query_faq` 的超时与重试策略在 `_execute_tool` 里按工具名分流：

```python
timeout = 15 if tool.name == "query_faq" else settings.tool_timeout_seconds
retries = 0 if tool.name == "query_faq" else settings.tool_max_retries
```

理由：`query_faq` 一次已经包含改写 + 检索 + 重排 + 自评，重试等于再花一轮钱；
15s 覆盖冷启动，仍超时就按故障回灌，用户重发即可。

## 15. 错误处理

| 情况 | 行为 |
|---|---|
| 改写 LLM 失败/超时/解析失败 | fail-open：`QueryPlan(question, [])`，warning，继续检索 |
| 嵌入失败 | `EmbeddingError` → `query_faq` 故障（`ok=False`），重试 0 次 |
| Milvus 连不上 | `MilvusUnavailableError` → 工具故障 |
| 集合不存在 | `RagNotReadyError` → 工具故障，提示先 `build_knowledge` |
| 旧 schema / 维度不符 | `RagConfigError` → 工具故障，提示 `--reset` |
| BM25 子请求报错 | `MilvusUnavailableError` → 故障；**不静默退化成 dense** |
| hybrid 报错 | 同上；不退回单路 |
| 重排模型未配置/加载失败 | `RagConfigError` → 故障；**不静默退化** |
| 重排推理异常/OOM | warning + fail-open 退回 hybrid 顺序；生产继续自评；评估直接失败 |
| 重排 top-1 低于阈值 | `ToolRefusal` + 入池 `retrieval_low_conf` |
| 检索无命中 | `ToolNotFound` + 入池 `retrieval_low_conf` |
| 自评明确 `useful=false` | `ToolRefusal` + 入池 `self_check` |
| 自评调用失败/超时 | fail-open 放行，warning，不拒答 |
| 入池写库失败 | warning，拒答结果不变 |
| MySQL 回填部分缺失 | warning 跳过；全部缺失 → `RagInconsistentError` |
| 工具故障 | `ok=False`，轨迹照写，模型兜底话术 |
| `category` 超长/含控制字符 | 超长由 pydantic 拦成**工具参数错误**（不重试，回灌模型）；控制字符视为 `None` 并 warning；两类都不进检索表达式。HTTP 400 只适用于 `/api/chat` 请求体，不适用于工具参数 |
| 构建文本超 65535 字节 | 构建失败，错误带 chunk id；不截断 |
| 评估 key 缺失 | 打印缺失清单，退出码 2 |
| 忠实度裁判失败 | 记录 `faithfulness=None`，整轮退出码 1 |

**日志**记录可操作细节（集合名、chunk id、分数、阈值、异常），但回灌给模型的
仍是 `run_tool` 的「执行出错（类型）」+「别凭常识推测」，不把内部细节喂给模型。

## 16. 测试策略

### 16.1 单测（不打 Ollama / Milvus / MySQL / 真实 LLM / 真 reranker）

沿用 ch01–ch03 口径：假依赖吐真实对象，生产代码路径不变。

| 文件 | 覆盖 |
|---|---|
| `tests/test_query_understanding.py` | 正常改写、空输入不调模型、超时/异常/解析失败 fail-open、keywords 去重截断、canonical 为空回退 |
| `tests/test_retrieval.py` | 四策略调用顺序、dense/bm25/hybrid 的 limit 与 expr 透传、RRF k、回填顺序、部分/全部缺失、空问题不碰依赖、重排后截断 |
| `tests/test_reranker.py` | 本地路径加载参数、sigmoid 分数、批量与顺序、线程锁/异常、未配置抛 `RagConfigError`、close 幂等 |
| `tests/test_evidence.py` | 首尾顺序（3/5/10 条）、编号按最终顺序、引用快照、空 section_path、渲染格式 |
| `tests/test_rag_gate.py` | 空命中 not_found、低分不调自评、自评 false → refused、自评失败 fail-open、reason 传递 |
| `tests/test_repositories_low_confidence.py` | SQLite 插入、source 校验、conversation_id 可空、created_at |
| `tests/test_repositories_faith_cases.py` | 首次插入、重复 upsert 的 seen_count/last_seen_at、复发退回未解决且保留 resolved_at、resolution 清空、JSON 快照 |
| `tests/test_eval_metrics.py` | Recall@K、MRR@10、多证据、未命中、引用有效性（纯函数） |
| `tests/test_vector_store.py` | **改写**：schema v2 字段/索引/BM25 Function、旧集合报错、upsert 数据形状、dense/bm25/hybrid 的 expr 与 Strong、score 方向 |
| `tests/test_rag_build.py` | **改写**：upsert 带 text/category/content_type、超长文本失败、`--reset`、幂等 |
| `tests/test_rag_search.py` | **改写**：兼容包装仍按阈值过滤、缺 id 行为不变 |
| `tests/test_tools_db.py::TestQueryFaq` | **重写**：命中返回编号证据、无命中 ToolNotFound + 入池、低分 ToolRefusal + 入池、自评 false ToolRefusal + 入池、入池失败不影响拒答、category 透传、签名含 question/category |
| `tests/test_chat_tools.py` | **扩展**：tool_end 的 refused 字段、citations 事件顺序、拒答短路不调第二轮、拒答落 user+assistant、正常命中仍落工具对 |
| `tests/test_config.py` | 新配置默认值；旧 judge 配置已删除 |
| `tests/test_prompts.py` | 引用规则、负面知识、拒答规则、固定拒答文案、docstring 含 category/引用 |

**删除**：`tests/test_rag_relevance.py`（连同 `app/rag/relevance.py`）。

### 16.2 原有测试与脚本的兼容性

- `tests/test_vector_store.py`、`test_rag_build.py`、`test_rag_search.py`
  里的 FakeStore 要按新 Protocol 补 `bm25_search` / `hybrid_search` /
  `upsert(VectorDocument)`；这是接口变更，不是行为回归。
- `tests/test_tools_db.py` 的 `TestQueryFaq` 必须重写；`TestCreateTicket`
  与工具注册表测试不动。
- `eval/run_rag_eval.py`：
  - `--case calibrate` **退役**（灰色区间判定已删除），由
    `run_rag_bench --case retrieval` 取代；同时删除 `POSITIVES` /
    `NEGATIVES`、`filter_relevant` / `search_faq` 的 import 与相关函数，
    argparse 的 choices 同步移除；
  - `--case e2e` 保留：真 HTTP 问「邮费是多少」，断言工具事件 + 回答含 99/10；
  - `--case resume` 保留：临时集合的 VectorStore fake 按新 Protocol 更新；
  - 默认依次跑 e2e / resume，不再跑 calibrate。
- `scripts/smoke_milvus.py`：构造 `VectorDocument`（带 `text` / `category`）
  再 upsert，断言 dense 检索仍通；BM25 / hybrid 由 `smoke_hybrid` 专验。
- `eval/run_tool_eval.py`、`run_chat_eval.py`、`run_prompt_probe.py`
  必须在 ch04 后重跑：System Prompt 与 `query_faq` docstring 都变了。
- `eval/run_prompt_probe.py` 增加两条断言：无工具时问「退款多久到账」
  不许承诺具体时效；有工具时答案含 `[n]`。不达标先调 Prompt，
  仍不达标停下来问，不把断言删掉了事。
- `README.md` / `CLAUDE.md` 更新命令与章节状态；删除 `--case calibrate`
  相关描述，加入 `run_rag_bench` 与 `setup/smoke reranker`。

### 16.3 Prompt / 评估验证（替代 TDD 的部分）

这些产出不是可单测代码，按用户要求用标注样例或评估集验证：

| 产出 | 验证 |
|---|---|
| `QUERY_REWRITE_SYSTEM_PROMPT` | `--case retrieval`，人工抽查 `C_colloquial` 的 canonical/keywords |
| `SELF_CHECK_SYSTEM_PROMPT` | `--case negative` 6/6 拒答 + `--case generation` 正例误拒率 |
| `FAITH_JUDGE_SYSTEM_PROMPT` | `--case generation`，人工抽查 10 条裁判结论 |
| System Prompt 引用/负面知识 | `eval.run_prompt_probe` + 聊天页手工 |
| 评估集本身 | key 解析 + 人工复核 `answer_points`，报告记 hash |

每项结论都追加到 `dev-notes/ch04.md`，不许收尾时补记。

## 17. 验收与回归

### 17.1 验收命令

```bash
# 0. 前置：Ollama、Milvus、MySQL 都在；重排模型已装
uv run python -m scripts.setup_reranker
uv run python -m scripts.smoke_reranker
uv run python -m scripts.smoke_hybrid

# 1. 建表 + 重建知识库（schema 变更，必须 reset）
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql
uv run python -m scripts.build_knowledge --reset

# 2. 验收 1：四策略报告
uv run python -m eval.run_rag_bench --case retrieval

# 3. 验收 2：型号 BM25
uv run python -m scripts.smoke_hybrid          # 含 F30 断言

# 4. 验收 3 + 4：生成、引用、负例入池
uv run python -m eval.run_rag_bench --case generation
uv run python -m eval.run_rag_bench --case negative
# 或一次跑完
uv run python -m eval.run_rag_bench --case full

# 5. 起服务，聊天页手工验收
uv run uvicorn app.main:app --reload
#   问「邮费是多少」→ 点 [1] → 看到「配送与运费 > 运费标准」
#   问「你们支持货到付款吗」→ 明确拒答 → 点 👎
#   查池：SELECT * FROM low_confidence_questions ORDER BY id DESC LIMIT 5;
```

### 17.2 回归

```bash
uv run pytest -q                              # 全绿；数量 ≥ 257 - 10 + 新增
uv run python -m eval.run_tool_eval           # ch02 三条工具链
uv run python -m eval.run_chat_eval           # 流式 + 多轮
uv run python -m eval.run_prompt_probe        # Prompt 边界
uv run python -m eval.run_rag_eval            # e2e + resume（calibrate 已退役）
```

**回归的已知变化**：

- `run_rag_eval --case calibrate` 删除；
- `run_rag_eval --case e2e` 的回答现在可能带 `[n]`，断言仍按 99/10 子串；
- 工具轨迹落库规则不变（拒答/没查到不落、故障落）。

## 18. 风险与待实测项

| # | 风险 / 待验 | 处置 |
|---|---|---|
| 1 | Milvus 2.5.6 的 BM25 / `chinese` analyzer / `hybrid_search` 接口与文档有版本差异 | **先跑 `scripts.smoke_hybrid`**；任一不成立停下来问用户，不自行换库/换 analyzer |
| 2 | 中文分析器把 `F30` 切成 `f` + `30`，型号 BM25 命中不了 | smoke 直接断言 F30；不通过停下来问（这是验收 2 的前提） |
| 3 | `hybrid_search` 的 `consistency_level` / `ranker` 行为与预期不符 | **已核对 pymilvus 3.0.2 源码**：`consistency_level` 经 `**kwargs` 进入 `construct_guarantee_ts`，`ranker` 是显式参数；`smoke_hybrid` 仍要实测，不符就停下来问 |
| 4 | 重排模型下载失败 / CUDA wheel 装不上 | `setup_reranker` + `smoke_reranker`；失败打印镜像与 CUDA 版本，停下来问 |
| 5 | 50 条重排 + 两跳 LLM 超过 15s | 先调 `RERANK_BATCH_SIZE` / `rag_rerank_top_n`；仍超时停下来问，不偷偷减召回 |
| 6 | 正负例重排分不可分 | `--case calibrate-rerank`；不可分则阈值设 0，只靠自评，报告写明重叠区间 |
| 7 | 自评把正例拒太多 | 先调 Prompt + 评估集复核；误拒率仍高停下来问，不关掉自评 |
| 8 | 模型不肯标 `[n]` 或编编号 | Prompt + 引用有效率指标；持续不达标停下来问 |
| 9 | 忠实度裁判本身不可靠 | 报告附 10 条人工抽查；不自动改判 |
| 10 | 知识库文档变动导致 key 失效 | key 解析失败退出码 2；报告记数据集 hash；重建后必须重跑 |
| 11 | `--reset` 误删 | 仅人工 flag；脚本打印将删除的集合与行数；不放进任何自动流程 |
| 12 | 重建耗时/嵌入成本 | 首次全量重建预计数分钟；`--vectorize-only` 只补 pending |
| 13 | 低置信度池被评估重复写入 | 预期行为；`source` + `created_at` 可区分；不做去重（ch09 归并） |
| 14 | SQLite 对 JSON / 中文 ENUM 的兼容 | ORM 用通用 `JSON` / `Enum`；`BIGINT_ID` 沿用；单测覆盖 |
| 15 | 引用快照 `answer` 超长 | DDL 是 `JSON`，MySQL 可存；报告只读摘要 |
| 16 | 前端 `localStorage` 隐私模式抛异常 | 全部读写包 try/catch；失败只 warning |
| 17 | 流式中途断连 | 沿用 ch02/ch03：`finally` 投写队列；citations 只影响前端，不影响落库 |
| 18 | 旧集合未 reset | `ensure_collection` 抛 `RagConfigError`，不静默降级 |
| 19 | 评估生成段成本 | 只跑 hybrid / hybrid_rerank；改写按题缓存；`--limit` 供开发 |
| 20 | `category` 表达式注入 | 转义 `\` 与 `"`，拒绝控制字符；pydantic 限长 |

**停止点**：1、2、3、4、5、7、8 任一触发，停下来问用户；不自行换 Milvus、
不换 analyzer、不换重排模型、不关自评、不降召回。

## 19. 交付物与演示命令

| 类别 | 文件 |
|---|---|
| DDL | `sql/04_schema.sql` |
| ORM | `app/models.py`（加 `LowConfidenceQuestion` / `FaithCase`） |
| 仓储 | `app/repositories/low_confidence.py`、`faith_cases.py` |
| RAG | `app/rag/query_understanding.py`、`retrieval.py`、`reranker.py`、`gate.py`、`evidence.py`、`low_confidence.py`；改 `vector_store.py`、`build.py`、`search.py`、`lifecycle.py`；删 `relevance.py` |
| Prompt | `app/prompts/rag.py`；改 `customer_service.py` |
| 工具 | `app/tools/faq.py`、`runner.py` |
| 路由 | `app/routers/chat.py`（citations / refused / 短路） |
| 配置 | `app/config.py`、`.env.example` |
| 前端 | `static/index.html` |
| CLI | `scripts/setup_reranker.py`、`smoke_reranker.py`、`smoke_hybrid.py`；改 `smoke_milvus.py` |
| 评估 | `eval/rag_bench.jsonl`、`run_rag_bench.py`、`metrics.py`、`prompts.py`、`reports/` |
| 知识 | `knowledge/型号与参数.md` |
| 测试 | `tests/test_query_understanding.py`、`test_retrieval.py`、`test_reranker.py`、`test_evidence.py`、`test_rag_gate.py`、`test_repositories_low_confidence.py`、`test_repositories_faith_cases.py`、`test_eval_metrics.py`；改 `test_vector_store.py`、`test_rag_build.py`、`test_rag_search.py`、`test_tools_db.py`、`test_chat_tools.py`、`test_config.py`、`test_prompts.py`；删 `test_rag_relevance.py` |
| 文档 | `dev-notes/ch04.md` 逐阶段追加；`README.md` / `CLAUDE.md` 收尾同步 |

**演示命令**：

```bash
# 1. 重排环境（一次性）
uv run python -m scripts.setup_reranker
uv run python -m scripts.smoke_reranker

# 2. Milvus BM25 冒烟（整章第一道闸）
uv run python -m scripts.smoke_hybrid

# 3. 建表 + 重建知识库
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql
uv run python -m scripts.build_knowledge --reset

# 4. 四策略报告 + 生成 + 负例
uv run python -m eval.run_rag_bench --case full
#   报告：eval/reports/2026-10-29-ch04-rag.md

# 5. 起服务，聊天页验收
uv run uvicorn app.main:app --reload

# 6. 回归
uv run pytest -q
uv run python -m eval.run_prompt_probe
uv run python -m eval.run_tool_eval
uv run python -m eval.run_chat_eval
uv run python -m eval.run_rag_eval
```

**分支**：全部开发在 `ch04-hybrid-rerank`，不改 `main`；整分支评审通过后
再问用户是否合并。ch03 已于 2026-10-29 合并进 `main`。
