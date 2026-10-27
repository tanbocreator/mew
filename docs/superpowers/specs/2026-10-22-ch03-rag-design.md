# ch03 · RAG 知识库与语义检索设计

2026-10-22。本文件是 ch03 的 spec，**冲突时以它为准**。

覆盖范围：知识库的离线构建（文档切块、历史对话挖掘、MySQL → Milvus 双写）、
在线语义检索、`query_faq` 的内部替换、验收脚本。
表结构以用户给定的 DDL 为准（落到 `sql/03_schema.sql`，**不增删列**）。

## 1. 目标

把 `query_faq` 从「SQL `LIKE` 关键词查表」换成「BGE-M3 向量 + Milvus Top-K」，
**工具的入参契约不变**，模型和上层编排无感知。具体交付：

1. **文档结构化切块**：Markdown 按标题层级切；超长内容递归切；块间按句子边界
   重叠；大表格按行切且每个块都复制表头。
2. **历史对话挖掘**：从 `conversations` / `messages` 挖 QA 对，分批送 LLM 抽取，
   写 `qa_extraction_staging`，整体去重后标 `kept` / `discarded`，保留项进入知识库。
3. **双写与可恢复**：MySQL `knowledge_chunks` 是权威源；Milvus 集合 `knowledge`
   只存 `id + vector`。先写 MySQL `pending`，再写 Milvus，回填 `vector_id` 并置
   `done`；按主键幂等，中断后重跑只补没做完的。
4. **在线检索**：问题 → BGE-M3 → Milvus Top-K（余弦）→ 按 id 回 MySQL 取原文。
5. **验收**：换个说法问「邮费是多少」能召回运费说明并答对；构建中断后重跑能续做。

## 2. 非目标

- **关键词召回 / 混合检索 / rerank**：本章只做 dense 单路。`faq` 表的
  `search_by_keyword` 保留但**不再在 `query_faq` 路径上**，不做兜底。
  **例外（2026-10-27 用户批准）**：dense 召回后允许一次批量的 LLM 相关性判定，
  用于把「主题相近」和「直接回答」分开；召回仍然只有 BGE-M3 一路，见 §9.4。
- 多路召回融合、查询改写、多向量/稀疏向量（BGE-M3 的 sparse / colbert 输出不用）。
- Agent 循环、多轮工具调用：ch02 的单轮编排一行不改。
- 对话挖掘的增量调度平台：只做独立 CLI + 系统计划任务，不引 Celery / Airflow。
- 知识库管理后台、人工审核 UI：`qa_extraction_staging` 就是审核入口，用户直接查表。
- 多租户 / 权限 / 版本化知识库：单库单集合。

## 3. 技术栈与外部前提

| 项 | 值 |
|---|---|
| Embedding | **BGE-M3**，1024 维，Ollama 本地 OpenAI 兼容端点 |
| 向量库 | **Milvus standalone** @ `192.168.172.130:19530`（与 MySQL 同机） |
| 权威源 | MySQL 8.0.46 @ `192.168.172.130:3306/mew` |
| 客户端 | `pymilvus` 2.6.x 的 `AsyncMilvusClient`；`openai` 的 `AsyncOpenAI` |
| 切块 | 纯 Python，按字符数，不引 tokenizer |

**已实测的外部前提**（2026-10-21，`scripts/smoke_embedding.py`）：

- Ollama `/v1/embeddings` 返回 3 条 1024 维向量；
- `邮费↔运费` 余弦 0.7798，`邮费↔退货` 0.4857，语义排序正确；
- 热调用单条 0.092s；首次 6.21s，空闲后首条 4.149s。

**冷启动是硬约束**：现有 `TOOL_TIMEOUT_SECONDS=5` 小于冷启动。本章的处置：

- 应用启动时做嵌入预热（`EMBED_WARMUP=true`，失败只警告、不阻止启动）；
- README 要求 Ollama 服务端设 `OLLAMA_KEEP_ALIVE=-1`，避免空闲 5 分钟后卸载；
- **不调大 `TOOL_TIMEOUT_SECONDS`**：它管所有工具，调大只会让真故障也慢；
  冷启动超时是环境问题，不是代码该吞的。

**Milvus 与 MySQL 当前端口不通**（2026-10-22 检查，容器未起）。单测不依赖它们；
真实验收前由用户把容器拉起。Milvus 的参考 compose 放 `deploy/milvus-standalone.yml`。

## 4. 不变量（ch01 / ch02 已定，不准推翻）

1. **`query_faq` 的签名不变**：仍然只有 `question: str`；
   `session` / `conversation_id` / 仓储对象绝不进签名（签名就是送给模型的 JSON Schema）。
2. **查不到 ≠ 失败**：没有命中仍是 `ToolNotFound` → `ok=True, not_found=True`，
   不重试、不标红、这一对工具轨迹不落库；嵌入/ Milvus / DB 故障仍是 `ok=False`，
   故障轨迹照写。
3. **应用侧统一说 OpenAI 协议**：嵌入走 `/v1/embeddings`，聊天走既有 LangChain；
   换嵌入上游只改 `.env`。
4. **依赖单向**：`routers/` 不被下层 import；`main.py` 只装配；`tools/` 不反向被 `rag/` import。
5. **仓储一个函数一个完整短事务**，写函数自带 commit。
6. **单测不打真实上游、不打真库**；新外部依赖全部走协议 + 注入的假实现。
7. **`.env` 不进 git**，`.env.example` 里 `MILVUS_TOKEN` 保持空，不放假默认。
8. **`sql/` 脚本开头 `SET NAMES utf8mb4;`**；DDL 按用户给的版本，列不增不减。

## 5. 架构与目录

```
app/config.py                 ← 加 EMBED_* / MILVUS_* / RAG_* / CHUNK_* / QA_*
   ↓
app/db.py                     ← 不变（唯一建引擎处）
   ↓
app/models.py                 ← 加 KnowledgeChunk / QaExtractionStaging
   ↓
app/repositories/
  knowledge.py                ← chunks 的 pending/done、按键查重、指针、staging 状态
  transcripts.py              ← 按会话分组读最近对话（给挖掘用）
  faq.py                      ← 保留 search_by_keyword；新增 list_all（构建取源）
   ↓
app/rag/                      ← 新层：外部能力都收在这里
  embedding.py                ← EmbeddingClient 协议 + Ollama 实现 + 缓存工厂
  vector_store.py             ← VectorStore 协议 + Milvus 实现 + 缓存工厂
  chunker.py                  ← Markdown 结构切块（纯函数）
  schemas.py                  ← QaPair / QaExtraction（LLM 结构化输出）
  build.py                    ← 文档/FAQ/staging → MySQL → Milvus，可恢复
  mining.py                   ← 对话 → LLM → staging → 去重
  search.py                   ← 在线检索：embed → Milvus → MySQL
  lifecycle.py                ← 预热与关闭
   ↓
app/tools/faq.py              ← 只改内部：search_by_keyword → rag.search.search_faq
app/prompts/                  ← 加 qa_mining.py；customer_service.py 加一条检索规则
   ↓
app/routers/ / app/main.py    ← main 的 lifespan 加预热 + 关闭，其余不动
```

`rag/` 在 `repositories/` 之上、`tools/` 之下；`rag/` 不 import `tools/`、`routers/`。
`build.py` / `mining.py` 是离线编排，在线路径只 import `search.py` + `lifecycle.py`。

**为什么加一层 `rag/` 而不是塞进工具**：嵌入和 Milvus 是外部服务，需要协议、
缓存生命周期、错误分类和独立的单测；塞进 `app/tools/faq.py` 会让工具同时负责
编排、IO、切块和降级，ch02 的工具层会被撑破。

## 6. 数据模型

### 6.1 MySQL 两张表

`sql/03_schema.sql`：`SET NAMES utf8mb4;` + `USE mew;` + 用户给定的
`knowledge_chunks` / `qa_extraction_staging` DDL，**原样**。

关键列（完整定义以 SQL 文件为准）：

| 表 | 列 | 用途 |
|---|---|---|
| `knowledge_chunks` | `category` / `questions` / `answer` | 向量化文本的三个来源，均 NOT NULL |
| | `section_path` / `content_type` / `is_key_clause` | 元数据，**不进向量** |
| | `prev_chunk_id` / `next_chunk_id` | 文档内相邻块指针，元数据 |
| | `vector_id` / `vectorize_status` | 双写状态；`pending` / `done` |
| `qa_extraction_staging` | `batch_no` / `source_ref` | 抽取批次与来源，按批追溯 |
| | `question` / `answer` | LLM 抽出的 QA |
| | `status` | `extracted` → `kept` / `discarded` |

`faq` 表**不删不改**：它退居「原始录入」，构建时读出来灌进知识库；
`query_faq` 不再查它。

### 6.2 ORM

`KnowledgeChunk` / `QaExtractionStaging` 加进 `app/models.py`，沿用现有约定：

- 主键 `BIGINT_ID = BigInteger().with_variant(Integer, "sqlite")`；
- `is_key_clause` 用 `Boolean`（MySQL 落 TINYINT(1)）；
- `vectorize_status` / `status` 用通用 `Enum(...)`，**默认值给在 Python 侧**；
- `prev/next` 用 `ForeignKey("knowledge_chunks.id", ondelete="SET NULL")`，可空；
- `updated_at` 用 `server_default=func.now(), onupdate=func.now()`；
- 每张表只加 DDL 里已有的索引（chunks 两个、staging 两个），不额外造索引。

SQLite 单测用 `Base.metadata.create_all`；MySQL 生产以 `sql/03_schema.sql` 为准，
应用不自动建表（沿用 ch02）。

### 6.3 Milvus 集合 `knowledge`

| 项 | 值 | 理由 |
|---|---|---|
| 主键 | `id` INT64 | **等于 MySQL `knowledge_chunks.id`**，双写靠它对齐 |
| 向量 | `vector` FLOAT_VECTOR, dim=1024 | BGE-M3 dense |
| 度量 | `COSINE` | 已 L2 归一化，余弦即内积；分数越大越相似 |
| 索引 | `AUTOINDEX` | standalone 够用，不手工调参 |
| 一致性 | `Strong` | 构建后立刻搜得到；教程规模不担心延迟 |
| 其他字段 | **无** | 原文、元数据全在 MySQL，Milvus 只做索引 |

`vector_id` 回填为 `str(chunk.id)`。集合名可配（`MILVUS_COLLECTION`），默认 `knowledge`。

**集合已存在时校验维度**：`ensure_collection` 读 `describe_collection`，若向量维度
与 `EMBED_DIM` 不一致，**抛配置错误并要求 `--reset`**——不要静默往错维度的集合里写。
集合不存在时的行为：

- 构建：自动创建；
- 在线检索：**不创建**，抛 `RagNotReadyError`（这是故障，不是「没查到」）。

### 6.4 向量化文本

三个字段按固定顺序拼，**不加字段标签**：

```python
def vector_text(category: str, questions: str, answer: str) -> str:
    return "\n".join([category.strip(), questions.strip(), answer.strip()])
```

- 文档块：`category` = 父标题路径（或文档标题），`questions` = 本节标题，
  `answer` = 本节正文。
- FAQ 块：`category` = `faq.category`，`questions` = `faq.question`，
  `answer` = `faq.answer`。
- 挖掘块：`category` = `"历史对话"`，`questions` = 抽出的问法，
  `answer` = 抽出的答案。

`section_path`、`content_type`、`is_key_clause`、指针**不拼进文本**。

## 7. 离线构建

### 7.1 入口与 CLI

`scripts/build_knowledge.py` 是薄壳，逻辑在 `app/rag/build.py`：

```bash
uv run python -m scripts.build_knowledge                  # 增量：文档 + FAQ + staging kept
uv run python -m scripts.build_knowledge --dry-run        # 只切文档并打印，不碰库
uv run python -m scripts.build_knowledge --vectorize-only # 只补 pending，不重新灌源
uv run python -m scripts.build_knowledge --reset          # 危险：删集合 + 清空 chunks 后重建
```

- `--dry-run` 与 `--vectorize-only` / `--reset` 互斥；组合直接报错退出 2。
- `--reset` **只能人工执行**；eval、脚本、应用启动都不许自动调。
  执行前打印将删除的集合名与行数，要求显式带 flag 才继续。
- 构建顺序：文档（按路径排序）→ FAQ（按 id）→ staging 的 `kept`（按 id）。
- 退出码：全部完成 0；有未向量化/失败 1；参数错误 2。

### 7.2 文档切块规则（`app/rag/chunker.py`）

输入一个 Markdown 文件，输出 `list[ChunkDraft]`：

```python
@dataclass(frozen=True)
class ChunkDraft:
    category: str          # 父标题路径 / 文档标题
    questions: str         # 本节标题
    answer: str            # 本节正文
    section_path: str | None
    content_type: str      # policy / manual / faq
    is_key_clause: bool
```

1. **归一化**：`\r\n` / `\r` → `\n`，去 BOM。
2. **front matter**（可选）：首行 `---` 到下一个 `---` 之间，只认
   `type` / `key_clause` / `title` 三个键，`key: value`，去掉值两侧引号。
   没有闭合的 `---` 就当没有 front matter，不吞正文。
   `key_clause` 接受 `true/false/1/0/yes/no`；它是全文的全局标记（见第 3 条）。
3. **标题栈**：ATX 标题 `^(#{1,6})\s+(.+?)\s*#*\s*$`，**代码围栏内不识别**。
   遇到第 L 级标题：清空栈中 L 及更深的槽位，写入本节标题。
   - `section_path` = 栈中非空项用 `" > "` 连接；
   - `questions` = 本节标题；
   - `category` = 栈中**本节标题之前**的所有非空项用 `" > "` 连接
     （完整的上层标题路径）；若没有父标题，用 front matter `title`，
     再退回文件名去扩展名；
   - `is_key_clause` = front matter 的全局值 **或** 栈中任一级标题含
     `【关键条款】`（标记只影响本节及其子节，不污染兄弟节）；
   - 第一个标题之前的内容：`questions` / `category` 都用文档标题（或文件名），
     `section_path=None`。
4. **正文分块**：按空行切块；围栏代码块内部不做空行切分，整块原子化。
   - **表格**：首行是表头、次行是 `|---|` 分隔行的块，按行切；每个块都重复
     `表头 + 分隔行`；**不切开任何一行**；单行超长就让它单独超限，不切行。
   - **段落**：把块按句子边界切：`。！？!?` 与换行后切（保留标点），
     再按 `max_chars - overlap_chars` 累积；分号不当作句末，避免把一句话
     切成两半。
   - **单句超长**：没有句末标点时按 `max_chars` 硬切——这是最后手段，
     并在日志里 warning；正常中文段落不应触发。
   - **代码块**：原子块；超过 `max_chars` 也不切（切代码比超长更糟）。
   - **块内顺序**：段落缓冲遇到表格/代码块先 flush，保证正文顺序不变。
5. **块间重叠**：同一节内相邻的**文本块**，后一块开头带上同一节**最近的前一个
   文本块**的末尾完整句子，总长不超过 `chunk_overlap_chars`：
   - 把上一块按句末标点切成句子，从尾部取完整句子，直到再加一句就超过
     `chunk_overlap_chars`；
   - 取不到任何完整句子（或最后一句本身超限）就**放弃重叠**，不截半句；
   - 表格块、代码块、跨节之间**不重叠**。
   - 存储的 `answer` **包含**重叠句；这是刻意重复，为了检索时上下文不断裂。
6. **空块**：`answer.strip()` 为空就丢弃（标题下面直接跟子标题的父节不产生块）。
7. **列宽**：`category` 超过 255 字符、`section_path` 超过 512 字符时截断并
   warning；`questions` 是 TEXT，不截。

**文档元数据**：`content_type` 取 front matter `type`，缺省 `policy`；
`is_key_clause` 的全局缺省是 `False`，再按第 3 条的 `【关键条款】` 标题标记叠加。
`section_path` 直接存标题栈路径，供溯源。

### 7.3 FAQ 与 staging 源

- FAQ：`SELECT * FROM faq ORDER BY id`。每行一个块，
  `category=faq.category`、`questions=faq.question`、`answer=faq.answer`、
  `section_path=None`、`content_type="faq"`、`is_key_clause=False`。
- staging：`status='kept'` 的行，`category="历史对话"`、
  `questions=row.question`、`answer=row.answer`、`section_path=None`、
  `content_type="qa"`、`is_key_clause=False`。
- 这两类**不设 prev/next 指针**（它们不是连续文档）。

### 7.4 写 MySQL：pending 与幂等

- 每个文档的块一次性插入；插入后 flush 拿到 id，再按插入顺序设置
  `prev_chunk_id` / `next_chunk_id`，最后 commit。
- 去重键 = `(category, questions, answer)` 的精确元组（进程内 set）。
  构建开始时一次性读出现有键；FAQ / staging 的重复项跳过。
- FAQ / staging 的每个源行生成一个块，批量插入，无指针。
- **不更新已有行**：同键已存在就跳过。这保证重跑不产生重复；
  内容修订会产生新块，旧块留给人工清理（本章不做版本化）。

### 7.5 写 Milvus：可恢复的双写

```
pending 行（MySQL）
   → embed(vector_text)
   → Milvus upsert([{id, vector}])
   → MySQL: vector_id = str(id), status = done
```

- `pending` 查询按 id 升序、每批 `EMBED_BATCH_SIZE` 条；
  `vectorize_pending` 接受 `batch_size` 参数（默认取配置），供 §7.6 造
  1 条/批的中断场景；
- 嵌入返回后**再** upsert；upsert 用主键，重跑天然幂等；
- 只有 Milvus 成功后，才把这一批标 `done`；
- 进程在任意一步被杀：
  - MySQL 已插、Milvus 没写 → 仍是 `pending`，重跑补；
  - Milvus 已写、MySQL 没标 → 仍是 `pending`，重跑重新 upsert 再标，幂等；
- **不按 `vector_id` 判重**，只按 `status='pending'` 取待办；
- `--vectorize-only` 只跑这一步，不读文档/FAQ/staging。

**没有自愈的缺口**：`status='done'` 但 Milvus 里实际没有的行不会被补。
本章接受这一点，因为唯一的写路径是 upsert + 成功后才标 done；要修只能 `--reset`
重建。写进 README 的故障处理一节。

### 7.6 中断验收怎么造

真跑构建很难卡在「一半」这个精确时刻，所以验收用**确定性模拟**：

- 用真实的 MySQL + Milvus + **确定性的假嵌入**（1024 维，不依赖 Ollama），
  插入 3 条 pending；
- `vectorize_pending(batch_size=1)`，包装真实 `VectorStore`，在第 2 次
  `upsert` 时抛 `RuntimeError`；
- 第一次跑完：1 条 `done`、2 条 `pending`；
- 去掉故障重跑：3 条全 `done`，Milvus 里能搜到 3 条；
- 清理这 3 条（MySQL + Milvus），不碰真实知识库。

## 8. 历史对话挖掘

### 8.1 入口

```bash
uv run python -m scripts.mine_qa
uv run python -m scripts.mine_qa --limit 50 --batch-size 5
uv run python -m scripts.mine_qa --dry-run   # 只列将处理的会话，不打 LLM
```

系统计划任务（用户自己建，代码不自动装）：

```powershell
# Windows：每天 03:00
schtasks /Create /SC DAILY /ST 03:00 /TN "mew-mine-qa" ^
  /TR "cd /d D:\Agent\Mew help && uv run python -m scripts.mine_qa"
```

```cron
# Linux：每天 03:00
0 3 * * * cd /path/to/Mew\ help && uv run python -m scripts.mine_qa >> logs/mine_qa.log 2>&1
```

### 8.2 选会话

- `conversations` 按 `id DESC` 取最近 `QA_MINING_CONVERSATION_LIMIT` 条；
- **跳过已经在 staging 里出现过的来源**：`source_ref = "conversation:<id>"`，
  查 `SELECT DISTINCT source_ref FROM qa_extraction_staging` 做差集。
  这避免计划任务每天把同一批对话重抽一遍；某会话抽不出 QA 时不会写行，
  下次会重抽（可接受）。
- 每个会话只取 `user` / `assistant` 的非空消息，按 id 升序；
  `tool` 消息不进 prompt（工具结果不是客服话术）。
- 每个会话的文本截到 `QA_TRANSCRIPT_MAX_CHARS`（默认 4000），
  格式：

```
[会话 12]
用户：...
客服：...
```

- 不足 2 条（没有问或没有答）的会话跳过。

### 8.3 分批抽取

- 每 `QA_MINING_BATCH_SIZE` 个会话一组（默认 8），一次 LLM 调用；
- `ChatPromptTemplate` + `with_structured_output(QaExtraction, method="function_calling")`
  （沿用 ch01 提取链路的做法；DeepSeek 的 thinking 已在 `.env` 里关掉）；
- `batch_no = "qa_" + YYYYmmdd_HHMMSS`（一次 CLI 一个批次号）；
- 每批抽出的所有 QA **先原样写 staging，`status='extracted'`**，一批一个事务；
- 单批 LLM 失败：打印错误、继续下一批；CLI 最后退出码 1；
  已成功的批次留库，下次重跑会因 `source_ref` 命中而跳过这些会话。
- `--dry-run`：只打印会话数与前几条文本，不调 LLM、不写库。

### 8.4 抽取 Schema 与 Prompt

`app/rag/schemas.py`：

```python
class QaPair(BaseModel):
    question: str = Field(description="用户问题，改写成不依赖上下文的完整问法")
    answer: str = Field(description="客服回答，保留原意，去掉个人化细节")
    source_conversation_id: int | None = Field(
        default=None, description="来自 [会话 N] 的 N；无法归属填 null"
    )

class QaExtraction(BaseModel):
    pairs: list[QaPair] = Field(default_factory=list)
```

`app/prompts/qa_mining.py` 的 system prompt 要点（**它是 Prompt，不是可单测代码**）：

1. 只抽「通用、对其他客户也成立」的问答；
2. 答案必须在会话原文里有依据，不许补充会话没有的信息；
3. 跳过寒暄、订单/物流/退款单号等个人化信息、工具报错、客服的「稍等 / 我查一下」
   这类过程话；
4. 问题改写成独立完整问法，不要「这个」「那我的呢」；
5. 每对给 `source_conversation_id`，必须来自本批 `[会话 N]`；
6. 没有可抽的就返回空 `pairs`，不要硬凑。

**这段 Prompt 的验证方式不是单测**：用一批真实会话跑 `scripts.mine_qa --dry-run`
（看输入）和真跑（看 staging 的行），人工抽查 10 条。写进 dev-notes。

### 8.5 两阶段去重

CLI 跑完所有批次后，对**所有 `status='extracted'` 的行**（含以前失败遗留的）
做一次整体去重，按 id 升序：

1. **精确去重**：问题归一化后，与「已有 `knowledge_chunks.questions` +
   所有已 `kept` 的 staging 问题（含以前运行留下的）」比较；命中 → `discarded`。
   归一化 = 去掉所有空白与常见中英文标点、转小写：
   `re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】《》<>]", "", q).lower()`。
2. **语义去重**：把候选问题批量嵌入，与已有问题向量比较；
   最大余弦 ≥ `QA_DEDUP_THRESHOLD`（默认 0.95）→ `discarded`；
   否则 → `kept`，并把它的问题/向量加入本次缓存，供后面的候选比较。
3. 已有问题向量在进程内缓存；每次运行只嵌入一次现有问题（教程规模可接受）。
4. 状态更新按批 commit；中途失败时已标的状态保留，重跑只处理剩下的 `extracted`。

去重只看 `question`，不看 `answer`：同一个问题不同答案应当被保守地丢掉；
不同问法同一答案可以都留（它们是不同的召回入口）。

### 8.6 构建衔接

`kept` 的 staging 行在下一次 `scripts.build_knowledge` 时进入 `knowledge_chunks`。
**不在挖掘结束时自动构建**：让用户有机会先查 `qa_extraction_staging` 人工审核。
README 写明「审核 → build」的顺序。

## 9. 在线检索与 `query_faq`

### 9.1 `search_faq`

`app/rag/search.py`：

```python
@dataclass(frozen=True)
class KnowledgeHit:
    chunk_id: int
    score: float          # 余弦相似度，越大越相似（由适配器统一）
    category: str
    questions: str
    answer: str
    section_path: str | None
    content_type: str | None
    is_key_clause: bool

async def search_faq(
    question: str,
    *,
    limit: int | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker | None = None,
) -> list[KnowledgeHit]:
    ...
```

缺省的 `embedder` / `store` / `session_factory` 分别取 `get_embedder()` /
`get_vector_store()` / `async_session_factory`；单测传假实现。

流程：

1. `question.strip()` 为空 → 直接返回 `[]`（不调嵌入）；
2. `embed_query(question)`；
3. `store.search(vector, limit=settings.rag_top_k)`；适配器把 Milvus 的
   `distance` 统一成 `score`（COSINE 下就是相似度，越大越好）；
4. 过滤 `score < settings.rag_score_threshold`；
5. 按 id 去重（保最高分），回 MySQL 批量取；
6. MySQL 缺 id（在阈值过滤之后仍非空的命中里）：
   - 部分缺 → warning 后跳过；
   - **全部缺** → 抛 `RagInconsistentError`（索引与权威源失配是故障，不是没查到）；
7. 按分数降序返回。

`limit` 默认 `RAG_TOP_K=3`。阈值默认 `0.4`，**是初步值**，实现时用标注集标定
（见 §13.3），把最终值写进 `.env.example` 注释和 dev-notes。

### 9.2 `query_faq` 改造

`app/tools/faq.py` 只改内部，签名、异常语义、落库行为都不变：

```python
@tool
async def query_faq(question: str) -> str:
    """检索知识库，回答退换货、配送运费、售后等常见问题。

    传入用户的完整问题原文，不要只挑关键词——检索按整句语义匹配，
    换一种说法也能找到。可能返回多条相关内容；没有命中会明确告诉你。
    """
    hits = await search_faq(question)
    if not hits:
        raise ToolNotFound(f"知识库里没有找到与「{question}」相关的内容。")
    ...
```

- 返回格式仍是编号列表：`找到 N 条相关内容：\n1. 问：...\n   答：...`；
- **没有关键词兜底**：RAG 故障就走 `run_tool` 的失败路径（`ok=False`），
  不偷偷退回 `LIKE`。理由：双路径会让「语义检索坏了」永远暴露不出来。
- 工具 docstring 变了 = **Prompt 变了**，必须重跑 `eval.run_prompt_probe`。

### 9.3 System Prompt 增加一条

`app/prompts/customer_service.py` 加一条边界（不推翻现有规则）：

> 用户问退换货、配送、运费、售后政策这类常见问题时，直接调用常见问题检索工具，
> 传入用户的完整原话；不要先反问「您想问哪方面」，也不要只提取关键词。

动机：ch02 dev-notes 实测「邮费是多少」会让模型反问。语义检索正是为了接住这种
短问法；如果模型先反问，工具根本没机会跑。

**这是 Prompt 变更**，验收要覆盖「邮费是多少」的真实对话。

### 9.4 相关性判定（2026-10-27 变更）

**为什么加**：标定实测「支持货到付款吗」top-1 = 0.6798（命中「配送范围」），
高于正例最低 0.6646；dense-only 对「知识库里没有的主题」没有缺席概念，
总会返回最近的段落。单一绝对阈值无法分开，改文档措辞的裕度只有约 0.02，
用户明确否掉。

**怎么加**：`app/rag/relevance.py` 的 `filter_relevant(question, hits)`：
dense 召回后，按 top-1 分数分三段处理。

| top-1 | 行为 | 是否调用 LLM |
|---|---|---|
| `>= RAG_JUDGE_ACCEPT_SCORE`（0.8） | 直接采信全部命中 | 否 |
| `< RAG_JUDGE_REJECT_SCORE`（0.5） | 直接视为没查到 | 否 |
| 中间灰色区间 | 一次批量判定所有命中，只保留「直接回答」的 | 是，一次 |

- 判定把所有命中放进**同一次**请求，逐条输出 `[n] 相关 / [n] 不相关`；
  全部不相关 → `query_faq` 抛 `ToolNotFound`（`ok=True, not_found=True`）。
- **判定失败 fail-open**：调用异常、输出无法解析、条数对不上，都退回 dense
  命中并 `logger.warning`。判定是增强，不是检索可用性的前提；不能让一次
  上游抖动把正常 FAQ 变成「查不到」。
- **这不是关键词/混合检索**：召回路径仍然只有 BGE-M3；判定只在灰色区间
  做一次语义判断，不引入词表、不做多路融合、不换向量库。
- `query_faq` 的签名、返回格式、`ToolNotFound` 语义、落库行为全部不变；
  判定在工具内部完成，模型看到的仍是编号列表。

**标定口径随之改变**：`eval.run_rag_eval --case calibrate` 仍打印原始 top-3
分数，但不再要求「单一阈值可分」；改为验证在线路径——正例经判定后至少保留
一条，负例经判定后全部被拒。

## 10. 配置

`app/config.py` 新增（全部有默认值；`.env.example` 同步）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `embed_base_url` | `http://localhost:11434/v1` | Ollama OpenAI 兼容端点（已加） |
| `embed_api_key` | `ollama` | SDK 必填，Ollama 忽略（已加） |
| `embed_model` | `bge-m3` | 已加 |
| `embed_dim` | `1024` | 已加；写进集合 schema |
| `embed_batch_size` | `16` | 构建/去重每批嵌入条数 |
| `embed_timeout_seconds` | `30` | 单次嵌入 HTTP 超时 |
| `embed_warmup` | `true` | 启动预热开关 |
| `embed_warmup_timeout_seconds` | `60` | 预热最多等多久，超时只警告 |
| `milvus_uri` | `http://192.168.172.130:19530` | 与 MySQL 同机 |
| `milvus_token` | `""` | standalone 默认无鉴权；模板保持空 |
| `milvus_collection` | `knowledge` | 集合名 |
| `milvus_consistency_level` | `Strong` | 构建后立刻可搜 |
| `rag_top_k` | `3` | 在线 Top-K |
| `rag_score_threshold` | `0.4` | dense 召回下限 |
| `rag_judge_accept_score` | `0.8` | top-1 达到此值直接采信，不调判定 |
| `rag_judge_reject_score` | `0.5` | top-1 低于此值直接判无，不调判定 |
| `knowledge_dir` | `knowledge` | 文档目录（相对仓库根） |
| `chunk_max_chars` | `500` | 块最终最大字符数 |
| `chunk_overlap_chars` | `80` | 相邻文本块重叠上限 |
| `qa_dedup_threshold` | `0.95` | 问题语义去重阈值 |
| `qa_mining_batch_size` | `8` | 每批会话数 |
| `qa_mining_conversation_limit` | `200` | 每次最多看多少条最近会话 |
| `qa_transcript_max_chars` | `4000` | 每个会话送进 prompt 的最大字符数 |

**嵌入客户端与 Milvus 客户端是进程级单例**：`get_embedder()` / `get_vector_store()`
懒加载并缓存；`app/main.py` 的 lifespan 在退出时 `close_rag_clients()`
（Milvus 客户端若支持 `close` 就先关它，再关嵌入的 HTTP 客户端）。
单测通过参数注入假实现，不碰缓存。

**启动预热**：lifespan 里若 `embed_warmup`，`asyncio.wait_for(embedder.warmup(),
timeout=embed_warmup_timeout_seconds)`；任何异常只 `logger.warning`，不影响启动。
理由：嵌入服务没起时，聊天和订单工具仍应可用；只有知识库检索该失败。

## 11. 错误处理

| 情况 | 行为 |
|---|---|
| 嵌入上游连不上 / 超时 | `EmbeddingError`；`query_faq` 走 `run_tool` 失败路径（`ok=False`，重试一次） |
| 嵌入维度不是 `EMBED_DIM` | `EmbeddingDimensionError`，**不写 Milvus**；提示查模型/改配置，不是改集合 |
| Milvus 连不上 | `MilvusUnavailableError`；工具失败；构建保留 pending，退出码 1 |
| 集合不存在 | 构建自动建；在线 `RagNotReadyError`（故障），提示先 build |
| 集合维度不一致 | `RagConfigError`，要求人工确认后 `--reset` |
| Milvus 有 id、MySQL 没有 | 部分缺：warning 跳过；全部缺：`RagInconsistentError` |
| 检索无命中 / 低于阈值 | `ToolNotFound` → `ok=True, not_found=True`，不落工具轨迹 |
| 构建时 MySQL 写失败 | 该文档事务回滚，CLI 退出码 1；已提交的其他文档保留 |
| 构建时 Milvus 写失败 | 本批不标 done，pending 保留；重跑续做 |
| 挖掘单批 LLM 失败 | 打印错误继续；CLI 退出码 1；已写 staging 保留 |
| 挖掘去重时嵌入失败 | 已标状态保留；剩余停在 `extracted`，重跑继续 |
| 嵌入返回条数 ≠ 输入条数 | `EmbeddingError`，不猜顺序、不截断 |
| `--reset` | 仅人工；先删 Milvus 集合，再清 MySQL chunks；staging 不动 |

**服务端日志**记录可操作细节（URIs、集合名、批量 id、异常消息），
但回灌给模型的仍是 `run_tool` 那句「执行出错（类型）」+「别凭常识推测」，
不把内部异常细节喂给模型。

## 12. 测试策略

### 12.1 单测（不打 Ollama / Milvus / MySQL / 真实 LLM）

沿用 ch01/ch02 口径：假依赖吐真实对象，生产代码路径不变。

| 文件 | 覆盖 |
|---|---|
| `tests/test_chunker.py` | 标题层级、围栏代码里的 `#`、front matter、CRLF/BOM、长段按句切、重叠在句界、表格每块重复表头、行不切、代码块原子、空文档、`vector_text` 精确拼接 |
| `tests/test_embedding.py` | 分批与顺序、L2 归一化、维度校验、空输入、API 异常包装、条数不匹配、warmup、close |
| `tests/test_vector_store.py` | 建集合 schema（dim/metric/Strong）、维度不一致报错、upsert 数据形状、search 的 score 语义与排序、集合不存在报错 |
| `tests/test_repositories_knowledge.py` | SQLite：插入 pending、按键查重、指针、pending 顺序、mark done、按 id 取、删除、清空、staging 插入/状态/来源去重 |
| `tests/test_rag_build.py` | 文档→pending→done、重跑幂等、故障后 pending 保留并续做、`--vectorize-only`、`--dry-run` 不写库、reset 顺序 |
| `tests/test_rag_search.py` | Top-K、阈值过滤、缺 id 的跳过与全缺报错、空问题、嵌入/Milvus 故障传播 |
| `tests/test_rag_relevance.py` | 高分区不调判定、低分区直接拒、灰色区间批量判定、全部不相关、解析失败/调用失败 fail-open、空命中不调模型 |
| `tests/test_rag_mining.py` | 会话筛选与跳过已挖、分批、`extracted` 写入、精确/语义去重、`kept`/`discarded`、非法 source id、单批失败继续 |
| `tests/test_tools_db.py::TestQueryFaq` | **重写**：注入假 `search_faq`，断言命中格式、空结果抛 `ToolNotFound`、问题原样透传、签名仍只有 `question` |
| `tests/test_config.py` | 新配置默认值 |
| `tests/test_prompts.py` | `query_faq` docstring 含「完整问题/语义」，不含「关键词」 |

`tests/conftest.py` 的 `client` / `store` fixtures 不动；新增的假实现放在各测试文件内
或 `tests/fakes.py`，不污染生产路径。

### 12.2 原有测试的兼容性

- `tests/test_tools_db.py::TestQueryFaq` 原来断言关键词命中/漏召回，**必须重写**；
  `TestCreateTicket` 与注册表测试不动。
- `tests/test_repositories_faq.py` 保留（仓库函数还在），它不再代表 `query_faq` 行为。
- `eval/run_tool_eval.py` 的案例 ②「退货政策是什么」、③「支持货到付款吗」
  是 ch02 的验收，**ch03 完成后要重跑**；知识文档必须包含 7 天退货政策，
  且**不得出现「货到付款」**，否则案例 ③ 的「查不到」会被我们自己写没。
- `eval/run_prompt_probe.py` 必须重跑（工具 docstring 与 system prompt 都改了）。

## 13. 验收

### 13.1 验收 1：换个说法也能召回并答对

**直接检索**（不花钱打聊天模型）：

```python
hits = await search_faq("邮费是多少")
# 期望：top-1 的 answer 同时包含「99」与「10」，且提到「运费」或「配送费」
```

知识文档 `knowledge/配送与运费.md` **刻意不写「邮费」二字**，用「运费 / 配送费」；
「邮费」只出现在用户问题里。这样验收的是语义，不是字面重合。

**端到端对话**（真上游 + 真库 + 真 Milvus + 真 Ollama）：

```bash
uv run python -m eval.run_rag_eval --case e2e
```

- 发 `POST /api/chat`，消息「邮费是多少」；
- 期望事件：`tool_start(query_faq)` → `tool_end(ok=true, not_found=false)` → token → done；
- 期望回答包含 99 元免运费 / 不满 99 收 10 元（或等价表述）；
- 如果模型先反问，**验收失败**，按 §9.3 调 Prompt / 工具描述后重跑；
  仍不通过就停下来问用户，不自作主张改方案。

### 13.2 验收 2：中断构建后续做

`eval/run_rag_eval.py --case resume`：按 §7.6 的确定性模拟，
断言第一次 1 done / 2 pending，重跑后 3 done 且 Milvus 可搜到，最后清理。
输出每一步的行数与状态，失败时打印差集。

另外给出手工演练（不是自动断言）：

```bash
uv run python -m scripts.build_knowledge
# 在向量化中途 Ctrl+C；再跑一次
uv run python -m scripts.build_knowledge
# 第二次应只处理 pending 行，最终 pending = 0
```

### 13.3 阈值标定（验收的前置）

`eval/run_rag_eval.py --case calibrate` 打印一组标注问题的 top-3 分数：

- **正例**：邮费是多少 / 退货政策是什么 / 支持七天无理由吗 / 退款多久到账；
- **负例**：今天天气怎么样 / 支持货到付款吗 / 你们老板是谁。

打印分数之后，对每条问题走**在线路径**（`filter_relevant`）：

- 正例：判定后至少保留一条命中；
- 负例：判定后一条都不保留（`query_faq` 会返回 `not_found`）。

把每条的原始 top-1、判定结果、灰色区间阈值写进 `dev-notes/ch03.md` 与
`.env.example` 注释。2026-10-27 的实测结论：原始 top-1 不可分
（正例最低 0.6646 < 负例最高 0.6798），因此引入了 §9.4 的灰色区间判定；
`RAG_SCORE_THRESHOLD` 仍是 dense 召回下限，不再承担正负例分离的职责。

### 13.4 回归

```bash
uv run pytest -q                       # 全绿，数量 ≥ 142 + 新增
uv run python -m eval.run_tool_eval    # ch02 三条，真上游 + 真库
uv run python -m eval.run_prompt_probe # Prompt 边界
uv run python -m eval.run_rag_eval     # ch03 三条（calibrate / e2e / resume）
```

不带 `--case` 时依次跑 calibrate / e2e / resume；任一失败退出码 1。

## 14. 风险与待实测项

| # | 风险 / 待验 | 处置 |
|---|---|---|
| 1 | Milvus 与 MySQL 当前未起 | 单测先走假实现；真实验收等用户拉起容器；README 写清 compose 步骤 |
| 2 | 冷启动 4–6s > `TOOL_TIMEOUT_SECONDS=5` | 启动预热 + `OLLAMA_KEEP_ALIVE=-1`；不调大全局超时 |
| 3 | 单一阈值分不开正/负例 | 已实测发生；按 §9.4 加灰色区间 LLM 判定，不加关键词兜底 |
| 4 | 模型对「邮费是多少」先反问 | §9.3 Prompt 规则 + 工具描述；e2e 验证；仍失败则停下问用户 |
| 5 | `AsyncMilvusClient.create_collection` 的 index_params / consistency 参数与文档版本有差异 | 先用 Context7 查当前版本文档；冒烟脚本实测；必要时退回同步 `MilvusClient` + `asyncio.to_thread`，`VectorStore` 接口不变——这是实现细节，不是换库 |
| 6 | Milvus COSINE 的 `distance` 方向 | 冒烟脚本用两个已知向量验方向；适配器统一成「越大越相似」 |
| 7 | SQLite 自引用外键与 `create_all` | 单测验证建表；指针由仓储显式设置；SQLite 不强制外键也不影响测试断言 |
| 8 | DeepSeek 结构化输出对 `QaExtraction` 的兼容 | 沿用 ch01 的 `function_calling` 方式；挖掘先 `--dry-run`，再小批量真跑 |
| 9 | 挖掘质量（误抽个人信息、编答案） | Prompt 明令禁止；staging 人工抽查；`kept` 不自动 build |
| 10 | `--reset` 误删 | 仅人工 flag；不放进任何自动脚本；执行前打印目标 |
| 11 | `faq` 表与文档重复 | 精确去重键兜底；重复的 FAQ 跳过 |
| 12 | Milvus 集合名冲突 / 旧 schema | `ensure_collection` 校验维度并报错，要求人工 `--reset` |

## 15. 交付物

| 类别 | 文件 |
|---|---|
| DDL | `sql/03_schema.sql` |
| ORM | `app/models.py`（加两个模型） |
| 仓储 | `app/repositories/knowledge.py`、`transcripts.py`；`faq.py` 加 `list_all` |
| RAG | `app/rag/{embedding,vector_store,chunker,schemas,build,mining,search,lifecycle}.py` |
| Prompt | `app/prompts/qa_mining.py`；`customer_service.py` 加一条 |
| 工具 | `app/tools/faq.py`（内部替换，签名不变） |
| 应用 | `app/config.py`、`app/main.py`（预热 + 关闭）、`.env.example` |
| CLI | `scripts/smoke_embedding.py`（已交付）、`smoke_milvus.py`、`build_knowledge.py`、`mine_qa.py` |
| 文档 | `knowledge/*.md`（退货政策 / 配送与运费 / 商品FAQ / 售后手册） |
| 部署 | `deploy/milvus-standalone.yml`（参考，不自动执行） |
| 评估 | `eval/run_rag_eval.py` |
| 测试 | `tests/test_chunker.py`、`test_embedding.py`、`test_vector_store.py`、`test_repositories_knowledge.py`、`test_rag_build.py`、`test_rag_search.py`、`test_rag_mining.py`；改 `test_tools_db.py`、`test_config.py`、`test_prompts.py` |
| 留痕 | `dev-notes/ch03.md` 逐阶段追加；`README.md` / `CLAUDE.md` 收尾同步 |

**演示命令**：

```bash
# 0. 前置：Ollama 拉模型并常驻；Milvus 容器起在 .130
ollama pull bge-m3
# Ollama 服务端设 OLLAMA_KEEP_ALIVE=-1

# 1. 建表
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/03_schema.sql

# 2. 冒烟
uv run python -m scripts.smoke_embedding
uv run python -m scripts.smoke_milvus

# 3. 构建知识库
uv run python -m scripts.build_knowledge --dry-run
uv run python -m scripts.build_knowledge

# 4. 验收
uv run python -m eval.run_rag_eval --case calibrate
uv run python -m eval.run_rag_eval --case e2e
uv run python -m eval.run_rag_eval --case resume

# 5. 回归
uv run pytest -q
uv run python -m eval.run_tool_eval

# 6. 起服务，聊天页问「邮费是多少」
uv run uvicorn app.main:app --reload
```

**分支**：全部开发在 `ch03-rag`，不改 `main`；整分支评审通过后再问用户是否合并。
