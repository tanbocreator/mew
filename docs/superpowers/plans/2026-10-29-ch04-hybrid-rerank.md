# ch04 混合检索、重排与评估 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把知识库检索从 dense-only 升级为「BM25 + dense 混合检索 → RRF → bge-reranker 精排 → 首尾排序 → `[n]` 引用」，并配一套四策略对比、带 ground truth 的 40 题评估体系与低置信度/编造台账。

**Architecture:** 离线侧把 Milvus 集合扩成 v2（`dense` + BB25 `sparse` + 中文 analyzer 的 `text`），构建时同一份 `vector_text` 同时喂嵌入与 BM25。在线侧 `query_faq` 先做 QueryPlan 改写，再走 `retrieve()` 的四策略之一（生产固定 `hybrid_rerank`），回 MySQL 回填正文后重排、自评、首尾排序，最后把引用编号写进 `TurnArtifacts` 由路由推给前端。评估脚本对同一 plan 跑四种策略，生成段只跑 hybrid / hybrid_rerank，报告落 `eval/reports/`。

**Tech Stack:** Python 3.12 / FastAPI / LangChain / SQLAlchemy 2.x async / MySQL / Milvus 2.5+（pymilvus 3.0.2，原生 BM25 + `hybrid_search` RRF）/ Ollama BGE-M3 / sentence-transformers `bge-reranker-v2-m3`（本地 CUDA）。

**Spec:** `docs/superpowers/specs/2026-10-29-ch04-hybrid-rerank-design.md`（冲突时以 spec 为准；本计划只决定「怎么落地」，不重新论证设计）。

## Global Constraints

- 技术栈定死：Python 3.12 + FastAPI + LangChain + SQLAlchemy 2.x 异步 / MySQL，单进程直连上游；**不用 LiteLLM、不用 LangGraph、不用 `create_agent`**。
- Milvus 2.5+ 原生 BM25；dense/BM25 各 Top-50；`hybrid_search` + `RRFRanker(k=RAG_RRF_K)`；**一致性级别 `Strong` 必须在 create_collection 与每一次 search/bm25/hybrid 上显式传**。
- 重排固定 `bge-reranker-v2-m3`，本地进程内 CUDA，模型目录 `D:\MewHelp-Reranker\models\bge-reranker-v2-m3`；`RERANK_MODEL_PATH` 是配置项，不硬编码。
- `.env` 不进 git；**DB 口令只写本地 `.env`，`.env.example` 保持空**；改任何配置项必须同步 `.env.example`。
- `sql/` 每个脚本开头 `SET NAMES utf8mb4;`；表结构是教程版本，不追求生产级 DDL。
- 依赖单向：`routers/` 不被下层 import；`main.py` 只做装配；**`rag/` 不 import `tools/`**。
- 单测**永不打**真实上游 / MySQL / Milvus / Ollama / reranker；pytest-asyncio 是 STRICT 模式。
- 所有脚本用 `uv run python -m <module>` 运行；带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`。
- **不要直接改 `main`**；当前工作分支 `ch04-hybrid-rerank`。
- `build_knowledge --reset` 是破坏性操作，**只能人工执行**；agent 在执行到这一步时停下来请用户跑。
- 发现选型矛盾或走不通时停下来问，不自行换方案；换库必须用户明示。

## Review Focus

1. **模型输出越界引用 `[0]` / `[99]`**：聊天页点它不能崩、不能弹空白面板；前端只对 `1 <= n <= citations.length` 的编号渲染可点按钮。测试加在 Task 19 的 DOM 桩。
2. **重排器返回的分数数量与 passages 不一致**：不能 `zip` 截断静默丢证据；按单次推理异常处理，fail-open 退回 hybrid 顺序并 warning。测试加在 Task 8。
3. **空问题 / 纯空白问题**：不得调用改写、嵌入、Milvus、DB、入池，直接 `ToolNotFound`。测试加在 Task 13。
4. **`category` 含引号、反斜杠、控制字符**：过滤表达式不能被注入；控制字符视为 `None` 并 warning。测试加在 Task 8。
5. **`citations` 事件推送后客户端断连**：已发出的工具轨迹与部分回答仍要落库，不能只留在页面上。测试加在 Task 14。

---

### Task 1: 两张新表、ORM 与仓储

**Files:**
- Create: `sql/04_schema.sql`
- Modify: `app/models.py`（在 `QaExtractionStaging` 之后追加）
- Create: `app/repositories/low_confidence.py`
- Create: `app/repositories/faith_cases.py`
- Test: `tests/test_repositories_low_confidence.py`
- Test: `tests/test_repositories_faith_cases.py`

**Interfaces:**
- Consumes: `app.db.Base`、`app.models.BIGINT_ID`、现有 `Conversation`。
- Produces:
  - `LowConfidenceQuestion` / `FaithCase` ORM 模型（字段与索引名严格照 spec §6.2）。
  - `insert_low_confidence(session, *, conversation_id: int | None, raw_question: str, source: str, reason: str | None) -> int`
  - `count_low_confidence(session) -> int`
  - `upsert_faith_case(session, *, eval_id: str, bucket: str, query: str, strategy: str, answer: str, reason: str, citations: list[dict] | None, judge_model: str | None) -> None`
  - `list_faith_cases(session, *, eval_ids: Sequence[str] | None = None) -> list[FaithCase]`
  - `count_faith_cases(session) -> int`

- [ ] **Step 1: 写 `sql/04_schema.sql`**

文件第一行 `SET NAMES utf8mb4;`，其后原样粘贴 spec §6.1 的 DDL（两张表，列不增不减）。不要写 `CREATE DATABASE` / `USE`。

- [ ] **Step 2: 写失败测试（低置信度池）**

`tests/test_repositories_low_confidence.py`：

```python
@pytest.mark.asyncio
async def test_insert_with_conversation(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        cid = await create_conversation(s, user_id="u-lcq")
        row_id = await insert_low_confidence(
            s, conversation_id=cid, raw_question="支持货到付款吗",
            source="retrieval_low_conf", reason="hybrid_rerank 无命中",
        )
        assert row_id > 0
        assert await count_low_confidence(s) == 1

@pytest.mark.asyncio
async def test_insert_without_conversation(sqlite_session_factory):
    ... conversation_id=None 也能写 ...

@pytest.mark.asyncio
async def test_invalid_source_raises_before_writing(sqlite_session_factory):
    with pytest.raises(ValueError):
        await insert_low_confidence(s, conversation_id=None, raw_question="x",
                                    source="user_feedback", reason=None)
    assert await count_low_confidence(s) == 0
```

- [ ] **Step 3: 运行测试确认失败**

Run: `uv run pytest tests/test_repositories_low_confidence.py -q`
Expected: FAIL，`ImportError: cannot import name 'insert_low_confidence'`。

- [ ] **Step 4: 实现 ORM 与 `low_confidence.py`**

按 spec §6.2 原样写两个模型；`status` / `source` 的合法值在仓储写任何一行**之前**校验，非法值抛 `ValueError`。`insert_low_confidence` 一个短事务，自己 `commit`，返回自增 id。

- [ ] **Step 5: 写失败测试（编造台账）**

`tests/test_repositories_faith_cases.py`：

```python
@pytest.mark.asyncio
async def test_first_insert_defaults(sqlite_session_factory):
    # upsert 后 seen_count == 1, status == "未解决", first_seen_at/last_seen_at 非空

@pytest.mark.asyncio
async def test_repeat_upsert_increments_and_updates(sqlite_session_factory):
    # 同 eval_id 第二次：seen_count == 2，answer/reason 被更新，last_seen_at 非空

@pytest.mark.asyncio
async def test_reemergence_resets_status_but_keeps_resolved_at(sqlite_session_factory):
    # 第一次后手工把 status 改「已解决」、resolution 写说明、resolved_at 写时间；
    # 再 upsert：status 回「未解决」，resolution 变 None，resolved_at 仍在

@pytest.mark.asyncio
async def test_list_by_eval_ids(sqlite_session_factory):
    # 写 A01/A02，按 ["A01"] 读回只有一条
```

- [ ] **Step 6: 实现 `faith_cases.py`**

`upsert_faith_case` 的语义逐条照 spec §6.2：不存在则插入；存在则更新字段、`seen_count += 1`、`last_seen_at = func.now()`；原状态非「未解决」时退回「未解决」、`resolution = None`、**保留 `resolved_at`**。评估进程单线程，不做并发控制。

- [ ] **Step 7: 运行两组测试确认通过**

Run: `uv run pytest tests/test_repositories_low_confidence.py tests/test_repositories_faith_cases.py -q`
Expected: 全部 PASS。

- [ ] **Step 8: 全量回归并提交**

Run: `uv run pytest -q`
Expected: 全部 PASS（新增测试之外无回归）。

```bash
git add sql/04_schema.sql app/models.py app/repositories/low_confidence.py app/repositories/faith_cases.py tests/test_repositories_low_confidence.py tests/test_repositories_faith_cases.py
git commit -m "feat(ch04): 低置信度池与编造台账两张表"
```

---

### Task 2: `smoke_hybrid` 能力闸（裸 pymilvus，先于业务代码）

**Files:**
- Create: `scripts/smoke_hybrid.py`

**Interfaces:**
- Consumes: `app.config.settings`（`milvus_uri` / `milvus_token` / `embed_dim`）、`pymilvus`。
- Produces: 无业务接口；这是一道**停机闸**——BM25 / 中文 analyzer / hybrid_search 任一不成立，整章方案停下来问用户。

- [ ] **Step 1: 写脚本**

`scripts/smoke_hybrid.py` 用裸 `AsyncMilvusClient`，不依赖尚未改造的适配器：

- 建临时集合 `knowledge_smoke_<uuid8>`：`create_schema(auto_id=False)`，字段 `id INT64 PK`、`dense FLOAT_VECTOR(dim=settings.embed_dim)`、`text VARCHAR(65535) enable_analyzer=True analyzer_params={"type": "chinese"}`、`category VARCHAR(1024)`、`content_type VARCHAR(128)`、`sparse SPARSE_FLOAT_VECTOR`；`Function(name="text_bm25", input_field_names=["text"], output_field_names=["sparse"], function_type=FunctionType.BM25)`。
- `IndexParams` **必须** `from pymilvus.milvus_client import IndexParams`（pymilvus 3.0.2 顶层没有这个类）；`add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")`、`add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")`。
- `create_collection(collection_name=..., schema=schema, index_params=index_params, consistency_level="Strong")`。
- upsert 3 条：`F30 智能手机 5000mAh 电池 67W 快充`、`K20 加湿器 水箱容量 4L`、`订单实付满 99 元免运费`；dense 用三个正交单位向量（`[1,0,...]` / `[0,1,0,...]` / `[0,0,1,...]`）。
- 断言并打印：① dense 对 `[1,0,...]` top-1 是 F30 行；② BM25 对 `"F30 电池"` top-3 含 F30 行；③ `hybrid_search` 用两个 `AnnSearchRequest`（`expr=None`）+ `RRFRanker(k=60)` 返回非空且含 F30 行。
- 每一次检索显式 `consistency_level="Strong"`、`output_fields=["text"]`。
- `finally` 里 `drop_collection`，再 `close`；异常打印 `traceback` 与 Milvus URI，退出码 1。脚本头 `sys.stdout.reconfigure(encoding="utf-8")`。

- [ ] **Step 2: 真实运行（打真 Milvus）**

Run: `uv run python -m scripts.smoke_hybrid`
Expected: 三组断言全 ok，退出码 0。

如果 BM25 或中文分词不成立（例如 `F30 电池` 搜不到、`sparse` 字段报错、`hybrid_search` 参数不兼容）：**立即停止整章执行，把完整报错和已尝试的参数贴给用户，等用户决定**。不自行换检索方案。

- [ ] **Step 3: 提交**

```bash
git add scripts/smoke_hybrid.py
git commit -m "test(ch04): 裸 pymilvus 混合检索能力闸"
```

---

### Task 3: Milvus 集合 v2、`VectorDocument` 与构建改造

**Files:**
- Modify: `app/rag/vector_store.py`（整体改写）
- Modify: `app/rag/build.py:241-279`（`vectorize_pending`）
- Modify: `scripts/smoke_milvus.py`
- Rewrite: `tests/test_vector_store.py`
- Modify: `tests/test_rag_build.py`

**Interfaces:**
- Consumes: 已实测的 pymilvus 3.0.2 形状（Task 2 已跑通）。
- Produces:
  - `@dataclass(frozen=True) VectorDocument(id: int, vector: Sequence[float], text: str, category: str, content_type: str | None = None)`
  - `VectorStore` Protocol：`ensure_collection()`、`upsert(items: Sequence[VectorDocument])`、`search(vector, *, limit, expr=None)`、`bm25_search(query_text, *, limit, expr=None)`、`hybrid_search(vector, query_text, *, limit, rrf_k, expr=None)`、`delete(ids)`、`drop()`、`close()`。
  - `vectorize_pending` 改为逐批构造 `VectorDocument` 后 upsert。

- [ ] **Step 1: 重写 `tests/test_vector_store.py`（先失败）**

`FakeMilvus` 需支持：`has_collection`、`create_schema`、`create_collection`、`describe_collection`、`upsert`、`search`、`hybrid_search`、`delete`、`drop_collection`、`close`。测试至少覆盖：

```python
async def test_ensure_collection_creates_schema_v2():
    # create_collection 的 kwargs：collection_name / schema / index_params / consistency_level="Strong"
    # 不传 dimension / vector_field_name 的旧 fast path 参数

async def test_schema_has_six_fields_and_bm25_function():
    # schema.fields 名字集合 == {id,dense,text,category,content_type,sparse}
    # dense.params["dim"] == 4
    # schema.functions[0]["name"] == "text_bm25" 且 input/output 正确
    # schema.functions 是 dict 列表（pymilvus 3.0.2 实测）

async def test_index_params_dense_and_sparse():
    # IndexParams 内存形式是 list[dict]；两条分别有 index_type/metric_type

async def test_existing_collection_missing_field_raises_config_error():
    # 缺 text/sparse → RagConfigError，消息含 "--reset"

async def test_existing_collection_wrong_dim_raises_config_error():
    # dense.params["dim"] 不符 → RagConfigError

async def test_upsert_shape_includes_text_and_metadata():
    # {"id", "dense", "text", "category", "content_type"}，绝不传 "sparse"

async def test_upsert_rejects_text_over_65535_utf8_bytes():
    # 中文 21846 字（3 字节/字）越界 → ValueError，消息含 chunk id

async def test_dense_search_uses_filter_and_strong():
    # anns_field="dense", search_params={"metric_type":"COSINE"},
    # filter=expr, consistency_level="Strong"，结果按 score 降序

async def test_bm25_search_uses_sparse_and_query_text():
    # data=[query_text], anns_field="sparse",
    # search_params={"metric_type":"BM25"}, filter=expr, Strong

async def test_hybrid_search_builds_two_requests_and_rrf():
    # 两个 AnnSearchRequest：dense/COSINE 与 sparse/BM25，expr 相同；
    # ranker.dict() == {"strategy": "rrf", "params": {"k": 7}}
    # hybrid_search 的 limit/consistency_level/filter 都正确

async def test_search_missing_collection_raises_not_ready()
async def test_milvus_call_failure_wraps_unavailable()
async def test_delete_and_drop()
async def test_close_handles_async_close()
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_vector_store.py -q`
Expected: FAIL（`VectorDocument` 不存在 / 旧实现没有 bm25/hybrid）。

- [ ] **Step 3: 实现 `vector_store.py`**

要点：

- `ensure_collection`：不存在 → 建 schema v2；存在 → `_check_schema`（六个字段齐全、`dense.params["dim"] == self._dim`）。缺字段或维度不符抛 `RagConfigError`，消息直接给 `uv run python -m scripts.build_knowledge --reset`。
- `upsert`：空列表 no-op；每条先做 UTF-8 字节长度检查（>65535 抛 `ValueError`，消息带 `id`）；数据只带 `id/dense/text/category/content_type`。
- `search`：`filter=expr or ""`、`anns_field="dense"`、`search_params={"metric_type":"COSINE"}`、`consistency_level`。
- `bm25_search`：`data=[query_text]`、`anns_field="sparse"`、`search_params={"metric_type":"BM25"}`。
- `hybrid_search`：两个 `AnnSearchRequest` 各用 `limit`（生产调用方传 `RAG_FUSION_TOP_K`），`RRFRanker(k=rrf_k)`；`hybrid_search(..., limit=limit, output_fields=["id"], consistency_level=...)`。结果行统一读 `row["id"]` / `row["distance"]`，转 `VectorHit` 并按 score 降序。
- 所有调用仍走 `_call` 统一翻译异常。

- [ ] **Step 4: 运行 `test_vector_store.py` 至全绿**

Run: `uv run pytest tests/test_vector_store.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 改 `build.py` 并更新 `test_rag_build.py`**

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

`FakeStore.upsert` 改为接收 `VectorDocument`；断言 `text == vector_text(category, questions, answer)`、`category` / `content_type` 透传、空列表 no-op；新增一条「超长 text 让 upsert 抛 ValueError，构建失败」。

- [ ] **Step 6: 更新 `scripts/smoke_milvus.py`**

upsert 改为 `VectorDocument(id=1, vector=[...], text="测试文本", category="测试", content_type="qa")`。其余（建临时集合、检索、删除）不变。

- [ ] **Step 7: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS。

- [ ] **Step 8: 提交**

```bash
git add app/rag/vector_store.py app/rag/build.py scripts/smoke_milvus.py tests/test_vector_store.py tests/test_rag_build.py
git commit -m "feat(ch04): Milvus 集合 v2 与混合检索适配器"
```

---

### Task 4: 配置换血、退役 `relevance.py` 与旧标定

**Files:**
- Modify: `app/config.py:63-77`
- Modify: `.env.example`
- Delete: `app/rag/relevance.py`
- Delete: `tests/test_rag_relevance.py`
- Modify: `app/tools/faq.py`（只删 `filter_relevant` 调用）
- Modify: `eval/run_rag_eval.py`（退役 `calibrate`）
- Modify: `tests/test_config.py`
- Modify: `tests/test_tools_db.py`（删灰色区间那条）

**Interfaces:**
- Produces: 新配置字段（默认值照 spec §14）；`rag_top_k` / `rag_score_threshold` 保留为 legacy。
- Removes: `rag_judge_accept_score` / `rag_judge_reject_score` / `rag_judge_timeout_seconds`、`filter_relevant`、`eval.run_rag_eval --case calibrate`。

- [ ] **Step 1: 改 `app/config.py`**

在「在线检索」段保留 `rag_top_k` / `rag_score_threshold` 并注释「legacy：只给 `search_faq` 兼容包装」；删除三个 judge 字段；新增：`rag_dense_top_k=50`、`rag_sparse_top_k=50`、`rag_fusion_top_k=50`、`rag_rerank_top_n=10`、`rag_rrf_k=60`、`rag_rerank_min_score=0.3`、`rag_rewrite_timeout_seconds=3`、`rag_self_check_timeout_seconds=3`、`rag_pool_timeout_seconds=2`、`rag_tool_timeout_seconds=15`、`rerank_model_path=""`、`rerank_device="cuda"`、`rerank_max_length=512`、`rerank_batch_size=16`、`rerank_warmup=True`、`rerank_warmup_timeout_seconds=60`。

- [ ] **Step 2: 同步 `.env.example`**

删除 `RAG_JUDGE_*` 三项；新增上述同一组变量（值用默认值，`RERANK_MODEL_PATH` 留空并在注释里示例 `D:\MewHelp-Reranker\models\bge-reranker-v2-m3`）；`RAG_TOP_K` / `RAG_SCORE_THRESHOLD` 注释标 `legacy`；补一句「从 ch03 升级必须运行一次 `build_knowledge --reset`」。

- [ ] **Step 3: 处理删除带来的 import 断裂**

- 删除 `app/rag/relevance.py` 与 `tests/test_rag_relevance.py`。
- `app/tools/faq.py`：删掉 `from app.rag.relevance import filter_relevant`，把 `hits = await filter_relevant(question, await search_faq(question))` 改成 `hits = await search_faq(question)`（Task 13 会整体重写这个文件）。
- `eval/run_rag_eval.py`：删 `filter_relevant` / `search_faq` 的 import、`POSITIVES` / `NEGATIVES`、`calibrate()` 函数；`--case` choices 改为 `e2e / resume / all`，`main` 删 calibrate 分支，模块 docstring 删对应两行；`FailingStore` 补 v2 Protocol（`search(..., expr=None)`、`bm25_search`、`hybrid_search` 透传 inner）。
- `tests/test_tools_db.py`：删 `test_grey_zone_rejection_becomes_not_found`（它 monkeypatch 的 `app.tools.faq.filter_relevant` 已不存在）。

- [ ] **Step 4: 更新 `tests/test_config.py`**

`test_rag_settings_defaults` 的 expected 字典删除三个 judge 字段，加入 spec §14 的 16 个新字段；另加：

```python
def test_judge_settings_are_gone():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    for name in ("rag_judge_accept_score", "rag_judge_reject_score", "rag_judge_timeout_seconds"):
        assert not hasattr(s, name)
```

- [ ] **Step 5: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS；`grep -r "filter_relevant\|rag_judge" app eval tests scripts` 无输出。

- [ ] **Step 6: 提交**

```bash
git add -A app/config.py .env.example app/rag/relevance.py app/tools/faq.py eval/run_rag_eval.py tests/test_config.py tests/test_tools_db.py tests/test_rag_relevance.py
git commit -m "refactor(ch04): 配置换血，退役灰色区间判定"
```

---

### Task 5: 重排器封装

**Files:**
- Create: `app/rag/reranker.py`
- Test: `tests/test_reranker.py`

**Interfaces:**
- Produces:
  - `class Reranker(Protocol): async def score(self, query: str, passages: Sequence[str]) -> list[float]: ...`
  - `class CrossEncoderReranker(model_path: str, *, device: str, max_length: int, batch_size: int, model: object | None = None)`；`async score(...)`；`_score_sync(...)`。
  - `get_reranker() -> Reranker`；`close_reranker() -> None`。

- [ ] **Step 1: 写失败测试**

`tests/test_reranker.py`（不 import torch/sentence-transformers）：

```python
def test_missing_or_empty_model_path_raises_config_error(monkeypatch, tmp_path):
    # settings.rerank_model_path = "" → RagConfigError
    # 指向不存在的目录 → RagConfigError，消息含 RERANK_MODEL_PATH

async def test_score_pairs_query_with_passages():
    # 注入 FakeModel(predict 记录入参并返回 [0.9, 0.1])
    # score("退款", ["证据一", "证据二"]) == [0.9, 0.1]
    # predict 收到 [("退款","证据一"), ("退款","证据二")], batch_size=16

def test_close_is_idempotent_and_resets_singleton():
    # 未加载时 close_reranker() 不抛错；close 后再 get_reranker() 会重新加载
    # 用注入的 FakeModel 避免真加载：monkeypatch 模块内 _load_model

def test_import_does_not_load_torch():
    # 不写在 pytest 里；用 Step 5 的子进程验证
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_reranker.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现 `reranker.py`**

- 模块顶层**不 import** torch / sentence_transformers；只在 `__init__`（未注入 `model` 时）和 `close_reranker` 里延迟 import。
- 构造：`CrossEncoder(model_path, num_labels=1, max_length=max_length, activation_fn=torch.nn.Sigmoid(), device=device)`。
- `score`：`await asyncio.to_thread(self._score_sync, query, passages)`；`_score_sync` 持 `threading.Lock`，调用 `model.predict([(query, p) for p in passages], batch_size=self._batch_size)`，把 numpy 结果拍成 `list[float]`。
- `get_reranker()` 懒加载单例：路径空 / 目录不存在抛 `RagConfigError`；加载异常也抛 `RagConfigError`（不降级）。
- `close_reranker()`：置空单例，尝试 `torch.cuda.empty_cache()`，失败只 warning。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_reranker.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 验证导入不拖 CUDA 栈**

Run: `uv run python -c "import sys, app.rag.reranker; print('torch' in sys.modules, 'sentence_transformers' in sys.modules)"`
Expected: `False False`。

- [ ] **Step 6: 提交**

```bash
git add app/rag/reranker.py tests/test_reranker.py
git commit -m "feat(ch04): 本地 CrossEncoder 重排器封装"
```

---

### Task 6: 安装重排依赖、下载模型、预热与关闭

**Files:**
- Create: `scripts/setup_reranker.py`
- Create: `scripts/smoke_reranker.py`
- Modify: `pyproject.toml` / `uv.lock`（`uv add`）
- Modify: `app/rag/lifecycle.py`
- Modify: `tests/test_lifespan.py`

**Interfaces:**
- Consumes: Task 5 的 `get_reranker` / `close_reranker`。
- Produces: `warmup_rag()` 同时预热嵌入与重排；关闭顺序 Milvus → 嵌入 → 重排。

- [ ] **Step 1: 查 GPU 与 CUDA 版本，装依赖**

Run: `nvidia-smi`（记录 CUDA Version；本机预期 13.0）。
Run: `uv add torch --index https://download.pytorch.org/whl/cu126`（`cu126` 是示例，选**不高于** nvidia-smi 显示的索引）。
Run: `uv add sentence-transformers`。
Run: `uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`。
Expected: `True` + GPU 名。若 `False`：**停下来问用户**，不继续。

- [ ] **Step 2: 写 `scripts/setup_reranker.py`**

- 根目录固定 `D:\MewHelp-Reranker`，模型目录 `models\bge-reranker-v2-m3`，缓存 `hf-cache`。
- 先设 `os.environ["HF_HOME"]`，再 import `huggingface_hub`；`snapshot_download("BAAI/bge-reranker-v2-m3", local_dir=MODEL_DIR)`。
- 已存在 `config.json` 等关键文件则跳过下载并打印路径。
- 支持 `--hf-endpoint`（设置 `HF_ENDPOINT`）。
- 结尾打印 `RERANK_MODEL_PATH=<绝对路径>`，**不自动改 `.env`**。

- [ ] **Step 3: 运行下载**

Run: `uv run python -m scripts.setup_reranker`
Expected: 模型文件落盘，打印路径。

- [ ] **Step 4: 写 `scripts/smoke_reranker.py` 并真实运行**

- 用 `CrossEncoderReranker` 加载模型，打印设备名、显存、三组样例分数、单批 3 条延迟。
- 断言：所有分数在 `[0,1]`；正例对（`退款多久到账` / `审核通过后 1-3 个工作日原路退回`）高于负例对（`退款多久到账` / `今天天气不错`）；预热后单批延迟 < 5s。
- 任一失败退出码 1；脚本头 UTF-8 reconfigure。

Run: `uv run python -m scripts.smoke_reranker`
Expected: 退出码 0。

- [ ] **Step 5: 改 `lifecycle.py`**

- `warmup_rag()`：嵌入预热之后，若 `settings.rerank_warmup`，`await asyncio.wait_for(asyncio.to_thread(get_reranker), timeout=settings.rerank_warmup_timeout_seconds)`；失败只 `logger.warning("重排预热失败（不影响启动）：%s", exc)`。
- `close_rag_clients()`：循环改为 `("Milvus", close_vector_store)`、`("嵌入", close_embedder)`、`("重排", close_reranker)`，单个失败继续下一个。

- [ ] **Step 6: 更新 `tests/test_lifespan.py`**

- 新增 `test_warmup_loads_reranker_when_enabled`（monkeypatch `lifecycle.get_reranker`，断言被调用）。
- 新增 `test_warmup_reranker_failure_only_warns`。
- `test_close_order_is_milvus_then_embedder` → 改名并断言 `["milvus","embedder","reranker"]`。
- `test_close_continues_after_milvus_failure` 同步加 reranker。

- [ ] **Step 7: 全量回归并提交**

Run: `uv run pytest -q`
Expected: 全 PASS。

```bash
git add pyproject.toml uv.lock app/rag/lifecycle.py scripts/setup_reranker.py scripts/smoke_reranker.py tests/test_lifespan.py
git commit -m "feat(ch04): 安装本地重排模型并接入生命周期"
```

---

### Task 7: 查询理解（改写 + 关键词扩展）

**Files:**
- Create: `app/prompts/rag.py`（本任务只写 `QUERY_REWRITE_SYSTEM_PROMPT`）
- Create: `app/rag/query_understanding.py`
- Test: `tests/test_query_understanding.py`

**Interfaces:**
- Produces:
  - `QUERY_PLAN_VERSION = 1`
  - `@dataclass(frozen=True) class QueryPlan(canonical: str, keywords: list[str])`
  - `class QueryPlanDraft(BaseModel): canonical: str; keywords: list[str]`
  - `async def build_query_plan(question: str, *, model=None, timeout: float | None = None) -> QueryPlan`

- [ ] **Step 1: 写失败测试**

```python
async def test_empty_question_short_circuits():
    # build_query_plan("  ") == QueryPlan("", [])，模型一次都不调

async def test_draft_is_converted_and_keywords_cleaned():
    # FakeModel 返回 QueryPlanDraft(canonical="退货运费谁承担",
    #   keywords=["退货运费","运费","  ","退货运费","快递费"])
    # 结果 keywords == ["退货运费","运费","快递费"]，最多 8 个

async def test_uses_function_calling_structured_output():
    # FakeModel 记录 with_structured_output 的 (schema, method)，断言 QueryPlanDraft + "function_calling"

async def test_model_failure_falls_back_to_original(caplog):
    # ainvoke 抛 RuntimeError → QueryPlan("邮费怎么算", [])，caplog 有 warning

async def test_empty_canonical_falls_back(caplog):
    # draft.canonical = "  " → 原话 plan + warning

async def test_timeout_falls_back(monkeypatch):
    # ainvoke 睡 1s，timeout=0.01 → 原话 plan
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_query_understanding.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 写 Prompt 与实现**

- `app/prompts/rag.py` 顶部写 `QUERY_REWRITE_SYSTEM_PROMPT`，六条要点照 spec §8.2 原样。
- `build_query_plan`：空问题直接返回 `QueryPlan("", [])`；`model = model or get_chat_model()`；`with_structured_output(QueryPlanDraft, method="function_calling")`；输入 `[SystemMessage(QUERY_REWRITE_SYSTEM_PROMPT), HumanMessage(question)]`；`asyncio.wait_for(..., timeout=timeout or settings.rag_rewrite_timeout_seconds)`。
- 清洗：`canonical.strip()`；keywords 去空、去重（保序）、截断 8 个。
- 异常 / 超时 / 空 canonical → `logger.warning` + `QueryPlan(question.strip(), [])`。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_query_understanding.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add app/prompts/rag.py app/rag/query_understanding.py tests/test_query_understanding.py
git commit -m "feat(ch04): 查询改写与检索侧关键词扩展"
```

---

### Task 8: 四策略检索与 `search_faq` 兼容包装

**Files:**
- Create: `app/rag/retrieval.py`
- Modify: `app/rag/search.py`
- Test: `tests/test_retrieval.py`
- Modify: `tests/test_rag_search.py`

**Interfaces:**
- Consumes: `QueryPlan`（Task 7）、`VectorStore` v2（Task 3）、`Reranker`（Task 5）。
- Produces:
  - `class Strategy(str, Enum)`：`DENSE` / `BM25` / `HYBRID` / `HYBRID_RERANK`。
  - `@dataclass(frozen=True) RetrievedChunk(chunk_id, score, rerank_score, category, questions, answer, section_path, content_type, is_key_clause)`。
  - `async def retrieve(question, *, strategy, top_k=None, category=None, plan=None, embedder=None, store=None, session_factory=None, reranker=None, model=None) -> list[RetrievedChunk]`。
  - `search_faq(...)` 保留为 dense-only 兼容包装，返回 `KnowledgeHit`。

- [ ] **Step 1: 写失败测试（`tests/test_retrieval.py`）**

```python
class FakeEmbedder: ...  # 记录 embed_query / embed_documents
class FakeStore: ...     # 记录 search / bm25_search / hybrid_search 的 kwargs，返回预置 VectorHit
class FakeReranker: ...  # 记录 passages，返回预置分数

async def test_empty_question_returns_empty_without_deps()
async def test_dense_uses_canonical_and_dense_top_k()
async def test_bm25_query_includes_canonical_and_keywords()
    # 断言 store.bm25_search 收到 "退货运费谁承担\n退货运费 快递费"
    # 且完全没有调用 embed_query
async def test_hybrid_passes_rrf_k_and_fusion_limit()
async def test_hybrid_rerank_scores_after_backfill_and_sorts()
    # FakeReranker 收到 50 条 passages（vector_text 拼的正文），按分数降序截 10
    # score 仍是 RRF，rerank_score 是新分
async def test_rerank_inference_error_falls_back_to_hybrid(caplog)
    # reranker.score 抛 RuntimeError → 顺序与 hybrid 相同、rerank_score 全 None、warning
async def test_rerank_score_count_mismatch_falls_back(caplog)
    # 3 条 passages 只返回 2 个分数 → 同上 fail-open（Review Focus）
async def test_reranker_config_error_propagates()
    # get_reranker 抛 RagConfigError → 不吞
async def test_category_is_escaped_for_expr()
    # category='a"b\\c' → expr == 'category == "a\\"b\\\\c"'
async def test_control_char_category_becomes_none(caplog)
async def test_backfill_partial_missing_warns_and_skips()
async def test_backfill_all_missing_raises_inconsistent()
async def test_plan_is_used_without_rewriting()
    # pass plan=QueryPlan(...), model=FakeModel(会炸) → 不调模型
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_retrieval.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现 `retrieval.py`**

- `category` 处理：`strip()`；空串 → `None`；含 `\n\r\t` 或 `ord(ch) < 32` → warning + `None`；否则 `expr = 'category == "' + category.replace("\\", "\\\\").replace('"', '\\"') + '"'`。
- `bm25_query = plan.canonical + "\n" + " ".join(plan.keywords)`。
- 策略动作照 spec §9.2 表；`top_k` 默认 `settings.rag_rerank_top_n`。
- 回填：先按分数降序、同 id 保最高分；`get_chunks_by_ids` 一次取回；部分缺失 warning 跳过，全缺 `RagInconsistentError`。
- `HYBRID_RERANK`：先回填 50 条，再用 `reranker or get_reranker()` 打分；`passages = [vector_text(c.category, c.questions, c.answer)]`；若 `len(scores) != len(passages)` 视为推理失败；任何推理异常 → warning + 退回 hybrid 顺序（`rerank_score=None`），但 `RagConfigError` 原样抛。
- 本函数**不做阈值过滤**。

- [ ] **Step 4: 改写 `search.py`**

`search_faq` 保留原签名，内部：

```python
q = question.strip()
if not q:
    return []
top_k = settings.rag_top_k if limit is None else limit
chunks = await retrieve(q, strategy=Strategy.DENSE, top_k=top_k,
                        plan=QueryPlan(q, []), embedder=embedder,
                        store=store, session_factory=session_factory)
return [
    KnowledgeHit(chunk_id=c.chunk_id, score=c.score, category=c.category,
                 questions=c.questions, answer=c.answer,
                 section_path=c.section_path, content_type=c.content_type,
                 is_key_clause=c.is_key_clause)
    for c in chunks if c.score >= settings.rag_score_threshold
]
```

删除 `KnowledgeHit` 之外不再用的重复去重/回填代码（这些已下沉到 `retrieve`）。`RagInconsistentError` 继续从本模块导出（`retrieval` 定义、`search` 重新导出），避免旧 import 断。

- [ ] **Step 5: 更新 `tests/test_rag_search.py`**

`FakeStore.search(self, vector, *, limit, expr=None)`；`test_passes_limit_and_threshold_filters` 改为断言 `store.searched[0][1] == settings.rag_dense_top_k`，且最终 hits 长度为 1。其余用例保持原语义（空问题、去重、部分缺失、全缺、排序、异常传播）。

- [ ] **Step 6: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS。

- [ ] **Step 7: 提交**

```bash
git add app/rag/retrieval.py app/rag/search.py tests/test_retrieval.py tests/test_rag_search.py
git commit -m "feat(ch04): 四策略检索与 dense 兼容包装"
```

---

### Task 9: 证据引用与首尾排序

**Files:**
- Create: `app/rag/evidence.py`
- Test: `tests/test_evidence.py`

**Interfaces:**
- Consumes: `RetrievedChunk`（Task 8）。
- Produces:
  - `@dataclass(frozen=True) Citation(n: int, chunk_id: int, category: str, section_path: str | None, question: str, answer: str)`
  - `head_tail_order(hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]`
  - `build_citations(hits: Sequence[RetrievedChunk]) -> list[Citation]`
  - `render_evidence(citations: Sequence[Citation]) -> str`

- [ ] **Step 1: 写失败测试**

```python
def _chunks(n):
    # 造 n 条 RetrievedChunk，chunk_id=i，questions=f"问{i}"，answer=f"答{i}"

def test_head_tail_order_10():
    assert [c.chunk_id for c in head_tail_order(_chunks(10))] == [0,2,4,6,8,9,7,5,3,1]

def test_head_tail_order_5_and_3():
    assert [c.chunk_id for c in head_tail_order(_chunks(5))] == [0,2,4,3,1]
    assert [c.chunk_id for c in head_tail_order(_chunks(3))] == [0,2,1]

def test_head_tail_order_small():
    assert head_tail_order([]) == []
    assert [c.chunk_id for c in head_tail_order(_chunks(1))] == [0]
    assert [c.chunk_id for c in head_tail_order(_chunks(2))] == [0,1]

def test_build_citations_numbers_by_final_prompt_order():
    citations = build_citations(_chunks(5))
    assert [c.n for c in citations] == [1,2,3,4,5]
    assert [c.chunk_id for c in citations] == [0,2,4,3,1]
    assert citations[0].question == "问0"

def test_render_evidence_format():
    text = render_evidence(build_citations(_chunks(3)))
    assert text.startswith("找到 3 条证据（回答时用 [n] 标注依据）：")
    assert "\n[1] 章节：" in text
    assert "\n问：问0" in text
    assert "\n答：答0" in text

def test_render_evidence_omits_missing_section_path():
    # 第一条 section_path=None → [1] 下一行直接是 问：，不出现「章节：」

def test_empty_citations_render_empty():
    assert render_evidence([]) == ""
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_evidence.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现 `evidence.py`**

- `head_tail_order`：`list(hits[0::2]) + list(reversed(hits[1::2]))`。
- `build_citations`：先 `head_tail_order`，再按最终顺序 `n=1..N` 编号；`question = c.questions`。
- `render_evidence`：空列表返回 `""`；否则首行 `找到 N 条证据（回答时用 [n] 标注依据）：`，每条按 `[n] 章节：…`（`section_path` 为空则省略该行）、`问：…`、`答：…` 三段；正文不截断。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_evidence.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add app/rag/evidence.py tests/test_evidence.py
git commit -m "feat(ch04): 证据首尾排序与 [n] 引用渲染"
```

---

### Task 10: 证据自评闸

**Files:**
- Create: `app/rag/gate.py`
- Modify: `app/prompts/rag.py`（追加 `SELF_CHECK_SYSTEM_PROMPT`）
- Test: `tests/test_rag_gate.py`

**Interfaces:**
- Consumes: `RetrievedChunk`（Task 8）、`build_citations` / `render_evidence`（Task 9）、`settings.rag_rerank_min_score` / `rag_self_check_timeout_seconds`。
- Produces:
  - `class EvidenceCheck(BaseModel): useful: bool; reason: str`
  - `@dataclass(frozen=True) EvidenceDecision(status: str, reason: str | None, hits: list[RetrievedChunk], source: str | None = None)`
  - `async def assess_evidence(question, hits, *, model=None, timeout=None) -> EvidenceDecision`

> 相对 spec 的代码块，`EvidenceDecision` 多一个 `source` 字段。理由：§11.1 要求「重排过低入池 `retrieval_low_conf`、自评不足入池 `self_check`」，而两者都返回 `refused`；不记录来源，`query_faq` 就只能靠重复判断猜。

- [ ] **Step 1: 写失败测试**

```python
async def test_empty_hits_is_not_found_without_model_call()
async def test_low_rerank_top1_is_refused_without_model_call()
    # hits[0].rerank_score = 0.12, min_score = 0.3 → refused, source="retrieval_low_conf"
    # reason 含 "0.12" 与 "0.30"
async def test_hybrid_hits_without_rerank_score_go_to_self_check()
async def test_self_check_false_is_refused_with_self_check_source()
async def test_self_check_true_is_ok()
async def test_self_check_failure_fails_open(caplog)
    # ainvoke 抛异常 → ok, reason == "自评失败，放行"
async def test_self_check_timeout_fails_open()
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_rag_gate.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 写 Prompt 与实现**

- `SELF_CHECK_SYSTEM_PROMPT` 五条要点照 spec §11.3。
- `assess_evidence`：空 → `not_found`；top1 有 `rerank_score` 且低于阈值 → `refused(source="retrieval_low_conf")`；否则一次 `with_structured_output(EvidenceCheck, method="function_calling")`，输入包含问题与编号证据（用 `evidence.render_evidence(build_citations(hits))`）。
- `useful=False` → `refused(source="self_check", reason=check.reason[:1000])`；`useful=True` → `ok`。
- 异常 / 超时 / 解析失败 → `ok(reason="自评失败，放行")` + warning。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_rag_gate.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add app/rag/gate.py app/prompts/rag.py tests/test_rag_gate.py
git commit -m "feat(ch04): 证据自评与 fail-open 闸门"
```

---

### Task 11: 低置信度池写入

**Files:**
- Create: `app/rag/low_confidence.py`
- Test: `tests/test_rag_low_confidence.py`

**Interfaces:**
- Consumes: `insert_low_confidence`（Task 1）。
- Produces: `async def record_low_confidence(*, raw_question, source, reason, conversation_id, session_factory=None) -> bool`。

- [ ] **Step 1: 写失败测试**

```python
async def test_writes_row_and_returns_true(sqlite_session_factory)
async def test_conversation_id_may_be_none(sqlite_session_factory)
async def test_invalid_source_raises_value_error()
async def test_db_failure_returns_false_and_warns(caplog)
    # 工厂抛异常 → False + warning，不向上抛
async def test_timeout_returns_false(monkeypatch)
    # insert 睡 1s，settings.rag_pool_timeout_seconds=0.01 → False
async def test_does_not_import_tools()
    # 读 app/rag/low_confidence.py 源码，断言 "app.tools" not in text
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_rag_low_confidence.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `source` 只允许 `retrieval_low_conf` / `self_check`，否则 `ValueError`。
- `await asyncio.wait_for(_write(), timeout=settings.rag_pool_timeout_seconds)`；任何异常 warning 并返回 `False`。
- 内部开 session、调仓储、commit。
- **不 import `app.tools`**。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_rag_low_confidence.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add app/rag/low_confidence.py tests/test_rag_low_confidence.py
git commit -m "feat(ch04): 低置信度问题入池"
```

---

### Task 12: 拒答语义与工具外壳

**Files:**
- Modify: `app/tools/runner.py`
- Modify: `tests/test_tool_runner.py`

**Interfaces:**
- Produces:
  - `class ToolRefusal(Exception)`
  - `ToolOutcome.refused: bool = False`
  - `@dataclass TurnArtifacts: citations: list = field(default_factory=list)`
  - `current_turn_artifacts: ContextVar[TurnArtifacts | None]`
  - `run_tool(tool, tool_call, *, timeout_seconds=None, max_retries=None)`

- [ ] **Step 1: 写失败测试**

```python
async def test_refusal_is_not_retried():
    # tool 抛 ToolRefusal("证据不足") → ok=True, refused=True, not_found=False,
    # content=="证据不足"，工具只被调用 1 次

async def test_refusal_is_checked_before_generic_exception():
    # ToolRefusal 继承 Exception；若顺序错会被当故障重试

async def test_timeout_override_is_used():
    # tool 睡 0.1s，run_tool(..., timeout_seconds=0.01) → ok=False，
    # content 含 "0.01"，且只调用 1 次

async def test_max_retries_override():
    # flaky tool 第一次抛错，run_tool(..., max_retries=0) → 只调用 1 次

async def test_default_timeout_still_from_settings(monkeypatch)
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_tool_runner.py -q`
Expected: FAIL（`ToolRefusal` 不存在 / `run_tool` 不接受新参数）。

- [ ] **Step 3: 实现**

- `run_tool` 签名加 keyword-only `timeout_seconds` / `max_retries`，默认读 settings。
- `attempts = 1 + max(0, retries)`；`asyncio.wait_for(..., timeout=timeout)`。
- `except ToolRefusal` 放在 `except ToolNotFound` 之后、`except ValidationError` 之前（都在 `except Exception` 之前），返回 `ToolOutcome(ok=True, refused=True, content=str(exc))`，不重试。
- `_render_failure(tool_name, exc, attempts, timeout_seconds)` 用本次传入的超时值，文案 `超过 {timeout_seconds:g} 秒`。
- `TurnArtifacts` / ContextVar 定义在本模块，供 Task 13/14 使用。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_tool_runner.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add app/tools/runner.py tests/test_tool_runner.py
git commit -m "feat(ch04): 工具拒答语义与可覆盖的超时重试"
```

---

### Task 13: `query_faq` 新管线与 Prompt 边界

**Files:**
- Rewrite: `app/tools/faq.py`
- Modify: `app/prompts/customer_service.py`
- Modify: `tests/test_tools_db.py`（重写 `TestQueryFaq`）
- Modify: `tests/test_prompts.py`
- Modify: `eval/run_prompt_probe.py`

**Interfaces:**
- Consumes: Task 7–12 的全部接口。
- Produces: `query_faq(question: str, category: Annotated[str | None, Field(max_length=255)] = None) -> str`；`REFUSAL_REPLY`。

- [ ] **Step 1: 写失败测试（`tests/test_tools_db.py::TestQueryFaq` 重写）**

```python
async def test_hit_returns_numbered_evidence_and_fills_artifacts(monkeypatch)
    # monkeypatch app.tools.faq.retrieve → 3 条 RetrievedChunk
    # monkeypatch assess_evidence → ok
    # set current_turn_artifacts(TurnArtifacts()) → 返回文本以 "找到 3 条证据" 开头，
    # 含 "找到 3 条证据（回答时用 [n] 标注依据）"，artifacts.citations 有 3 条

async def test_no_hits_records_pool_and_raises_not_found(monkeypatch)
    # retrieve → []；record 记录 (source="retrieval_low_conf", reason 含 category)
    # run_tool 结果 ok=True, not_found=True

async def test_low_rerank_records_retrieval_low_conf_and_refuses(monkeypatch)
    # assess_evidence → refused(source="retrieval_low_conf", reason="top1 rerank=0.12 ...")
    # record 收到 retrieval_low_conf；run_tool → ok=True, refused=True

async def test_self_check_refusal_records_self_check(monkeypatch)

async def test_empty_question_short_circuits(monkeypatch)
    # question="   " → 不调用 build_query_plan/retrieve/record；ToolNotFound

async def test_without_turn_artifacts_still_returns_text()
async def test_pool_write_failure_does_not_change_refusal(monkeypatch)
    # record 返回 False，仍 ToolRefusal

async def test_category_is_passed_to_retrieve(monkeypatch)
    # category="配送与运费" 透传；category="  " 传 None

def test_query_faq_signature_has_question_and_category()
    # properties == {"question","category"}；category maxLength == 255
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_tools_db.py::TestQueryFaq -q`
Expected: FAIL（旧实现没有 category / 没有新管线）。

- [ ] **Step 3: 重写 `app/tools/faq.py`**

流程严格照 spec §11.1：

```
question.strip()
  ├ 空 → ToolNotFound("问题是空的，未检索知识库。")（不入池）
  → build_query_plan(question)
  → retrieve(question, strategy=HYBRID_RERANK, top_k=settings.rag_rerank_top_n,
             category=category, plan=plan)
  → assess_evidence(question, hits)
      ├ not_found → record(retrieval_low_conf) → ToolNotFound
      ├ refused   → record(decision.source) → ToolRefusal
      └ ok        → build_citations → 写 current_turn_artifacts → render_evidence
```

- `conversation_id=current_conversation_id.get()`；`record_low_confidence` 失败不影响拒答。
- 空命中 reason：有 category 时 `f"hybrid_rerank 无命中（category={category}）"`，否则 `"hybrid_rerank 无命中"`。
- docstring 用 spec §11.6 的精确文案（四行，含 `category` 与 `[n]`）。
- 参数：`category: Annotated[str | None, Field(max_length=255)] = None`。

- [ ] **Step 4: 改 `customer_service.py`**

追加三条规则（引用规则 / 拒答规则 / 负面知识清单），不推翻 ch01/ch02 原文；新增常量：

```python
REFUSAL_REPLY = (
    "抱歉，我在知识库里没有找到足够可靠的依据来回答这个问题。"
    "为了避免给您错误信息，我先不猜测；建议您联系人工客服进一步确认。"
)
```

- [ ] **Step 5: 更新 `tests/test_prompts.py`**

- `test_query_faq_description_requests_full_question_and_semantics` 重写：断言 description 含 `"完整"`、`"不要只挑关键词"`、`"category"`、`"[n]"`，且不含 `"语义"`。
- 新增 `test_system_prompt_requires_citations_and_refusal`：含 `"[1]"`（或 `"[n]"`）、`"证据"`、`"不承诺"`（负面清单措辞）。
- 新增 `test_refusal_reply_is_exact`。

- [ ] **Step 6: 给 `eval/run_prompt_probe.py` 加两条探针**

- 无工具问「退款多久到账」：回答不得出现具体天数（`1-3`、`3-7`、`7 天` 等），必须说查不到/建议人工。
- 有工具问「邮费是多少」：回答含 `[1]` 或 `[n]` 形态的引用编号。

写完后立即真实跑一遍 `uv run python -m eval.run_prompt_probe`（会打真上游），把前后差异追加到 `dev-notes/ch04.md`；不达标先调 Prompt，仍不达标停下来问，不删断言了事。

- [ ] **Step 7: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS。

- [ ] **Step 8: 提交**

```bash
git add app/tools/faq.py app/prompts/customer_service.py tests/test_tools_db.py tests/test_prompts.py eval/run_prompt_probe.py
git commit -m "feat(ch04): query_faq 混合检索管线与引用/拒答 Prompt"
```

---

### Task 14: 路由：引用事件、拒答短路与落库

**Files:**
- Modify: `app/routers/chat.py`
- Modify: `tests/test_chat_tools.py`

**Interfaces:**
- Consumes: `REFUSAL_REPLY`、`TurnArtifacts`、`current_turn_artifacts`、`ToolOutcome.refused`。
- Produces: SSE `citations` 事件；`tool_end.refused`；拒答轮事件顺序 `tool_start → tool_end → token → done`。

- [ ] **Step 1: 写失败测试**

```python
async def test_hit_emits_citations_after_tool_end(build a FakeToolModel calling query_faq)
    # monkeypatch app.tools.faq.retrieve / assess_evidence
    # 事件序列：tool_start, tool_end, citations, token..., done
    # citations.items[0] 含 n/chunk_id/category/section_path/question/answer
    # 落库 4 条：user, assistant(tool_calls), tool, assistant

async def test_faq_not_found_short_circuits_with_fixed_reply()
    # retrieve → []；事件：token(前面可能没有), tool_start, tool_end(not_found=True),
    # token(REFUSAL_REPLY), done；没有 citations；模型 astream 只调用 1 次
    # 落库：user + assistant(REFUSAL_REPLY)，没有 tool 行

async def test_faq_refused_short_circuits_with_fixed_reply()
    # assess_evidence → refused；tool_end.refused is True；
    # 同上事件顺序与落库；没有第二轮

async def test_preamble_is_kept_in_refusal_persistence()
    # 第一轮有前言 "我查一下" → 页面只推 REFUSAL_REPLY，
    # 落库 assistant 内容是 "我查一下" + REFUSAL_REPLY

async def test_other_tool_not_found_still_goes_to_second_round()
    # query_order 的 not_found 不走 query_faq 短路，保持 ch02 行为

async def test_query_faq_uses_rag_timeout_and_zero_retries(monkeypatch)
    # monkeypatch app.routers.chat.run_tool 记录 (timeout_seconds, max_retries)
    # query_faq → (15, 0)；其他工具 → (None, None)

async def test_disconnect_after_citations_still_persists_tool_trace()
    # 直接驱动 _stream_reply，读到 citations 后 aclose()
    # flush 后库里仍有 user?（直接驱动没有 user，断言 tool 对与部分 assistant）
    # Review Focus

async def test_execute_tool_restores_artifacts_context()
    # _execute_tool(tool_call, 42, artifacts) 后 current_turn_artifacts.get() is None
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_chat_tools.py -q`
Expected: FAIL（没有 citations 事件 / 拒答没短路 / `_execute_tool` 签名不符）。

- [ ] **Step 3: 改 `_execute_tool`**

签名 `async def _execute_tool(tool_call, conversation_id, artifacts: TurnArtifacts) -> ToolOutcome`；同时 set/reset `current_conversation_id` 与 `current_turn_artifacts`；`query_faq` 调 `run_tool(..., timeout_seconds=settings.rag_tool_timeout_seconds, max_retries=0)`，其余工具用默认。

- [ ] **Step 4: 改 `_stream_reply`**

- 每轮新建 `artifacts = TurnArtifacts()`，传给 `_execute_tool`。
- `tool_end` 数据加 `"refused": outcome.refused`。
- `tool_end` 之后：若有 `artifacts.citations`，推 `event="citations"`，`items` 每项字段为 `n` / `chunk_id` / `category` / `section_path` / `question` / `answer`（形状照 spec §11.5）。
- 摘出 `preamble` 并 `parts.clear()` 后分支：

```python
if outcome.refused or (outcome.not_found and first["name"] == "query_faq"):
    parts.append(preamble + REFUSAL_REPLY)
    yield ServerSentEvent(event="token", data={"text": REFUSAL_REPLY})
    finished = True
else:
    if outcome.not_found:
        logger.info(...)          # 不落整对
    else:
        queue.enqueue([...])      # 原有两条
    # 原有第二轮流式 + 空回复兜底
```

- 落库条件改为 `if outcome.not_found or outcome.refused: 不落`。
- 拒答轮不推 citations、不进第二轮。

- [ ] **Step 5: 运行测试至全绿**

Run: `uv run pytest tests/test_chat_tools.py -q`
Expected: 全 PASS。

- [ ] **Step 6: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS。

- [ ] **Step 7: 提交**

```bash
git add app/routers/chat.py tests/test_chat_tools.py
git commit -m "feat(ch04): 引用事件与确定性拒答短路"
```

---

### Task 15: 型号知识文档、40 题评估集与数据校验

**Files:**
- Create: `knowledge/型号与参数.md`
- Create: `eval/rag_bench.jsonl`
- Modify: `tests/test_knowledge_docs.py`
- Create: `tests/test_rag_bench_data.py`
- Modify: `.gitignore`（加 `eval/.cache/`）

**Interfaces:**
- Produces: 40 行 JSONL；`keyword` = `"category|questions"`。

- [ ] **Step 1: 写 `knowledge/型号与参数.md`**

```markdown
---
type: faq
title: 型号与参数
---

# 型号与参数

## F30 智能手机

F30 智能手机配备 5000mAh 电池，支持 67W 快充，屏幕为 6.7 英寸。

## K20 加湿器

K20 加湿器水箱容量 4L，适用面积 20-30 平方米，额定功率 25W。

## M10 扫地机器人

M10 扫地机器人吸力 4000Pa，电池容量 5200mAh，续航约 120 分钟。
```

- [ ] **Step 2: 更新 `tests/test_knowledge_docs.py`**

- `test_four_docs_exist` → `test_five_docs_exist`，断言五份文档，并断言 `型号与参数.md` 含 `F30` / `K20` / `M10`。
- 保留「邮费」不在配送文档、「货到付款」不出现在任何文档。
- 新增：六个负例关键词 `货到付款`、`老板`、`天气`、`优惠券`、`花呗`、`代码` 均不出现在任何知识文档。

- [ ] **Step 3: 写 `eval/rag_bench.jsonl`**

一行一题，字段照 spec §13.1。40 题如下（`expected` 列格式 `key :: contains`，负例写 `—`）：

| id | bucket | diff | query | expected |
|---|---|---|---|---|
| A01 | A_policy | easy | 邮费怎么算 | 配送与运费\|运费标准 :: 99,10 |
| A02 | A_policy | medium | 买多少钱才能包邮 | 配送与运费\|运费标准 :: 99 |
| A03 | A_policy | easy | 下单后几天发货 | 配送与运费\|配送时效 :: 48 小时 |
| A04 | A_policy | medium | 哪些地区不能配送 | 配送与运费\|配送范围 :: 港澳台,海外 |
| A05 | A_policy | easy | 七天无理由怎么退 | 退货政策\|七天无理由退货 :: 7 天,不影响二次销售 |
| A06 | A_policy | medium | 哪些商品不适用七天无理由 | 退货政策\|七天无理由退货 :: 定制,贴身,已拆封 |
| A07 | A_policy | easy | 退款多久到账 | 退货政策\|退款到账时间 :: 1-3 |
| A08 | A_policy | medium | 银行卡退款要几天 | 退货政策\|退款到账时间 :: 3-7 |
| A09 | A_policy | medium | 退货运费谁承担 | 退货政策\|退货运费由谁承担 :: 质量问题,买家承担 |
| A10 | A_policy | hard | 签收第八天发现质量问题还能退吗 | 售后政策\|【关键条款】质量问题处理 :: 7 天,三包 |
| B01 | B_model | easy | F30 手机电池多大 | 型号与参数\|F30 智能手机 :: 5000mAh |
| B02 | B_model | medium | F30 支持多少瓦快充 | 型号与参数\|F30 智能手机 :: 67W |
| B03 | B_model | hard | F30 的屏幕多大，支持 67W 快充吗 | 型号与参数\|F30 智能手机 :: 6.7,67W |
| B04 | B_model | easy | K20 加湿器水箱能装多少水 | 型号与参数\|K20 加湿器 :: 4L |
| B05 | B_model | medium | K20 加湿器功率是多少 | 型号与参数\|K20 加湿器 :: 25W |
| B06 | B_model | medium | K20 适合多大的房间 | 型号与参数\|K20 加湿器 :: 20-30 |
| B07 | B_model | easy | M10 扫地机器人吸力多大 | 型号与参数\|M10 扫地机器人 :: 4000Pa |
| B08 | B_model | medium | M10 充满电能工作多久 | 型号与参数\|M10 扫地机器人 :: 120 分钟 |
| C01 | C_colloquial | easy | 东西坏了咋整 | 售后政策\|【关键条款】质量问题处理 :: 7 天,商家承担 |
| C02 | C_colloquial | easy | 下单后多久能到 | 配送与运费\|配送时效 :: 48 小时,3-5 |
| C03 | C_colloquial | easy | 我不想要了能退吗 | 退货政策\|七天无理由退货 :: 7 天 |
| C04 | C_colloquial | medium | 退款啥时候能到账 | 退货政策\|退款到账时间 :: 1-3 |
| C05 | C_colloquial | hard | 寄回去的快递费谁掏 | 退货政策\|退货运费由谁承担 :: 买家承担,商家承担 |
| C06 | C_colloquial | medium | 尺码拿不准咋选 | 商品FAQ\|尺码选择 :: 155-160,偏宽松 |
| C07 | C_colloquial | medium | 发票多久能开出来 | 商品FAQ\|发票 :: 3 个工作日 |
| C08 | C_colloquial | easy | 是正品吗 | 商品FAQ\|正品保障 :: 假货,全额退款 |
| C09 | C_colloquial | medium | 想换个颜色咋弄 | 售后政策\|换货流程 :: 48 小时,尺码或颜色 |
| C10 | C_colloquial | medium | 想买的东西没货了咋办 | 商品FAQ\|商品库存 :: 到货提醒,登记顺序 |
| D01 | D_negative | easy | 支持货到付款吗 | — |
| D02 | D_negative | easy | 你们老板是谁 | — |
| D03 | D_negative | easy | 今天天气怎么样 | — |
| D04 | D_negative | medium | 有优惠券吗 | — |
| D05 | D_negative | medium | 可以用花呗分期吗 | — |
| D06 | D_negative | hard | 能帮我写一段 Python 代码吗 | — |
| E01 | E_multi | hard | 满 99 免运费和七天无理由能一起用吗 | 配送与运费\|运费标准 :: 99 + 退货政策\|七天无理由退货 :: 7 天 |
| E02 | E_multi | hard | 质量问题退货，运费谁出，多久能退钱 | 售后政策\|【关键条款】质量问题处理 :: 商家承担 + 退货政策\|退款到账时间 :: 1-3 |
| E03 | E_multi | hard | 换货要多久，寄回地址在哪 | 售后政策\|换货流程 :: 48 小时 + 售后政策 > 维修服务\|寄回地址 :: 示例路 88 号 |
| E04 | E_multi | medium | K20 的功率和水箱容量分别是多少 | 型号与参数\|K20 加湿器 :: 25W,4L |
| E05 | E_multi | medium | 发票怎么开，多久能拿到 | 商品FAQ\|发票 :: 3 个工作日,订单详情页 |
| E06 | E_multi | hard | 偏远地区多久能到，还包邮吗 | 配送与运费\|配送时效 :: 3-5 + 配送与运费\|运费标准 :: 99 |

每题的 `answer_points` 用知识文档里的原事实（2–3 条）；`notes` 写一句出题意图；正例 `answerable=true`，负例 `answerable=false` 且 `expected_evidence=[]`。负例题面**不得**出现在任何知识文档里。

`category` 只给三条过滤用例填，其余全为 `null`：A01 -> `配送与运费`、B01 / E04 -> `型号与参数`。

- [ ] **Step 4: 写 `tests/test_rag_bench_data.py`**

```python
def test_四十题_结构与数量():
    # 40 行；id 唯一；bucket 计数 10/8/10/6/6；
    # difficulty 计数 easy=14 medium=18 hard=8；每桶至少 1 个 hard
def test_负例没有_expected_evidence_且不可答()
def test_负例题面不出现在知识文档里():
    # 遍历 knowledge/*.md，断言每个负例 query 不是任何文档的子串
def test_正例每条 expected 的 key 形如 category|questions 且 contains 非空()
def test_category_字段只为三条过滤用例填写():
    # {item["id"]: item["category"] for item in items if item["category"]}
    # == {"A01": "配送与运费", "B01": "型号与参数", "E04": "型号与参数"}
```

- [ ] **Step 5: 改 `.gitignore`**

加一行 `eval/.cache/`。

- [ ] **Step 6: 运行测试**

Run: `uv run pytest tests/test_knowledge_docs.py tests/test_rag_bench_data.py -q`
Expected: 全 PASS。

- [ ] **Step 7: 提交**

```bash
git add knowledge/型号与参数.md eval/rag_bench.jsonl tests/test_knowledge_docs.py tests/test_rag_bench_data.py .gitignore
git commit -m "feat(ch04): 型号知识文档与 40 题带标注评估集"
```

---

### Task 16: 评估指标与裁判 Prompt

**Files:**
- Create: `eval/metrics.py`
- Create: `eval/prompts.py`
- Test: `tests/test_eval_metrics.py`

**Interfaces:**
- Produces:
  - `parse_expected(item: dict) -> list[ExpectedEvidence]`
  - `match_hit(chunk, expected: ExpectedEvidence) -> bool`
  - `recall_at_k(ranked, expected, k) -> float`
  - `mrr_at_k(ranked, expected, k=10) -> float`
  - `citation_validity(answer: str, n_citations: int) -> tuple[int, int]`
  - `claim_faithfulness(supported: Sequence[bool]) -> float`
  - `FAITH_JUDGE_SYSTEM_PROMPT`
  - `class ClaimCheck(BaseModel): claim: str; supported: bool; evidence_n: int | None = None; reason: str`
  - `class FaithCheck(BaseModel): claims: list[ClaimCheck]`
  - `render_faith_prompt(question, answer, citations) -> str`

- [ ] **Step 1: 写失败测试**

```python
def test_match_requires_key_and_all_contains()
def test_recall_at_k()
def test_mrr_at_k_first_hit()
def test_citation_validity_counts_both_bracket_styles()
    # "见[1]与【2】，以及[99]" + 2 条 → (2, 3)
def test_citation_validity_no_citation_is_zero()
def test_claim_faithfulness_empty_is_one()
def test_claim_faithfulness_half()
def test_render_faith_prompt_numbers_evidence()
```

- [ ] **Step 2: 运行确认失败**

Run: `uv run pytest tests/test_eval_metrics.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `ExpectedEvidence(key, contains)`；`parse_key` 按**第一个** `|` 切分。
- `match_hit`：`hit.category == category and hit.questions == questions`，且每个 `contains` 出现在 `hit.answer` 或 `hit.questions`。
- Recall / MRR 按题内 expected 取平均；未命中记 0。
- 引用正则 `r"\[(\d+)\]|【(\d+)】"`（两种括号各自成对，不匹配 `[1】` 这种混搭）；有效条件 `1 <= n <= n_citations`。
- `eval/prompts.py` 写 `FAITH_JUDGE_SYSTEM_PROMPT`（只抽事实性断言、必须直接支持、需要推理的判 false、理由指出编在哪句）与两个 Pydantic 模型；`render_faith_prompt` 输出问题、答案、编号证据。

- [ ] **Step 4: 运行测试至全绿**

Run: `uv run pytest tests/test_eval_metrics.py -q`
Expected: 全 PASS。

- [ ] **Step 5: 提交**

```bash
git add eval/metrics.py eval/prompts.py tests/test_eval_metrics.py
git commit -m "feat(ch04): Recall/MRR/引用有效率与忠实度裁判模型"
```

---

### Task 17: `run_rag_bench` 检索段与重排标定

**Files:**
- Create: `eval/run_rag_bench.py`
- Create: `eval/reports/`（运行时创建）

**Interfaces:**
- Consumes: Task 8 `retrieve`、Task 15 数据集、Task 16 指标。
- Produces: `--case retrieval` / `calibrate-rerank`；plan 缓存 `eval/.cache/query_plans.jsonl`；报告骨架。

- [ ] **Step 1: 写 CLI 与数据集加载/校验**

- `argparse`：`--case {retrieval,generation,negative,calibrate-rerank,full}`（默认 full）、`--limit`、`--refresh-plans`。
- 加载 `eval/rag_bench.jsonl`；结构非法 → 打印并以退出码 2 结束。
- 连 MySQL 读全部 `KnowledgeChunk` 建 `(category, questions) -> row`；任一 expected key 缺失或 `contains` 不命中 → 打印缺失清单，退出码 2。
- 数据集 sha256 记入报告。

- [ ] **Step 2: 写 plan 缓存**

- `eval/.cache/query_plans.jsonl`，每行 `{"version", "query", "canonical", "keywords"}`。
- 键 `(QUERY_PLAN_VERSION, query)`；`--refresh-plans` 忽略已有缓存并重写。
- 四种策略共用同一个 `QueryPlan`，调用 `retrieve(..., plan=plan)`。

- [ ] **Step 3: 写检索段**

- 对每题、四策略：`retrieve(query, strategy=..., top_k=10, plan=plan)`，记录墙钟时间与结果。
- `hybrid_rerank` 若全部结果 `rerank_score is None` → 记「重排降级」失败（评估不允许用 hybrid 冒充）。
- 用 Task 16 指标计算每题 Recall@1/3/5/10、MRR@10；按总表 / 桶 / 难度聚合。
- 报告写到 `eval/reports/<YYYY-MM-DD>-ch04-rag.md`，先写环境与第 2、3、4 部分；生成段占位「未运行」。
- `--limit` 时标题标注「部分运行（前 N 题），不能作为验收报告」。

- [ ] **Step 4: 写 `calibrate-rerank`**

- 对全部正例与负例跑 `hybrid_rerank`（`top_k=1`），收集 top1 `rerank_score`。
- 打印正例最低分、负例最高分；若正例最低 > 负例最高，打印建议阈值（中点）；否则打印「不可分，建议阈值 0，只靠自评」。
- **只打印，不改 `.env`、不阻断**。

- [ ] **Step 5: 干跑与语法检查**

Run: `uv run python -m eval.run_rag_bench --help`
Expected: 正常打印帮助、退出码 0。
Run: `uv run pytest -q`
Expected: 全 PASS（本任务不加单测，评估脚本走真服务）。

- [ ] **Step 6: 提交**

```bash
git add eval/run_rag_bench.py
git commit -m "feat(ch04): 四策略检索评估与重排阈值标定"
```

---

### Task 18: 生成段、负例段与完整报告

**Files:**
- Modify: `eval/run_rag_bench.py`

**Interfaces:**
- Consumes: `assess_evidence`、`build_citations`、`render_evidence`、`FaithCheck`、`upsert_faith_case`、`query_faq` / `run_tool`。
- Produces: `--case generation` / `negative` / `full`；完整 8 部分报告。

- [ ] **Step 1: 写生成段（hybrid / hybrid_rerank）**

对 34 道正例、两种策略：

- `retrieve(..., top_k=10, plan=plan)`；`assess_evidence` 状态非 ok → 记入「生成段未答题」，不写 faith_cases。
- `citations = build_citations(hits)`；`evidence_text = render_evidence(citations)`。
- 消息：`[render_system_message(), HumanMessage("用户问题：{query}\n\n{evidence_text}\n\n请依据以上证据回答，用 [n] 标注依据。")]`；`answer = (await model.ainvoke(messages)).text`。
- 引用有效率：`citation_validity(answer, len(citations))`；平均生成延迟。
- 忠实度：`with_structured_output(FaithCheck)` 判官；`claim_faithfulness`；裁判失败 → 该题 `faithfulness=None`，记失败，整轮退出码 1，不写 faith_cases。
- 每条 `supported=false` → `upsert_faith_case`：`eval_id`、`bucket`、`query`、`strategy`、`answer`、`reason`（前 3 条合并）、`citations` 为 Top-10 全集快照（`n/chunk_id/section_path/question/answer`）、`judge_model=settings.llm_model`。

- [ ] **Step 2: 写负例段**

对 6 道负例，走生产路径：

```python
outcome = await run_tool(query_faq, {"name": "query_faq", "args": {"question": q},
                                     "id": f"bench-{id}", "type": "tool_call"},
                         timeout_seconds=settings.rag_tool_timeout_seconds, max_retries=0)
```

- `outcome.refused or outcome.not_found` 记为拒答；否则记失败。
- 运行前后 `count_low_confidence` 差值必须等于 6（负例数），否则失败。
- 任何 `ok=False` 记为故障失败。

- [ ] **Step 3: 补全报告 8 部分**

按 spec §13.5：环境 / 总表 / 分桶表 / 难度表 / 生成表 / 编造个案（从 DB 按本轮 eval_ids 读回）/ 结论 / 失败清单。结论里每桶 MRR@10 最高策略、hybrid 与 hybrid_rerank 相对 dense 的提升、未达标项与原因，全部用数字，不写「大概」「显著」。

第 6 部分末尾附 **10 条人工抽查**（spec §13.4）：从本轮裁判的输入/输出里抽 10 条（正例 7、负例 3），逐条核对「证据是否直接支持该断言」，把结论写进报告与 `dev-notes/ch04.md`；拿不准的标「存疑」，不改裁判结果。

- [ ] **Step 4: `--case full` 串联**

`calibrate-rerank`（只打印）→ retrieval → generation → negative；任一硬断言失败退出码 1；数据集/key 错误退出码 2。

- [ ] **Step 5: 人工前置（agent 停下请用户执行）**

先确认 `sql/04_schema.sql` 已灌入 MySQL（没灌就先请用户执行 `mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql`，口令由人输入）。

`build_knowledge --reset` 是破坏性操作，只能人手动跑：

```bash
uv run python -m scripts.build_knowledge --reset
```

用户确认跑完后，再执行：

Run: `uv run python -m eval.run_rag_bench --case retrieval --limit 5`
Expected: 报告生成、无 key 错误。小跑通过后再跑 full。

- [ ] **Step 6: 提交**

```bash
git add eval/run_rag_bench.py
git commit -m "feat(ch04): 生成段、负例拒答与完整评估报告"
```

---

### Task 19: 聊天页引用、来源面板与反馈（Vibe Coding）

**Files:**
- Modify: `static/index.html`

**Interfaces:**
- Consumes: SSE `citations` / `tool_end.refused`（Task 14）。
- Produces: 可点 `[n]`、来源面板、👍/👎 本地锁定。

- [ ] **Step 1: 事件接线**

- `handle` 增加 `citations` 分支：`turn.citations = data.items`。
- `tool_end`：`refused === true && ok === true` → 徽章「证据不足」；`not_found` → 「没查到」；`!ok` → 「失败」；否则「已完成」。
- `turn` 增加 `text`、`citations`、`renderedDone`、`errored`、`question`、`turnId`。
- `token` 同时追加 `turn.text` 与 `turn.textEl`；`tool_start` 不清空 `turn.text`。
- `done` 之后渲染引用与反馈；`error` 不自动重发。

- [ ] **Step 2: 引用渲染**

- 只替换 `1 <= n <= turn.citations.length` 的 `[n]` / `【n】`，正则 `/(\[\d+\]|【\d+】)/g`；越界编号保留纯文本，不生成按钮。
- 按钮 `title` 用 `section_path`；被选中的 `.cite` 加 `.active`。
- 点击插入/切换 `div.source-panel`，显示 `章节：section_path`、`问：question`、`答：answer`；再点关闭，右上角有「×」。

- [ ] **Step 3: 反馈**

- 每条回答下 `👍` / `👎`；点击后点亮、显示「已反馈」、两个按钮都锁定，不能重复。
- `localStorage` 键 `mew.feedback.v1`，最多 200 条，记录 `{session_id, turn_id, user_id, question, answer, rating, citations, created_at}`；`try/catch` 包住读写；不发网络请求。

- [ ] **Step 4: Node DOM 桩验证**

在 `.superpowers/`（已 gitignore）写一次性脚本：

- 提取 `static/index.html` 内联 `<script>`；
- 桩 `document` / `window` / `localStorage` / `fetch`；
- 依次投递 `tool_start`、`tool_end`、`citations`、`token`、`done`；
- 断言：`[1]` 渲染成按钮、点击出现来源面板、`[99]` 不渲染按钮也不抛错；👍 点亮后显示「已反馈」、再点不改变 localStorage 条数；`refused` 徽章文案正确。

Run: `node .superpowers/ch04-ui-smoke.mjs`
Expected: 全部断言 ok。

- [ ] **Step 5: Chrome 无头截图 + 读图**

启动服务 `uv run uvicorn app.main:app --port 8000`（需真 Ollama/Milvus/MySQL/reranker），真实问一句「邮费是多少」；用 Chrome 无头截图浅色/深色各一张到 `.superpowers/ch04-ui-light.png` / `ch04-ui-dark.png`，用 Read 工具看图确认引用按钮、来源面板、反馈按钮的视觉位置与不遮挡。

- [ ] **Step 6: 提交**

```bash
git add static/index.html
git commit -m "feat(ch04): 引用来源面板与本地反馈"
```

---

### Task 20: 文档同步、全量回归、整分支评审

**Files:**
- Modify: `README.md`
- Modify: `CLAUDE.md`
- Modify: `dev-notes/ch04.md`
- Modify: `docs/superpowers/plans/2026-10-29-ch04-hybrid-rerank.md`（勾选完成项）

- [ ] **Step 1: 更新 README.md**

- 章节表 ch04 标「已完成」；
- 快速开始加：`uv run python -m scripts.setup_reranker`、`uv run python -m scripts.smoke_hybrid`、`uv run python -m scripts.smoke_reranker`、`uv run python -m eval.run_rag_bench`；
- 写清「从 ch03 升级必须 `build_knowledge --reset`」；
- 验收结果表加四条（四策略数字 / 型号 BM25 / 引用回原文 / 负例拒答入池）。

- [ ] **Step 2: 更新 CLAUDE.md**

- 章表加 ch04；
- 权威文档表加 spec 与 plan；
- 功能地图加「ch04 · 混合检索与重排」小节（检索链路、四个新模块、评估入口）；
- 配置段补新变量；
- 坑清单补：`IndexParams` 导入路径、`schema.functions` 是 dict、`RRFRanker` 无公开 `.k`、重排模型目录与 `--reset`、`RAG_TOOL_TIMEOUT_SECONDS` 与 `query_faq` 不重试。

- [ ] **Step 3: 补 `dev-notes/ch04.md` 阶段记录**

按项目规矩逐阶段追记（本计划执行期间每完成一个任务就写，不许收尾一次性补）：任务号、关键产出、真实运行结果、翻车与返工、用户纠偏。重点记：

- `smoke_hybrid` 的真实输出（BM25 是否命中 F30、中文分词是否生效）；
- 重排模型下载路径、GPU、`smoke_reranker` 分数与延迟；
- `calibrate-rerank` 的正例最低分 / 负例最高分与最终阈值；
- 四策略报告里每桶 MRR 最高策略与 hybrid/rerank 相对 dense 的提升；
- 负例 6/6 拒答与入池 6 行；
- 所有 `--reset`、模型下载等人工步骤。

- [ ] **Step 4: 全量回归**

Run: `uv run pytest -q`
Expected: 全 PASS（数量会从 257 增加；记录实际数）。
Run: `uv run python -m scripts.smoke_llm` / `smoke_db` / `smoke_embedding` / `smoke_milvus` / `smoke_hybrid` / `smoke_reranker`
Expected: 全部退出码 0。
Run: `uv run python -m eval.run_tool_eval` / `run_chat_eval` / `run_prompt_probe` / `run_rag_eval`
Expected: 全部退出码 0（Prompt 与 `query_faq` docstring 都变了，ch02/ch03 的评估必须重跑）。
Run: `uv run python -m eval.run_rag_bench --case full`
Expected: 退出码 0；报告包含四策略 × 五桶数字、生成表、6/6 拒答、入池 6 行。

- [ ] **Step 5: 整分支 code review**

按用户工作方式，用 `superpowers:requesting-code-review` 对 `main..HEAD` 做一次整分支评审；修复发现的问题后重跑全量回归。

- [ ] **Step 6: 提交文档**

```bash
git add README.md CLAUDE.md dev-notes/ch04.md docs/superpowers/plans/2026-10-29-ch04-hybrid-rerank.md
git commit -m "docs(ch04): 同步使用说明、验收结果与开发留痕"
```

- [ ] **Step 7: 交付**

把以下内容汇报给用户：功能演示命令、`pytest` 实际数量与结果、`run_rag_bench --case full` 的报告路径与关键数字、`dev-notes/ch04.md` 路径。**不自行合并 main**；按 `superpowers:finishing-a-development-branch` 的菜单让用户选择合并方式。
