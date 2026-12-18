# ch09 · 可观测性与数据飞轮实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给客服系统接上 Langfuse 全链路可观测与按意图成本统计，建起「三入口入池 → 标准化/查重 → 待审队列 → 审核通过写回知识库」的数据飞轮，并落地定期评估趋势（`eval_runs`）。

**Architecture:** 请求根 span 由 `app/tracing.py` 包住 `graph.astream`，`build_graph` 编译时挂 Langfuse `CallbackHandler`，`classify_intent` 后置写根 span metadata；知识类 `confidence_gate` 改确定性 `evidence_confidence`（ch04 评估集校准阈值）；三入口落池带 `retrieved_chunks` 快照；lifespan 后台 worker 轮询未归并原话，标准化 + 查重后入 `review_queue`；审核通过复用 ch03 原语写知识库；评估流水线复用 ch04 40 题落 `eval_runs`，管理页 `/admin` 展示队列与趋势。

**Tech Stack:** Python 3.12、FastAPI、LangChain/LangGraph、SQLAlchemy 2.x async（MySQL/SQLite 单测）、Langfuse 5.3.0（自部署 v4.99.0）、httpx、pytest/pytest-asyncio（STRICT）、Node DOM 桩（前端验证）。

**Spec:** `docs/superpowers/specs/2026-12-18-ch09-observability-flywheel-design.md`（执行者必须同时读 spec 与本计划）

## Global Constraints

- Python 3.12 + FastAPI + LangChain/LangGraph + SQLAlchemy 2.x 异步；单进程直连上游；不用 `create_react_agent` / `create_agent`；不引中间网关。
- 脚本一律 `uv run python -m <module>`，禁止按路径运行；所有带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`。
- 单测不打真上游、不打真库、不打真网络、不连真 Langfuse/MCP；评估脚本才打真实服务。conftest autouse 必须关掉 tracing / flywheel / eval scheduler。
- `.env` 不进 git；`.env.example` 同步新增配置（Langfuse 三个密钥留空）；不直接改 `main`（当前分支 `ch09-observability-flywheel`）。
- 涉及库/框架/API 用法，先用 Context7 查文档；已核实结论见 spec §3。
- 阈值校准不得拍脑袋；若校准 J ≤ 0 或 DeepSeek 流式 usage 不可用，停下向用户报告，不私自换方案。
- 前端（`static/admin.html` 与聊天页 👎 接线）用 Vibe Coding，不套 TDD / code review；其余任务照 TDD。
- 每个任务结束在 `dev-notes/ch09.md` 追记一段（关键原话 / 关键产出 / 拒绝或纠偏 / 翻车与返工），不许收尾一次性补记。
- 已前置完成（勿重做）：`sql/06_schema.sql` 已应用 MySQL、Langfuse v4.99.0 自部署与冒烟、`langfuse>=5.3.0` 已装、`.env.example` 的 `LANGFUSE_*` 三项、`deploy/langfuse.md`。

## Review Focus

1. **Langfuse 不可达 / SDK 抛错**：对话主路径必须照常完成、不因 tracing 报错或超时失败（Task 7/8 测试：failing client 下 tracing 函数吞异常、`stream_turn` 仍完成）。
2. **写低置信度池失败/超时**：拒答语义与兜底话术不被改变，只 warning 返回 False（Task 3 测试：坏 factory + 快照参数仍不抛）。
3. **👎 时检查点缺失 / turn_id 不匹配 / 旧消息**：快照留空（NULL）但问题仍落池；空问题才 400（Task 6 测试）。
4. **审核通过后向量化失败**：审核状态保持「待审」、本次新建的 pending 块清理掉、可安全重试；复用已有 pending 不删（Task 12/13 测试）。
5. **后台任务异常与关停**：飞轮单条失败退避不写 `matched_review_id`；评估中途失败不写半截 `eval_runs`；lifespan 关闭时两个后台任务都在引擎 dispose 前停掉（Task 11/14/15 测试）。

---

## 文件结构

**新增**

```
app/tracing.py                    app/rag/confidence.py
app/flywheel.py                   app/prompts/flywheel.py
app/repositories/review_queue.py  app/repositories/eval_runs.py
app/routers/feedback.py           app/routers/review.py
app/routers/eval_runs.py          app/eval_scheduler.py
scripts/cost_by_intent.py         scripts/calibrate_evidence_confidence.py
eval/run_eval_pipeline.py         eval/run_ch09_eval.py
eval/ch09_flywheel_samples.jsonl  static/admin.html
tests/test_ch09_models.py         tests/test_repositories_review_queue.py
tests/test_repositories_eval_runs.py
tests/test_evidence_confidence.py tests/test_calibrate_evidence_confidence.py
tests/test_low_confidence_snapshots.py
tests/test_feedback_api.py        tests/test_tracing.py
tests/test_tracing_integration.py tests/test_cost_by_intent.py
tests/test_flywheel_pipeline.py   tests/test_flywheel_worker.py
tests/test_add_reviewed_chunk.py  tests/test_review_api.py
tests/test_eval_pipeline.py       tests/test_eval_scheduler.py
tests/test_eval_runs_api.py       tests/dom/admin_check.mjs
tests/dom/feedback_check.mjs      tests/test_frontend_admin.py
tests/test_frontend_feedback.py
```

**修改**

```
app/config.py .env.example app/models.py app/llm.py
app/agent/graph.py app/agent/streaming.py app/agent/nodes.py app/agent/state.py
app/agent/deps.py app/agent/react.py app/tools/runner.py app/tools/faq.py
app/rag/retrieval.py app/rag/evidence.py app/rag/low_confidence.py app/rag/build.py
app/repositories/low_confidence.py app/repositories/knowledge.py
app/schemas.py app/main.py
tests/conftest.py tests/agent_fakes.py tests/test_config.py
tests/test_agent_retrieval_gate.py tests/test_agent_graph.py
tests/test_agent_streaming.py tests/test_agent_react.py
tests/test_rag_low_confidence.py tests/test_repositories_low_confidence.py
tests/test_evidence.py tests/test_llm.py tests/test_lifespan.py
static/index.html
```

---

### Task 1: ch09 配置、ORM 模型与仓储

**Files:**
- Modify: `app/config.py`（ch07 配置块末尾追加 ch09 字段）
- Modify: `.env.example`（Langfuse 段后追加 ch09 配置段）
- Modify: `app/models.py`（`LowConfidenceQuestion` 加两列；类前新增 `ReviewQueue`、`EvalRun`）
- Modify: `app/repositories/low_confidence.py`
- Create: `app/repositories/review_queue.py`、`app/repositories/eval_runs.py`
- Test: `tests/test_ch09_models.py`、`tests/test_repositories_review_queue.py`、`tests/test_repositories_eval_runs.py`（新建）；`tests/test_config.py`、`tests/test_repositories_low_confidence.py`（修改）

**Interfaces:**
- Consumes: 既有 `BIGINT_ID`、`Base`、`sqlite_session_factory` fixture、`create_conversation`。
- Produces（后续任务依赖）：
  - `settings`: `langfuse_base_url/langfuse_public_key/langfuse_secret_key: str = ""`、`evidence_confidence_threshold: float = 0.5`、`low_confidence_snapshot_top_n: int = 5`、`flywheel_enabled: bool = True`、`flywheel_poll_interval_seconds: float = 3.0`、`flywheel_batch_size: int = 5`、`flywheel_llm_timeout_seconds: float = 15.0`、`flywheel_dedupe_candidate_limit: int = 100`、`eval_schedule_enabled: bool = True`、`eval_schedule_interval_hours: float = 24.0`
  - ORM `ReviewQueue(id, normalized_question, ai_suggested_answer, occurrence_count, review_status, approved_answer, created_at, updated_at)`
  - ORM `EvalRun(id, triggered_by, dataset_size, metrics, created_at)`
  - ORM `LowConfidenceQuestion.retrieved_chunks: list | None`、`matched_review_id: int | None`
  - `insert_low_confidence(session, *, conversation_id, raw_question, source, reason, retrieved_chunks: list[dict] | None = None) -> int`
  - `review_queue` 仓储：
    - `list_queue(session, status: str | None = None, limit: int = 100) -> list[ReviewQueue]`
    - `get_gap(session, gap_id: int) -> ReviewQueue | None`
    - `list_merged_raw(session, gap_id: int) -> list[LowConfidenceQuestion]`
    - `create_gap(session, *, normalized_question: str, ai_suggested_answer: str) -> int`
    - `increment_occurrence(session, gap_id: int) -> None`
    - `create_and_link(session, *, normalized_question: str, ai_suggested_answer: str, low_confidence_id: int) -> int`
    - `merge_and_link(session, *, gap_id: int, low_confidence_id: int) -> None`
    - `mark_approved(session, gap_id: int, *, approved_answer: str, normalized_question: str | None = None) -> None`
    - `mark_rejected(session, gap_id: int) -> None`
  - `eval_runs` 仓储：`insert_eval_run(session, *, triggered_by: str, dataset_size: int, metrics: dict) -> int`；`list_eval_runs(session, limit: int = 30) -> list[EvalRun]`（取最新 N 条后按时间/ID 正序返回）

- [ ] **Step 1: 写失败测试**

`tests/test_ch09_models.py`（示意，覆盖字段/默认值/中文 ENUM/JSON 往返/索引不撞名）：

```python
import pytest
from sqlalchemy import select
from app.models import EvalRun, LowConfidenceQuestion, ReviewQueue


@pytest.mark.asyncio
async def test_review_queue_orm_roundtrip(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        row = ReviewQueue(normalized_question="支持货到付款吗", ai_suggested_answer="暂不支持")
        s.add(row); await s.commit()
        assert row.review_status == "待审" and row.occurrence_count == 1
        assert row.created_at is not None


@pytest.mark.asyncio
async def test_eval_run_orm_roundtrip(sqlite_session_factory):
    async with sqlite_session_factory() as s:
        row = EvalRun(triggered_by="手动", dataset_size=40, metrics={"recall_at_5": 0.8})
        s.add(row); await s.commit()
        assert row.metrics == {"recall_at_5": 0.8} and row.created_at is not None
```

`tests/test_repositories_low_confidence.py` 追加：

```python
@pytest.mark.asyncio
async def test_insert_with_retrieved_chunks_json(sqlite_session_factory):
    snap = [{"chunk_id": 1, "section_path": None, "question": "q", "answer": "a",
             "score": 0.1, "rerank_score": 0.2}]
    async with sqlite_session_factory() as s:
        rid = await insert_low_confidence(
            s, conversation_id=None, raw_question="问题", source="self_check",
            reason="r", retrieved_chunks=snap,
        )
        row = await s.get(LowConfidenceQuestion, rid)
        assert row.retrieved_chunks == snap and row.matched_review_id is None
```

`tests/test_repositories_review_queue.py`（新文件）至少覆盖：
- `create_and_link`：插 gap、`occurrence_count==1/待审`、原始 low_confidence 行 `matched_review_id==gap_id`；返回 id。
- `merge_and_link`：已有 gap 上 `occurrence_count` 1→2，低置信行指向 gap，不新建行。
- `list_merged_raw(gap_id)` 只返回该 gap 指向的原话，按 id 升序。
- `mark_approved` 写 `approved_answer` 与可选 `normalized_question`、状态「通过」；`mark_rejected` 状态「驳回」。
- `list_queue(status="待审")` 过滤并倒序；`get_gap` 不存在返回 None。

`tests/test_repositories_eval_runs.py`（新文件）：
- `insert_eval_run` 落行、返回 id、`triggered_by` 中文枚举可读回。
- 插 3 行后 `list_eval_runs(limit=2)` 返回最新 2 行且按 `id`/时间正序。

`tests/test_config.py` 追加：

```python
def test_ch09_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.evidence_confidence_threshold == 0.5
    assert s.low_confidence_snapshot_top_n == 5
    assert s.flywheel_poll_interval_seconds == 3.0
    assert s.flywheel_dedupe_candidate_limit == 100
    assert s.eval_schedule_interval_hours == 24.0
    assert s.langfuse_base_url == ""
```

- [ ] **Step 2: 跑测试确认失败（ImportError / 缺字段）**

Run: `uv run pytest tests/test_ch09_models.py tests/test_config.py -q`
Expected: FAIL（`cannot import name 'ReviewQueue'` / `AttributeError` 等）。

- [ ] **Step 3: 实现**

- `app/config.py` 追加 §13.1 表中全部字段（带中文注释；`evidence_confidence_threshold: float = 0.5` 注释注明「Task 2 校准后替换」）。
- `.env.example` 追加 ch09 段：`EVIDENCE_CONFIDENCE_THRESHOLD=0.5`、`LOW_CONFIDENCE_SNAPSHOT_TOP_N=5`、`FLYWHEEL_ENABLED=true`、`FLYWHEEL_POLL_INTERVAL_SECONDS=3`、`FLYWHEEL_BATCH_SIZE=5`、`FLYWHEEL_LLM_TIMEOUT_SECONDS=15`、`FLYWHEEL_DEDUPE_CANDIDATE_LIMIT=100`、`EVAL_SCHEDULE_ENABLED=true`、`EVAL_SCHEDULE_INTERVAL_HOURS=24`；每项带中文注释。
- `app/models.py`：
  - `ReviewQueue`（`__tablename__="review_queue"`；`review_status` 用 `Enum("待审","通过","驳回", name="review_status")`，`default="待审"`；`occurrence_count` default 1；`created_at`/`updated_at` server_default `func.now()`，`updated_at` 加 `onupdate=func.now()`；`__table_args__=(Index("idx_review_queue_status","review_status"),)`）。
  - `EvalRun`（`__tablename__="eval_runs"`；`triggered_by` `Enum("定时","手动", name="eval_triggered_by")` default "定时"；`metrics` JSON；`__table_args__=(Index("idx_eval_runs_created_at","created_at"),)`）。
  - `LowConfidenceQuestion` 加 `retrieved_chunks`（`JSON`, nullable）与 `matched_review_id`（`BIGINT_ID`, `ForeignKey("review_queue.id", ondelete="SET NULL")`, nullable）；`__table_args__` 追加 `Index("idx_lcq_matched_review_id","matched_review_id")`（SQLite 索引名全局唯一，不要复用 `idx_created_at`）。
- `app/repositories/low_confidence.py`：`insert_low_confidence` 加 `retrieved_chunks` 参数并传给 ORM fixture；`_ALLOWED_SOURCES` 本任务不动（Task 3 改）。
- `review_queue.py` 仓储：按 Interfaces 实现，写函数自带 `await session.commit()`；`create_and_link` / `merge_and_link` 内两步写在同一事务提交（先更新/插入 gap，再 `await session.get(LowConfidenceQuestion, low_confidence_id)` 置 `matched_review_id`，再 commit）。
- `eval_runs.py` 仓储：`list_eval_runs` 用 `select(EvalRun).order_by(EvalRun.id.desc()).limit(limit)` 后 `list(reversed(rows))`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_ch09_models.py tests/test_repositories_low_confidence.py tests/test_repositories_review_queue.py tests/test_repositories_eval_runs.py tests/test_config.py -q`
Expected: PASS。顺手跑 `uv run pytest tests/test_db.py -q` 确认 `Base.metadata.create_all` 对 SQLite 无索引名冲突。

- [ ] **Step 5: 提交**

```bash
git add app/config.py .env.example app/models.py app/repositories/low_confidence.py app/repositories/review_queue.py app/repositories/eval_runs.py tests/test_ch09_models.py tests/test_repositories_review_queue.py tests/test_repositories_eval_runs.py tests/test_repositories_low_confidence.py tests/test_config.py dev-notes/ch09.md
git commit -m "feat(ch09): 配置、review_queue/eval_runs 模型与仓储"
```

---

### Task 2: `evidence_confidence` 纯函数 + 校准脚本 + 阈值落地

**Files:**
- Create: `app/rag/confidence.py`、`scripts/calibrate_evidence_confidence.py`
- Test: `tests/test_evidence_confidence.py`、`tests/test_calibrate_evidence_confidence.py`（新建）
- Modify: `app/config.py`、`.env.example`（阈值写成实测值）、本机 `.env`（可选填同一值）

**Interfaces:**
- Consumes: `RetrievedChunk`、`settings.evidence_confidence_threshold`、`eval.run_rag_bench.load_items/load_plan_cache/build_plans`、`app.rag.retrieval.retrieve/Strategy`、`app.rag.query_understanding.build_query_plan`。
- Produces：
  - 常量 `EVIDENCE_COUNT_RATIO = 0.5`、`EVIDENCE_COUNT_CAP = 3`、`W_TOP1 = 0.5`、`W_COUNT = 0.25`、`W_MARGIN = 0.25`
  - `@dataclass(frozen=True) EvidenceConfidence(score, top1, top2, effective_count, count_score, margin, threshold)`
  - `compute_evidence_confidence(hits: Sequence[RetrievedChunk], *, threshold: float | None = None) -> EvidenceConfidence`
  - `describe_confidence(conf: EvidenceConfidence) -> str`：`evidence_confidence={score:.3f} {">=" if score >= threshold else "<"} 阈值 {threshold:.3f}（top1={top1:.3f}, 有效证据={effective_count}, 分差={margin:.3f}）`
  - `scripts.calibrate_evidence_confidence`：`select_threshold(scores: Sequence[float], labels: Sequence[bool], *, step: float = 0.01) -> ThresholdChoice`（`labels=True` 为正例；按 max J → min FPR → max threshold 选；dataclass 字段 `threshold/tpr/fpr/youden_j`）；CLI。

- [ ] **Step 1: 写失败测试**

`tests/test_evidence_confidence.py`：

```python
import pytest
from app.rag.confidence import (
    EvidenceConfidence, compute_evidence_confidence, describe_confidence,
)
from app.rag.retrieval import RetrievedChunk


def _hit(rerank_score, chunk_id=1):
    return RetrievedChunk(
        chunk_id=chunk_id, score=0.5, rerank_score=rerank_score,
        category="c", questions="q", answer="a",
        section_path=None, content_type=None, is_key_clause=False,
    )


def test_empty_hits_all_zero():
    c = compute_evidence_confidence([], threshold=0.5)
    assert (c.score, c.top1, c.effective_count, c.count_score, c.margin) == (0.0, 0.0, 0, 0.0, 0.0)
    assert c.threshold == 0.5


def test_formula_exact_values():
    c = compute_evidence_confidence([_hit(0.8), _hit(0.6, 2), _hit(0.4, 3), _hit(0.2, 4)], threshold=0.5)
    assert c.top1 == pytest.approx(0.8)
    assert c.top2 == pytest.approx(0.6)
    assert c.effective_count == 3 and c.count_score == pytest.approx(1.0)
    assert c.margin == pytest.approx(0.25)
    assert c.score == pytest.approx(0.5 * 0.8 + 0.25 * 1.0 + 0.25 * 0.25)


def test_single_hit_margin_is_one():
    c = compute_evidence_confidence([_hit(0.8)], threshold=0.5)
    assert c.margin == 1.0 and c.effective_count == 1
    assert c.score == pytest.approx(0.5 * 0.8 + 0.25 / 3 + 0.25)


def test_zero_top1_or_no_scores_scores_zero():
    assert compute_evidence_confidence([_hit(0.0), _hit(0.0, 2)], threshold=0.1).score == 0.0
    assert compute_evidence_confidence([_hit(None)], threshold=0.1).score == 0.0


def test_describe_confidence_format():
    c = compute_evidence_confidence([_hit(0.8)], threshold=0.9)
    text = describe_confidence(c)
    assert text.startswith("evidence_confidence=") and "< 阈值 0.900" in text
    assert "top1=0.800" in text and "有效证据=1" in text
```

`tests/test_calibrate_evidence_confidence.py`：

```python
from scripts.calibrate_evidence_confidence import select_threshold


def test_select_threshold_max_youden_and_tie_breaks():
    scores = [0.9, 0.8, 0.7, 0.3, 0.2]
    labels = [True, True, True, False, False]
    choice = select_threshold(scores, labels, step=0.1)
    assert choice.threshold == 0.7
    assert choice.tpr == 1.0 and choice.fpr == 0.0 and choice.youden_j == 1.0


def test_tie_prefers_lower_fpr():
    # t=0.1: TPR=1, FPR=1 (J=0)；t=0.6: TPR=0, FPR=0 (J=0) → 并列选 FPR 更低（t=0.6）
    choice = select_threshold([0.7, 0.2], [True, False], step=0.1)
    assert choice.fpr <= choice.tpr and choice.youden_j == 0.0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_evidence_confidence.py tests/test_calibrate_evidence_confidence.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `app/rag/confidence.py`：按 spec §7.1 实现（`scores` 仅取非空 `rerank_score`；无 scores 或 `top1 <= 0` 直接返回全 0、`threshold` 仍填；`effective_count` 为 `scores` 中 `>= top1 * 0.5` 的条数；`margin=min(max((top1-top2)/top1,0),1)`；`score=clamp(0.5*top1+0.25*count_score+0.25*margin,0,1)`；`threshold` 缺省取 `settings.evidence_confidence_threshold`）。
- `scripts/calibrate_evidence_confidence.py`：
  - `select_threshold` 扫描 `round(i*step, 2)`（i=0..int(round(1/step))）；`passed = score >= threshold`；`tpr = 正例通过率`、`fpr = 负例通过率`、`youden_j = tpr - fpr`；选 max J，并列 min FPR，再并列 max threshold。
  - `async def calibrate() -> dict`：`load_items()`（40 题）；`load_plan_cache()` 匹配每题 query（任一版本命中即可），缺失的用 `build_query_plan` 补并 `write_plan_cache`；每题 `await retrieve(query, strategy=Strategy.HYBRID_RERANK, top_k=10, category=item.get("category"), plan=plan)` 得 hits，`compute_evidence_confidence(hits, threshold=0.0).score`；labels=`bool(item["answerable"])`；`select_threshold`；再算选定阈值下混淆矩阵与分桶（A–E）通过率。
  - 写 `eval/results/ch09-confidence-calibration.json`（`Path.mkdir(parents=True, exist_ok=True)`）；打印阈值、混淆矩阵、分桶表。`main()`：`sys.stdout.reconfigure(encoding="utf-8")`；未配置 RAG/服务报清晰错误退出 1；若 `youden_j <= 0` 打印醒目警告并退出码 2（执行者此时停下报告用户，不硬改阈值）。
- **跑校准（真服务任务）**：Milvus/Ollama/MySQL 就绪；无 CUDA 时 `RERANK_DEVICE=cpu uv run python -m scripts.calibrate_evidence_confidence`。把输出阈值写进 `app/config.py` 默认值 + `.env.example` 的 `EVIDENCE_CONFIDENCE_THRESHOLD`（注释附校准日期与矩阵摘要），本地 `.env` 同步；把混淆矩阵、分桶通过率、选定阈值记入 `dev-notes/ch09.md`。若 J ≤ 0：停下报告用户。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_evidence_confidence.py tests/test_calibrate_evidence_confidence.py -q`
Expected: PASS。校准后复跑 `uv run pytest tests/test_config.py -q`（若 Task 1 的默认值断言写了 0.5，更新为校准值）。

- [ ] **Step 5: 提交**

```bash
git add app/rag/confidence.py scripts/calibrate_evidence_confidence.py tests/test_evidence_confidence.py tests/test_calibrate_evidence_confidence.py app/config.py .env.example tests/test_config.py dev-notes/ch09.md
git commit -m "feat(ch09): evidence_confidence 计算、校准脚本与实测阈值"
```

---

### Task 3: 召回快照与三入口落池

**Files:**
- Modify: `app/rag/evidence.py`、`app/rag/low_confidence.py`、`app/repositories/low_confidence.py`、`app/tools/faq.py`
- Test: `tests/test_evidence.py`（追加）、`tests/test_low_confidence_snapshots.py`（新建）、`tests/test_rag_low_confidence.py`、`tests/test_repositories_low_confidence.py`（改既有 `user_feedback` 非法断言）

**Interfaces:**
- Consumes: `RetrievedChunk`、`settings.low_confidence_snapshot_top_n`、`insert_low_confidence(..., retrieved_chunks=...)`。
- Produces：
  - `snapshot_hits(hits: Sequence[RetrievedChunk], limit: int) -> list[dict]`：前 `limit` 条，键固定 `chunk_id/section_path/question/answer/score/rerank_score`（原样值，不截断）。
  - `record_low_confidence(*, raw_question, source, reason, conversation_id, retrieved_chunks: list[dict] | None = None, session_factory=None) -> bool`；`ALLOWED_SOURCES` 含 `"user_feedback"`；仓储 `_ALLOWED_SOURCES` 同上。
  - `query_faq`：not_found 落池 `retrieved_chunks=[]`；refused 落池 `retrieved_chunks=snapshot_hits(decision.hits, settings.low_confidence_snapshot_top_n)`。

- [ ] **Step 1: 写失败测试**

`tests/test_evidence.py` 追加 `snapshot_hits` 测试（构造带 section_path 的 hits，断言键集合与顺序、limit 截断、原文字段原样不截断）。

`tests/test_rag_low_confidence.py`：
- `test_invalid_source_raises_value_error` 把 `"user_feedback"` 改成 `"bogus_source"`；
- 新增 `test_user_feedback_allowed_and_snapshot_saved`：`source="user_feedback"` + `retrieved_chunks=[...]` 返回 True，读回 `row.retrieved_chunks == [...]`；
- 新增 `test_snapshot_write_failure_returns_false`：坏 `session_factory` + `retrieved_chunks=[...]` 仍返回 False 不抛（Review Focus 2）。

`tests/test_repositories_low_confidence.py` 同步把 `user_feedback` 非法断言换成 `"bogus_source"`，并加 `user_feedback` 可写入断言。

`tests/test_low_confidence_snapshots.py`（新文件，monkeypatch `app.tools.faq` 上的 `build_query_plan/retrieve/assess_evidence/record_low_confidence`）：
- `not_found`（hits=[]）→ `record_low_confidence` 收到 `source="retrieval_low_conf", retrieved_chunks=[]`，抛 `ToolNotFound`。
- `refused`（assess 返回 `EvidenceDecision(status="refused", reason="证据不足", hits=[hit], source="self_check")`）→ 收到 `source="self_check"` 且 `retrieved_chunks` 为快照（含 `chunk_id/question/answer/rerank_score`），抛 `ToolRefusal`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_evidence.py tests/test_low_confidence_snapshots.py tests/test_rag_low_confidence.py tests/test_repositories_low_confidence.py -q`
Expected: FAIL（`snapshot_hits` 不存在 / `user_feedback` 仍被拒）。

- [ ] **Step 3: 实现**

- `app/rag/evidence.py` 增加 `snapshot_hits`（`hits[:limit]`，按 spec §8.1 固定六个键）。
- `app/rag/low_confidence.py`：`ALLOWED_SOURCES = frozenset({"retrieval_low_conf","self_check","user_feedback"})`；`record_low_confidence` 加 `retrieved_chunks` 参数并传给 `insert_low_confidence`。
- `app/repositories/low_confidence.py`：`_ALLOWED_SOURCES` 加 `"user_feedback"`。
- `app/tools/faq.py`：not_found 分支加 `retrieved_chunks=[]`；refused 分支加 `retrieved_chunks=snapshot_hits(decision.hits, settings.low_confidence_snapshot_top_n)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_evidence.py tests/test_low_confidence_snapshots.py tests/test_rag_low_confidence.py tests/test_repositories_low_confidence.py tests/test_tools_db.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/rag/evidence.py app/rag/low_confidence.py app/repositories/low_confidence.py app/tools/faq.py tests/test_evidence.py tests/test_low_confidence_snapshots.py tests/test_rag_low_confidence.py tests/test_repositories_low_confidence.py dev-notes/ch09.md
git commit -m "feat(ch09): 低置信度落池召回快照与 user_feedback 入口"
```

---

### Task 4: 知识类闸门升级为确定性 `evidence_confidence`

**Files:**
- Modify: `app/agent/nodes.py`（`Nodes.confidence_gate`）、`app/agent/deps.py`（移除 `assess`）
- Test: `tests/agent_fakes.py`、`tests/test_agent_retrieval_gate.py`、`tests/test_agent_graph.py`（改受影响的 assess 注入用例）

**Interfaces:**
- Consumes: `compute_evidence_confidence` / `describe_confidence`（Task 2）、`snapshot_hits`（Task 3）、`settings.evidence_confidence_threshold`、`settings.low_confidence_snapshot_top_n`。
- Produces：`Nodes.confidence_gate` 新语义（知识类：无 hits→`not_found`；分数 < 阈值→`refused`；≥→`ok`；退款 `refund_order + hits`→`ok` 不算分；`retrieval_error`→`error`）；`stage` 事件含 `evidence_confidence: float | None`；`AgentDeps` 不再有 `assess` 字段。

- [ ] **Step 1: 写失败测试（改写 `tests/test_agent_retrieval_gate.py` 与 `tests/agent_fakes.py`）**

- `tests/agent_fakes.py::make_deps` 移除 `assess` 参数与 `_assess_ok`（如仍有其他测试引用，改为相应新依赖）。
- `tests/test_agent_retrieval_gate.py` 至少覆盖（`monkeypatch.setattr(settings, "evidence_confidence_threshold", 0.5)`）：
  1. `retrieve_knowledge` 成功返回 `{"candidates": [asdict(chunk)], "retrieval_error": None, "retrieval_snapshot": [<snapshot entry>]}`（Task 5 才改节点返回值时，此处先只断言 candidates/retrieval_error；snapshot 断言在 Task 5 加）。
  2. 高分配送（如 `[0.9, 0.85]`）→ `update["gate_status"] == "ok"`，`evidence`/`citations` 生成，`stage` 事件有 `evidence_confidence >= 0.5`。
  3. 低分配送（如 `[0.1, 0.05]`）→ `update["gate_status"] == "refused"`，`record_low_confidence` 被调用且 `source="retrieval_low_conf"`、`reason` 含 `"evidence_confidence="` 与 `"< 阈值"`、`retrieved_chunks` 非空且首项 `chunk_id` 对应 hits[0]；`citations == []`。
  4. 无 hits → `gate_status == "not_found"`，`record_low_confidence` 收到 `retrieved_chunks=[]`、`reason` 含 `"无命中"`。
  5. `retrieval_error` → `gate_status == "error"` 且 `record_low_confidence` 未被调用。
  6. 退款路径 `{"refund_order": {...}, "candidates": [低分 chunk]}` → 仍 `gate_status == "ok"`（不因低分被拦）。
- `tests/test_agent_graph.py` 里给 `Nodes` 注入 `assess` 的用例：改为注入新阈值/分配送或删除无意义的自评注入；确保全图测试通过。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_retrieval_gate.py -q`
Expected: FAIL（仍走 `assess` 旧逻辑 / `AgentDeps` 签名不符）。

- [ ] **Step 3: 实现**

- `app/agent/deps.py`：删 `assess` 字段、`default_assess` / 装配里的 `assess=assess` 与 import（保持其它依赖不变）。
- `app/agent/nodes.py::confidence_gate`：
  - `retrieval_error` 分支原样（`stage(... gate="error", candidates=0)`）。
  - 收集 `hits = [RetrievedChunk(**c) for c in state.get("candidates", [])]`。
  - `order and hits` → 原退款 ok 分支（`EvidenceDecision` 等价结果：直接 `citations = build_citations(hits)`、`evidence`、SSE citations、`stage(... gate="ok", candidates=len(hits))`；返回 `gate_status="ok"`, `gate_reason="退款子流程：..."`, `evidence`, `citations`；`evidence_confidence` 事件字段为 None）。
  - 无 hits → `gate_status="not_found"`, `gate_reason="hybrid_rerank 无命中"`；`await self._deps.record_low_confidence(raw_question=question, source="retrieval_low_conf", reason=..., conversation_id=..., retrieved_chunks=[])`；返回 `evidence=None, citations=[]`。
  - 否则 `conf = compute_evidence_confidence(hits)`；`reason = describe_confidence(conf)`：
    - `conf.score < conf.threshold` → `gate_status="refused"`；`record_low_confidence(..., source="retrieval_low_conf", reason=reason, conversation_id=..., retrieved_chunks=snapshot_hits(hits, settings.low_confidence_snapshot_top_n))`；返回 `evidence=None, citations=[]`。
    - 否则 ok：`citations = build_citations(hits)`、emit `citations` 事件、返回 `gate_status="ok"`, `gate_reason=reason`, `evidence=render_evidence(citations)`, `citations=payload`。
  - 所有分支 `self._stage("confidence_gate", turn=turn, gate=..., candidates=len(hits), evidence_confidence=<conf.score or None>)`。
  - 兜底话术仍由 `fallback_reply` 依据 `gate_status == "error"` 分流，不改。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_agent_retrieval_gate.py tests/test_agent_graph.py tests/test_agent_refund_flow.py tests/test_confirm_flow.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/agent/nodes.py app/agent/deps.py tests/agent_fakes.py tests/test_agent_retrieval_gate.py tests/test_agent_graph.py dev-notes/ch09.md
git commit -m "feat(ch09): 知识类置信度闸升级为 evidence_confidence 阈值判定"
```

---

### Task 5: `retrieval_snapshot` 状态与 `query_faq` 快照回带

**Files:**
- Modify: `app/agent/state.py`、`app/agent/nodes.py`（`resolve_coreference` / `retrieve_knowledge` / `retrieve_policy`）、`app/tools/runner.py`（`TurnArtifacts`）、`app/tools/faq.py`、`app/agent/react.py`（agent 节点返回）
- Test: `tests/test_agent_retrieval_gate.py`、`tests/test_agent_react.py`、`tests/test_retrieval_snapshot_state.py`（新建）

**Interfaces:**
- Consumes: `snapshot_hits`（Task 3）、`settings.low_confidence_snapshot_top_n`、`TurnArtifacts`、`current_turn_artifacts`。
- Produces：
  - `ChatState.retrieval_snapshot: list[dict] | None`
  - `TurnArtifacts.retrieval_snapshot: list[dict] | None = None`
  - `resolve_coreference` 每轮入口清空 `candidates/citations/retrieval_snapshot/retrieval_error`
  - `retrieve_knowledge` / `retrieve_policy` 成功返回值含 `retrieval_snapshot = snapshot_hits(hits, ...)`（空 hits 为 `[]`；异常分支不覆盖，保持 None）
  - `query_faq` 在 `retrieve` 返回后写入 `artifacts.retrieval_snapshot = snapshot_hits(hits, settings.low_confidence_snapshot_top_n)`（ok/refused/not_found 都写）
  - `agent` 节点返回的 state 更新若 `artifacts.retrieval_snapshot is not None` 则含 `"retrieval_snapshot"`。

- [ ] **Step 1: 写失败测试**

`tests/test_agent_retrieval_gate.py` 更新：
- `test_retrieve_knowledge_stores_dict_candidates` 断言现在等于 `{"candidates": [asdict(chunk)], "retrieval_error": None, "retrieval_snapshot": snapshot_hits([chunk], settings.low_confidence_snapshot_top_n)}`。
- 新增 `test_retrieve_knowledge_empty_hits_snapshot_is_empty_list`：retrieve 返回 `[]` → `retrieval_snapshot == []`。
- 新增 `test_retrieve_policy_also_records_snapshot`（带 `refund_order`、`resolved_query`、monkeypatch `expand_queries`/`retrieve_multi` 返回 `[chunk]`）→ 返回含 `retrieval_snapshot` 首项 `chunk_id`。

`tests/test_retrieval_snapshot_state.py`（新文件）：
- `resolve_coreference`（fake deps）返回更新包含 `candidates == []`, `citations == []`, `retrieval_snapshot is None`, `retrieval_error is None`（normal 分支与 resume 分支都查；参考既有 `tests/test_agent_coref_node.py` 构造）。
- `query_faq` 有 hits 时（monkeypatch 检索 + assess 返回 ok）在 `current_turn_artifacts` 里写入 `retrieval_snapshot`；无 hits（not_found）写 `[]`。
- `agent` 节点（参考 `tests/test_agent_react.py` 用 `FakeToolModel` 调 `query_faq` 或直接构造 artifacts）返回的 state 更新含 `retrieval_snapshot`；若 artifacts 原本为 None 则返回字典不含该键。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_retrieval_gate.py tests/test_retrieval_snapshot_state.py -q`
Expected: FAIL（缺字段 / 断言不匹配）。

- [ ] **Step 3: 实现**

- `app/agent/state.py`：`ChatState` 加 `retrieval_snapshot: list[dict[str, Any]] | None`。
- `app/agent/nodes.py::resolve_coreference`：构造 `cleared = {"candidates": [], "citations": [], "retrieval_snapshot": None, "retrieval_error": None}`，在它的每个 `return` 的更新字典里合并 `cleared`（含正常轮、resume 轮、异常兜底轮）。
- `retrieve_knowledge`：成功 return 加 `"retrieval_snapshot": snapshot_hits(hits, settings.low_confidence_snapshot_top_n)`；异常 return 加 `"retrieval_snapshot": None`。
- `retrieve_policy`：成功 return 加 `"retrieval_snapshot": snapshot_hits(hits, settings.low_confidence_snapshot_top_n)`；异常 return 加 `"retrieval_snapshot": None`。
- `app/tools/runner.py`：`TurnArtifacts` 加 `retrieval_snapshot: list[dict] | None = None`。
- `app/tools/faq.py`：`hits = await retrieve(...)` 之后、`assess_evidence` 之前：
  ```python
  artifacts = current_turn_artifacts.get()
  if artifacts is not None:
      artifacts.retrieval_snapshot = snapshot_hits(hits, settings.low_confidence_snapshot_top_n)
  ```
  （后面 ok 分支已有的 `artifacts.citations = citations` 保留。）
- `app/agent/react.py`：在 agent 节点每个构造最终 state 更新的 `return` 处，若 `artifacts.retrieval_snapshot is not None`，把 `"retrieval_snapshot": artifacts.retrieval_snapshot` 并入返回字典（写一个局部 helper `def _with_snapshot(update, artifacts)` 统一处理）。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_agent_retrieval_gate.py tests/test_agent_react.py tests/test_retrieval_snapshot_state.py tests/test_confirm_flow.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/agent/state.py app/agent/nodes.py app/tools/runner.py app/tools/faq.py app/agent/react.py tests/test_agent_retrieval_gate.py tests/test_agent_react.py tests/test_retrieval_snapshot_state.py dev-notes/ch09.md
git commit -m "feat(ch09): 检索快照进 state 与 query_faq 回带"
```

---

### Task 6: 👎 后端接口、`done` 带 `turn_id` 与 resume 字段

**Files:**
- Modify: `app/schemas.py`（`FeedbackRequest`）、`app/agent/streaming.py`、`app/routers/chat.py`（`ResumeTurn`/`_resume_dep`/`resume`）、`app/main.py`（挂 feedback router）
- Create: `app/routers/feedback.py`
- Test: `tests/test_feedback_api.py`（新建）、`tests/test_agent_streaming.py`（追加）

**Interfaces:**
- Consumes: `insert_low_confidence`（Task 1，带 `retrieved_chunks`）、`get_for_user`、`get_agent_graph`、`ChatState.retrieval_snapshot`（Task 5）。
- Produces：
  - `FeedbackRequest(conversation_id: int, user_id: str, turn_id: str, rating: Literal["up","down"], question: str)`
  - `POST /api/feedback` → `{"recorded": false}`（up）/ `{"recorded": true, "pool_id": int}`（down）
  - `done` SSE payload 增加 `"turn_id": str`
  - `ResumeTurn(conversation_id, session_id, decision, user_id, turn_id)`；`stream_resume(graph, conversation_id, session_id, decision, queue, *, user_id="", turn_id=None)`

- [ ] **Step 1: 写失败测试**

`tests/test_feedback_api.py`（直接用 sqlite_session_factory 调 `feedback.create_feedback`，`graph` 用带 `async def aget_state(config)` 的假对象；state 用 `types.SimpleNamespace(values={...})`）：

```python
@pytest.mark.asyncio
async def test_down_uses_state_question_and_snapshot(sqlite_session_factory):
    # 先 create_conversation；state.values = {"turn_id": "T1", "user_message": "原话",
    #   "retrieval_snapshot": [{"chunk_id": 1, ...}]}
    # 调 create_feedback(FeedbackRequest(..., turn_id="T1", rating="down", question="请求里的"),
    #   session=session, graph=FakeGraph(state))
    # 断言返回 recorded True；读 low_confidence_questions：source=="user_feedback",
    # raw_question=="原话", retrieved_chunks==snapshot, conversation_id==cid,
    # reason=="用户反馈未解决（👎）"
```

其余用例（同上模式）：
- `test_down_no_retrieval_turn_snapshot_null`（state 匹配但 `retrieval_snapshot=None` → 落库 `retrieved_chunks is None`）。
- `test_down_turn_mismatch_uses_request_question_and_null_snapshot`（state.turn_id 不同）。
- `test_down_checkpoint_error_still_records`（`aget_state` 抛 RuntimeError → 仍落池，快照 None）。
- `test_up_records_nothing`（返回 `{"recorded": False}`，池行数 0）。
- `test_foreign_conversation_404`（会话不存在或属于别的 user → `HTTPException.status_code == 404`）。
- `test_blank_question_without_state_match_400`（`question="   "` 且 state 不匹配 → 400）。
- `test_checkpoint_error_best_effort` 已含。

`tests/test_agent_streaming.py` 追加：
- `done` 事件含 `"turn_id": <TurnInput.turn_id>`；
- `stream_resume` 传入 `turn_id="T-orig"` 时 done 也带 `"turn_id": "T-orig"`；`_resume_dep` 从检查点 state 取原 turn_id（用 fake graph snapshot 断言 `ResumeTurn.turn_id == "T-orig"`），state 无 turn_id 时回退为 `resume-...` 前缀。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_feedback_api.py tests/test_agent_streaming.py -q`
Expected: FAIL（路由/字段不存在）。

- [ ] **Step 3: 实现**

- `app/schemas.py`：加 `FeedbackRequest`（`rating: Literal["up","down"]`；`question: str`）。引入 `Literal`。
- `app/routers/feedback.py`：
  ```python
  router = APIRouter()

  @router.post("/api/feedback")
  async def create_feedback(
      req: FeedbackRequest,
      session: AsyncSession = Depends(get_session),
      graph: CompiledStateGraph = Depends(get_agent_graph),
  ) -> dict:
  ```
  流程严格按 spec §8.4：`get_for_user` 404；`rating=="up"` → `{"recorded": False}`；读 `graph.aget_state({"configurable": {"thread_id": str(req.conversation_id)}})`（异常 log warning 后 state=None）；`values = getattr(state, "values", None) or {}`；`state_match = values.get("turn_id") == req.turn_id`；`raw_question = (values.get("user_message") or "").strip()` if state_match else ""，为空退回 `req.question.strip()`，仍为空 `HTTPException(400, "问题不能为空")`；`snapshot = values.get("retrieval_snapshot")` if state_match and isinstance(..., list) else None；`insert_low_confidence(session, conversation_id=req.conversation_id, raw_question=raw_question, source="user_feedback", reason="用户反馈未解决（👎）", retrieved_chunks=snapshot)`（`SQLAlchemyError` → 503）；返回 `{"recorded": True, "pool_id": pool_id}`。
- `app/main.py`：`from app.routers import feedback` + `app.include_router(feedback.router)`。
- `app/agent/streaming.py`：`_stream_graph` 的 done payload 加 `"turn_id": turn_id`；`stream_resume` 加关键字参数 `user_id: str = ""`、`turn_id: str | None = None`；`resolved_turn_id = turn_id or f"resume-{uuid.uuid4().hex}"` 传进 `_stream_graph`。
- `app/routers/chat.py`：`ResumeTurn` 加 `user_id: str`、`turn_id: str`；`_resume_dep` 在 `snapshot` 读完后取 `orig = (snapshot.values or {}).get("turn_id") if snapshot and snapshot.values else None`，`turn_id = orig or f"resume-{uuid.uuid4().hex}"`；`resume` 调 `stream_resume(..., user_id=turn.user_id, turn_id=turn.turn_id)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_feedback_api.py tests/test_agent_streaming.py tests/test_chat_router.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/schemas.py app/routers/feedback.py app/main.py app/agent/streaming.py app/routers/chat.py tests/test_feedback_api.py tests/test_agent_streaming.py dev-notes/ch09.md
git commit -m "feat(ch09): 👎 反馈落池接口、done 带 turn_id 与 resume 原轮编号"
```

---

### Task 7: Langfuse tracing 基础设施

**Files:**
- Create: `app/tracing.py`
- Modify: `app/agent/graph.py`、`app/llm.py`、`tests/conftest.py`（autouse 关 tracing）
- Test: `tests/test_tracing.py`（新建）、`tests/test_llm.py`（追加）

**Interfaces:**
- Consumes: `settings.langfuse_base_url/langfuse_public_key/langfuse_secret_key`；`langfuse.Langfuse`、`langfuse.propagate_attributes`、`langfuse.langchain.CallbackHandler`。
- Produces：
  - `tracing_enabled() -> bool`：三项设置都非空。
  - `get_langfuse_handler() -> Any | None`：未启用 → None；启用时懒创建单例 handler（经 `_make_handler()`，便于测试 monkeypatch）。
  - `@contextmanager turn_trace(*, user_id: str, conversation_id: int, turn_id: str, input: Any = None) -> Iterator[Any | None]`
  - `update_trace_metadata(**fields: Any) -> None`
  - `class SpanHandle`（`update(*, output=..., metadata=..., level=..., status_message=...)` 空实现 for no-op）
  - `@contextmanager trace_span(name: str, input: Any = None, *, metadata: dict[str, Any] | None = None) -> Iterator[SpanHandle]`（无活跃 `turn_trace` 时 no-op；异常标 ERROR 再重抛）
  - `flush_tracing() -> None`
  - 内部可 monkeypatch 点：`_get_client()`、`_make_handler()`、模块属 `propagate_attributes`。
  - `ChatOpenAI(..., stream_usage=True)`（`app/llm.py::get_chat_model`）。

- [ ] **Step 1: 写失败测试**

`tests/test_tracing.py`：
- `test_disabled_when_keys_missing(monkeypatch)`：清空三项 settings → `tracing_enabled() is False`、`get_langfuse_handler() is None`、`with turn_trace(...) as span: assert span is None`、`trace_span` no-op、`update_trace_metadata` 不报错。
- `test_turn_trace_updates_metadata_full_dict(monkeypatch)`：设三项 keys；用假 client/假 span/假 `propagate_attributes`（nullcontext 记录 kwargs）替换 monkeypatch 点。断言 `turn_trace` 里调用 `update_trace_metadata(intent="商品咨询", intent_confidence=0.9)` 后：
  - 进入时 `propagate_attributes` 收到 `user_id/session_id=str(conversation_id)/trace_name="chat_turn"`；
  - `start_as_current_observation` 收到 `as_type="span", name="chat_turn", input=..., metadata={"conversation_id":..., "turn_id":...}`；
  - 两次更新后假 span 最后一次 `update(metadata=...)` 同时含 `conversation_id/turn_id/intent/intent_confidence`（合并完整字典）；
  - 退出后 ContextVar 重置（再调 `update_trace_metadata` 不再碰假 span）。
- `test_trace_span_outside_turn_is_noop` 与 `test_trace_span_inside_turn_records_and_marks_error`（异常时 span.update 收到 `level="ERROR"` 且异常继续抛出）。
- `test_tracing_failure_does_not_leak(monkeypatch)`：假 client 的 `start_as_current_observation` 抛 RuntimeError → `with turn_trace(...)` 不抛、yield 哑对象；假 span `.update` 抛错时 `update_trace_metadata` 不抛（Review Focus 1）。
- `test_build_graph_attaches_handler_when_enabled(monkeypatch)`：monkeypatch `app.agent.graph.get_langfuse_handler` 返回 sentinel；`graph = build_graph(deps, InMemorySaver())` 断言 `sentinel in (graph.config.get("callbacks") or [])`；默认（None）时断言 `graph.config.get("callbacks")` 为空/不存在。
- `test_llm_stream_usage_enabled()`：`get_chat_model().stream_usage is True`（放 `tests/test_llm.py` 或本文件）。

`tests/conftest.py` 新增 autouse fixture：

```python
@pytest.fixture(autouse=True)
def _no_langfuse_tracing(monkeypatch):
    """单测默认关闭 Langfuse；需要测试启用分支的用例自行 monkeypatch 覆盖。"""
    monkeypatch.setattr(settings, "langfuse_base_url", "")
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    monkeypatch.setattr(settings, "langfuse_secret_key", "")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tracing.py -q`
Expected: FAIL（`app.tracing` 不存在）。

- [ ] **Step 3: 实现**

- `app/tracing.py` 按 Interfaces 实现，注意：
  - 顶部 `from langfuse import Langfuse, propagate_attributes`；`_get_client()` 懒建并缓存 `Langfuse(public_key=..., secret_key=..., base_url=...)`；`_make_handler()` 懒建 `from langfuse.langchain import CallbackHandler; return CallbackHandler()`。
  - 模块级 `_trace_ctx: ContextVar[_TraceContext | None]`（含 `span`, `metadata: dict`, `client`）；`turn_trace` 依次 enter `propagate_attributes(...)` 与 `client.start_as_current_observation(...)`，`finally` 先 `span.update(output=...)`（不要求；无输出可省）、再退出两个上下文、reset ContextVar；整个函数体 try/except 捕获 SDK 异常 log warning（失败时 yield None 并保证退出顺序正确）。
  - `update_trace_metadata`：无 ctx → return；合并 `ctx.metadata.update(fields)`；`ctx.span.update(metadata=dict(ctx.metadata))`；异常 warning。
  - `trace_span`：无 ctx 或 `ctx is None` → yield `SpanHandle()` 哑对象；有 ctx：`client.start_as_current_observation(as_type="span", name=name, input=input, metadata=metadata)`；业务代码在 with 里调 `handle.update(output=...)`；异常时 `handle.update(level="ERROR", status_message=str(exc))` 后重抛；异常吞掉 SDK 侧错误。
  - `flush_tracing()`：启用且 client 存在时 `client.flush()`，异常 warning。
- `app/agent/graph.py::build_graph`：
  ```python
  graph = builder.compile(checkpointer=checkpointer)
  handler = get_langfuse_handler()  # from app.tracing import get_langfuse_handler
  if handler is not None:
      graph = graph.with_config({"callbacks": [handler]})
  return graph
  ```
- `app/llm.py`：`ChatOpenAI(..., stream_usage=True, **_extra_body())`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_tracing.py tests/test_llm.py tests/test_agent_graph.py -q`
Expected: PASS。再跑 `uv run pytest -q` 确认 conftest 新 fixture 未破坏既有测试（此任务不改变行为，应全绿）。

- [ ] **Step 5: 提交**

```bash
git add app/tracing.py app/agent/graph.py app/llm.py tests/conftest.py tests/test_tracing.py tests/test_llm.py dev-notes/ch09.md
git commit -m "feat(ch09): Langfuse tracing 基础设施与编译时回调挂载"
```

---

### Task 8: tracing 接入请求链路（根 span / 元数据 / 检索与闸门 span）

**Files:**
- Modify: `app/agent/streaming.py`、`app/agent/nodes.py`、`app/rag/retrieval.py`、`app/main.py`（lifespan 关闭时 `flush_tracing()`）
- Test: `tests/test_tracing_integration.py`（新建）、`tests/test_lifespan.py`（追加 flush 调用断言）

**Interfaces:**
- Consumes: `turn_trace` / `update_trace_metadata` / `trace_span`（Task 7）、`compute_evidence_confidence`（Task 2）、`ResumeTurn.user_id/turn_id`（Task 6）。
- Produces：
  - `stream_turn` 用 `with turn_trace(user_id=turn.user_id, conversation_id=turn.conversation_id, turn_id=turn.turn_id, input={"user_message": turn.user_message}):` 包住 `aclosing(_stream_graph(...))`；`stream_resume` 同理（`input={"resume": decision}`）。
  - `classify_intent` 成功/失败分支都 `update_trace_metadata(intent=..., intent_confidence=...)`。
  - `confidence_gate` 的确定性算分包 `trace_span("evidence_confidence", input=[{"chunk_id","rerank_score"}...])`，with 内 `handle.update(output={score, top1, effective_count, count_score, margin, threshold})`；并 `update_trace_metadata(gate_status=..., evidence_confidence=...)`。
  - `confirm_ticket` 在 `interrupt(...)` **之后**（副作用只在 interrupt 后）调用 `update_trace_metadata(intent=state.get("intent"), intent_confidence=state.get("intent_confidence"))`（值缺省时不写 None？按实际 state；若 intent 存在才写）。
  - `app/rag/retrieval.py::retrieve` 全程包 `trace_span("retrieve", input={"question": question, "strategy": strategy.value, "top_k": top_k, "category": category})`；返回前 `handle.update(output=[{"chunk_id", "section_path", "question", "answer": h.answer[:300], "score", "rerank_score"} for h in hits])`。
  - `main.py` lifespan `finally` 在 `engine.dispose()` 之前调用 `flush_tracing()`。

- [ ] **Step 1: 写失败测试**

`tests/test_tracing_integration.py`（monkeypatch `app.agent.nodes.update_trace_metadata`、`app.agent.nodes.trace_span`、`app.agent.streaming.turn_trace`、`app.rag.retrieval.trace_span`，全部用记录型假对象，不联网）：
- `classify_intent` 成功（假 deps `classify_intent` 返回 intent=商品咨询/conf=0.9）→ 记录到 `update_trace_metadata(intent="商品咨询", intent_confidence=0.9)`；分类抛错 fail-open 分支 → 记录 `intent="其他", intent_confidence=0.0`。
- `confidence_gate` 低分（阈值 0.5）→ 记录 `gate_status="refused"` + `evidence_confidence=<float>`；`trace_span("evidence_confidence", ...)` 进入且 update output 含 `score/top1/effective_count/margin/threshold`；高分 → `gate_status="ok"` 同记录。
- `confirm_ticket`（monkeypatch `app.agent.nodes.interrupt` 返回 `{"decision": "cancel"}`，state 带 `intent="退款退货"`、`intent_confidence=0.8`、`pending_write` 含一个写调用）→ `update_trace_metadata` 被调用且含 intent/confidence，且调用发生在 interrupt 之后（用事件列表顺序断言 `["interrupt", "metadata"]`）。
- `retrieve` span：monkeypatch `app.rag.retrieval.trace_span` 记录 name/input/update，用假 vector store/embedder 跑某个策略（或直接 monkeypatch `_backfill`/vector store 让 retrieve 返回两条 hits；参考 `tests/test_rag_retrieval*` 既有测试）→ 记录 name=="retrieve"、input 含 question/strategy/top_k/category、output 首项含 `chunk_id` 且 `answer` 截断 ≤300。
- `stream_turn`：monkeypatch `app.agent.streaming.turn_trace` 返回记录型 contextmanager；驱动 `stream_turn` 一次（参考 `tests/test_agent_streaming.py` 的最小 graph fake，有 `astream` async generator）→ 断言 `turn_trace` 收到 `user_id/conversation_id/turn_id/input={"user_message": ...}` 且 `astream` 在上下文内被调用；`stream_resume` 同理收 `input={"resume": decision}`。

`tests/test_lifespan.py` 追加：monkeypatch `app.main.flush_tracing` 记录调用；驱动 `app.router.lifespan_context(app)` 退出后断言被调用一次（并保持原有关闭顺序测试通过）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tracing_integration.py -q`
Expected: FAIL（尚无调用）。

- [ ] **Step 3: 实现**

- `app/agent/streaming.py`：在 `stream_turn` / `stream_resume` 里：
  ```python
  with turn_trace(user_id=turn.user_id, conversation_id=turn.conversation_id,
                  turn_id=turn.turn_id, input={"user_message": turn.user_message}):
      async with aclosing(_stream_graph(...)) as events:
          async for event in events:
              yield event
  ```
  `stream_resume` 使用新签名 `user_id`/`resolved_turn_id` 与 `input={"resume": decision}`。
- `app/agent/nodes.py`:
  - 顶部 `from app.tracing import trace_span, update_trace_metadata`。
  - `classify_intent`：在现有 stage 发送与两个 return 之前调用 `update_trace_metadata(intent=intent, intent_confidence=float(confidence))`（两个分支都覆盖；注意实际变量名以现有代码为准）。
  - `confidence_gate`：确定性算分处包 `with trace_span("evidence_confidence", input=[...]) as span:` 并在得到 `conf` 后 `span.update(output={...})`；分支末尾 `update_trace_metadata(gate_status=..., evidence_confidence=conf.score)`（非知识类路径可传 `evidence_confidence=None` 或只在算分时更新；测试按上面断言）。
  - `confirm_ticket`：`decision = interrupt(...)` 之后、执行整步之前调用 `update_trace_metadata(intent=state.get("intent"), intent_confidence=state.get("intent_confidence"))`（仅当 `state.get("intent")` 非空才调用）。
- `app/rag/retrieval.py::retrieve`：把现有函数体包进 `with trace_span("retrieve", input=...) as span:`；每个 return 前调用 `span.update(output=[...])`（可写一个局部 `_trace_output(hits)` helper 生成列表；answer 截前 300 字符）。
- `app/main.py`：`from app.tracing import flush_tracing`；lifespan finally 最内层 `... finally: flush_tracing(); await engine.dispose()`（或 flush 之后再 dispose；保证 try/finally 链仍完整）。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_tracing_integration.py tests/test_lifespan.py tests/test_agent_retrieval_gate.py tests/test_agent_streaming.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/agent/streaming.py app/agent/nodes.py app/rag/retrieval.py app/main.py tests/test_tracing_integration.py tests/test_lifespan.py dev-notes/ch09.md
git commit -m "feat(ch09): 请求根 span、意图 metadata 与检索/闸门子 span"
```

---

### Task 9: 按意图 token 统计脚本 `scripts/cost_by_intent.py`

**Files:**
- Create: `scripts/cost_by_intent.py`
- Test: `tests/test_cost_by_intent.py`（新建）

**Interfaces:**
- Consumes: `settings.langfuse_base_url/public_key/secret_key`；httpx。
- Produces：
  - `aggregate_by_intent(observations: Iterable[dict]) -> list[dict]`：每项 `{"intent", "traces", "input_tokens", "output_tokens", "total_tokens", "cost", "avg_total_tokens"}`，按 `total_tokens` 降序（同值按 intent 名升序）。
  - `format_table(rows) -> str`（中文表头打印）。
  - CLI：`--days`（默认 7）或 `--from`/`--to`（ISO）；未配置 Langfuse 打印提示退出 1。

- [ ] **Step 1: 写失败测试**

`tests/test_cost_by_intent.py`：

```python
from scripts.cost_by_intent import aggregate_by_intent, format_table


def test_aggregate_joins_root_intent_with_generation_usage():
    obs = [
        {"traceId": "t1", "type": "SPAN", "isRootObservation": True,
         "parentObservationId": None, "metadata": {"intent": "物流"}},
        {"traceId": "t1", "type": "GENERATION", "isRootObservation": False,
         "parentObservationId": "s1", "usageDetails": {"input": 10, "output": 5, "total": 15}, "totalCost": 0.02},
        {"traceId": "t1", "type": "GENERATION", "isRootObservation": False,
         "parentObservationId": "s2", "usageDetails": {"input": 20, "output": 10}, "totalCost": None},
        {"traceId": "t2", "type": "SPAN", "isRootObservation": True,
         "parentObservationId": None, "metadata": {}},
        {"traceId": "t2", "type": "GENERATION", "isRootObservation": False,
         "parentObservationId": "s3", "usageDetails": {"input": 7, "output": 3}},
    ]
    rows = aggregate_by_intent(obs)
    by = {r["intent"]: r for r in rows}
    assert by["物流"]["traces"] == 1
    assert by["物流"]["input_tokens"] == 30 and by["物流"]["output_tokens"] == 15
    assert by["物流"]["total_tokens"] == 45 and by["物流"]["cost"] == 0.02
    assert by["未知"]["total_tokens"] == 10
    assert rows[0]["intent"] == "物流"
    assert "物流" in format_table(rows)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_cost_by_intent.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `aggregate_by_intent`：按 `traceId` 分组；根 observation 判定优先 `isRootObservation is True`，否则 `parentObservationId in (None, "")`；意图取根 `metadata.get("intent")`（去空白，缺省「未知」）；对该 trace 的 `type == "GENERATION"` 累加 `usageDetails.input/output/total`（缺 total 用 input+output）；`totalCost` 缺省 0；`traces` 为该意图出现过的 trace 数；`avg_total_tokens = round(total_tokens / traces, 2)`。
- 取数：`async def fetch_observations(base_url, public_key, secret_key, *, from_time, to_time) -> list[dict]`：`httpx.AsyncClient` GET `{base_url}/api/public/v2/observations`，params `fields="core,basic,usage,metadata,trace_context"`, `limit=1000`, `fromStartTime`, `toStartTime`, 认证用 Basic auth `(public_key, secret_key)`；按 `meta.cursor` 翻页直到无 cursor；请求异常/非 200 抛清晰错误。
- `main(argv=None)`：argparse（`--days` 默认 7；`--from`/`--to` 与 `--days` 二选一，`--from/--to` 用 `datetime.fromisoformat`）；未配置三项 → print 并 `sys.exit(1)`；`asyncio.run(fetch...)` → `aggregate` → `format_table` 打印（含占比 `total_tokens / sum` 可选列）；`sys.stdout.reconfigure(encoding="utf-8")`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_cost_by_intent.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add scripts/cost_by_intent.py tests/test_cost_by_intent.py dev-notes/ch09.md
git commit -m "feat(ch09): 按意图汇总 token 花销脚本"
```

---

### Task 10: 飞轮 Prompt 与流水线核心

**Files:**
- Create: `app/prompts/flywheel.py`、`app/flywheel.py`
- Test: `tests/test_flywheel_pipeline.py`（新建）、`tests/test_prompts.py`（追加 prompt 渲染断言，可选）

**Interfaces:**
- Consumes: `get_chat_model`、`review_queue` 仓储（Task 1）、`models.LowConfidenceQuestion`、`settings.flywheel_llm_timeout_seconds/flywheel_dedupe_candidate_limit/flywheel_batch_size`。
- Produces：
  - `app/prompts/flywheel.py`：`GapNormalization(BaseModel{normalized_question: str, suggested_answer: str})`、`GapDedupe(BaseModel{is_duplicate: bool, matched_id: int | None})`、`NORMALIZE_SYSTEM_PROMPT`、`DEDUPE_SYSTEM_PROMPT`、`render_normalize_input(row) -> str`、`render_dedupe_input(question: str, candidates: list[tuple[int, str]]) -> str`。
  - `app/flywheel.py`：
    - `async def normalize_question(row, model, *, timeout: float) -> GapNormalization`
    - `async def find_duplicate(normalized_question: str, candidates: list[tuple[int, str]], model, *, timeout: float) -> int | None`
    - `async def process_row(row_id: int, *, session_factory, model_factory, timeout: float) -> bool`（成功归并/新建返回 True；无此行返回 False；异常向上抛，由批处理记冷却）
    - `async def process_pending_once(*, session_factory, model_factory, batch_size: int = 5, timeout: float = 15.0, cooldowns: dict[int, tuple[int, float]] | None = None, now: Callable[[], float] = time.monotonic) -> int`
    - 冷却：失败 attempts+1，`next_allowed = now() + min(10 * 2 ** (attempts - 1), 300)`，存 `cooldowns[row_id] = (attempts, next_allowed)`；成功 `cooldowns.pop(row_id, None)`。

- [ ] **Step 1: 写失败测试**

`tests/test_flywheel_pipeline.py`（`sqlite_session_factory`；假模型实现 `with_structured_output(schema, method=None)` 返回自身，`ainvoke(messages)` 从预置队列弹结果并记录调用）：

```python
class FakeStructuredModel:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []
    def with_structured_output(self, schema, method=None):
        self.calls.append(schema)
        return self
    async def ainvoke(self, messages):
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result
```

用例：
- `test_new_question_creates_gap_and_links`：低置信行 raw="能货到付款吗"（via insert_low_confidence，source=self_check）；模型返回 `GapNormalization(normalized_question="支持货到付款吗？", suggested_answer="暂不支持")`；`process_pending_once` 后 review_queue 有 1 行（count 1、待审、字段一致），低置信行 `matched_review_id` 指向该行；返回处理数 1。
- `test_duplicate_merges_and_increments`：预置 1 条待审 gap（id 记下）；模型先 normalization，再 `GapDedupe(is_duplicate=True, matched_id=gap_id)`；处理后 review_queue 仍 1 行、`occurrence_count == 2`、低置信行指向 gap_id。
- `test_hallucinated_matched_id_treated_as_new`：dedupe 返回 `matched_id=9999` → 新建一行、`occurrence_count==1`，原 gap 不变。
- `test_no_pending_gaps_skips_dedupe_model_call`：无待审 gap → 模型只被调用 1 次（schema 为 `GapNormalization`）。
- `test_dedupe_false_creates_new`：已有 gap + `GapDedupe(is_duplicate=False, matched_id=existing_id)` → 新行。
- `test_failure_leaves_unmatched_and_sets_cooldown`：模型抛 `TimeoutError`（或返回异常对象）→ `matched_review_id` 仍 NULL、`cooldowns[row_id]` 记录 `(1, t+10)`；用固定 `now` 再调 `process_pending_once` 在冷却期内不调用模型（calls 长度不变）；`now` 前进 11s 后重试成功。
- `test_batch_size_limits_rows`：3 条未归并行，batch_size=2 → 处理 2 条，剩 1 条 unmatched。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_flywheel_pipeline.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `app/prompts/flywheel.py`：按 spec §9.2/§9.3 写中文 System Prompt 与 `render_*`；`render_normalize_input` 包含原话/source/reason，`retrieved_chunks` 非空时附 Top 3 片段（`question`/`answer` 各截 300 字 + score）；`render_dedupe_input` 列 `id: normalized_question` 候选清单。
- `app/flywheel.py`：
  - `normalize_question`：`structured = model.with_structured_output(GapNormalization, method="function_calling")`；`asyncio.wait_for(structured.ainvoke([SystemMessage(content=NORMALIZE_SYSTEM_PROMPT), HumanMessage(content=render_normalize_input(row))]), timeout=timeout)`；strip 校验 `normalized_question`、`suggested_answer` 非空，否则 `ValueError`。
  - `find_duplicate`：候选为空返回 None；`structured = model.with_structured_output(GapDedupe, method="function_calling")` + `wait_for`；`if not out.is_duplicate: return None`；`ids = {cid for cid, _ in candidates}`；`return out.matched_id if out.matched_id in ids else None`（非法 id 记 warning 并按新问题处理）。
  - `process_row`：开 session 读 `LowConfidenceQuestion`；不在/已 matched → False；`model = model_factory()`；`norm = await normalize_question(...)`；开 session 取 `list_queue(status="待审", limit=settings.flywheel_dedupe_candidate_limit)` 得 `candidates=[(g.id, g.normalized_question) ...]`；`dup_id = await find_duplicate(norm.normalized_question, candidates, model, timeout=timeout)`；开 session：`dup_id` → `merge_and_link(...)`；否则 `create_and_link(...)`；return True。
  - `process_pending_once`：一次 session 查 `select(LowConfidenceQuestion).where(matched_review_id.is_(None)).order_by(id).limit(batch_size * 3)`（足够跳过冷却行），过滤 `cooldowns` 中 `next_allowed > now()` 的行；取前 batch_size 个 row id；逐个 `try: await process_row(...) except Exception: log warning; 记/加冷却`；返回成功处理条数（或处理条数？定义返回成功条数，测试按断言用；失败不计）。`cooldowns` None 时用局部空 dict。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_flywheel_pipeline.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/prompts/flywheel.py app/flywheel.py tests/test_flywheel_pipeline.py dev-notes/ch09.md
git commit -m "feat(ch09): 飞轮标准化/查重/归并流水线核心"
```

---

### Task 11: 飞轮后台 worker 与 lifespan 启停

**Files:**
- Modify: `app/flywheel.py`（`FlywheelWorker`）、`app/main.py`（lifespan 启停）、`tests/conftest.py`（autouse 关后台任务）
- Test: `tests/test_flywheel_worker.py`（新建）、`tests/test_lifespan.py`（追加）

**Interfaces:**
- Consumes: `process_pending_once`（Task 10）、`settings.flywheel_*`。
- Produces：
  - `class FlywheelWorker(session_factory, model_factory, *, poll_interval: float, batch_size: int, timeout: float)`：`start() -> None`（起 asyncio task 循环：每次先 `await asyncio.sleep(poll_interval)` 再 `await process_pending_once(...)`，异常 log warning 继续；共享 `self._cooldowns`）；`async stop() -> None`（set flag + cancel task + await 吞 CancelledError）。
  - lifespan：`if settings.flywheel_enabled:` 创建 `FlywheelWorker(async_session_factory, get_chat_model, poll_interval=settings.flywheel_poll_interval_seconds, batch_size=settings.flywheel_batch_size, timeout=settings.flywheel_llm_timeout_seconds)`；`worker.start()`；`app.state.flywheel_worker = worker`；`finally` 最先 `await worker.stop()`。

- [ ] **Step 1: 写失败测试**

`tests/test_flywheel_worker.py`：
- `test_worker_processes_row_then_stops`：用 sqlite_session_factory 插入一条未归并低置信行；模型工厂返回 fake structured model；`worker = FlywheelWorker(factory, lambda: fake_model, poll_interval=0.01, batch_size=5, timeout=1.0)`；`worker.start()`；`await asyncio.wait_for(_wait_review_queue(factory, expect=1), timeout=3)`；`await worker.stop()`；断言 review_queue 1 行、task 已结束（再调 stop 幂等不抛）。
- `test_worker_survives_iteration_exception`：`process_pending_once` monkeypatch 先抛 RuntimeError 一次再返回 0（用 `app.flywheel.process_pending_once` monkeypatch；worker 调模块级函数以便 patch）；启动后短等，断言 worker task 未 done 且调用了 ≥2 次；stop 正常。

`tests/test_lifespan.py` 追加：
- 用 monkeypatch 把 `settings.flywheel_enabled=True` 并把 `app.main.FlywheelWorker` 换成记录 `start/stop` 的假类；驱动 `lifespan_context` 启动/退出，断言 `start` 与 `stop` 各一次且 `stop` 在 `engine.dispose` 之前（按现有测试记录 event 顺序方式实现）。
- `tests/conftest.py` autouse fixture：`monkeypatch.setattr(settings, "flywheel_enabled", False)` 与 `monkeypatch.setattr(settings, "eval_schedule_enabled", False)`（后者字段 Task 1 已有；本任务一并加，Task 15 用）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_flywheel_worker.py tests/test_lifespan.py -q`
Expected: FAIL（`FlywheelWorker` 不存在）。

- [ ] **Step 3: 实现**

- `app/flywheel.py` 追加 `FlywheelWorker`（注意循环内 import `process_pending_once` 通过模块全局名调用以便测试 monkeypatch：`await asyncio.sleep(...); await process_pending_once(...)` 直接引用模块级函数名）。`stop()` 幂等；`start()` 若已在跑不重复起。
- `app/main.py`：导入 `FlywheelWorker` 与 `get_chat_model`（已有 `get_chat_model` 导入）；lifespan 在 summary_manager 之后、checkpointer 之前创建/启动 worker（或 yield 前任意位置；`app.state.flywheel_worker`）；finally 最外层先 `await worker.stop()`（当 worker 存在），再进入原有的 `queue.drain()` 链。注意嵌套结构仍保持任何一步异常后续照跑。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_flywheel_worker.py tests/test_lifespan.py -q`
Expected: PASS。再 `uv run pytest -q` 确认 conftest 新开关没让既有测试起真 worker。

- [ ] **Step 5: 提交**

```bash
git add app/flywheel.py app/main.py tests/conftest.py tests/test_flywheel_worker.py tests/test_lifespan.py dev-notes/ch09.md
git commit -m "feat(ch09): 飞轮后台轮询 worker 与 lifespan 启停"
```

---

### Task 12: 审核通过写知识库（`add_reviewed_chunk`）

**Files:**
- Modify: `app/repositories/knowledge.py`（`find_chunk_by_key`）、`app/rag/build.py`（`add_reviewed_chunk`）
- Test: `tests/test_add_reviewed_chunk.py`（新建）

**Interfaces:**
- Consumes: `insert_single_chunks`、`mark_vectorized`、`delete_chunks_by_ids`、`vector_text`、`get_embedder`、`get_vector_store`、`VectorDocument`、`ChunkDraft`（或同形对象）。
- Produces：
  - `find_chunk_by_key(session, *, category: str, questions: str, answer: str) -> tuple[int, str | None, str] | None`（返回 `(id, vector_id, vectorize_status)`）
  - `REVIEW_CATEGORY = "人工审核"`
  - `add_reviewed_chunk(*, question: str, answer: str, session_factory=None, embedder=None, store=None) -> tuple[int, str]`（返回 `(chunk_id, vector_id)`）

- [ ] **Step 1: 写失败测试**

`tests/test_add_reviewed_chunk.py`（复用 `tests/test_rag_build.py` 的 `FakeEmbedder` / `FakeStore` 风格；`store` 需要 `ensure_collection`/`upsert` 记录调用，`embedder.embed_documents` 返回向量）：
- `test_new_reviewed_chunk_inserts_vectors_and_marks_done`：调用后 `knowledge_chunks` 1 行（category="人工审核"、questions/answer 一致、content_type="faq"、vectorize_status="done"、vector_id==str(id)）；embedder 收到 `vector_text("人工审核", question, answer)`；store.upsert 收到 id/vector/text/category/content_type。
- `test_existing_done_chunk_is_idempotent`：先调一次，再调一次（同 question/answer）→ knowledge_chunks 仍 1 行，embedder 只 1 次，返回同一 (id, vector_id)。
- `test_existing_pending_chunk_reused_and_vectorized`：直接 `insert_single_chunks` 插同 key pending 行 → `add_reviewed_chunk` 复用它（不新插），向量化后 done，返回该 id。
- `test_upsert_failure_deletes_new_pending_and_raises`：FakeStore `fail_with=RuntimeError("milvus down")` → 抛 RuntimeError；knowledge_chunks 无残留行（新建 pending 被清理）（Review Focus 4）。
- `test_upsert_failure_keeps_reused_pending`：复用旧 pending 行时失败 → 行仍存在且 `pending`（留给 `--vectorize-only`）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_add_reviewed_chunk.py -q`
Expected: FAIL（函数不存在）。

- [ ] **Step 3: 实现**

- `app/repositories/knowledge.py::find_chunk_by_key`：`select(KnowledgeChunk).where(category==..., questions==..., answer==...)` 取首行，返回元组或 None；不 commit。
- `app/rag/build.py::add_reviewed_chunk`：
  1. `factory = session_factory or async_session_factory`。
  2. 查 key：`async with factory() as session: existing = await find_chunk_by_key(...)`；`created_new = False`；若 existing 且 status=="done" → 返回 `(id, vector_id or str(id))`；若 existing pending → `row_id=id`；否则 `async with factory() as session: ids = await insert_single_chunks(session, [ChunkDraft(...)])`，`row_id=ids[0]`、`created_new=True`（`category=REVIEW_CATEGORY`, `section_path=None`, `content_type="faq"`, `is_key_clause=False`）。
  3. `embedder = embedder or get_embedder(); store = store or get_vector_store(); await store.ensure_collection(); text = vector_text(REVIEW_CATEGORY, question, answer); vectors = await embedder.embed_documents([text]);`
  4. `try: await store.upsert([VectorDocument(id=row_id, vector=vectors[0], text=text, category=REVIEW_CATEGORY, content_type="faq")]); async with factory() as session: await mark_vectorized(session, [(row_id, str(row_id))])`
     `except Exception: if created_new: async with factory() as session: await delete_chunks_by_ids(session, [row_id]); raise`
  5. 返回 `(row_id, str(row_id))`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_add_reviewed_chunk.py tests/test_rag_build.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/repositories/knowledge.py app/rag/build.py tests/test_add_reviewed_chunk.py dev-notes/ch09.md
git commit -m "feat(ch09): 审核通过块走 ch03 落库流程 add_reviewed_chunk"
```

---

### Task 13: 待审队列审核 API

**Files:**
- Create: `app/routers/review.py`
- Modify: `app/schemas.py`（`ReviewApproveRequest`）、`app/main.py`（挂 review router）
- Test: `tests/test_review_api.py`（新建）

**Interfaces:**
- Consumes: `review_queue` 仓储（Task 1）、`add_reviewed_chunk`（Task 12）、`get_session`。
- Produces：
  - `ReviewApproveRequest(normalized_question: str | None = None, approved_answer: str)`
  - `GET /api/review/queue?status=`、`GET /api/review/queue/{gap_id}`、`POST /api/review/queue/{gap_id}/approve`、`POST /api/review/queue/{gap_id}/reject`

- [ ] **Step 1: 写失败测试**

`tests/test_review_api.py`（直接 `await review.list_queue(...)` 等调用，注入 sqlite session；approve 测试 monkeypatch `app.routers.review.add_reviewed_chunk` 为记录型假 async 函数）：
- 列表：插 3 行不同状态；`status="待审"` 只返回待审且新在前；`status="bogus"` → HTTPException 400。
- 详情：404 不存在；存在时返回字段 + `raw_questions`（插入两条低置信行 `matched_review_id=gap_id`，断言含 `id/raw_question/source/reason/retrieved_chunks/created_at` 按 id 升序）。
- approve 成功：monkeypatch 假 `add_reviewed_chunk` 返回 `(77, "77")` 并记录入参；`ReviewApproveRequest(normalized_question=" 新问法 ", approved_answer=" 核准答案 ")` → 返回 `{"id": gap_id, "review_status": "通过", "chunk_id": 77, "vector_id": "77"}`；DB 状态「通过」、`approved_answer=="核准答案"`、`normalized_question=="新问法"`；假函数收到 `question="新问法", answer="核准答案"`。
- approve 校验：空 `approved_answer` → 400；`normalized_question="   "` → 400；不存在 → 404；已通过/驳回 → 409。
- approve 落库失败：假 `add_reviewed_chunk` 抛 RuntimeError → HTTPException 502；DB 仍「待审」、`approved_answer is None`（Review Focus 4）。
- reject：待审 → 200 `{"id": gap_id, "review_status": "驳回"}`，DB 「驳回」；非待审 → 409；不存在 404。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_review_api.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `app/schemas.py`：`ReviewApproveRequest`。
- `app/routers/review.py`：
  - `_VALID_STATUSES = {"待审","通过","驳回"}`；`list_queue(status: str | None = None, session=Depends(get_session))`：status 非空且不在集合 → `HTTPException(400, ...)`；返回 `{"items": [...]}`（字段按 spec §10.2，datetime 用 isoformat 或交给 FastAPI 序列化——直接返回 dict 含 datetime 时 FastAPI 会序列化；直接单测里自行 `isoformat()` 更稳：统一转 `.isoformat()` 字符串）。
  - `queue_detail(gap_id, session)`：无 → 404；返回 gap 字段 + `raw_questions`（每项 `{id, raw_question, source, reason, retrieved_chunks, created_at}` `created_at` isoformat）。
  - `approve(gap_id, req, session)`：`answer = req.approved_answer.strip()` 空→400；`override = req.normalized_question`：若不为 None 则 strip，空或 `len > 512` → 400；取 gap（无→404）；status != "待审" → 409；`final_question = override or gap.normalized_question`；`try: chunk_id, vector_id = await add_reviewed_chunk(question=final_question, answer=answer) except Exception: logger.exception(...); raise HTTPException(502, "写入知识库失败，请稍后重试")`；`await mark_approved(session, gap_id, approved_answer=answer, normalized_question=override)`；返回 dict。
  - `reject(gap_id, session)`：无→404；非待审→409；`await mark_rejected(...)`；返回 dict。
- `app/main.py`：`from app.routers import review` + `include_router(review.router)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_review_api.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/routers/review.py app/schemas.py app/main.py tests/test_review_api.py dev-notes/ch09.md
git commit -m "feat(ch09): 待审队列审核 API（列表/详情/通过/驳回）"
```

---

### Task 14: 自动化评估流水线核心与 CLI

**Files:**
- Create: `eval/run_eval_pipeline.py`
- Test: `tests/test_eval_pipeline.py`（新建）

**Interfaces:**
- Consumes: `eval.run_rag_bench.load_items/build_plans` / `eval.metrics`（`parse_expected/recall_at_k/mrr_at_k/claim_faithfulness/citation_validity`）/ `eval.prompts`（`FAITH_JUDGE_SYSTEM_PROMPT/FaithCheck/render_faith_prompt`）/ `app.prompts.customer_service.render_system_message`、`app.rag.gate.assess_evidence`、`app.rag.evidence.build_citations/render_evidence`、`app.rag.retrieval.retrieve/Strategy`、`app.rag.query_understanding.QueryPlan`、`eval_runs.insert_eval_run`（Task 1）。
- Produces：
  - `class EvalRoundError(RuntimeError)`（含 `failures: list[str]`）
  - `@dataclass(frozen=True) EvalRoundResult(run_id: int, triggered_by: str, dataset_size: int, metrics: dict)`
  - `async def run_round(triggered_by: str, *, session_factory=None, items: list[dict] | None = None, plans: dict[str, QueryPlan] | None = None, retrieve_fn=None, faithfulness_fn: Callable[[dict, list[RetrievedChunk]], Awaitable[float | None]] | None = None) -> EvalRoundResult`
  - `async def _faithfulness_for_item(item: dict, hits: list[RetrievedChunk]) -> float | None`（默认实现）
  - CLI `--manual`（`triggered_by="手动"`；打印指标与 run_id；成功退出 0 / 失败退出 1）

- [ ] **Step 1: 写失败测试**

`tests/test_eval_pipeline.py`（注入小型 items/plans/fake retrieve_fn/fake faithfulness_fn，写 sqlite）：
- 构造一条可答题 item（`{"id":"T1","bucket":"A_policy","difficulty":"easy","query":"q","answerable":True,"category":None,"expected_evidence":[{"key":"cat|sec","contains":["99"]}]}`）与一条负例（answerable False）。
- fake `retrieve_fn` 对可答题返回含 `questions="q"`/`section_path="cat > sec"`/`answer="满 99 包邮"` 等能命中 expected 的 `RetrievedChunk`（用 `eval.metrics.match_hit` 能匹配，参考 `tests/test_eval_metrics.py` 构造），负例返回任意低分 chunk。
- `test_run_round_computes_metrics_and_writes_row`：`faithfulness_fn` 返回 1.0 → `result.dataset_size == 2`；`metrics["recall_at_1"] == metrics["mrr_at_10"] == metrics["faithfulness"] == 1.0`；metrics 含六键 `recall_at_1/3/5/10,mrr_at_10,faithfulness`；eval_runs 表 1 行且 `triggered_by=="手动"`。
- `test_faithfulness_none_excluded_from_mean`：faithfulness_fn 对一个可答题返回 None（模拟闸门拒答），另一个返回 1.0 → faithfulness 均值 1.0（只均非 None）；若全 None → 抛 `EvalRoundError` 且不写表。
- `test_retrieval_failure_fails_round_without_writing`：fake retrieve_fn 对某题抛 RuntimeError → `pytest.raises(EvalRoundError)`；eval_runs 表 0 行（Review Focus 5）。
- `test_triggered_by_passed_through`：传 `"定时"`，DB 行 `triggered_by=="定时"`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_eval_pipeline.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `eval/run_eval_pipeline.py`：
  - `run_round`：默认 `items = items or load_items()`；默认 `plans = plans or await build_plans(items, refresh=False)`（注意 build_plans 会调用真 LLM 改写缺失计划；单测传入 plans 跳过）；`retrieve_fn` 默认 `app.rag.retrieval.retrieve`；`positives = [it for it in items if it.get("answerable")]`；循环所有 items 检索（任何异常记 failures 并在循环后 raise `EvalRoundError`，不写表）；对正例用 `parse_expected` + `recall_at_k(hits, expected, k)` k=1/3/5/10 与 `mrr_at_k(hits, expected, 10)` 收集；计算每指标算术均值（`round(mean, 4)`），无正例时抛 `EvalRoundError`；生成段对每个正例 `value = await faithfulness_fn(item, hits)`（默认 `_faithfulness_for_item`），非 None 求均值；若所有 faithfulness 为 None 抛 `EvalRoundError`；组装六键 metrics；`insert_eval_run(session_factory or async_session_factory, triggered_by=triggered_by, dataset_size=len(items), metrics=metrics)`；返回 `EvalRoundResult`。
  - `_faithfulness_for_item(item, hits)`：`model = get_chat_model()`；`decision = await assess_evidence(query, hits, model=model)`；`if decision.status != "ok": return None`（拒答不计入均值，同 ch04 口径）；`citations = build_citations(decision.hits)`；`evidence_text = render_evidence(citations)`；`prompt = f"用户问题：{query}\n\n{evidence_text}\n\n请依据以上证据回答，用 [n] 标注依据。"`；`message = await model.ainvoke([render_system_message(), HumanMessage(content=prompt)])`（消息列表与 ch04 `run_generation` 一致：若 `render_system_message()` 返回字符串则按 ch04 写法 `[render_system_message(), HumanMessage(...)]`）；`judge = model.with_structured_output(FaithCheck, method="function_calling")`；`check = await asyncio.wait_for(judge.ainvoke([SystemMessage(content=FAITH_JUDGE_SYSTEM_PROMPT), HumanMessage(content=render_faith_prompt(query, message.text, citations))]), timeout=60)`；`return claim_faithfulness([c.claim... c.supported for c in check.claims])`。任一异常向上抛（被 run_round 记 failure 整轮失败）。
  - `main()`：argparse `--manual`（动作 store_true；缺 `--manual` 打印用法退出 2）；`sys.stdout.reconfigure(encoding="utf-8")`；`asyncio.run(run_round("手动"))`；打印 `run_id` 与 metrics 表；捕获 `Exception` 打印失败并退出 1。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_eval_pipeline.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add eval/run_eval_pipeline.py tests/test_eval_pipeline.py dev-notes/ch09.md
git commit -m "feat(ch09): 自动化评估流水线核心与 --manual CLI"
```

---

### Task 15: 评估定时器、`eval_runs` 趋势 API 与 lifespan 接线

**Files:**
- Create: `app/eval_scheduler.py`、`app/routers/eval_runs.py`
- Modify: `app/main.py`（启停 scheduler、挂 router）
- Test: `tests/test_eval_scheduler.py`、`tests/test_eval_runs_api.py`（新建）；`tests/test_lifespan.py`（追加）

**Interfaces:**
- Consumes: `eval.run_eval_pipeline.run_round`（Task 14）、`eval_runs.list_eval_runs`（Task 1）、`settings.eval_schedule_enabled/eval_schedule_interval_hours`。
- Produces：
  - `class EvalScheduler(*, interval_hours: float, run_round_fn: Callable[[str], Awaitable[Any]] | None = None, interval_seconds: float | None = None)`（`interval_seconds` 仅测试覆盖，默认 `interval_hours * 3600`）：`start()`（后台 task：先 `await asyncio.sleep(interval_seconds)`，再 `await run_round_fn("定时")`，异常 log warning，循环）；`async stop()`（幂等取消等待）。
  - `GET /api/eval/runs?limit=30` → `{"runs": [{id, triggered_by, dataset_size, metrics, created_at}]}` 按时间升序（旧→新）；limit 非 1..100 → 400。

- [ ] **Step 1: 写失败测试**

`tests/test_eval_scheduler.py`：
- 用极短间隔（monkeypatch 或构造时传秒？按设计 `interval_hours`，测试传 `1/3600` 即 1 秒太慢；改为构造参数 `interval_seconds: float | None = None`？——**确定接口**：`EvalScheduler(*, interval_hours: float, run_round_fn=None, interval_seconds: float | None = None)`，`interval_seconds` 仅供测试覆盖，默认 `interval_hours * 3600`）→ 测试传 `interval_seconds=0.01`；假 `run_round_fn` 记录调用次数并在第 2 次触发 `asyncio.Event`；start 后 `wait_for(event, 2)`；stop；断言调用 ≥2 次、task 结束；再测 `run_round_fn` 抛异常一次后仍继续跑（调用次数 ≥2）。
- `test_eval_runs_api_returns_ascending_and_validates_limit`：插 3 行（created_at/id 递增），直接调 `eval_runs.list_runs(limit=10, session=...)` → 返回 3 行升序、字段含 isoformat 时间；`limit=0`/`101` → HTTPException 400；`limit=2` 返回最新 2 行升序。
- `tests/test_lifespan.py`：与 Task 11 相同方式断言 `app.main.EvalScheduler` 在 `eval_schedule_enabled=True` 时被 start/stop（且 stop 在引擎 dispose 之前）；conftest 已默认关掉。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_eval_scheduler.py tests/test_eval_runs_api.py -q`
Expected: FAIL（模块不存在）。

- [ ] **Step 3: 实现**

- `app/eval_scheduler.py`：`EvalScheduler`；默认 `run_round_fn` 懒导入 `from eval.run_eval_pipeline import run_round` 并包装 `lambda triggered_by: run_round(triggered_by)`；循环用 `asyncio.Event`/flag 便于 stop；`start` 幂等。
- `app/routers/eval_runs.py`：`@router.get("/api/eval/runs") async def list_runs(limit: int = 30, session=Depends(get_session)) -> dict`；`if not (1 <= limit <= 100): raise HTTPException(400,...)`；`rows = await list_eval_runs(session, limit=limit)`；序列化 `created_at.isoformat()`。
- `app/main.py`：include eval_runs router；lifespan `if settings.eval_schedule_enabled:` 创建 `EvalScheduler(interval_hours=settings.eval_schedule_interval_hours)`、存 `app.state.eval_scheduler`、`start()`；finally 在 `worker.stop()` 之后（或之前，均需在 dispose 前）`await scheduler.stop()`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_eval_scheduler.py tests/test_eval_runs_api.py tests/test_lifespan.py -q`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add app/eval_scheduler.py app/routers/eval_runs.py app/main.py tests/test_eval_scheduler.py tests/test_eval_runs_api.py tests/test_lifespan.py dev-notes/ch09.md
git commit -m "feat(ch09): 评估定时调度、eval_runs 趋势 API 与 lifespan 接线"
```

---

### Task 16: 前端管理页与聊天页 👎 接线（Vibe Coding，不套 TDD / code review）

**Files:**
- Create: `static/admin.html`、`tests/dom/admin_check.mjs`、`tests/test_frontend_admin.py`、`tests/dom/feedback_check.mjs`、`tests/test_frontend_feedback.py`
- Modify: `app/main.py`（`GET /admin` → `FileResponse(STATIC_DIR / "admin.html")`）、`static/index.html`（👎 调 `/api/feedback`、保存 `done.turn_id`）

**Interfaces:**
- Consumes: 审核 API（Task 13）、`GET /api/eval/runs`（Task 15）、`POST /api/feedback`（Task 6）、SSE `done.turn_id`（Task 6）。
- Produces: 页面行为与 DOM 脚本（不产 Python API）。

- [ ] **Step 1: 加 `/admin` 路由并建 `static/admin.html` 骨架**

`app/main.py` 加：

```python
@app.get("/admin", include_in_schema=False)
async def admin() -> FileResponse:
    return FileResponse(STATIC_DIR / "admin.html")
```

`static/admin.html`：零依赖单文件，沿用 `static/index.html` 的配色/字体风格；两块：
1. 待审队列：状态下拉（待审/通过/驳回/全部）+ 刷新；表格列：标准化问题、出现次数、示例答案摘要、操作（通过/驳回）与展开按钮；点行展开详情面板：
   - 审核表单：`<textarea>` 标准化问题（可编辑）、核准答案（默认填 `ai_suggested_answer`，可编辑）、通过/驳回按钮；
   - 归并原话列表：每条显示 `raw_question`、来源 badge、`reason`、时间；其下渲染 `retrieved_chunks`（每条：section_path、question、answer、score / rerank_score；空数组显示「检索无命中」、NULL 显示「该轮无检索快照」）；
   - 调 `GET /api/review/queue/{id}` 取详情；通过 `POST .../approve` 体 `{normalized_question, approved_answer}`；驳回 `POST .../reject`；成功后刷新列表，失败显示错误文本不静默。
2. 评估趋势：`GET /api/eval/runs?limit=30` 渲染表格（时间、触发、各指标两三位小数）；最新一行对比上一行每指标显示 ▲/▼ 与差值，下滑标红（同时用字符 ▼ 不只靠颜色）；每个指标一条内联 SVG 迷你折线；无数据/单轮显示提示。

- [ ] **Step 2: 聊天页 👎 接线（Vibe Coding）**

`static/index.html`：
- `turn` 对象新增 `serverTurnId`（在 `done` 处理里 `if (payload.turn_id) turn.serverTurnId = payload.turn_id`）。
- 点 👎 时在 `saveFeedback(turn, "down")` 之后调用：

```js
fetch("/api/feedback", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    conversation_id: activeConversationId,
    user_id: userId,
    turn_id: turn.serverTurnId,
    rating: "down",
    question: turn.question,
  }),
}).catch(() => {});
```

  只有在 `activeConversationId != null && turn.serverTurnId` 时发请求；失败静默不影响已反馈锁定与 localStorage 台账。👍 不调后端。

- [ ] **Step 3: Node DOM 桩验证**

- `tests/dom/admin_check.mjs`：构造最小 DOM 桩与 `fetch` 桩，载入 `static/admin.html` 内联脚本（可用正则抽出 `<script>` 或独立 `<script>` 标签读取；参考 `tests/dom/ticket_confirm_check.mjs` 做法）：验证列表渲染（标准化问题/次数/示例答案）、点开详情调用 detail API 并渲染原话与快照、点通过发 approve 请求体含编辑后的问题与答案、趋势表渲染且下滑指标带 ▼/红样式标记、无数据提示。
- `tests/dom/feedback_check.mjs`：最小 DOM 桩驱动 `static/index.html` 的反馈逻辑（可复用/参考 `tests/dom/sidebar_check.mjs` 抽取方式）：模拟 `done` 带 `turn_id`、点 👎 → 断言 `fetch` 收到 `/api/feedback` 且 body 含 conversation_id/user_id/turn_id/rating:"down"/question，本地台账仍写入、按钮锁定、请求拒绝时页面不报错。
- `tests/test_frontend_admin.py` / `tests/test_frontend_feedback.py`：仿 `tests/test_frontend_ch08.py` 用 `subprocess.run(["node", str(dom_script)])` 断言 returncode 0；Node 不在 PATH 则 skip。
- 视觉：用无头 Chrome 截图 `/admin` 并读图复核布局（记录到 dev-notes）。

- [ ] **Step 4: 跑验证**

Run: `uv run pytest tests/test_frontend_admin.py tests/test_frontend_feedback.py -q`
Expected: PASS（或 node 缺失时 skip 并明确提示手工验证）。

- [ ] **Step 5: 提交**

```bash
git add static/admin.html static/index.html app/main.py tests/dom/admin_check.mjs tests/dom/feedback_check.mjs tests/test_frontend_admin.py tests/test_frontend_feedback.py dev-notes/ch09.md
git commit -m "feat(ch09): 审核管理页 /admin 与聊天页 👎 后端接线（Vibe Coding）"
```

---

### Task 17: 标注样例与 `eval/run_ch09_eval.py`（flywheel / trace / cost-by-intent）

**Files:**
- Create: `eval/ch09_flywheel_samples.jsonl`、`eval/run_ch09_eval.py`
- Test: 真实评估（`--case flywheel` / `trace` / `cost-by-intent`），无需单测文件；脚本自带前置检查与退出码。

**Interfaces:**
- Consumes: 服务 `http://localhost:8000`（真实运行，需 `.env` 配好 Langfuse/DB/RAG/MCP）、`app.prompts.flywheel` 结构与渲染、`scripts.cost_by_intent` CLI。
- Produces：`uv run python -m eval.run_ch09_eval --case {flywheel,trace,cost-by-intent}`；全部通过退出 0。

- [ ] **Step 1: 写标注样例 `eval/ch09_flywheel_samples.jsonl`**

每行 JSON；两类记录：
- `{"kind":"normalize","id":"N1","raw_question":"那个货到付款可以吗？","must_contain":["货到付款"]}`（至少 6 条，覆盖不同意图/口语；`must_contain` 用关键词断言）
- `{"kind":"dedupe_pair","id":"D1","question_a":"支持货到付款吗？","question_b":"能不能货到付款","expected_duplicate":true}`（≥6 条，同义与不同义各半，不同义如「怎么退货」vs「怎么换货」）

- [ ] **Step 2: 写 `eval/run_ch09_eval.py` 脚手架与三个 case**

- 脚本头：`uv run python -m eval.run_ch09_eval --case <name>`；`sys.stdout.reconfigure(encoding="utf-8")`；argparse `--case` 必填 choices 含 `flywheel/trace/cost-by-intent`（后续 Task 18 再加 `loop/feedback/eval-trend`）。每个 case 独立 try/except 打印通过/失败并设置退出码。
- `--case flywheel`：读 jsonl；对 normalize 记录用真 `get_chat_model()` 调 `GapNormalization` 结构化输出（提示用 `NORMALIZE_SYSTEM_PROMPT` + 构造一条临时 `LowConfidenceQuestion`-like 或直接渲染原话输入；可用 `types.SimpleNamespace(raw_question=..., source="self_check", reason=None, retrieved_chunks=None)` 调 `render_normalize_input`）→ 断言 `normalized_question` 含全部 `must_contain` 关键词、`suggested_answer` 非空；对 dedupe_pair 直接调 `find_duplicate`（候选给 `[(1, question_a)]`，新问题 `question_b`，真模型）→ 断言 `(matched_id == 1) == expected_duplicate`；打印命中统计，全部通过退出 0。
- `--case trace`：
  1. 前置检查 `GET http://localhost:8000/health` 200，且 `.env` 的 `LANGFUSE_*` 非空（否则报错退出）。
  2. 真 POST `/api/chat`（`httpx.AsyncClient`，读 SSE）：`{"session_id": f"ch09-trace-{uuid4().hex}", "user_id": "ch09-eval", "message": "邮费怎么算？"}`；收集事件，拿到 `done.conversation_id` / `done.turn_id`。
  3. 轮询 Langfuse Observations API v2（`/api/public/v2/observations?fields=core,basic,usage,metadata,trace_context&sessionId={conversation_id}&limit=100`，Basic auth public/secret，最多等 30s）直到出现 `name=="chat_turn"` 的根 observation。
  4. 断言：根 span `metadata.intent` 非空、`turn_id == done.turn_id`、`isRootObservation is True`；该 trace 的 observation `name` 集合包含至少一个节点名（如 `classify_intent`/`agent`）与 `retrieve`（商品咨询应走知识检索）且存在 `type=="GENERATION"` 的 observation `usageDetails` 非空（total/ input+output > 0）；打印 observation 树摘要。打印 trace_id / UI URL（`http://192.168.172.130:3000` 可人工复核）。若 generation 的 usage 为空/为 0：按 spec §5.6 停下报告用户（`stream_usage` 上游支持问题），不自行改方案。
- `--case cost-by-intent`：
  1. 前置检查同 trace；真发 3 轮不同意图问题（商品咨询「邮费怎么算？」、物流「订单 1001 的物流」、闲聊「你好」），用同一 user_id、不同 session。
  2. 等 5s 让 Langfuse ingest；`subprocess.run([sys.executable, "-m", "scripts.cost_by_intent", "--days", "1"], capture_output=True, text=True)`（脚本内用当前解释器，等价 `uv run python -m`）；断言 returncode 0、stdout 至少含两种意图名与表头，且能解析出 token 数 > 0 的行；打印表。

- [ ] **Step 3: 真跑（前置：服务启动 + Langfuse/Ollama/Milvus/MCP 就绪）**

Run: `uv run python -m eval.run_ch09_eval --case flywheel && uv run python -m eval.run_ch09_eval --case trace && uv run python -m eval.run_ch09_eval --case cost-by-intent`
Expected: 三个 case 全部退出 0；记录真实输出到 `dev-notes/ch09.md`（Flywheel 标注命中率、trace 树摘要与 token、cost 表）。

- [ ] **Step 4: 提交**

```bash
git add eval/ch09_flywheel_samples.jsonl eval/run_ch09_eval.py dev-notes/ch09.md
git commit -m "feat(ch09): 飞轮标注样例与评估脚本（flywheel/trace/cost-by-intent）"
```

---

### Task 18: `eval/run_ch09_eval.py` 验收 cases（loop / feedback / eval-trend）与真实验收

**Files:**
- Modify: `eval/run_ch09_eval.py`（加 `loop` / `feedback` / `eval-trend`）

**Interfaces:**
- Consumes: 服务运行（含 flywheel worker、Langfuse、RAG、MySQL/Milvus）、`POST /api/chat`、`POST /api/feedback`、`GET /api/review/queue*`、`POST approve`、`GET /api/eval/runs`、`app.db.async_session_factory`（读池表校验）、`eval.run_eval_pipeline` CLI。
- Produces：`--case loop|feedback|eval-trend`；与验收 2/3/4/6 一一对应。

- [ ] **Step 1: 实现 `--case loop`（验收 2+3）**

1. 选一个知识库没有的独有问题（例如含独有词「星河会员积分抵扣运费」：`"可以用星河会员积分抵扣运费吗？"`；若重跑前已有通过记录可换唯一后缀/先查库确认仍会走兜底）。
2. POST `/api/chat` 得 SSE：把 `token` 事件拼成完整回复文本，断言未抛错、回复文本等于兜底话术（引用 `app.prompts.workflow.REFUSAL_REPLY` 比对）、拿到 `conversation_id` 与 `turn_id`。
3. 轮询 `GET /api/review/queue?status=待审`（最多 60s，间隔 2s）直到出现一条 `normalized_question` 与问题语义对应的新 gap（按创建时间/关键词匹配，例如含 `must_contain` 关键词；若多次运行旧行干扰，以 `id > start_max_id` 过滤——脚本开始先记录当前最大 id）。若无新行失败退出。
4. `GET /api/review/queue/{gap_id}`：断言 `raw_questions` 至少一条 `raw_question` 等于用户原话、`source=="retrieval_low_conf"`、`retrieved_chunks` 是 list（字段含 chunk_id/question/answer/score/rerank_score；可为空数组但通常非空 → 记录实际值）。
5. `POST /api/review/queue/{gap_id}/approve`：`approved_answer` 填独有答案（含 marker 如「星河会员积分满 500 分可抵扣 10 元运费」），`normalized_question` 可留空；断言 200、`review_status=="通过"`、返回 `chunk_id`。
6. 用同一 `session_id`（或新）再问同一问题：POST `/api/chat`；断言回复文本包含 marker 关键词（如「500 积分」「10 元」）且不等于兜底话术；断言出现 `citations` 事件（可选）。打印通过结论。
   - 注意：新问题需分类为知识类（商品咨询），否则不会走知识检索+闸门；问题文案选用商品咨询口气。

- [ ] **Step 2: 实现 `--case feedback`（验收 4）**

1. 真发一轮知识类问题（如「邮费怎么算？」）拿 `done.conversation_id` 与 `done.turn_id`。
2. `POST /api/feedback` `{conversation_id, user_id:"ch09-eval", turn_id, rating:"down", question:原问题}` → 断言 `recorded is True`、`pool_id` 返回。
3. 直接读 MySQL（`async_session_factory` + `select(LowConfidenceQuestion).where(id==pool_id)`）：断言 `source=="user_feedback"`、`raw_question` 非空、`retrieved_chunks` 为 list（知识类轮次应有快照，非 None；断言首项含 `chunk_id/rerank_score`）。
4. 再发一轮闲聊「你好」拿 `turn_id` → 👎 → 读池行断言 `retrieved_chunks is None`（无检索轮次留空）。
5. 轮询 `GET /api/review/queue`（≤60s）直到步骤 3 的池行 `matched_review_id` 非空（直接读池行校验），且该 gap 在 `GET /api/review/queue/{id}` 的 `raw_questions` 里含这条原话；若同一标准化问题再点一次 👎（可选加测）则 `occurrence_count` 累加——至少断言归并落点写入。
6. 打印结论。

- [ ] **Step 3: 实现 `--case eval-trend`（验收 6）**

1. 记录执行前 `GET /api/eval/runs?limit=100` 的 runs 数 N。
2. 连续执行两次 `subprocess.run([sys.executable, "-m", "eval.run_eval_pipeline", "--manual"], ...)`（真上游，耐心等；各自断言 returncode 0 并打印输出）。
3. 再 GET `/api/eval/runs?limit=100`：断言 runs 数 ≥ N+2、最后两轮均含六指标键且为 0..1 float、`triggered_by` 为「手动」、按时间升序；打印最后两轮逐指标对比表（差值/涨跌），确认可对比。
   - 若本机 RAG/上游未就绪，给出清晰前置报错，不伪造通过。

- [ ] **Step 4: 真跑验收并记录**

Run:
```bash
uv run python -m eval.run_ch09_eval --case loop
uv run python -m eval.run_ch09_eval --case feedback
uv run python -m eval.run_ch09_eval --case eval-trend
```
Expected: 三个 case 退出 0；把每一步真实输出（队列详情、审核通过前后回答、池行快照、两轮指标对比）记入 `dev-notes/ch09.md`；验收 1–6 结果在此汇总。

- [ ] **Step 5: 提交**

```bash
git add eval/run_ch09_eval.py dev-notes/ch09.md
git commit -m "test(ch09): 验收 cases loop/feedback/eval-trend 真实验收"
```

---

### Task 19: 全量验证、文档与交付

**Files:**
- Modify: `CLAUDE.md`、`README.md`、`dev-notes/ch09.md`（若某任务未及则补齐）
- Test: 全量 `uv run pytest -q`

**Interfaces:**
- Consumes: 前 18 个任务全部产出。
- Produces: 更新的仓库文档与交付结论（整分支 code review 在任务后单独进行）。

- [ ] **Step 1: 全量单测**

Run: `uv run pytest -q`
Expected: 全绿；记录通过数（用于更新文档里的测试总数）。

- [ ] **Step 2: 更新 `CLAUDE.md` 与 `README.md`**

- `CLAUDE.md`：章节状态表加 ch09（已完成）；常用命令加 ch09 校准 / 成本统计 / 评估流水线 / 验收脚本；布局加入新模块；功能地图加 ch09 节；「三十七个坑」追加 ch09 实踩（如 Langfuse v4 events_only 读路径、Observations API 归并 token、根 span 后置 metadata、SQLite 索引名冲突、`stream_usage` 验证结果、校准阈值数字等）；设计决策表补关键决策；测试数量更新。
- `README.md`：同步快速开始/验收结果/关键取舍中与 ch09 相关的部分（按现有 README 结构最小必要更新）。
- `dev-notes/ch09.md` 补「阶段 · 全量验证与文档」段。

- [ ] **Step 3: 跑冒烟/回归关键测试**

Run: `uv run pytest tests/test_ch09_models.py tests/test_evidence_confidence.py tests/test_flywheel_pipeline.py tests/test_review_api.py tests/test_eval_pipeline.py tests/test_tracing.py tests/test_feedback_api.py -q`
Expected: PASS。

- [ ] **Step 4: 提交**

```bash
git add CLAUDE.md README.md dev-notes/ch09.md
git commit -m "docs(ch09): 同步 ch09 现状、命令与决策/坑"
```

- [ ] **Step 5: 交付前检查**

确认工作区仅剩有意文件（不要提交 `.claude/`、`create-db-template.sql` 等无关未跟踪文件）；`git status --short` 检查；在开发留痕记录「待整分支 code review」状态。
