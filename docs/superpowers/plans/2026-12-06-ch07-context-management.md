# ch07 会话上下文管理实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch01 的简单 token 裁剪升级成三层上下文管理（原文 / 截短 / 异步摘要），预算从模型窗口倒推，配套 `model_ctx` / `history_ctx` 可观测与多会话侧栏。

**Architecture:** 层边界与摘要锚定 MySQL `messages.id`；模型视图的历史部分从 `messages` 读，State 保留完整历史/检查点，当前轮从 State 拼；每轮写队列屏障保证上一轮已落库。摘要由进程内 asyncio 任务后台追加到 `conversation_summaries`，同时更新 `conversations.summary` 投影与锚点。

**Tech Stack:** Python 3.12、FastAPI、LangChain、LangGraph（`add_messages` + `AsyncSqliteSaver`）、SQLAlchemy 2.x 异步 / MySQL、pytest-asyncio strict。

**Spec:** `docs/superpowers/specs/2026-12-05-ch07-context-management-design.md`

## Global Constraints

- 技术栈定死：Python 3.12 + FastAPI + LangChain + SQLAlchemy 2.x 异步 / MySQL；单进程直连上游；不用 `create_agent` / `create_react_agent`；不引新网关。
- 所有脚本一律 `uv run python -m <module>`，不按路径运行。
- 单测永不打真实上游、永不打真库；`pytest-asyncio` STRICT：异步测试显式 `@pytest.mark.asyncio`，异步 fixture 用 `@pytest_asyncio.fixture`。
- `.env` 不进 git；`.env.example` 必须与新增配置同步。
- `sql/` 每个文件开头 `SET NAMES utf8mb4;`；本次 DDL 按 spec §5.1 用户原文，不改列序/COMMENT。
- 分支：`ch07-context-management`；不直接改 `main`。
- 涉及 LangGraph / LangChain / SQLAlchemy / FastAPI API 的写法，动手前先用 Context7 MCP 核实；核到的版本/签名记进 `dev-notes/ch07.md`。
- 每个任务完成即提交，并在 `dev-notes/ch07.md` 追记一段（关键产出、拒绝/纠偏、翻车与返工）；不许全部收尾时补记。
- 聊天页面 `static/index.html` 按项目规矩走 Vibe Coding：不套 TDD/code review，用 Node DOM 桩 + Chrome 截图验证。
- 纯 Prompt / 评估集任务（摘要 Prompt、摘要质量样例）把 TDD 换成「拿标注样例/评估集跑一遍」。
- Commit 末尾带 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。

## Review Focus

Spec 没逐条写、但上线后最可能咬人的五类输入/故障；每类都在对应任务里钉了测试：

1. **单条超长工具结果 / 用户粘贴 4000 字**：期望被 `TOOL_RESULT_MAX_TOKENS` 截断、用户输入超 `MAX_USER_INPUT_TOKENS` 返 400，而不是打到上游才爆窗。测试在 Task 10（工具截断）与 Task 11（用户 400）。
2. **摘要任务失败 / 超时 / 在飞重复触发**：期望不插摘要、不挪锚点、下一轮还能重试；在飞时 skip 而不是叠任务。测试在 Task 6。
3. **拿别人的 `conversation_id` 续聊 / 读历史**：期望统一 404，不泄露会话存在性。测试在 Task 11 与 Task 13。
4. **检查点为空但 DB 已有摘要/锚点（重启后）**：期望用 DB 历史种子、`history_ctx` 带摘要、按 DB 锚点分层，不崩也不重复摘要。测试在 Task 11/12。
5. **中文/emoji 截断边界**：期望 `truncate_to_tokens` / 40 字截短不切坏 UTF-8、不产生孤儿代理项，预算数字仍是 CJK 口径。测试在 Task 1 与 Task 5。

## Preflight：Context7 核实（先做，不改代码）

- [ ] 用 Context7 查 LangGraph：`add_messages` 更新语义、`RemoveMessage`、`graph.aget_state` 返回结构、`AsyncSqliteSaver` 生命周期；记录实际版本与结论到 `dev-notes/ch07.md`。
- [ ] 用 Context7 查 LangChain：`ChatOpenAI` 如何限制单次摘要输出 token（`bind(max_tokens=...)` vs `ainvoke(..., max_tokens=...)`），以及 `BaseMessage.text` / `AIMessage.tool_calls` 的当前行为。
- [ ] 用 Context7 查 SQLAlchemy 异步：`select(...).with_for_update()`、相关子查询、`EXISTS` 在 MySQL / SQLite 测试库的写法。
- [ ] 用 Context7 查 FastAPI SSE：扩展 `done` event payload 是否仍是 `ServerSentEvent(data=dict)` 自动 JSON 编码（不要二次 `json.dumps`）。

---

### Task 1: 配置 + 中文 token 估算 + 预算计算

**Files:**
- Create: `app/context/__init__.py`、`app/context/tokens.py`、`app/context/budget.py`
- Modify: `app/config.py`、`.env.example`
- Test: `tests/test_context_tokens.py`、`tests/test_context_budget.py`、`tests/test_config.py`

**Interfaces:**
- Produces:
  - `estimate_text_tokens(text: str) -> int`
  - `estimate_message_tokens(message: BaseMessage) -> int`
  - `estimate_messages_tokens(messages: Sequence[BaseMessage]) -> int`
  - `truncate_to_tokens(text: str, limit: int, marker: str = "…") -> str`
  - `@dataclass(frozen=True) ContextBudget`：`model_window/output_reserve/user_input_reserve/react_peak/system_reserve/evidence_reserve/summary_reserve/safety_margin/window_available/history_budget/layer1_budget/layer2_budget`
  - `class ContextBudgetError(Exception)`
  - `compute_budget(summary_text: str = "") -> ContextBudget`
  - `effective_rerank_top_k() -> int`
  - `format_budget_breakdown(budget: ContextBudget) -> str`
- 新增 Settings 字段（先加不删旧字段）：
  `model_context_window=131072`、`max_output_tokens=2000`、`max_user_input_tokens=2000`、`tool_result_max_tokens=1200`、`rerank_top_k=0`、`context_keep_turns=60`、`context_turn_tokens=1000`、`context_system_reserve_tokens=3094`、`context_evidence_tokens_per_chunk=200`、`context_summary_reserve_tokens=400`、`context_safety_margin_tokens=256`、`context_min_raw_turns=2`、`context_assistant_prefix_chars=40`、`summary_timeout_seconds=20`、`summary_max_output_tokens=300`、`summary_max_chars=400`、`write_barrier_timeout_seconds=2`、`log_file="log/app.log"`、`conversation_list_limit=50`、`conversation_history_limit=500`。

- [ ] **Step 1: 写失败测试**

`tests/test_context_tokens.py`：
```python
def test_cjk_counts_one_token_per_char():
    assert estimate_text_tokens("订单退款") == 4

def test_ascii_four_chars_per_token():
    assert estimate_text_tokens("abcd") == 1

def test_message_overhead_is_three():
    assert estimate_message_tokens(HumanMessage("订单")) == 5

def test_truncate_never_exceeds_limit():
    text = "长" * 100
    assert estimate_text_tokens(truncate_to_tokens(text, 10)) <= 10
    assert truncate_to_tokens(text, 10).endswith("…")

def test_truncate_handles_cjk_and_emoji_boundary():
    text = "中文😀混合" * 20
    cut = truncate_to_tokens(text, 8)
    assert cut.encode("utf-8").decode("utf-8") == cut  # 不切坏 UTF-8
    assert estimate_text_tokens(cut) <= 8
```
`tests/test_context_budget.py`（演示数字按 spec §6.3）：
```python
def test_demo_config_matches_acceptance(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 18000)
    monkeypatch.setattr(settings, "max_output_tokens", 2000)
    monkeypatch.setattr(settings, "max_user_input_tokens", 2000)
    monkeypatch.setattr(settings, "agent_max_steps", 3)
    monkeypatch.setattr(settings, "tool_result_max_tokens", 1200)
    monkeypatch.setattr(settings, "rerank_top_k", 5)
    b = compute_budget()
    assert (b.history_budget, b.layer1_budget, b.layer2_budget) == (5650, 3954, 1695)
    assert b.window_available == 5650

def test_insufficient_budget_raises(monkeypatch):
    monkeypatch.setattr(settings, "model_context_window", 100)
    with pytest.raises(ContextBudgetError, match="上下文预算不足"):
        compute_budget()
```
`tests/test_config.py` 增加默认值断言（新字段）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_context_tokens.py tests/test_context_budget.py -q`
Expected: FAIL，`ModuleNotFoundError: app.context`。

- [ ] **Step 3: 实现**

- `tokens.py`：CJK 判定用 `一-鿿` + 中文标点区；`estimate_text_tokens` 向上取整；`truncate_to_tokens` 用二分找最大前缀，末尾加 `marker`（marker 自身的 token 也算进 limit）。
- `budget.py`：按 spec §6.2 公式；`summary_reserve = max(settings.context_summary_reserve_tokens, estimate_text_tokens(summary_text))`；`window_available <= 0` / `history_budget <= 0` / `layer1_budget <= 0` 抛 `ContextBudgetError("上下文预算不足 ...")`，消息里带分解。
- `config.py`：加字段，保留 `context_token_budget` / `min_keep_turns` / `history_read_limit` 到 Task 17 再删，避免中间任务红。
- `.env.example`：加 §14.1 全部变量和演示配置注释块。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_context_tokens.py tests/test_context_budget.py tests/test_config.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/context app/config.py .env.example tests/test_context_tokens.py tests/test_context_budget.py tests/test_config.py
git commit -m "feat(context): 中文 token 估算与窗口倒推预算

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
在 `dev-notes/ch07.md` 追记 Task 1：演示数字、估算口径、Context7 结论。

---

### Task 2: DDL + ORM 锚点/摘要表 + 摘要仓储 + 会话锚点

**Files:**
- Create: `sql/ch07-context.sql`、`sql/ch07-layers.sql`、`app/repositories/summaries.py`
- Modify: `app/models.py`、`app/repositories/conversations.py`
- Test: `tests/test_repositories_summaries.py`、`tests/test_repositories_conversations.py`

**Interfaces:**
- Produces:
  - `Conversation.summary: str | None`、`summary_upto_msg_id: int | None`、`layer1_from_msg_id: int | None`
  - `ConversationSummary`（`conversation_summaries`）
  - `SummaryRow`（`id/conversation_id/seq/from_msg_id/upto_msg_id/content/created_at`）
  - `append_and_advance(session, *, conversation_id, content, from_msg_id, upto_msg_id) -> int`（返回 seq；原子更新投影与 `summary_upto_msg_id`）
  - `list_for_conversation(session, conversation_id) -> list[SummaryRow]`
  - `exists_for_conversation(session, conversation_id) -> bool`
  - `get_for_user(session, conversation_id, user_id) -> Conversation | None`
  - `update_layer1_from(session, conversation_id, msg_id) -> None`
  - `touch(session, conversation_id) -> None`

- [ ] **Step 1: 写失败测试**

`tests/test_repositories_summaries.py`：
```python
@pytest.mark.asyncio
async def test_append_and_advance_updates_projection_and_anchor(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    seq = await append_and_advance(
        sqlite_session, conversation_id=cid, content="用户问过订单 1001",
        from_msg_id=10, upto_msg_id=20,
    )
    conv = await sqlite_session.get(Conversation, cid)
    assert seq == 1
    assert conv.summary == "第1段：用户问过订单 1001"
    assert conv.summary_upto_msg_id == 20
    rows = await list_for_conversation(sqlite_session, cid)
    assert [(r.seq, r.from_msg_id, r.upto_msg_id) for r in rows] == [(1, 10, 20)]

@pytest.mark.asyncio
async def test_second_append_appends_projection(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_and_advance(sqlite_session, conversation_id=cid,
                             content="第一段", from_msg_id=1, upto_msg_id=2)
    seq = await append_and_advance(sqlite_session, conversation_id=cid,
                                   content="第二段", from_msg_id=3, upto_msg_id=4)
    conv = await sqlite_session.get(Conversation, cid)
    assert seq == 2
    assert conv.summary == "第1段：第一段\n第2段：第二段"
    assert conv.summary_upto_msg_id == 4
```
`tests/test_repositories_conversations.py` 增加：
- `get_for_user` 命中/不属于该用户返回 None。
- `update_layer1_from` 落库。
- `touch` 不抛错且 `updated_at` 非空。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_repositories_summaries.py tests/test_repositories_conversations.py -q`
Expected: FAIL，`ImportError` / 无 `append_and_advance`。

- [ ] **Step 3: 实现**

- 两个 SQL 文件按 spec §5.1 用户原文逐字写；开头 `SET NAMES utf8mb4;`。
- `models.py`：加三列与 `ConversationSummary`；`BIGINT_ID`；`UniqueConstraint("conversation_id","seq", name="uk_conv_seq")`。
- `summaries.py`：`append_and_advance` 用 `async with session.begin()`（或等价短事务）：`max(seq)+1` → `session.add` → 取 `Conversation` → 追投影（首次不加前导换行）→ 推锚点 → commit；会话不存在抛 `ValueError`。`list_for_conversation` 按 seq。
- `conversations.py`：`get_for_user` 用 `select(Conversation).where(id==..., user_id==...)`；`update_layer1_from` 只改一列并 commit；`touch` 显式 `conv.updated_at = func.now()` 或触发 onupdate。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_repositories_summaries.py tests/test_repositories_conversations.py tests/test_db.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add sql/ch07-context.sql sql/ch07-layers.sql app/models.py app/repositories/summaries.py app/repositories/conversations.py tests/test_repositories_summaries.py tests/test_repositories_conversations.py
git commit -m "feat(context): ch07 DDL 与摘要/锚点仓储

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 3: 消息仓储扩展 + 会话列表 + `rows_to_langchain` 带 db_id

**Files:**
- Modify: `app/repositories/messages.py`、`app/repositories/conversations.py`、`app/memory.py`
- Test: `tests/test_repositories_messages.py`、`tests/test_repositories_conversations.py`、`tests/test_session_map.py`

**Interfaces:**
- Produces:
  - `MessageRow` 末尾增加 `id: int | None = None`、`created_at: datetime | None = None`
  - `append_many(...) -> list[int]`（返回自增 id，按入参顺序）
  - `list_for_conversation(session, conversation_id, limit) -> list[MessageRow]`
  - `list_after(session, conversation_id, *, after_id: int | None, before_id: int | None = None, limit: int | None = None) -> list[MessageRow]`
  - `first_user_content(session, conversation_id) -> str | None`
  - `ConversationListItem`（`id/preview/updated_at/summarized/status`）
  - `list_for_user(session, user_id, limit) -> list[ConversationListItem]`
  - `rows_to_langchain` 给每条消息写 `additional_kwargs["db_id"] = row.id`（仅当 `row.id is not None`）

- [ ] **Step 1: 写失败测试**

`tests/test_repositories_messages.py` 新增：
```python
@pytest.mark.asyncio
async def test_append_many_returns_ids_and_list_after_respects_bounds(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    ids = await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])
    assert len(ids) == 5 and ids == sorted(ids)
    rows = await list_after(sqlite_session, cid, after_id=ids[1], before_id=ids[4])
    assert [r.content for r in rows] == ["第2条", "第3条"]

@pytest.mark.asyncio
async def test_first_user_content(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="u1")
    await append_many(sqlite_session, [
        MessageRow(cid, "assistant", "欢迎", None, None),
        MessageRow(cid, "user", "第一个问题", None, None),
        MessageRow(cid, "user", "第二个问题", None, None),
    ])
    assert await first_user_content(sqlite_session, cid) == "第一个问题"
```
`tests/test_repositories_conversations.py` 新增：
- `list_for_user` 顺序 `updated_at DESC, id DESC`；`preview` 是首条 user；`summarized` 在无/有摘要时 false/true。
`tests/test_session_map.py` 增加：
- 传入带 `id` 的 `MessageRow` 时，`rows_to_langchain` 的每条消息 `additional_kwargs["db_id"] == row.id`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_repositories_messages.py tests/test_repositories_conversations.py tests/test_session_map.py -q`
Expected: FAIL（无 `list_after` / `list_for_user` / `append_many` 仍返回 None）。

- [ ] **Step 3: 实现**

- `append_many`：`session.add_all` 后 `await session.flush()` 再 `commit()`，按插入对象顺序收集 `id`；空列表返回 `[]`。
- 查询按 `Message.id` 正序；`list_after` 的边界是 `id > after_id`、`id < before_id`。
- `list_for_user`：`Conversation.user_id == user_id`；preview 用相关子查询取首条 `role='user'` 的 `content`；`summarized` 用 `EXISTS` 子查询；排序 `updated_at DESC, id DESC`；服务端不截断（截断在前端或路由器，按 spec 由路由器截 30 字）。
- `rows_to_langchain`：构造消息时 `additional_kwargs={"db_id": row.id}`；注意 `ToolMessage` 和 `AIMessage` 构造器都接受 `additional_kwargs`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_repositories_messages.py tests/test_repositories_conversations.py tests/test_session_map.py -q`
Expected: PASS。旧 `recent` 测试仍绿（保留 `recent` 兼容）。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/repositories/messages.py app/repositories/conversations.py app/memory.py tests/test_repositories_messages.py tests/test_repositories_conversations.py tests/test_session_map.py
git commit -m "feat(context): 消息 id/区间查询与会话列表仓储

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 4: 写队列屏障

**Files:**
- Modify: `app/write_queue.py`
- Test: `tests/test_write_queue.py`

**Interfaces:**
- Produces: `async wait_writes(timeout: float) -> bool`；内部 `_Barrier(asyncio.Event)`；worker 遇到 barrier 只 `set()`，不落库。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_wait_writes_returns_after_prior_rows_persisted(sqlite_session_factory):
    cid = await make_conversation(sqlite_session_factory)
    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "assistant", "前一条", None, None)])
    assert await q.wait_writes(timeout=1) is True
    assert await count_messages(sqlite_session_factory, cid) == 1
    await q.drain()

@pytest.mark.asyncio
async def test_wait_writes_times_out_when_queue_not_consumed(sqlite_session_factory):
    q = WriteQueue(sqlite_session_factory, maxsize=1)
    # 不 start()，worker 不存在
    assert await q.wait_writes(timeout=0.01) is False
```
再加：队列满返回 False；barrier 不阻止后续 `drain()`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_write_queue.py -q`
Expected: FAIL，无 `wait_writes`。

- [ ] **Step 3: 实现**

- 队列类型 `asyncio.Queue[list[MessageRow] | _Stop | _Barrier]`。
- `wait_writes`：`put_nowait` barrier；`QueueFull` 返回 False；`await asyncio.wait_for(event.wait(), timeout)`；`TimeoutError` 返回 False；队列未 start 时同样超时（不要额外检查 `_task`，行为一致）。
- worker：`isinstance(batch, _Barrier)` → `batch.event.set()` → continue；`_Stop` 先判断。
- `drain` 不变；注释写清屏障只保证已入队写入。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_write_queue.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/write_queue.py tests/test_write_queue.py
git commit -m "feat(context): 写队列屏障保证上一轮落库

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 5: 分层规划、截短与滑窗渲染

**Files:**
- Create: `app/context/layers.py`
- Test: `tests/test_context_layers.py`

**Interfaces:**
- Produces:
  - `message_db_id(message: BaseMessage) -> int | None`
  - `@dataclass(frozen=True) TurnGroup`：`messages: list[BaseMessage]`、`start_id: int`、`end_id: int`
  - `@dataclass(frozen=True) LayerPlan`：`layer1_messages`、`layer2_messages`（截短）、`layer2_raw_messages`（原文）、`layer1_tokens`、`layer2_tokens`、`layer1_tokens_before`、`layer1_from_msg_id`、`summary_upto_msg_id`、`demoted`、`turns_moved`、`trigger_summary`、`summary_from_msg_id`、`summary_upto_target`、`overflow`
  - `split_turn_groups(messages: Sequence[BaseMessage]) -> list[TurnGroup]`
  - `split_layers(messages, *, summary_upto_msg_id, layer1_from_msg_id) -> tuple[list[BaseMessage], list[BaseMessage]]`（返回 layer1 raw、layer2 raw）
  - `shorten_layer2(messages, *, assistant_prefix_chars: int) -> list[BaseMessage]`
  - `plan_layers(messages, *, summary_upto_msg_id, layer1_from_msg_id, layer1_budget, layer2_budget, min_raw_turns, assistant_prefix_chars) -> LayerPlan`
  - `render_history_window(messages, *, limit: int) -> tuple[str, int]`

- [ ] **Step 1: 写失败测试**

测试辅助：`msg(role, db_id, text=..., tool_calls=..., tool_call_id=...)`。
关键断言：
```python
def test_groups_tool_turn_as_one_unit():
    groups = split_turn_groups([h(1), a_call(2), tool(3), a(4), h(5), a(6)])
    assert [(g.start_id, g.end_id) for g in groups] == [(1, 4), (5, 6)]

def test_layer1_demotes_oldest_complete_groups():
    plan = plan_layers(
        [h(1), a(2), h(3), a(4), h(5), a(6)], summary_upto_msg_id=None,
        layer1_from_msg_id=None, layer1_budget=2, layer2_budget=1000,
        min_raw_turns=1, assistant_prefix_chars=40,
    )
    assert plan.demoted is True
    assert plan.layer1_from_msg_id == 4
    assert [m.additional_kwargs["db_id"] for m in plan.layer1_messages] == [5, 6]

def test_shorten_rules():
    shortened = shorten_layer2([h(1, "用户原话"), a(2, "长回答" * 30), tool(3, "长工具结果")], assistant_prefix_chars=5)
    assert shortened[0].content == "用户原话"
    assert shortened[1].content.startswith("长回答") and shortened[1].content.endswith("…")
    assert shortened[2].content.startswith("[工具结果已省略")
    assert shortened[2].tool_call_id == "call_1"

def test_trigger_summary_only_when_layer2_over_budget():
    # summary_upto=2、layer1_from=4：层2 是第 3–4 条，层1 是第 5–6 条
    plan = plan_layers(
        [h(1), a(2), h(3), a(4), h(5), a(6)], summary_upto_msg_id=2,
        layer1_from_msg_id=4, layer1_budget=1000, layer2_budget=1,
        min_raw_turns=1, assistant_prefix_chars=40,
    )
    assert plan.trigger_summary is True
    assert (plan.summary_from_msg_id, plan.summary_upto_target) == (3, 4)
```
再加：`min_raw_turns` 保留、最后一组超预算 `overflow=True`、`summary_upto` 过滤、`render_history_window` 跳过 tool/tool_calls、层边界不拆工具组；`summary_upto >= layer1_from` 时按层 2 为空处理、`layer1_from` 指向不存在的 id 仍按数值比较。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_context_layers.py -q`
Expected: FAIL，`ModuleNotFoundError`。

- [ ] **Step 3: 实现**

- 所有消息必须有 `db_id`；缺失抛 `ValueError`（生产行一定带 id）。
- `split_turn_groups` 以 `HumanMessage` 起组；开头孤儿消息跳过并 `logger.warning`；尾部不完整组跳过。
- `split_layers`：layer2 = 组内消息全部满足 `summary_upto < id <= layer1_from`；layer1 = 组起点 `id > layer1_from`；`layer1_from is None` 时全部 layer1。
- `plan_layers`：先算 layer1 raw；超预算时从最老组整组移到 layer2，直到不超或只剩 `min_raw_turns`；新锚点 = 最后移出组的 `end_id`；仍超则 `overflow=True`。再把 layer2 raw 截短、估算；`trigger_summary = bool(layer2_raw) and layer1_from is not None and layer2_tokens > layer2_budget`。
- `summary_from_msg_id` = layer2 raw 首条的 db_id；`summary_upto_target` = 新 `layer1_from`。
- `shorten_layer2`：Human 原样；AI 正文截字符 + `…`，`tool_calls` 保留；Tool 换 `[工具结果已省略：约 N 字]`，保留 `tool_call_id`。
- `render_history_window`：取尾部 `limit` 条，只留 Human/AI 非空正文，跳过 tool_calls，渲染 `用户：`/`客服：`，返回 `(text, count)`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_context_layers.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/context/layers.py tests/test_context_layers.py
git commit -m "feat(context): 三层划分、降级与截短规则

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 6: 摘要 Prompt + 后台任务管理器

**Files:**
- Create: `app/prompts/summary.py`、`app/context/summary.py`
- Test: `tests/test_context_summary.py`、`tests/test_prompts_ch07.py`

**Interfaces:**
- Produces:
  - `SUMMARY_SYSTEM_PROMPT: str`
  - `render_summary_transcript(messages: Sequence[BaseMessage]) -> str`
  - `SummaryTaskManager(session_factory, model_factory: Callable[[], BaseChatModel], *, timeout: float, max_output_tokens: int, max_chars: int, clock=time.monotonic)`
  - `trigger(*, conversation_id: int, messages: Sequence[BaseMessage], from_msg_id: int, upto_msg_id: int, layer2_tokens: int = 0, layer2_budget: int = 0) -> bool`
  - `async drain() -> None`
- 依赖 Task 2 的 `append_and_advance`。

- [ ] **Step 1: 写失败测试（Prompt 是纯文本，断言接线与规则关键词；质量留 Task 16）**

```python
def test_transcript_has_roles_and_skips_old_summary():
    text = render_summary_transcript([HumanMessage("订单 1001 要退款"), AIMessage("好的")])
    assert "用户：订单 1001 要退款" in text and "客服：好的" in text
    assert "旧摘要" not in text

def test_prompt_forbids_invention():
    assert "不许编" in SUMMARY_SYSTEM_PROMPT or "不要编" in SUMMARY_SYSTEM_PROMPT
    assert "订单号" in SUMMARY_SYSTEM_PROMPT and "诉求" in SUMMARY_SYSTEM_PROMPT

@pytest.mark.asyncio
async def test_trigger_is_non_blocking_and_persists(sqlite_session_factory):
    async with sqlite_session_factory() as session:
        cid = await create_conversation(session, user_id="u1")
    started = asyncio.Event()
    release = asyncio.Event()
    class SlowModel:
        def bind(self, **kwargs): return self
        async def ainvoke(self, messages):
            started.set()
            await release.wait()
            return AIMessage("摘要")
    mgr = SummaryTaskManager(sqlite_session_factory, lambda: SlowModel(),
                             timeout=20, max_output_tokens=300, max_chars=400)
    assert mgr.trigger(conversation_id=cid, messages=[HumanMessage("订单 1001 退款")],
                       from_msg_id=1, upto_msg_id=2) is True
    await asyncio.wait_for(started.wait(), timeout=1)   # 任务已起
    # trigger 没等模型：调用方立即返回
    assert mgr.trigger(conversation_id=cid, messages=[HumanMessage("x")],
                       from_msg_id=3, upto_msg_id=4,
                       layer2_tokens=10, layer2_budget=5) is False  # inflight skip
    release.set()
    await mgr.drain()  # 收尾
```
再加：成功写入行/投影/锚点（用快模型）；失败不写；空摘要不写；`summary_max_chars` 截断；`caplog` 含 `summary start/done/fail/skip`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_context_summary.py tests/test_prompts_ch07.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `prompts/summary.py`：按 spec §8.2 写 System Prompt；`render_summary_transcript` 渲染 `用户：`/`客服：`；tool 结果截到 200 字并标 `工具结果：`；AI 带 tool_calls 只取正文。
- `summary.py`：
  - `trigger`：`_inflight` 集合去重；空消息/空边界 skip；`asyncio.create_task(self._run(...))`；`_tasks` 集合；done callback 清理；日志 `summary trigger`（由调用方传入 layer2 token/budget 时可后置，见 Task 12）与 `summary skip`。
  - `_run`：`summary start` → `model_factory()` → `model.bind(max_tokens=...)`（按 Preflight 结论）→ `asyncio.wait_for` → `message.text` → strip/截断 → `append_and_advance` → `summary done 第N段`；异常 `summary fail`，不写库。
  - `drain`：`asyncio.gather(*tasks)` 带总超时；超时 cancel，warning。
- 日志用 `logging.getLogger("app.context.summary")`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_context_summary.py tests/test_prompts_ch07.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/prompts/summary.py app/context/summary.py tests/test_context_summary.py tests/test_prompts_ch07.py
git commit -m "feat(context): 后台摘要任务与摘要 Prompt

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
留痕标注：Prompt 质量待 Task 16 标注样例验证，TDD 只验接线与生命周期。

---

### Task 7: 日志配置 + `model_ctx` / `history_ctx` 渲染

**Files:**
- Create: `app/logging_setup.py`、`app/context/observability.py`
- Test: `tests/test_logging_setup.py`、`tests/test_context_observability.py`

**Interfaces:**
- Produces:
  - `configure_logging(log_file: str | None = None) -> None`
  - `render_message_block(messages: Sequence[BaseMessage]) -> str`
  - `log_history_ctx(*, conversation_id: int, turn_id: str, history_ctx: dict[str, Any]) -> None`
  - `log_model_ctx(*, conversation_id: int, turn_id: str, step: int, messages: Sequence[BaseMessage], summary: str, tokens: int) -> None`
  - `log_budget(budget: ContextBudget, *, prefix: str = "context_budget") -> None`

- [ ] **Step 1: 写失败测试**

```python
def test_configure_logging_writes_utf8_and_is_idempotent(tmp_path):
    path = tmp_path / "app.log"
    configure_logging(str(path)); configure_logging(str(path))
    logging.getLogger("app.context").info("history_ctx 测试中文")
    text = path.read_text(encoding="utf-8")
    assert "history_ctx 测试中文" in text
    # 只加一个同 baseFilename 的 FileHandler

def test_render_message_block_contains_role_id_and_tool_calls():
    call = {"name": "query_order", "args": {"order_id": "1001"},
            "id": "c1", "type": "tool_call"}
    text = render_message_block([AIMessage("", id="a1", tool_calls=[call])])
    assert "role=assistant" in text and "id=a1" in text and "query_order" in text

def test_log_model_ctx_contains_summary_and_window_count(caplog):
    with caplog.at_level("INFO", logger="app.context"):
        log_model_ctx(conversation_id=1, turn_id="t", step=1,
                      messages=[HumanMessage("问题")], summary="第1段：订单 1001", tokens=10)
    assert "model_ctx" in caplog.text and "第1段：订单 1001" in caplog.text
    assert "window_count=" in caplog.text
```
再加：`log_history_ctx` 含 `summary:` 与 `window:`；`log_budget` 含 5650/3954/1695（用演示 budget）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_logging_setup.py tests/test_context_observability.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `logging_setup.py`：根 logger INFO；控制台 + `RotatingFileHandler(maxBytes=10*1024*1024, backupCount=3, encoding="utf-8")`；目录不存在先 `mkdir(parents=True)`；按 `baseFilename` 去重；失败只 warning。
- `observability.py`：固定格式，`model_ctx` 首行带 `window_count/tokens~`，下面 `summary:` 全文与 `messages:` 逐条；`history_ctx` 带 `window_count/tokens~`；`render_message_block` 逐条 `[i] role=... id=<db_id或-> tokens~... content=...`，tool_calls 用 `repr`/JSON 摘要。
- 日志用 `logging.getLogger("app.context")`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_logging_setup.py tests/test_context_observability.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/logging_setup.py app/context/observability.py tests/test_logging_setup.py tests/test_context_observability.py .gitignore
git commit -m "feat(context): app.log 与 model_ctx/history_ctx 可观测

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
（`.gitignore` 加 `log/`。）

---

### Task 8: 上下文装配（纯函数）

**Files:**
- Create: `app/context/assembly.py`
- Test: `tests/test_context_assembly.py`

**Interfaces:**
- Produces:
  - `build_static_system(max_steps: int) -> SystemMessage`
  - `build_dynamic_message(*, summary: str, evidence: str | None, order: dict | None, refund: bool) -> HumanMessage | None`
  - `@dataclass(frozen=True) AgentContext`：`messages: list[BaseMessage]`、`window_count: int`、`tokens: int`、`hard_trimmed: bool`
  - `build_agent_context(*, static_system: SystemMessage, history: Sequence[BaseMessage], current_user: BaseMessage, summary_upto_msg_id: int | None, layer1_from_msg_id: int | None, summary_text: str, evidence: str | None, order: dict | None, refund: bool, assistant_prefix_chars: int, model_window: int, max_output_tokens: int) -> AgentContext`

- [ ] **Step 1: 写失败测试**

```python
def test_static_system_has_no_evidence_or_order():
    system = build_static_system(3)
    assert "本轮知识库检索结果" not in system.content
    assert "本轮订单信息" not in system.content
    assert "你能查订单" in system.content

def test_dynamic_message_is_one_human_message_after_current_user():
    ctx = build_agent_context(
        static_system=SystemMessage("系统"), history=[h(1), a(2)], current_user=h(3),
        summary_upto_msg_id=None, layer1_from_msg_id=None,
        summary_text="第1段：订单 1001", evidence="[1] 政策", order=None, refund=False,
        assistant_prefix_chars=40, model_window=10000, max_output_tokens=1000,
    )
    assert [m.type for m in ctx.messages] == ["system", "human", "ai", "human", "human"]
    assert "第1段：订单 1001" in ctx.messages[-1].content
    assert "[1] 政策" in ctx.messages[-1].content
    assert ctx.messages[-1].type == "human"

def _ctx(evidence: str):
    return build_agent_context(
        static_system=build_static_system(3), history=[],
        current_user=HumanMessage("问题"), summary_upto_msg_id=None,
        layer1_from_msg_id=None, summary_text="", evidence=evidence,
        order=None, refund=False, assistant_prefix_chars=40,
        model_window=10000, max_output_tokens=1000,
    )

def test_evidence_change_does_not_change_static_system():
    base = build_static_system(3)
    assert _ctx("A").messages[0].content == base.content
    assert _ctx("B").messages[0].content == base.content
```
再加：层 2 截短、层 1 原文、无动态消息时不追加、硬溢出丢最老层 1 组且不丢当前 user。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_context_assembly.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `build_static_system`：`render_system_message().content + "\n\n" + AGENT_ADDENDUM.format(max_steps=max_steps)`；不拼证据/订单/退款。
- `build_dynamic_message`：按 spec §9.3 顺序拼 `（以下是系统补充信息，不是用户新说的话）`、早期梗概、证据、订单事实、`REFUND_ADDENDUM`；全空返回 None；始终 `HumanMessage`。
- `build_agent_context`：用 `split_layers` + `shorten_layer2`；顺序 system → layer2 → layer1 → current → dynamic；估算总 token；若 `tokens + max_output_tokens > model_window`，从最老层 1 完整组丢，直到装下，`hard_trimmed=True`；当前 user 与动态消息不丢。
- `format_order_facts` / `REFUND_ADDENDUM` 从现有 prompts 复用。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_context_assembly.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/context/assembly.py tests/test_context_assembly.py
git commit -m "feat(context): 静态 system 与摘要/证据合并装配

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 9: State 字段 + 早节点吃 history_ctx + finalize 不瘦身

**Files:**
- Modify: `app/agent/state.py`、`app/agent/nodes.py`、`app/agent/deps.py`、`app/agent/understanding.py`、`app/prompts/intent.py`
- Test: `tests/test_agent_state.py`、`tests/test_agent_coref_node.py`、`tests/test_agent_intent.py`、`tests/test_agent_understanding.py`、`tests/test_agent_graph.py`、`tests/test_agent_checkpoint.py`

**Interfaces:**
- Produces:
  - `ChatState` 新增 `history_ctx: dict[str, Any]`、`summary_upto_msg_id: int | None`、`layer1_from_msg_id: int | None`、`history_budget: int`、`layer1_budget: int`、`layer2_budget: int`、`current_user_msg_id: int | None`
  - `AgentDeps.classify_intent: Callable[[str, dict], Awaitable[IntentClassification]]`
  - `AgentDeps.understand_query: Callable[..., Awaitable[QueryUnderstanding]]`（第二参数 `history_ctx`）
  - `AgentDeps.load_history` 字段（可默认 None，Task 10 使用）
  - `resolve_query(question, history=None, *, history_text=None, summary=None, model=None, timeout=None, selected_order_id=None)`
  - `render_intent_input(question: str, history_ctx: dict) -> str`
  - `finalize_log` 返回 `{"reply": reply}`，不再返回 `RemoveMessage`

- [ ] **Step 1: 写失败测试**

- `test_agent_state` 断言新键在 `ChatState.__annotations__`。
- `test_agent_coref_node`：fake `understand(question, history_ctx, *, selected_order_id=None)` 断言收到 `history_ctx["text"]`/`summary`；grounding 命中摘要里的订单号。
- `test_agent_intent`：fake `classify(question, history_ctx)` 断言收到摘要+滑窗；`stage` 仍带 `intent/confidence`；schema 仍只有两字段。
- `test_agent_understanding`：`resolve_query(..., history_text="用户：订单 1001", summary="第1段：1001 要退款")` 的 prompt 含两段；旧 `history=` 路径仍可用（兼容）。
- `test_agent_graph` / `test_agent_checkpoint`：`finalize_log` 不再删消息（构造超 40 条的状态，断言 update 不含 `RemoveMessage`）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_state.py tests/test_agent_coref_node.py tests/test_agent_intent.py tests/test_agent_understanding.py tests/test_agent_graph.py -q`
Expected: FAIL（签名/字段不匹配）。

- [ ] **Step 3: 实现**

- `state.py`：加字段；`finalize_log` 删除 RemoveMessage 块（保留 reply 提取与日志）。
- `deps.py`：`classify_intent`/`understand_query` 签名；`default_classify_intent` 返回 `classify(question, history_ctx=None)`，把 `render_intent_input` 渲染进 HumanMessage；`default_deps.understand` 接收 `history_ctx` 并传给 `resolve_query`。
- `understanding.py`：`resolve_query` 支持 `history_text`/`summary`；旧 `history` 参数保留并渲染；grounding haystack 加 summary。
- `prompts/intent.py`：`render_intent_input` 在无历史时输出与 ch06 等价的问题文本。
- `nodes.py`：coref/intent 从 `state.get("history_ctx", {})` 取；intent 调 `self._deps.classify_intent(question, history_ctx)`；coref 调 `self._deps.understand_query(question, history_ctx, selected_order_id=...)`。
- `tests/agent_fakes.py`：`keyword_classifier(question, history_ctx=None)`；`_passthrough_understanding(question, history_ctx, *, selected_order_id=None)`；`make_deps` 默认 `load_history` 返回 `[]`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_agent_state.py tests/test_agent_coref_node.py tests/test_agent_intent.py tests/test_agent_understanding.py tests/test_agent_graph.py tests/test_agent_checkpoint.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/agent/state.py app/agent/nodes.py app/agent/deps.py app/agent/understanding.py app/prompts/intent.py tests/agent_fakes.py tests/test_agent_state.py tests/test_agent_coref_node.py tests/test_agent_intent.py tests/test_agent_understanding.py tests/test_agent_graph.py tests/test_agent_checkpoint.py
git commit -m "feat(context): history_ctx 贯通指代/意图并停止检查点瘦身

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 10: Agent 接入装配 + model_ctx + 工具结果截断

**Files:**
- Modify: `app/agent/deps.py`、`app/agent/react.py`、`app/agent/tool_exec.py`
- Test: `tests/test_agent_react.py`、`tests/agent_fakes.py`、`tests/test_tool_runner.py`、`tests/test_context_observability.py`

**Interfaces:**
- Produces:
  - `AgentDeps.load_history: Callable[[int, int | None, int | None, int | None], Awaitable[list[BaseMessage]]]`
  - `default_deps.load_history` 用 `async_session_factory` + `messages.list_after` + `rows_to_langchain`
  - `run_react_loop` 使用 `build_agent_context` 与 `log_model_ctx`
  - `execute_tool` 截断 `ToolOutcome.content` 到 `TOOL_RESULT_MAX_TOKENS`

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_agent_uses_assembly_order_and_logs_model_ctx(caplog):
    async def load_history(*args):
        return [HumanMessage("旧问题", additional_kwargs={"db_id": 1}),
                AIMessage("旧回答", additional_kwargs={"db_id": 2})]
    model = ScriptedChatModel([text_chunks("新回答")])
    with caplog.at_level("INFO", logger="app.context"):
        await run_react_loop(make_deps(model=model, load_history=load_history), _state(), lambda e: None)
    sent = model.received[0]
    assert sent[0].type == "system"
    assert [m.content for m in sent[1:3]] == ["旧问题", "旧回答"]
    assert sent[-1].content == "查一下订单 1001"
    assert "model_ctx" in caplog.text

@pytest.mark.asyncio
async def test_tool_result_is_capped(monkeypatch):
    async def fake_run_tool(tool, call, **kwargs):
        return ToolOutcome(call["id"], tool.name, True, "长" * 5000, 0)
    monkeypatch.setattr("app.agent.tool_exec.run_tool", fake_run_tool)
    call = {"name": "query_order", "args": {"order_id": "1001"},
            "id": "c1", "type": "tool_call"}
    outcome = await execute_tool(call, 1, TurnArtifacts())
    assert estimate_text_tokens(outcome.content) <= settings.tool_result_max_tokens
```
再加：证据/订单只出现在当前 user 之后的 HumanMessage；system 不含证据；`agent_token_budget` 用新估算器；`history_fallback` 在 load_history 抛错时只 warning。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_react.py tests/test_tool_runner.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `tool_exec.execute_tool`：在返回前 `dataclasses.replace(outcome, content=truncate_to_tokens(..., marker="\n[工具结果过长，已截断]"))`；所有工具（含失败文案）都过一遍。
- `deps.default_deps`：实现 `load_history`；`make_deps` 默认 `load_history`；`retrieve` / `retrieve_multi` 的 `top_k` 改用 `effective_rerank_top_k()`（`RERANK_TOP_K` 覆盖 `RAG_RERANK_TOP_N`，与预算一致）。
- `react.py`：
  - `state["messages"][-1]` 作为 current user；`await deps.load_history(conversation_id, summary_upto, layer1_from, current_user_msg_id)`。
  - `build_static_system(steps_limit)` + `build_agent_context(... state summary/evidence/order/refund ...)`。
  - `AgentContext.hard_trimmed` 为真时 `logger.warning("context_hard_trim ...")`。
  - 每次 `bound.astream(work)` 前 `log_model_ctx(...)`。
  - `used = estimate_messages_tokens(work)`；预算判断同现有逻辑。
  - `load_history` 异常：`logger.warning("history_fallback ...")`，**不要**再调 `build_agent_context`（State 消息没有 `db_id`，层规划会抛）；直接用 `build_dynamic_message` 拼 `[system, *state 尾部, 当前 user, dynamic]`，尾部按 `layer1_budget` 从后往前保留完整消息（不拆 tool 组）。
  - `deps.load_history is None` 时按空历史处理（测试/旧路径）。
  - 删除 `_system_prompt` / `trim_messages` / `count_tokens_approximately` 使用。
- `deps.py` 的 `load_history` 生产实现要处理 `before_id=None`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_agent_react.py tests/test_tool_runner.py tests/test_context_observability.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/agent/deps.py app/agent/react.py app/agent/tool_exec.py tests/test_agent_react.py tests/agent_fakes.py tests/test_tool_runner.py
git commit -m "feat(context): Agent 三层装配、model_ctx 与工具截断

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 11: `_turn_dep` 上半段：会话、屏障、预算、历史、种子、done

**Files:**
- Modify: `app/routers/chat.py`、`app/agent/streaming.py`、`app/schemas.py`
- Test: `tests/test_chat_router.py`、`tests/test_schemas.py`、`tests/conftest.py`

**Interfaces:**
- Produces:
  - `ChatRequest.conversation_id: int | None`
  - `TurnInput` 新字段：`history_ctx: dict`、`summary_upto_msg_id`、`layer1_from_msg_id`、`history_budget`、`layer1_budget`、`layer2_budget`、`current_user_msg_id`；新字段给默认值（`field(default_factory=dict)` / `None` / `0`），旧构造点不破
  - `_turn_dep` 流程：定会话 → `write_queue.wait_writes` → 读 conversation → 读历史行 → 读检查点 → 预算检查/构建 history_ctx → 检查点空则先读种子历史 → 写 user（拿 id）→ TurnInput
  - `done` data 增加 `conversation_id`
- 本任务**不做**分层降级/摘要触发（Task 12）。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_chat_continues_explicit_conversation(client, write_queue, sqlite_session_factory):
    first = await client.post("/api/chat", json=_body(session_id="s1"))
    cid = [d for n, d in sse_events(first.text) if n == "done"][0]["conversation_id"]
    second = await client.post(
        "/api/chat", json=_body(session_id="s2", conversation_id=cid)
    )
    assert second.status_code == 200
    assert await conversation_count(sqlite_session_factory) == 1

@pytest.mark.asyncio
async def test_chat_rejects_other_users_conversation(client):
    other = await client.post(
        "/api/chat", json=_body(session_id="other", user_id="other")
    )
    other_id = [d for n, d in sse_events(other.text) if n == "done"][0]["conversation_id"]
    resp = await client.post(
        "/api/chat", json=_body(conversation_id=other_id, user_id="u1")
    )
    assert resp.status_code == 404

@pytest.mark.asyncio
async def test_chat_returns_400_when_user_input_over_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "max_user_input_tokens", 1)
    resp = await client.post("/api/chat", json=_body(message="长" * 100))
    assert resp.status_code == 400
    assert "上下文" in resp.text or "输入" in resp.text

@pytest.mark.asyncio
async def test_done_includes_conversation_id(client):
    resp = await client.post("/api/chat", json=_body())
    done = [d for n, d in sse_events(resp.text) if n == "done"][0]
    assert "conversation_id" in done
```
再加：`wait_writes` 被调用（fake queue 记录）；历史读取/种子行为（检查点空 vs 非空）；**检查点为空但 DB 已有 `summary`/锚点**时 `history_ctx` 带摘要、`TurnInput` 带 DB 锚点且不崩；`history_ctx` 日志含摘要+滑窗；闲聊轮（不进 Agent）也打 `history_ctx`；user 行 id 传入 `TurnInput`。旧用例 `test_context_overflow_returns_400` 改成收紧 `model_context_window`，`test_db_failure_returns_503` 改为 monkeypatch `list_after`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_router.py tests/test_schemas.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `schemas.py`：`conversation_id: int | None = Field(default=None, ge=1)`。
- `chat.py`：
  - `_turn_dep` 增加 `write_queue: WriteQueue = Depends(get_write_queue)`。
  - 会话解析：`conversation_id` 有值 → `get_for_user`；无 → `store.get`/create；`store.set`。
  - `await write_queue.wait_writes(settings.write_barrier_timeout_seconds)`；False 只 warning。
  - 读 `get_for_user` 返回的 `Conversation`（summary/锚点）；读 `messages.list_after(cid, after_id=summary_upto)`。
  - `compute_budget(summary_text=conv.summary or "")`；`ContextBudgetError` → 400；当前 user `estimate_text_tokens > max_user_input_tokens` → 400。
  - `turn_id = new_turn_id()` 在依赖开头生成，`history_ctx` 日志与 `TurnInput` 共用同一个 id。
  - `render_history_window(rows_to_langchain(rows), limit=coreference_history_messages)`；`history_ctx = {"summary": conv.summary or "", "text": text, "count": count, "tokens": ...}`；`log_history_ctx`。
  - 读检查点 `graph.aget_state`；失败 503。检查点空时，在写 user **之前**读 `messages.list_for_conversation(cid, conversation_history_limit)` 作为种子历史（避免把本轮 user 读两遍）。
  - 写 user：`ids = await append_many(...)`；`current_user_msg_id = ids[0]`；`touch` conversation。
  - 种子：检查点空 → 种子历史转消息 + 当前 user；否则当前 user。
  - `TurnInput` 带新字段；`_graph_input` 传。
- `streaming.py`：`done` data 加 `conversation_id`。
- `tests/conftest.py`：`_wired_client` 给图注入 `load_history`（读 SQLite `messages.list_after`）；增加 fake summary manager 依赖覆盖（Task 12 用）。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_chat_router.py tests/test_schemas.py tests/test_agent_streaming.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/routers/chat.py app/agent/streaming.py app/schemas.py tests/conftest.py tests/test_chat_router.py tests/test_schemas.py
git commit -m "feat(context): 会话续聊、写屏障与预算/history_ctx 接入路由

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 12: `_turn_dep` 下半段：分层降级 + 摘要触发

**Files:**
- Modify: `app/routers/chat.py`、`app/main.py`
- Test: `tests/test_chat_router.py`、`tests/test_context_integration.py`、`tests/test_lifespan.py`

**Interfaces:**
- Produces:
  - `_turn_dep` 在预算/历史后调用 `plan_layers`；`demoted` → `conversations.update_layer1_from` + `layer1_demote` 日志；`trigger_summary` → `summary_manager.trigger(...)`
  - 新依赖 `get_summary_manager(request)`（`app.state.summary_manager`；测试可 override）
  - `_turn_dep` 调用 `trigger` 时传入 `layer2_tokens` / `layer2_budget`（Task 6 已留可选参数，负责打 `summary trigger` 日志）
- 本任务把 `TurnInput` 的锚点改成规划后的值。

- [ ] **Step 1: 写失败测试**

```python
from types import SimpleNamespace

@pytest.mark.asyncio
async def test_turn_dep_demotes_and_persists(monkeypatch, client, sqlite_session_factory):
    first = await client.post("/api/chat", json=_body(session_id="s1"))
    cid = [d for n, d in sse_events(first.text) if n == "done"][0]["conversation_id"]
    plan = SimpleNamespace(
        demoted=True, layer1_from_msg_id=2, layer1_tokens_before=100,
        layer1_tokens=50, turns_moved=1, trigger_summary=False, overflow=False,
        layer2_raw_messages=[], layer2_tokens=0,
        summary_from_msg_id=None, summary_upto_target=None,
    )
    monkeypatch.setattr("app.routers.chat.plan_layers", lambda *a, **k: plan)
    resp = await client.post("/api/chat", json=_body(session_id="s1"))
    assert resp.status_code == 200
    async with sqlite_session_factory() as session:
        conv = await session.get(Conversation, cid)
        assert conv.layer1_from_msg_id == 2

@pytest.mark.asyncio
async def test_turn_dep_triggers_summary_with_batch(monkeypatch, client):
    calls = []
    class FakeManager:
        def trigger(self, **kwargs):
            calls.append(kwargs); return True
    app.dependency_overrides[get_summary_manager] = lambda: FakeManager()
    plan = SimpleNamespace(
        demoted=False, overflow=False, trigger_summary=True,
        layer1_from_msg_id=2, layer1_tokens_before=10, layer1_tokens=10,
        turns_moved=0, layer2_raw_messages=[HumanMessage("旧问题")],
        layer2_tokens=50, summary_from_msg_id=1, summary_upto_target=2,
    )
    monkeypatch.setattr("app.routers.chat.plan_layers", lambda *a, **k: plan)
    resp = await client.post("/api/chat", json=_body(session_id="s2"))
    assert resp.status_code == 200
    assert calls[0]["from_msg_id"] == 1
    assert calls[0]["upto_msg_id"] == 2
    assert calls[0]["layer2_tokens"] == 50
```
再加：层 1 未超预算不降级；层 2 未超预算不触发；`summary skip reason=inflight` 路径（FakeManager 返回 False 时日志由 manager 打，路由不重复）；`test_lifespan` 断言 `summary_manager.drain()` 在 `engine.dispose()` 之前被调用（fake manager 记录顺序）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_router.py tests/test_context_integration.py -q`
Expected: FAIL。

- [ ] **Step 3: 实现**

- `chat.py`：
  - 把历史行转消息（带 db_id）；`plan_layers(..., layer1_budget=budget.layer1_budget, layer2_budget=budget.layer2_budget, min_raw_turns=settings.context_min_raw_turns, assistant_prefix_chars=settings.context_assistant_prefix_chars)`。
  - `demoted`：`await update_layer1_from(session, cid, plan.layer1_from_msg_id)`；`logger.info("layer1_demote ... 层1 降级 %d→%d turns_moved=%d layer1_from=%s", ...)`。
  - `plan.overflow`：`logger.warning("layer1_overflow ... 最后一组仍超预算")`。
  - `trigger_summary`：`summary_manager.trigger(conversation_id=cid, messages=plan.layer2_raw_messages, from_msg_id=plan.summary_from_msg_id, upto_msg_id=plan.summary_upto_target, layer2_tokens=plan.layer2_tokens, layer2_budget=budget.layer2_budget)`。
  - `TurnInput` 锚点用 `plan.layer1_from_msg_id`（降级后），`history_ctx` 仍用原 summary+滑窗。
- `summary.py`：确认 `trigger` 已按 Task 6 的可选参数打 `summary trigger conversation=... 层2 约 N token > 预算 M`；skip 日志补 reason。
- `main.py`：
  - lifespan 开头 `configure_logging(settings.log_file)`；
  - 算一次基线预算，`log_budget`；`ContextBudgetError` 时 `logger.error("上下文预算不足 ...")`，不阻断启动；`layer1_budget < context_turn_tokens` 时 `logger.warning("上下文预算不足：层1 连一轮稳态都装不下 ...")`；
  - `app.state.summary_manager = SummaryTaskManager(async_session_factory, get_chat_model, timeout=..., max_output_tokens=..., max_chars=...)`；
  - 关停顺序：`queue.drain()` → `summary_manager.drain()` → `close_rag_clients()` → 检查点关闭 → `engine.dispose()`。
- conftest：override `get_summary_manager`；`_no_agent_lifecycle` 里 patch `app.main.SummaryTaskManager` 或让 lifespan 用 fake factory，避免 TestClient 用例碰真模型。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_chat_router.py tests/test_context_integration.py tests/test_context_summary.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/routers/chat.py app/context/summary.py app/main.py tests/conftest.py tests/test_chat_router.py tests/test_context_integration.py
git commit -m "feat(context): 层1降级与后台摘要触发接入路由

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 13: 多会话只读接口

**Files:**
- Create: `app/routers/conversations.py`
- Modify: `app/main.py`
- Test: `tests/test_conversations_router.py`

**Interfaces:**
- Produces:
  - `GET /api/conversations?user_id=...` → `{"items":[{id, preview, updated_at, summarized, status}]}`
  - `GET /api/conversations/{id}/messages?user_id=...` → `{"items":[{id, role, content, created_at}]}`
  - 缺失/空白 `user_id` → 400；归属不匹配/不存在 → 404

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_list_conversations_preview_and_order(client, write_queue):
    await client.post("/api/chat", json=_body(session_id="a", message="第一个问题"))
    await client.post("/api/chat", json=_body(session_id="b", message="第二个问题"))
    await flush(write_queue)
    resp = await client.get("/api/conversations", params={"user_id": "u1"})
    items = resp.json()["items"]
    assert [item["preview"] for item in items] == ["第二个问题", "第一个问题"]
    assert items[0]["summarized"] is False

@pytest.mark.asyncio
async def test_messages_reject_other_user(client):
    other = await client.post(
        "/api/chat", json=_body(session_id="a", user_id="other")
    )
    cid = [d for n, d in sse_events(other.text) if n == "done"][0]["conversation_id"]
    resp = await client.get(
        f"/api/conversations/{cid}/messages", params={"user_id": "u1"}
    )
    assert resp.status_code == 404

@pytest.mark.asyncio
async def test_messages_returns_chronological_rows(client, write_queue):
    first = await client.post("/api/chat", json=_body(message="订单 1001"))
    cid = [d for n, d in sse_events(first.text) if n == "done"][0]["conversation_id"]
    await flush(write_queue)
    resp = await client.get(
        f"/api/conversations/{cid}/messages", params={"user_id": "u1"}
    )
    items = resp.json()["items"]
    assert [item["role"] for item in items] == ["user", "assistant"]
    assert [item["id"] for item in items] == sorted(item["id"] for item in items)
```
再加：`summarized=true`（插入摘要后）；`user_id` 缺失 400；历史上限。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_conversations_router.py -q`
Expected: FAIL，404（路由未挂）。

- [ ] **Step 3: 实现**

- `routers/conversations.py`：两个 `GET`，用 `get_session`；`list_for_user` / `get_for_user` / `list_for_conversation`；preview 截 30 字 + `…`；`updated_at` ISO 字符串。
- `main.py`：`app.include_router(conversations.router)`。
- `conversations.list_for_user` 已由 Task 3 提供。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_conversations_router.py -q`
Expected: PASS。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add app/routers/conversations.py app/main.py tests/test_conversations_router.py
git commit -m "feat(context): 会话列表与历史只读接口

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 14: 前端会话侧栏（Vibe Coding）

**Files:**
- Modify: `static/index.html`
- Create: `tests/dom/sidebar_check.mjs`、`tests/test_frontend_sidebar.py`

**说明：** 按项目规矩，`static/index.html` 直接做，不套 TDD；验证用 Node DOM 桩 + Chrome 截图。

- [ ] **Step 1: 实现侧栏布局与样式**

`body` 横向分栏：左侧 `aside#sidebar`（新对话按钮 + 会话列表），右侧主区（现有 header/#log/footer）。每项：preview、`MM-DD HH:mm`、`已摘要` 徽章、当前高亮。窄屏可折叠。

- [ ] **Step 2: 实现 JS 行为**

- `loadConversations()`：`GET /api/conversations?user_id=`；失败静默。
- `openConversation(id)`：`activeConversationId=id`、换新 `sessionId`、清空 log、`GET /api/conversations/{id}/messages`、重绘 user/assistant 气泡；之后 `send` 带 `conversation_id`。
- `newConversation()`：`activeConversationId=null`、换新 `sessionId`、清空 log。
- `handle("done")`：若 payload 有 `conversation_id` 且当前为空，回填并刷新侧栏；每轮 done 后刷新。
- 历史重绘跳过 tool/空 content；不挂引用/反馈。

- [ ] **Step 3: 写 Node DOM 桩**

`tests/dom/sidebar_check.mjs`：mock `fetch`，驱动页面脚本，断言：
- 侧栏渲染两个会话项（preview/徽章）；
- 点击第二项调用 messages 接口并按序渲染 user/assistant 气泡；
- 新对话清空 log、`activeConversationId` 为空；
- 列表接口失败时页面仍可发送（不抛异常）。

`tests/test_frontend_sidebar.py` 照 `test_frontend_ch06.py` 的模式跑 Node；Node 不在 PATH 时 skip。

- [ ] **Step 4: 验证**

Run: `uv run pytest tests/test_frontend_sidebar.py -q`
Expected: PASS 或 skip（无 Node）。
Chrome 无头截图：开两个会话、切回、已摘要徽章；把截图路径与肉眼结论记进 dev-notes。

- [ ] **Step 5: 提交 + 留痕**

```bash
git add static/index.html tests/dom/sidebar_check.mjs tests/test_frontend_sidebar.py
git commit -m "feat(frontend): 会话侧栏与历史回载

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 15: 评估脚本：预算 + default-20 + sidebar-api

**Files:**
- Create: `eval/run_ch07_eval.py`
- Test: `tests/test_ch07_eval_data.py`

**Interfaces:**
- `--case budget|default-20|sidebar-api|full`
- 独立检查点 `data/checkpoints-ch07-eval.sqlite`；每次跑前删除。
- 日志写到独立文件（`settings.log_file` 临时路径），case 读取并过滤会话。

- [ ] **Step 1: 写数据/断言测试**

`tests/test_ch07_eval_data.py`：
- 30 轮默认对话的剧本长度 ≥ 20；
- case 名称/CLI choices 存在；
- 预算 case 的演示配置常量与 spec §6.3 一致。

- [ ] **Step 2: 实现脚本**

- `budget`（零上游）：设置演示配置 → `compute_budget()` → 断言/打印 5650/3954/1695。
- `default-20`：默认 settings；`app.router.lifespan_context(app)` + `httpx.ASGITransport`；同一会话 20 轮短消息；每轮断言 200、有 token、done；读日志断言无 `layer1_demote` / `summary trigger` / `context_hard_trim`。
- `sidebar-api`：两个会话各聊一轮；GET 列表断言新在前/preview；GET 历史正序；越权 404。
- `full`：跑以上 + Task 16 的 case（Task 16 接入）。

- [ ] **Step 3: 跑 case**

Run: `uv run python -m eval.run_ch07_eval --case budget`
Expected: 退出码 0，打印 5650/3954/1695。
Run: `uv run python -m eval.run_ch07_eval --case sidebar-api`
Expected: 退出码 0。
`default-20` 打真上游，放到 Task 17 全量验收时跑（会花钱/耗时）。

- [ ] **Step 4: 提交 + 留痕**

```bash
git add eval/run_ch07_eval.py tests/test_ch07_eval_data.py
git commit -m "test(ch07): 预算与默认多轮/侧栏评估入口

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 16: 评估：demo-cascade + 摘要质量 + 非阻塞

**Files:**
- Modify: `eval/run_ch07_eval.py`
- Create: `eval/ch07_summary_samples.jsonl`
- Test: `tests/test_ch07_eval_data.py`

**说明：** 摘要 Prompt 是纯 Prompt 任务，本任务用标注样例验证，不写 TDD 单测。

- [ ] **Step 1: 准备标注样例**

`eval/ch07_summary_samples.jsonl` 每行：
```json
{"id":"s1","dialogue":["用户：订单 1001 的耳机能退吗","客服：签收 3 天内可以","用户：那我退，手机号 138xxxx"],"must_include":["1001","退"],"must_not_include":["13800000000 已退款"]}
```
至少 3 条，覆盖订单号、诉求、寒暄不残留、不得编造。

- [ ] **Step 2: 实现 `summary-quality`**

- 读样例；用生产 `SUMMARY_SYSTEM_PROMPT` + `render_summary_transcript` 调主模型；
- 断言 `must_include` 全部命中、`must_not_include` 不出现；
- 打印摘要供人复核；不通过退出码 1。

- [ ] **Step 3: 实现 `demo-cascade`**

- 设置演示配置（§6.3）；
- 同会话 20+ 轮剧本（含订单 1001、退款诉求，足够长以触发降级/摘要）；
- 每轮 200；读日志断言 `layer1_demote`、`summary trigger`、`summary done 第N段`；
- 再问「最开始那个订单后来怎么说」，断言回答含 `1001` 与诉求关键词；
- 查 `conversation_summaries` / `conversations.summary` 含 `1001`。

- [ ] **Step 4: 实现 `nonblocking`**

- 单测已证：`tests/test_context_summary.py::test_trigger_is_non_blocking_and_persists`；
- eval 里打印 `demo-cascade` 日志中 `summary start/done` 与本轮回答的时间顺序/耗时，断言 `elapsed_ms` 存在；若摘要完成早于回复，注明「本机快模型，非阻塞由单测证明」。

- [ ] **Step 5: 跑 case + 提交**

Run: `uv run python -m eval.run_ch07_eval --case summary-quality`
Expected: 退出码 0（或打印需人复核项）。
Run: `uv run python -m eval.run_ch07_eval --case demo-cascade`
Expected: 退出码 0；日志级联与召回断言通过（真上游，会花钱）。
```bash
git add eval/run_ch07_eval.py eval/ch07_summary_samples.jsonl tests/test_ch07_eval_data.py
git commit -m "test(ch07): 演示级联、摘要质量与非阻塞评估

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### Task 17: 退役旧裁剪、文档、全量验收与整分支评审

**Files:**
- Modify: `app/memory.py`、`app/routers/chat.py`、`app/config.py`、`.env.example`、`README.md`、`CLAUDE.md`、`tests/test_memory.py`、`tests/test_config.py`、`dev-notes/ch07.md`
- Delete: `tests/test_memory.py`（`build_context` 退役后无用）；或改写成只测 `SessionStore`/`rows_to_langchain`（`test_session_map.py` 已覆盖则删除）。

- [ ] **Step 1: 退役旧实现**

- 删除 `app/memory.py` 的 `ContextOverflowError`、`build_context`、`_complete_turns`、`_last_complete_turns`、`_turn_start`、`_is_complete_turn`；保留 `SessionStore`、`rows_to_langchain`。
- 删除 `app/config.py` 的 `context_token_budget`、`min_keep_turns`、`history_read_limit`；`.env.example` 同步删除/标注废弃。
- 删除 `tests/test_memory.py`（或改写）；更新 `tests/test_config.py` 不再断言旧字段。
- 确认 `app/routers/chat.py`、`app/agent/react.py` 无旧引用（`rg "build_context|context_token_budget|min_keep_turns|history_read_limit"`）。

- [ ] **Step 2: 文档**

- `README.md`：ch07 功能、DDL apply 命令（两个文件）、评估命令、默认/演示配置说明。
- `CLAUDE.md`：章节表加 ch07 完成、分支现状、命令、坑（新增：写屏障、锚点排他语义、预算常量校准）。
- `dev-notes/ch07.md`：本任务留痕。

- [ ] **Step 3: 全量单测**

Run: `uv run pytest -q`
Expected: 全绿（数量以实际为准，新增用例全部通过）。

- [ ] **Step 4: 真实评估**

Run: `uv run python -m eval.run_ch07_eval --case budget`
Run: `uv run python -m eval.run_ch07_eval --case default-20`
Run: `uv run python -m eval.run_ch07_eval --case demo-cascade`
Run: `uv run python -m eval.run_ch07_eval --case summary-quality`
Run: `uv run python -m eval.run_ch07_eval --case sidebar-api`
Expected: 全部退出码 0；`demo-cascade` 日志含级联；`default-20` 无降级/摘要。
若 `default-20` 误触发降级：只上调 `CONTEXT_KEEP_TURNS`/`CONTEXT_TURN_TOKENS`（乘积仍 > 5650），重跑；不得改演示数字。

- [ ] **Step 5: 整分支 code review**

按 `superpowers:requesting-code-review` 发起整分支评审；收到意见后按 `superpowers:receiving-code-review` 逐条核实/修复；修复后重跑 `uv run pytest -q` 与受影响评估 case。

- [ ] **Step 6: 收尾提交 + finish**

先 `git status --short` 核对；**不要**把 `.claude/`、`create-db-template.sql`、未计划的 `uv.lock` 变更带进来。按实际改动点名文件：

```bash
git add app tests eval docs dev-notes static sql README.md CLAUDE.md .env.example .gitignore
git commit -m "chore(ch07): 退役旧裁剪、文档与全量验收

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```
按 `superpowers:finishing-a-development-branch` 决定合并/保留分支；交付物：功能演示命令、测试结果、`dev-notes/ch07.md` 路径。
