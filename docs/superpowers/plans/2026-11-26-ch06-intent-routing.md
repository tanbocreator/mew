# ch06 指代消解、意图识别与退款子流程 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch05 的占位分流器做成正式版：多轮指代消解 + Query 改写、七类 + 「其他」的 LLM 意图识别、退款退货 / 售后的确定性子流程（订单 → 扩写 → 多查询检索 → 强制政策证据 → Agent 判断）、订单选择器与退款表单。

**Architecture:** 仍是 ch05 的「一张 LangGraph + 手写 ReAct Agent 节点」。新增 `resolve_coreference` 的正式实现、`classify_intent` 的八类 Prompt、`acquire_order → retrieve_policy → confidence_gate` 退款分支，以及 `offer_refund` UI 节点。槽位续跑用检查点里的 `awaiting_slot / pending_intent / pending_query` + 下一轮 `/api/chat` 的 `selected_order_id`，不引入 interrupt/子图。

**Tech Stack:** Python 3.12、FastAPI、LangChain、LangGraph、SQLAlchemy 2.x 异步 / MySQL、现有 Milvus + bge-reranker、单文件前端。

**Spec:** `docs/superpowers/specs/2026-11-26-ch06-intent-routing-design.md`（冲突时以 spec 为准；本计划是它的论证与任务分解）

## Global Constraints

- 技术栈定死：不新增依赖、不新增组件、不换库；没有 SQL / Milvus schema 变更。
- 涉及 LangChain / LangGraph / FastAPI 的接口，动手前先用 Context7 核实；与文档不符就停下来问，不自行换方案。
- `.env` 不进 git；`.env.example` 必须与 `app/config.py` 同步；**不要提交 `.claude/` 与 `create-db-template.sql`**。
- 单测不打真实上游、不打真库；pytest-asyncio 严格模式：异步测试加 `@pytest.mark.asyncio`，异步 fixture 用 `@pytest_asyncio.fixture`。
- 脚本一律 `uv run python -m <module>`；带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`。
- Prompt / 固定话术 / 事件名一旦写进 spec，逐字复现；改 Prompt 要重跑评估。
- **索引侧零改动**：扩写只发生在查询侧，知识仍只存一份。
- `query_order` 对同一 `order_id` 的旧字段（status / amount / created_at / tracking_no）必须与 ch02–ch05 完全一致。
- 每个任务结束：跑本任务测试 → 追记 `dev-notes/ch06.md` → commit。**不许收尾时一次性补记。**
- 分支 `ch06-intent-routing`，不直接改 `main`。
- 前端 `static/index.html` 按仓库例外走 Vibe Coding：不套 brainstorm / TDD / code review，验证用 Node DOM 桩 + Chrome 无头截图。

## Review Focus

1. **用户在退款子流程等待选订单时改问别的问题** → 下一轮必须清掉 `awaiting_slot / pending_intent / pending_query`，按新意图走，不能重复弹旧选择器（Task 6：`test_normal_turn_clears_pending_fields`）。
2. **续跑轮带 `selected_order_id` 但检查点里没有 pending** → 不能崩，退化成普通轮，靠订单号继续（Task 6：`test_resume_without_pending_falls_back_to_normal`）。
3. **意图分类器返回历史里不存在的订单号** → grounding 守卫必须丢弃，不能让 Agent 拿假订单回答（Task 2：`test_ungrounded_order_id_is_discarded`）。
4. **多查询检索里某一条查询失败** → 用成功的查询继续；只有全部失败才记 `retrieval_error`，不能把「一条失败」误报成「知识库挂了」（Task 4：`test_partial_query_failure_uses_successful`）。
5. **退款退货泛政策问题（无具体订单）** → 不弹订单选择器、不弹退款表单，仍走强制政策检索并由 Agent 回答（Task 7：`test_refund_policy_without_order_skips_selector_and_form`）。

---

### Task 0: Context7 接口核实与基线

**Files:**
- Modify: `dev-notes/ch06.md`（新增「阶段 1 · 接口核实」）

**Interfaces:**
- Consumes: spec §3 的四个核实点。
- Produces: 一份核实的接口结论；后续任务按结论写代码。

- [ ] **Step 1: 用 Context7 查四个接口**

用 `mcp__context7__resolve-library-id` + `mcp__context7__query-docs` 查：

1. LangChain `with_structured_output(..., method="function_calling")` 对
   `list[str]`、`str | None` 嵌套字段的支持；
2. `ChatOpenAI` 是否支持按实例覆盖 `model`；
3. LangGraph 节点返回 `None` 值（清 pending）时的状态合并语义；
4. FastAPI SSE `ServerSentEvent(data=dict)` 的 JSON 编码行为。

把「版本 / 结论 / 与 spec 是否一致」写进 `dev-notes/ch06.md`。任一条与
spec 不符，停下来问用户，不自行换库。

- [ ] **Step 2: 跑基线单测**

Run: `uv run pytest -q`
Expected: `388 passed`（或当前 main 的既有数量；记录实际值）。

- [ ] **Step 3: 提交留痕**

```bash
git add dev-notes/ch06.md
git commit -m "docs(ch06): Context7 接口核实与基线" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- dev-notes/ch06.md
```

---

### Task 1: 配置、模型覆盖与订单 mock 扩展

**Files:**
- Modify: `app/config.py`（ch05 配置段之后）
- Modify: `.env.example`
- Modify: `app/llm.py`
- Modify: `app/tools/order.py`
- Modify: `tests/test_config.py`
- Modify: `tests/test_llm.py`
- Modify: `tests/test_tools_mock.py`

**Interfaces:**
- Consumes: 无。
- Produces:
  - `Settings` 新字段：`coreference_history_messages=10`、`coreference_timeout_seconds=6.0`、`intent_model=""`、`intent_escalation_model=""`、`intent_escalation_threshold=0.6`、`intent_escalation_timeout_seconds=5.0`、`query_expansion_timeout_seconds=3.0`、`query_expansion_max_queries=4`、`refund_retrieval_timeout_seconds=20.0`、`order_picker_limit=3`。
  - `get_chat_model(model: str | None = None) -> ChatOpenAI`。
  - `lookup_order(order_id: str) -> dict`：键为 `order_id / status / amount / created_at / signed_at / category / product / tracking_no`。
  - `list_orders_for_user(user_id: str, limit: int = 3) -> list[dict]`。
  - `query_order` 返回 `lookup_order(order_id)`。

- [ ] **Step 1: 写失败测试（配置默认值）**

在 `tests/test_config.py` 追加：

```python
def test_ch06_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.coreference_history_messages == 10
    assert s.coreference_timeout_seconds == 6.0
    assert s.intent_model == ""
    assert s.intent_escalation_model == ""
    assert s.intent_escalation_threshold == 0.6
    assert s.intent_escalation_timeout_seconds == 5.0
    assert s.query_expansion_timeout_seconds == 3.0
    assert s.query_expansion_max_queries == 4
    assert s.refund_retrieval_timeout_seconds == 20.0
    assert s.order_picker_limit == 3
```

- [ ] **Step 2: 写失败测试（模型覆盖）**

在 `tests/test_llm.py` 追加：

```python
def test_get_chat_model_uses_model_override(monkeypatch):
    monkeypatch.setattr("app.llm.settings", _settings())

    model = get_chat_model("intent-small")

    assert model.model_name == "intent-small"
    assert model.openai_api_base == "http://upstream.test/v1"
```

- [ ] **Step 3: 写失败测试（订单 mock）**

在 `tests/test_tools_mock.py` 追加：

```python
from app.tools.order import list_orders_for_user, lookup_order

@pytest.mark.asyncio
async def test_lookup_order_agrees_with_query_order():
    order = lookup_order("A20261016001")
    tool = await _content("query_order", {"order_id": "A20261016001"})
    for key in (
        "order_id", "status", "amount", "created_at",
        "signed_at", "category", "product", "tracking_no",
    ):
        assert order[key] == tool[key]

def test_lookup_order_signed_at_only_when_signed():
    statuses = set()
    for index in range(40):
        order = lookup_order(f"X{index}")
        statuses.add(order["status"])
        assert (order["signed_at"] is not None) == (order["status"] == "已签收")
    assert "已签收" in statuses, "样本里必须出现已签收，否则只测了 None 分支"

def test_list_orders_for_user_is_deterministic_unique_and_consistent():
    first = list_orders_for_user("visitor-1")
    second = list_orders_for_user("visitor-1")
    other = list_orders_for_user("visitor-2")

    assert first == second
    assert first != other
    assert len(first) == 3
    assert len({item["order_id"] for item in first}) == 3
    for item in first:
        assert item == lookup_order(item["order_id"])

def test_order_helpers_are_not_model_tools():
    assert "lookup_order" not in TOOLS_BY_NAME
    assert "list_orders_for_user" not in TOOLS_BY_NAME
```

- [ ] **Step 4: 跑测试确认失败**

Run: `uv run pytest tests/test_config.py::test_ch06_settings_defaults tests/test_llm.py::test_get_chat_model_uses_model_override tests/test_tools_mock.py -q`
Expected: FAIL（字段不存在 / import 失败 / 缺少新键）。

- [ ] **Step 5: 实现配置与 `.env.example`**

在 `app/config.py` 的 ch05 段之后加：

```python
    # ── ch06 指代消解 / 意图识别 / 退款子流程 ──
    coreference_history_messages: int = 10
    coreference_timeout_seconds: float = 6
    # 空 = 直接用主模型；非空 = 小模型先判，低置信度升级主模型重判一次。
    intent_model: str = ""
    intent_escalation_model: str = ""
    intent_escalation_threshold: float = 0.6
    intent_escalation_timeout_seconds: float = 5
    query_expansion_timeout_seconds: float = 3
    query_expansion_max_queries: int = 4
    refund_retrieval_timeout_seconds: float = 20
    order_picker_limit: int = 3
```

`.env.example` 同步以上字段，注释写清「默认主模型；成本吃紧时再配
`INTENT_MODEL` 小模型」。

- [ ] **Step 6: 实现模型覆盖**

`app/llm.py` 的 `get_chat_model` 改为：

```python
def get_chat_model(model: str | None = None) -> ChatOpenAI:
    ...
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=model or settings.llm_model,
        temperature=settings.llm_temperature,
        **_extra_body(),
    )
```

- [ ] **Step 7: 实现订单 mock**

`app/tools/order.py`：

- 保留 `_STATUSES`。
- 新增 `_ORDER_CATEGORIES = ("宠物食品", "宠物用品", "服饰", "数码配件", "家居")` 与
  `_ORDER_PRODUCTS`（不少于 6 个宠物商品名）。
- `lookup_order(order_id)`：`status / amount / created_at` 仍从
  `rng_for("order", order_id)` 取；`tracking_no(order_id)` 不变；新增
  `signed_at / category / product` 从独立的 `rng_for("order_meta", order_id)`
  取，**不许从原 rng 流多取数**（会改变旧字段）。
- `signed_at` 只在 `status == "已签收"` 时给 0–12 天前的日期，否则 `None`。
- `list_orders_for_user(user_id, limit=3)`：`rng_for("user_orders", user_id)`
  生成不重复的 `SO` + 6 位数字，逐个 `lookup_order`。
- `query_order` 的 `@tool` 函数体改成 `return lookup_order(order_id)`，签名
  与 docstring 不动。

- [ ] **Step 8: 跑测试**

Run: `uv run pytest tests/test_config.py tests/test_llm.py tests/test_tools_mock.py -q`
Expected: PASS；再跑 `uv run pytest tests/test_tools_db.py -q` 确认工单等不受影响。

- [ ] **Step 9: 追记 dev-notes 并提交**

在 `dev-notes/ch06.md` 追加「任务 1 · 配置与订单 mock」：新增字段、订单
新字段、一个翻车点（若有）。

```bash
git add app/config.py .env.example app/llm.py app/tools/order.py tests/test_config.py tests/test_llm.py tests/test_tools_mock.py dev-notes/ch06.md
git commit -m "feat(ch06): 配置、模型覆盖与订单 mock 扩展" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/config.py .env.example app/llm.py app/tools/order.py tests/test_config.py tests/test_llm.py tests/test_tools_mock.py dev-notes/ch06.md
```

---

### Task 2: 指代消解与 Query 改写

**Files:**
- Create: `app/prompts/coreference.py`
- Modify: `app/rag/query_understanding.py`（`_clean_keywords` → `clean_keywords`）
- Create: `app/agent/understanding.py`
- Create: `tests/test_agent_understanding.py`

**Interfaces:**
- Consumes: `app/config.py` 的 `coreference_history_messages` / `coreference_timeout_seconds`。
- Produces:
  - `clean_keywords(values: list[str], *, max_items: int = 8) -> list[str]`（公开；`build_query_plan` 继续用它）。
  - `QueryUnderstanding`（frozen dataclass：`resolved_query: str`、`keywords: list[str]`、`order_id: str | None`、`needs_order: bool`）。
  - `QueryUnderstandingDraft(BaseModel)`（字段同名；字段描述进 JSON schema）。
  - `COREFERENCE_SYSTEM_PROMPT`。
  - `resolve_query(question: str, history: Sequence[BaseMessage], *, model=None, timeout: float | None = None, selected_order_id: str | None = None) -> QueryUnderstanding`。

- [ ] **Step 1: 写失败测试**

`tests/test_agent_understanding.py` 用与 `tests/test_query_understanding.py`
相同的 `FakeModel` / `FakeRunner` 形状（`with_structured_output` 返回
`ainvoke` 的 runner）。测试名与断言：

```python
@pytest.mark.asyncio
async def test_passthrough_when_model_returns_same():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="退货政策是什么"))
    result = await resolve_query("退货政策是什么", [], model=model)
    assert result.resolved_query == "退货政策是什么"
    assert result.order_id is None and result.needs_order is False

@pytest.mark.asyncio
async def test_history_is_rendered_and_sent():
    model = FakeModel(QueryUnderstandingDraft(
        resolved_query="订单 1001 能退吗", order_id="1001", needs_order=True))
    history = [HumanMessage("订单 1001 的物流到哪了"), AIMessage("运输中")]
    result = await resolve_query("这个能退吗", history, model=model)
    text = model.messages[-1].content
    assert "订单 1001 的物流到哪了" in text and "客服" in text
    assert result.order_id == "1001" and result.needs_order is True

@pytest.mark.asyncio
async def test_ungrounded_order_id_is_discarded(caplog):
    model = FakeModel(QueryUnderstandingDraft(
        resolved_query="订单 9999 能退吗", order_id="9999", needs_order=True))
    with caplog.at_level("WARNING"):
        result = await resolve_query("这个能退吗", [], model=model)
    assert result.order_id is None and result.needs_order is False
    assert "订单号" in caplog.text

@pytest.mark.asyncio
async def test_grounded_order_id_is_kept():
    model = FakeModel(QueryUnderstandingDraft(
        resolved_query="订单 1001 能退吗", order_id="1001", needs_order=True))
    result = await resolve_query("订单 1001 能退吗", [], model=model)
    assert result.order_id == "1001" and result.needs_order is True

@pytest.mark.asyncio
async def test_selected_order_hint_is_forced():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="能退吗"))
    result = await resolve_query(
        "这个能退吗", [], model=model, selected_order_id="SO123456")
    assert result.order_id == "SO123456" and result.needs_order is True
    assert "SO123456" in result.resolved_query

@pytest.mark.asyncio
async def test_selected_hint_fail_open_keeps_order():
    model = FakeModel(exc=RuntimeError("上游挂了"))
    result = await resolve_query(
        "这个能退吗", [], model=model, selected_order_id="SO123456")
    assert result.order_id == "SO123456" and result.needs_order is True
    assert "SO123456" in result.resolved_query

@pytest.mark.asyncio
async def test_empty_resolved_falls_back_to_question():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="  "))
    result = await resolve_query("退货政策是什么", [], model=model)
    assert result.resolved_query == "退货政策是什么"

@pytest.mark.asyncio
async def test_timeout_falls_back():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="x"), delay=1.0)
    result = await resolve_query("退货政策是什么", [], model=model, timeout=0.01)
    assert result.resolved_query == "退货政策是什么"

@pytest.mark.asyncio
async def test_keywords_are_cleaned():
    model = FakeModel(QueryUnderstandingDraft(
        resolved_query="退货运费谁出",
        keywords=["退货运费", "  ", "退货运费", "运费"] + [f"词{i}" for i in range(10)],
    ))
    result = await resolve_query("退货的钱谁出", [], model=model)
    assert result.keywords[:3] == ["退货运费", "运费", "词0"]
    assert len(result.keywords) == 8
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_understanding.py -q`
Expected: FAIL（`ModuleNotFoundError` / `resolve_query` 不存在）。

- [ ] **Step 3: 实现 `clean_keywords`**

`app/rag/query_understanding.py`：把 `_clean_keywords(values)` 改名为
`clean_keywords(values, *, max_items=8)`，`build_query_plan` 的调用改成
`clean_keywords(getattr(draft, "keywords", []))`。行为不变（去空、去重保序、
截断）。

- [ ] **Step 4: 写 Prompt**

`app/prompts/coreference.py` 的 `COREFERENCE_SYSTEM_PROMPT` 必须包含 spec
§7.2 的七条规则与五条 few-shot：

- 已完整原样透传；只使用原话/历史信息；订单号只能逐字出现；需要具体订单
  才回答时 `needs_order=true`；历史里的订单/商品可以补进当前问题；
  `keywords` 最多 8 个；给了 `selected_order_id` 就视为已确认订单号。
- few-shot：历史订单 1001 +「这个能退吗」→「订单 1001 能退吗」；
  「退货政策是什么」原样；历史猫粮 +「那它多少钱」；
  无历史「我要退款」→「我要申请退款」+ needs_order；
  「订单 1001 的退款什么时候到账」原样。

- [ ] **Step 5: 实现 `resolve_query`**

`app/agent/understanding.py`：

```python
@dataclass(frozen=True)
class QueryUnderstanding:
    resolved_query: str
    keywords: list[str]
    order_id: str | None
    needs_order: bool

class QueryUnderstandingDraft(BaseModel):
    resolved_query: str = Field(description="补全后的完整问题；已完整则原样返回")
    keywords: list[str] = Field(default_factory=list, description="检索关键词与同义词，最多 8 个")
    order_id: str | None = Field(default=None, description="用户原话或历史里逐字出现的订单号；没有就 null")
    needs_order: bool = Field(default=False, description="是否必须结合某一张具体订单才能回答")

async def resolve_query(question, history, *, model=None, timeout=None, selected_order_id=None):
    ...
```

实现要点：

- `question.strip()` 为空 → `QueryUnderstanding("", [], None, False)`，不调模型。
- 历史只取最近 `settings.coreference_history_messages` 条纯文本
  `HumanMessage` / `AIMessage`（跳过有 `tool_calls` 的 assistant 与所有
  `ToolMessage`），渲染成「用户：… / 客服：…」。
- Human 消息格式：
  ```
  对话历史：
  {history_text}

  当前问题：{question}

  [已选订单] {selected_order_id}   # 仅在给了 hint 时出现
  ```
- 结构化调用 `model.with_structured_output(QueryUnderstandingDraft,
  method="function_calling").ainvoke([SystemMessage(COREFERENCE_SYSTEM_PROMPT),
  HumanMessage(human)])`，整体 `asyncio.wait_for`。
- `haystack = question + "\n" + history_text`；`draft.order_id` 不是
  `haystack` 的子串 → 丢弃 + `logger.warning("...订单号...")`。
- `needs_order = draft.needs_order or order_id is not None`。
- `resolved_query = draft.resolved_query.strip() or question`。
- `selected_order_id` 非空：无论模型返回什么，强制
  `order_id=selected_order_id`、`needs_order=True`；`resolved_query` 不含
  该订单号时追加 `（订单 {selected_order_id}）`。
- 任何异常/超时：有 hint 时返回
  `QueryUnderstanding(f"{question}（订单 {hint}）", [], hint, True)`；
  否则返回 `QueryUnderstanding(question, [], None, False)`，warning。

- [ ] **Step 6: 跑测试**

Run: `uv run pytest tests/test_agent_understanding.py tests/test_query_understanding.py -q`
Expected: PASS（含既有查询改写测试，确认 `clean_keywords` 改名无回归）。

- [ ] **Step 7: 追记 dev-notes 并提交**

追加「任务 2 · 指代消解与改写」；记 Prompt 版本、grounding 守卫、任何翻车。

```bash
git add app/prompts/coreference.py app/rag/query_understanding.py app/agent/understanding.py tests/test_agent_understanding.py dev-notes/ch06.md
git commit -m "feat(ch06): 指代消解与 Query 改写" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/prompts/coreference.py app/rag/query_understanding.py app/agent/understanding.py tests/test_agent_understanding.py dev-notes/ch06.md
```

---

### Task 3: 意图识别正式版与降级路

**Files:**
- Modify: `app/prompts/intent.py`
- Modify: `app/agent/deps.py`
- Modify: `app/agent/nodes.py`（`classify_intent` 的输入、预算与 fail-open）
- Modify: `tests/agent_fakes.py`
- Modify: `tests/test_agent_intent.py`
- Modify: `tests/test_agent_graph.py`
- Modify: `tests/test_prompts_ch05.py`

**Interfaces:**
- Consumes: `get_chat_model(model=...)`（Task 1）。
- Produces:
  - `Intent` 八个值（新增 `OTHER = "其他"`）。
  - `IntentClassification`：**只有** `intent: Intent` 与 `confidence: float`。
  - `INTENT_SYSTEM_PROMPT`：八类枚举 + 9 条 few-shot + 强制 JSON + 其他兜底。
  - `default_classify_intent(primary_model, *, escalation_model=None, threshold=0.6, primary_timeout=None, escalation_timeout=None) -> Callable[[str], Awaitable[IntentClassification]]`。

- [ ] **Step 1: 写失败测试（schema / Prompt / 节点）**

更新 `tests/test_agent_intent.py`：

- `test_classify_intent_returns_structured_output`：构造
  `IntentClassification(intent=Intent.LOGISTICS, confidence=0.88)`；断言
  `update["intent"] == "物流"`、`intent_confidence == 0.88`、
  `intent_reason == ""`。
- `test_classify_intent_fail_open_on_exception`：断言
  `update["intent"] == "其他"`、`intent_confidence == 0.0`、
  `"fail-open" in update["intent_reason"]`。
- `test_classify_intent_fail_open_on_timeout`：同上，改断言「其他」；
  monkeypatch `settings.intent_timeout_seconds = 0.01` 与
  `settings.intent_model = ""`（否则外层预算会带上升级超时，慢调用不会超时）。
- 新增 `test_intent_schema_has_exactly_two_fields`：
  ```python
  assert set(IntentClassification.model_fields) == {"intent", "confidence"}
  ```
- 新增 `test_intent_prompt_lists_all_eight_and_few_shots`：
  ```python
  for value in ("物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "闲聊", "其他"):
      assert value in INTENT_SYSTEM_PROMPT
  assert "帮我写一首诗" in INTENT_SYSTEM_PROMPT
  assert "我的快递怎么还没到" in INTENT_SYSTEM_PROMPT
  ```

更新 `tests/test_prompts_ch05.py` 的 `test_intent_prompt_lists_all_seven`
为 `..._all_eight`，循环里加「其他」。

- [ ] **Step 2: 写失败测试（降级路）**

在 `tests/test_agent_intent.py` 追加一个最小结构化假模型：

```python
class _Structured:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, 0
    def with_structured_output(self, schema, method=None):
        return self
    async def ainvoke(self, messages):
        self.calls += 1
        if self.exc: raise self.exc
        return self.result

@pytest.mark.asyncio
async def test_escalates_only_below_threshold():
    primary = _Structured(IntentClassification(intent=Intent.OTHER, confidence=0.3))
    escalation = _Structured(IntentClassification(intent=Intent.REFUND, confidence=0.9))
    classify = default_classify_intent(primary, escalation_model=escalation, threshold=0.6)
    result = await classify("这单能退吗")
    assert result.intent is Intent.REFUND
    assert primary.calls == 1 and escalation.calls == 1

@pytest.mark.asyncio
async def test_does_not_escalate_above_threshold():
    primary = _Structured(IntentClassification(intent=Intent.LOGISTICS, confidence=0.9))
    escalation = _Structured(IntentClassification(intent=Intent.REFUND, confidence=0.9))
    classify = default_classify_intent(primary, escalation_model=escalation, threshold=0.6)
    result = await classify("物流到哪了")
    assert result.intent is Intent.LOGISTICS and escalation.calls == 0

@pytest.mark.asyncio
async def test_escalation_failure_keeps_primary():
    primary = _Structured(IntentClassification(intent=Intent.OTHER, confidence=0.2))
    escalation = _Structured(exc=RuntimeError("大模型挂了"))
    classify = default_classify_intent(primary, escalation_model=escalation)
    result = await classify("随便问点什么")
    assert result.intent is Intent.OTHER
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_intent.py tests/test_prompts_ch05.py -q`
Expected: FAIL（`OTHER` 不存在 / schema 仍有 reason / 降级函数不存在）。

- [ ] **Step 4: 实现 Intent 与 Prompt**

`app/prompts/intent.py`：

- 加 `OTHER = "其他"`。
- `IntentClassification` 删 `reason`。
- 重写 `INTENT_SYSTEM_PROMPT`：八类定义（商品咨询包含「配送与运费」），
  9 条 few-shot（spec §8.2 的列表），规则「只判要干什么、不回答、不抽槽位、
  拿不准归其他」。

- [ ] **Step 5: 实现 `default_classify_intent`**

`app/agent/deps.py`：

```python
def default_classify_intent(
    primary_model: BaseChatModel,
    *,
    escalation_model: BaseChatModel | None = None,
    threshold: float = 0.6,
    primary_timeout: float | None = None,
    escalation_timeout: float | None = None,
) -> Callable[[str], Awaitable[IntentClassification]]:
    primary = primary_model.with_structured_output(IntentClassification, method="function_calling")
    escalation = (
        escalation_model.with_structured_output(IntentClassification, method="function_calling")
        if escalation_model is not None else None
    )
    ...
```

行为：主模型调用（`asyncio.wait_for`）；`escalation is None` 或
`confidence >= threshold` 直接返回；否则升级一次，失败/超时保留主结果并
warning。消息是 `[SystemMessage(INTENT_SYSTEM_PROMPT), HumanMessage(question)]`。

`default_deps` 装配：

```python
primary = model
if settings.intent_model:
    primary = get_chat_model(settings.intent_model)
escalation = None
if settings.intent_model:
    escalation = get_chat_model(settings.intent_escalation_model or None)
classify_intent = default_classify_intent(
    primary,
    escalation_model=escalation,
    threshold=settings.intent_escalation_threshold,
    primary_timeout=settings.intent_timeout_seconds,
    escalation_timeout=settings.intent_escalation_timeout_seconds,
)
```

- [ ] **Step 6: 改 `Nodes.classify_intent`**

- 输入：`state.get("resolved_query") or state.get("user_message", "")`。
- 外层 `wait_for` 预算：
  `settings.intent_timeout_seconds + (settings.intent_escalation_timeout_seconds
  if settings.intent_model else 0)`——没配小模型时不许把升级超时算进去，
  否则 fail-open 会从 5s 变成 10s。
- 成功返回 `intent_reason=""`，日志不带 `result.reason`。
- 异常/超时返回 `"intent": "其他"`、`"intent_confidence": 0.0`、
  `"intent_reason": "分类失败，fail-open 到其他"`。

- [ ] **Step 7: 更新假模型与既有测试**

- `tests/agent_fakes.py` 的 `keyword_classifier`：
  - 删除 `reason=...`；
  - `else` 分支改为 `Intent.OTHER`。
- `tests/test_agent_graph.py` 的 `_intent` 删 `reason`；
  `test_unknown_intent_fail_open_routes_business` 断言 `intent == "其他"`。
- 全仓搜 `IntentClassification(`，只允许两字段构造。

- [ ] **Step 8: 跑测试**

Run: `uv run pytest tests/test_agent_intent.py tests/test_agent_graph.py tests/test_prompts_ch05.py -q`
Expected: PASS。

- [ ] **Step 9: 追记 dev-notes 并提交**

追加「任务 3 · 意图识别与降级路」；记 Prompt 版本、few-shot 列表、失败
兜底从售后改其他的理由。

```bash
git add app/prompts/intent.py app/agent/deps.py app/agent/nodes.py tests/agent_fakes.py tests/test_agent_intent.py tests/test_agent_graph.py tests/test_prompts_ch05.py dev-notes/ch06.md
git commit -m "feat(ch06): 八类意图 Prompt 与降级路" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/prompts/intent.py app/agent/deps.py app/agent/nodes.py tests/agent_fakes.py tests/test_agent_intent.py tests/test_agent_graph.py tests/test_prompts_ch05.py dev-notes/ch06.md
```

---

### Task 4: Query 扩写与多查询检索

**Files:**
- Create: `app/prompts/expansion.py`
- Modify: `app/rag/query_understanding.py`（`QueryExpansionDraft` / `build_expanded_queries`）
- Modify: `app/rag/retrieval.py`（`retrieve_multi`）
- Modify: `tests/test_query_understanding.py`
- Create: `tests/test_retrieval_multi.py`

**Interfaces:**
- Consumes: `clean_keywords`（Task 2）、`_backfill` / `_rerank` / `retrieve` / `VectorHit` / `settings`。
- Produces:
  - `QueryExpansionDraft(BaseModel)`：**只有** `queries: list[str]`。
  - `build_expanded_queries(question: str, order: dict | None = None, *, model=None, timeout: float | None = None, max_queries: int | None = None) -> list[str]`。
  - `retrieve_multi(queries: Sequence[str], *, plan: QueryPlan, top_k: int | None = None, category: str | None = None, embedder=None, store=None, session_factory=None, reranker=None) -> list[RetrievedChunk]`。

- [ ] **Step 1: 写失败测试（扩写）**

在 `tests/test_query_understanding.py` 追加（复用 `FakeModel`）：

```python
from app.rag.query_understanding import QueryExpansionDraft, build_expanded_queries

@pytest.mark.asyncio
async def test_expansion_keeps_original_first_and_dedupes():
    model = FakeModel(QueryExpansionDraft(queries=["退货运费谁出", "退货 运费", "退货运费谁出", "  "]))
    queries = await build_expanded_queries("退货运费谁出", model=model)
    assert queries == ["退货运费谁出", "退货 运费"]

@pytest.mark.asyncio
async def test_expansion_caps_max_queries():
    model = FakeModel(QueryExpansionDraft(queries=["a", "b", "c", "d", "e"]))
    queries = await build_expanded_queries("原问题", model=model, max_queries=3)
    assert queries == ["原问题", "a", "b"]

@pytest.mark.asyncio
async def test_expansion_failure_falls_back(caplog):
    model = FakeModel(exc=RuntimeError("上游 500"))
    with caplog.at_level("WARNING"):
        queries = await build_expanded_queries("退货运费谁出", model=model)
    assert queries == ["退货运费谁出"]
    assert "扩写" in caplog.text

@pytest.mark.asyncio
async def test_expansion_schema_has_only_queries():
    assert set(QueryExpansionDraft.model_fields) == {"queries"}
```

- [ ] **Step 2: 写失败测试（多查询检索）**

`tests/test_retrieval_multi.py` 自建 `MultiStore`（按 `query_text` 返回
不同 hybrid 列表）、`FakeEmbedder`、`FakeReranker`（可复用
`tests/test_retrieval.py` 的形状，但不要 import 测试模块内部类；在本文件
复制最小版本）。关键断言：

```python
@pytest.mark.asyncio
async def test_multi_query_rrf_merges_and_dedupes(monkeypatch, sqlite_session_factory):
    # 查询 A -> [1, 2]；查询 B -> [2, 3]
    # 合并分：2 = 1/62 + 1/61，1 = 1/61，3 = 1/62
    # 重排分数全相等时，稳定排序保持合并顺序 [2, 1, 3]
    ...
    assert [hit.chunk_id for hit in hits] == [2, 1, 3]

@pytest.mark.asyncio
async def test_multi_query_backfills_once_and_reranks_once(...):
    calls = []
    async def fake_backfill(raw, factory):
        calls.append(list(raw))
        return [_chunk(hit.id) for hit in raw]
    monkeypatch.setattr("app.rag.retrieval._backfill", fake_backfill)
    ...
    assert len(calls) == 1
    assert len(reranker.calls) == 1
    assert reranker.calls[0]["query"] == plan.canonical

@pytest.mark.asyncio
async def test_partial_query_failure_uses_successful(caplog):
    # 第二条查询的 embed_query 抛异常；断言结果来自第一条，warning 含失败查询
    ...

@pytest.mark.asyncio
async def test_all_query_failures_raise():
    # 两条都抛；pytest.raises(RuntimeError)
    ...
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_query_understanding.py tests/test_retrieval_multi.py -q`
Expected: FAIL（import / 函数不存在）。

- [ ] **Step 4: 实现扩写 Prompt 与函数**

`app/prompts/expansion.py`：按 spec §9.2 的 5 条规则写系统 Prompt，
强调「只输出 queries、3–5 条、覆盖政策/条件/运费/例外、保留实体、不编造」。

`app/rag/query_understanding.py`：

- `QueryExpansionDraft` 只有 `queries`。
- `build_expanded_queries`：
  - `question.strip()` 为空 → `[]`。
  - `order` 非空时，把订单摘要（order_id/status/category/signed_at/amount/product）
    作为 Human 消息的一部分；不要带 user_id。
  - structured output + `asyncio.wait_for(query_expansion_timeout_seconds)`。
  - 清洗：strip、去空、去重保序、原问题放第一位（没有就补）、截断到
    `max_queries`（默认 `settings.query_expansion_max_queries`）。
  - 失败/空输出 → `[question]`，warning。

- [ ] **Step 5: 实现 `retrieve_multi`**

`app/rag/retrieval.py`：

- 查询清洗去重；空 → `[]`。
- 只有一条 → 直接 `return await retrieve(q, strategy=Strategy.HYBRID_RERANK,
  top_k=top_k, category=category, plan=plan, embedder=..., store=...,
  session_factory=..., reranker=...)`。
- 多条：
  - `expr = _category_expr(category)`。
  - 每条查询一个协程：`vector = await embedder.embed_query(q)`；
    `bm25_text = _bm25_query(plan) if q == plan.canonical else q`；
    `raw = await store.hybrid_search(vector, bm25_text, limit=settings.rag_fusion_top_k,
    rrf_k=settings.rag_rrf_k, expr=expr)`。
  - `asyncio.gather(..., return_exceptions=True)`；失败的记 warning 并跳过；
    全部失败抛第一个异常。
  - 跨查询 RRF：`scores[hit.id] += 1 / (settings.rag_rrf_k + rank + 1)`；
    按 `(-score, id)` 排序；构造 `VectorHit(id, score)`。
  - `_backfill` 一次；`_rerank(plan.canonical, hits, limit, reranker)` 一次。
- `limit = settings.rag_rerank_top_n if top_k is None else top_k`。

- [ ] **Step 6: 跑测试**

Run: `uv run pytest tests/test_query_understanding.py tests/test_retrieval_multi.py tests/test_retrieval.py -q`
Expected: PASS；既有四策略测试不回归。

- [ ] **Step 7: 追记 dev-notes 并提交**

追加「任务 4 · Query 扩写与多查询检索」；记 RRF 合并语义、单条快路、
部分失败口径。

```bash
git add app/prompts/expansion.py app/rag/query_understanding.py app/rag/retrieval.py tests/test_query_understanding.py tests/test_retrieval_multi.py dev-notes/ch06.md
git commit -m "feat(ch06): Query 扩写与多查询 RRF 检索" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/prompts/expansion.py app/rag/query_understanding.py app/rag/retrieval.py tests/test_query_understanding.py tests/test_retrieval_multi.py dev-notes/ch06.md
```

---

### Task 5: `resolve_coreference` 正式版（普通路径）与状态字段

**Files:**
- Modify: `app/agent/state.py`
- Modify: `app/agent/nodes.py`
- Modify: `app/agent/deps.py`
- Modify: `tests/agent_fakes.py`
- Modify: `tests/test_agent_intent.py`（resolve 两个用例）
- Create: `tests/test_agent_coref_node.py`（新增普通路径/清 pending 用例）

**Interfaces:**
- Consumes: `resolve_query` / `QueryUnderstanding`（Task 2）。
- Produces:
  - `ChatState` 新字段：`query_keywords: list[str]`、`order_id: str | None`、`needs_order: bool`、`refund_order: dict | None`、`awaiting_slot: str | None`、`pending_intent: str | None`、`pending_query: str | None`、`resume_refund: bool`、`selected_order_id: str | None`。
  - `AgentDeps.understand_query: Callable[..., Awaitable[QueryUnderstanding]]`。
  - `make_deps(understand_query=...)` 默认返回原话透传。

- [ ] **Step 1: 写失败测试**

`tests/test_agent_coref_node.py`：

```python
@pytest.mark.asyncio
async def test_resolve_coreference_writes_understanding_fields():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("订单 1001 能退吗", ["退货"], "1001", True)
    nodes, events = _nodes(understand_query=understand)
    update = await nodes.resolve_coreference({
        "messages": [HumanMessage("这个能退吗", id="h1")],
        "user_message": "这个能退吗",
        "turn_id": "t",
    })
    assert update["resolved_query"] == "订单 1001 能退吗"
    assert update["query_keywords"] == ["退货"]
    assert update["order_id"] == "1001" and update["needs_order"] is True
    assert update["resume_refund"] is False
    assert events[0]["resolved"] == "订单 1001 能退吗"

@pytest.mark.asyncio
async def test_normal_turn_clears_pending_fields():
    nodes, _ = _nodes()
    update = await nodes.resolve_coreference({
        "messages": [HumanMessage("我想问别的", id="h1")],
        "user_message": "我想问别的",
        "turn_id": "t",
        "awaiting_slot": "order_id",
        "pending_intent": "退款退货",
        "pending_query": "我要退款",
        "refund_order": {"order_id": "SO1"},
        "selected_order_id": None,
    })
    assert update["awaiting_slot"] is None
    assert update["pending_intent"] is None
    assert update["pending_query"] is None
    assert update["refund_order"] is None

@pytest.mark.asyncio
async def test_resolve_coreference_removes_dangling_tail():
    # 复用现有 test_agent_intent 的断言
```

更新 `tests/test_agent_intent.py` 的两个 resolve 用例：默认 fake understanding
返回原话；`resolved_query` 断言不变；`messages` 只在有残轮时出现。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_coref_node.py tests/test_agent_intent.py -q`
Expected: FAIL（`AgentDeps` 没有 `understand_query` / 返回字段缺失）。

- [ ] **Step 3: 加状态字段**

`app/agent/state.py` 的 `ChatState` 在「节点产物」组加 §5.1 的九个字段。
`query_keywords` 注释写「只用于检索侧」。

- [ ] **Step 4: 加依赖与假函数**

`app/agent/deps.py`：

- `AgentDeps` 加 `understand_query`。
- `default_deps`：
  ```python
  from app.agent.understanding import resolve_query
  async def understand(question, history, *, selected_order_id=None):
      return await resolve_query(
          question, history,
          timeout=settings.coreference_timeout_seconds,
          selected_order_id=selected_order_id,
      )
  ```
- `tests/agent_fakes.py` 加默认：
  ```python
  async def _passthrough_understanding(question, history, *, selected_order_id=None):
      return QueryUnderstanding(question, [], selected_order_id, bool(selected_order_id))
  ```
  `make_deps` 加参数并注入；`AgentDeps` 构造补字段。

- [ ] **Step 5: 改 `Nodes.resolve_coreference` 普通路径**

按 spec §6.1 正常路径实现：sanitize → 调 `deps.understand_query(user_message,
messages[:-1])` → 返回 9 个字段 + 可选 `RemoveMessage`。续跑路径留到 Task 6。

`stage` 字段：`resolved`、`order_id`、`needs_order`、`removed`。

- [ ] **Step 6: 跑测试**

Run: `uv run pytest tests/test_agent_coref_node.py tests/test_agent_intent.py tests/test_agent_graph.py -q`
Expected: PASS；图测试因默认 understanding 透传不受影响。

- [ ] **Step 7: 追记 dev-notes 并提交**

追加「任务 5 · resolve 正式版普通路径」；记九字段与清 pending 的理由。

```bash
git add app/agent/state.py app/agent/nodes.py app/agent/deps.py tests/agent_fakes.py tests/test_agent_intent.py tests/test_agent_coref_node.py dev-notes/ch06.md
git commit -m "feat(ch06): resolve_coreference 接入指代消解" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/agent/state.py app/agent/nodes.py app/agent/deps.py tests/agent_fakes.py tests/test_agent_intent.py tests/test_agent_coref_node.py dev-notes/ch06.md
```

---

### Task 6: 退款确定性子流程（状态、路由、订单、政策检索、续跑）

**Files:**
- Modify: `app/agent/state.py`（`ExitRoute.REFUND`、8 类映射）
- Modify: `app/agent/nodes.py`（`route_by_intent`、`retrieve_knowledge`、`acquire_order`、`retrieve_policy`、`resolve_coreference` 续跑）
- Modify: `app/agent/deps.py`（`expand_queries` / `retrieve_multi` / `retrieve` 签名）
- Modify: `app/agent/graph.py`
- Create: `app/prompts/refund.py`
- Modify: `tests/agent_fakes.py`
- Modify: `tests/test_agent_state.py`
- Modify: `tests/test_agent_graph.py`
- Modify: `tests/test_agent_retrieval_gate.py`
- Modify: `tests/test_agent_streaming.py`
- Create: `tests/test_agent_refund_flow.py`

**Interfaces:**
- Consumes: Task 2/3/4/5 的 `QueryUnderstanding` / `Intent` / `build_expanded_queries` / `retrieve_multi` / `lookup_order` / `list_orders_for_user`。
- Produces:
  - `ExitRoute.REFUND = "refund"`。
  - `EXIT_BY_INTENT` 八类映射（spec §6.3）。
  - `AgentDeps` 新字段：`expand_queries`、`retrieve_multi`；`retrieve` 签名改为 `(str, QueryPlan)`。
  - `Nodes.acquire_order` / `retrieve_policy`。
  - `refund_order` / `awaiting_slot` / `pending_*` / `resume_refund` 状态机。
  - `app/prompts/refund.py`：`ORDER_SELECT_REPLY`、`NO_ORDER_REPLY`、`REFUND_REASONS`、`REFUND_ADDENDUM`。

- [ ] **Step 1: 写失败测试（状态与路由）**

更新 `tests/test_agent_state.py`：

```python
def test_exit_by_intent_covers_all_eight():
    assert set(EXIT_BY_INTENT) == {intent.value for intent in Intent}
    assert set(EXIT_BY_INTENT.values()) == {route.value for route in ExitRoute}

def test_mapping_matches_ch06_rules():
    assert EXIT_BY_INTENT["商品咨询"] == "knowledge"
    assert EXIT_BY_INTENT["退款退货"] == "refund"
    assert EXIT_BY_INTENT["售后"] == "refund"
    assert EXIT_BY_INTENT["物流"] == "business"
    assert EXIT_BY_INTENT["订单"] == "business"
    assert EXIT_BY_INTENT["其他"] == "business"
    assert EXIT_BY_INTENT["投诉"] == "complaint"
    assert EXIT_BY_INTENT["闲聊"] == "chitchat"
```

`ChatState` 契约键加上九个新字段。

更新 `tests/test_agent_intent.py` 的 `test_route_...`：

- 物流 → `{"exit_route": "business", "gate_status": "skipped"}`。
- 商品咨询 → `{"exit_route": "knowledge"}`。
- 退款退货 → `{"exit_route": "refund"}`（**不带** gate_status）。
- 其他 → `{"exit_route": "business", "gate_status": "skipped"}`。

- [ ] **Step 2: 写失败测试（acquire_order / retrieve_policy / 续跑）**

`tests/test_agent_refund_flow.py` 用 `_nodes(...)` 与 `events` 列表：

```python
@pytest.mark.asyncio
async def test_acquire_order_uses_selected_order_id():
    user_id = "visitor-1"
    expected = list_orders_for_user(user_id)[0]["order_id"]
    nodes, events = _nodes()
    update = await nodes.acquire_order({
        "turn_id": "t", "user_id": user_id,
        "selected_order_id": expected, "needs_order": True,
        "order_id": None, "intent": "退款退货",
    })
    assert update["refund_order"]["order_id"] == expected
    assert update["awaiting_slot"] is None

@pytest.mark.asyncio
async def test_acquire_order_waits_when_order_needed():
    nodes, events = _nodes()
    update = await nodes.acquire_order({
        "turn_id": "t", "user_id": "visitor-1",
        "selected_order_id": None, "needs_order": True,
        "order_id": None, "intent": "退款退货",
        "resolved_query": "我要退款",
    })
    assert update["awaiting_slot"] == "order_id"
    assert update["pending_intent"] == "退款退货"
    assert update["pending_query"] == "我要退款"
    assert update["refund_order"] is None
    assert any(event["type"] == "order_select" for event in events)
    assert events[0] == {"type": "token", "text": ORDER_SELECT_REPLY}

@pytest.mark.asyncio
async def test_acquire_order_generic_policy_skips_selector():
    nodes, events = _nodes()
    update = await nodes.acquire_order({
        "turn_id": "t", "user_id": "visitor-1",
        "selected_order_id": None, "needs_order": False,
        "order_id": None, "intent": "退款退货",
        "resolved_query": "退货政策是什么",
    })
    assert update == {"refund_order": None}
    assert not any(event["type"] == "order_select" for event in events)

@pytest.mark.asyncio
async def test_acquire_order_invalid_selected_waits_again():
    nodes, events = _nodes()
    update = await nodes.acquire_order({
        "turn_id": "t", "user_id": "visitor-1",
        "selected_order_id": "NOT-AN-ORDER", "needs_order": True,
        "order_id": None, "intent": "退款退货",
        "resolved_query": "我要退款",
    })
    assert update["awaiting_slot"] == "order_id"
    assert any(event["type"] == "order_select" for event in events)

@pytest.mark.asyncio
async def test_acquire_order_no_orders_emits_transfer_action(monkeypatch):
    monkeypatch.setattr("app.agent.nodes.list_orders_for_user", lambda *a, **k: [])
    nodes, events = _nodes()
    update = await nodes.acquire_order({
        "turn_id": "t", "user_id": "visitor-1",
        "selected_order_id": None, "needs_order": True,
        "order_id": None, "intent": "退款退货",
    })
    assert update["reply"] == NO_ORDER_REPLY
    assert any(event["type"] == "actions" for event in events)
    assert "awaiting_slot" not in update

@pytest.mark.asyncio
async def test_retrieve_policy_uses_expanded_queries():
    calls = []
    async def expand(question, order):
        return ["订单 1001 能退吗", "退货 7 天", "退货 运费"]
    async def retrieve_multi(queries, plan):
        calls.append((list(queries), plan))
        return [_chunk()]
    nodes, events = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)
    update = await nodes.retrieve_policy({
        "turn_id": "t", "resolved_query": "订单 1001 能退吗",
        "refund_order": {"order_id": "1001"}, "query_keywords": ["退货"],
    })
    assert update["candidates"] and update["retrieval_error"] is None
    assert len(calls[0][0]) == 3 and calls[0][1].canonical == "订单 1001 能退吗"

@pytest.mark.asyncio
async def test_retrieve_policy_expand_failure_still_retrieves():
    async def expand(question, order):
        raise RuntimeError("扩写挂了")
    async def retrieve_multi(queries, plan):
        return [_chunk()]
    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)
    update = await nodes.retrieve_policy({
        "turn_id": "t", "resolved_query": "退货政策是什么",
        "refund_order": None, "query_keywords": [],
    })
    assert update["retrieval_error"] is None
    assert update["candidates"]

@pytest.mark.asyncio
async def test_retrieve_policy_timeout_sets_error(monkeypatch):
    async def expand(question, order): return [question]
    async def retrieve_multi(queries, plan):
        await asyncio.sleep(1)
        return []
    monkeypatch.setattr(settings, "refund_retrieval_timeout_seconds", 0.01)
    nodes, _ = _nodes(expand_queries=expand, retrieve_multi=retrieve_multi)
    update = await nodes.retrieve_policy({
        "turn_id": "t", "resolved_query": "退货政策是什么",
        "refund_order": None, "query_keywords": [],
    })
    assert update["candidates"] == [] and "Timeout" in update["retrieval_error"]
```

续跑与 Review Focus 用例：

```python
@pytest.mark.asyncio
async def test_resolve_coreference_resume_uses_pending_and_hint():
    seen = {}
    async def understand(question, history, *, selected_order_id=None):
        seen["question"] = question
        seen["hint"] = selected_order_id
        return QueryUnderstanding(f"订单 {selected_order_id} 能退吗", [], selected_order_id, True)
    nodes, events = _nodes(understand_query=understand)
    update = await nodes.resolve_coreference({
        "messages": [HumanMessage("我选择订单 SO1，继续申请退款", id="h2")],
        "user_message": "我选择订单 SO1，继续申请退款",
        "turn_id": "t",
        "awaiting_slot": "order_id",
        "pending_intent": "退款退货",
        "pending_query": "这个能退吗",
        "selected_order_id": "SO1",
    })
    assert seen["question"] == "这个能退吗" and seen["hint"] == "SO1"
    assert update["resume_refund"] is True
    assert update["intent"] == "退款退货"
    assert update["exit_route"] == "refund"

@pytest.mark.asyncio
async def test_resume_without_pending_falls_back_to_normal():
    nodes, _ = _nodes()
    update = await nodes.resolve_coreference({
        "messages": [HumanMessage("我选择订单 SO1", id="h2")],
        "user_message": "我选择订单 SO1",
        "turn_id": "t",
        "awaiting_slot": "order_id",
        "selected_order_id": "SO1",
        # 没有 pending_intent / pending_query
    })
    assert update["resume_refund"] is False
    assert update["resolved_query"] == "我选择订单 SO1"
```

- [ ] **Step 3: 写失败测试（图与 Review Focus 5）**

更新 `tests/test_agent_graph.py`：

- `test_knowledge_route_visits_retrieve_and_gate_then_agent` 的 classifier
  改成 `Intent.PRODUCT`（退款不再走 knowledge）。
- `retrieve` 假函数签名改成 `(question, plan)`。
- 新增：

```python
@pytest.mark.asyncio
async def test_refund_route_waits_for_order():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("我要退款", [], None, True)
    graph = build_graph(make_deps(
        model=ScriptedChatModel([]),
        understand_query=understand,
        classify_intent=lambda q: _intent(Intent.REFUND),
    ), InMemorySaver())
    chunks, final = await _collect(graph, _input("我要退款"))
    stages = _stages(chunks)
    assert "acquire_order" in stages and "agent" not in stages
    assert any(
        c["data"].get("type") == "order_select"
        for c in chunks if c.get("type") == "custom"
    )
    assert final.values["awaiting_slot"] == "order_id"

@pytest.mark.asyncio
async def test_refund_route_with_order_retrieves_policy_and_agent():
    async def understand(question, history, *, selected_order_id=None):
        return QueryUnderstanding("订单 1001 能退吗", [], "1001", True)
    async def expand(question, order): return [question]
    async def retrieve_multi(queries, plan): return [_chunk()]
    async def assess(question, hits):
        return EvidenceDecision(status="ok", reason="够", hits=[_chunk()])
    graph = build_graph(make_deps(
        model=ScriptedChatModel([text_chunks("按退货政策，这一单可以退。")]),
        understand_query=understand,
        classify_intent=lambda q: _intent(Intent.REFUND),
        expand_queries=expand,
        retrieve_multi=retrieve_multi,
        assess=assess,
    ), InMemorySaver())
    chunks, final = await _collect(graph, _input("订单 1001 能退吗"))
    stages = _stages(chunks)
    assert stages == [
        "resolve_coreference", "classify_intent", "route_by_intent",
        "acquire_order", "retrieve_policy", "confidence_gate",
        "agent", "finalize_log",
    ]
    assert final.values["refund_order"]["order_id"] == "1001"

@pytest.mark.asyncio
async def test_resume_turn_skips_classifier():
    # 第一轮 wait；第二轮输入带 selected_order_id；断言第二轮 stages 没有 classify_intent
    ...

@pytest.mark.asyncio
async def test_refund_policy_without_order_skips_selector():
    # needs_order=False；断言没有 order_select，
    # stages 走 acquire_order -> retrieve_policy -> confidence_gate -> agent
    ...
```

- [ ] **Step 4: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_state.py tests/test_agent_refund_flow.py tests/test_agent_graph.py -q`
Expected: FAIL（`ExitRoute.REFUND` 不存在 / 节点不存在 / 签名不匹配）。

- [ ] **Step 5: 实现状态与常量**

`app/agent/state.py`：加 `ExitRoute.REFUND`；按 spec §6.3 写
`EXIT_BY_INTENT`（售后、退款退货 → refund；其他 → business）。

`app/prompts/refund.py`：

```python
REFUND_REASONS = (
    "质量问题", "尺码/型号不合适", "不喜欢/不想要",
    "发错货/少发漏发", "七天无理由", "其他",
)
ORDER_SELECT_REPLY = "为了确认这一单是否符合条件，请选择要处理的订单。"
NO_ORDER_REPLY = "没有查到您可以处理的订单。需要的话，我可以帮您转人工核实。"
REFUND_ADDENDUM = """# 退款 / 售后判断
- 本轮已经拿到订单信息和政策证据。你只需要判断这一单是否符合退款 / 退货 /
  售后条件，不要重新查订单。
- 结论必须能追溯到证据编号 [n] 或订单字段；证据没写的条件不要补。
- 签收时间为空表示尚未签收，不要假设签收日期；不要编造政策天数。
- 不要追问退款原因，原因由退款表单收集。
- 还需要用户补充信息时（例如是否拆封、是否影响二次销售），一次只问一个
  最关键的问题。"""
```

- [ ] **Step 6: 实现 `route_by_intent` 与 `retrieve_knowledge`**

- `route_by_intent`：`gate_status="skipped"` 只给 business / complaint /
  chitchat；knowledge / refund 不写。
- `retrieve_knowledge`：构造
  `QueryPlan(canonical=question, keywords=state.get("query_keywords", []))`，
  调 `deps.retrieve(question, plan)`。

- [ ] **Step 7: 实现 `acquire_order`**

按 spec §6.5：

- 取 `selected_order_id` / `order_id` / `needs_order`。
- `selected` 非空时用 `list_orders_for_user(user_id, limit=settings.order_picker_limit)`
  校验；不在列表 → warning，selected 视为 None（同时不要把 understanding
  的 order_id 当成有效，因为它已被 hint 强制成同一个值；实现为
  `order_id = selected if selected else None`，若 selected 无效则整体视为缺订单）。
- 有订单 → `lookup_order`，返回 ready 状态（清 pending）。
- 缺订单且 `needs_order` → 取列表：
  - 空 → `self._emit({"type":"token","text":NO_ORDER_REPLY})` +
    `self._emit({"type":"actions","items":[{"id":"transfer_human","label":"转人工"}]})`；
    返回 `reply/messages`，不带 `awaiting_slot`。
  - 非空 → 写 pending，`self._emit({"type":"token","text":ORDER_SELECT_REPLY})`
    + `self._emit({"type":"order_select","items":orders,"intent":intent,"question":resolved_query})`；
    返回 `reply` / `messages` / pending 字段。
- 缺订单且不需要 → `{"refund_order": None}`。
- `stage` 字段：`order_id`、`waiting`、`orders`。

- [ ] **Step 8: 实现 `retrieve_policy`**

按 spec §6.6：`expand_queries` 包 try/except（节点兜底 `[question]`），
`retrieve_multi` 整体 `wait_for(refund_retrieval_timeout_seconds)`；异常写
`retrieval_error`，`logger.exception`。

- [ ] **Step 9: 实现续跑路径**

`resolve_coreference` 顶部判断：

```python
awaiting = state.get("awaiting_slot")
selected = state.get("selected_order_id")
pending_intent = state.get("pending_intent")
resume = awaiting == "order_id" and bool(selected) and bool(pending_intent)
```

- `resume=False`：现有普通路径。
- `resume=True`：sanitize；`question = pending_query or user_message`；
  调 `deps.understand_query(question, messages[:-1], selected_order_id=selected)`；
  强制 `order_id=selected`、`needs_order=True`；返回
  `intent=pending_intent`、`intent_confidence=1.0`、
  `intent_reason="槽位回填，跳过意图分类"`、`exit_route="refund"`、
  `resume_refund=True`、`messages=[RemoveMessage...]`。

- [ ] **Step 10: 装配依赖与图**

`app/agent/deps.py`：

- `retrieve: Callable[[str, QueryPlan], ...]`；默认包装只调 `rag_retrieve(question,
  strategy=HYBRID_RERANK, top_k=..., plan=plan)`。
- `expand_queries`：`build_expanded_queries(question, order, timeout=...)`。
- `retrieve_multi`：`rag_retrieve_multi(queries, plan=plan, top_k=...)`。
- `tests/agent_fakes.py`：`_empty_retrieve(question, plan)`；默认
  `expand_queries` 返回 `[question]`；默认 `retrieve_multi` 返回 `[]`。

`app/agent/graph.py`：

- 加 `acquire_order` / `retrieve_policy` 节点。
- `resolve_coreference` 后加条件边 `resume_key`：`resume → acquire_order`，
  `normal → classify_intent`。
- `route_by_intent` 的条件边映射加 `"refund": "acquire_order"`。
- `acquire_order` 后加条件边 `order_key`：`wait → finalize_log`，
  `ready → retrieve_policy`。
- `retrieve_policy → confidence_gate`。
- `agent` 仍 → `finalize_log`（Task 7 再改条件边）。
- `route_key` 的合法集合包含 `refund`。

- [ ] **Step 11: 更新既有测试的假 retrieve 签名**

- `tests/test_agent_graph.py` 的 `retrieve`/lambda 改成 `(question, plan)`。
- `tests/test_agent_retrieval_gate.py` 的 `retrieve`/`slow` 加 `plan` 参数。
- `tests/test_agent_streaming.py` 的 `retrieve` 加 `plan` 参数。

- [ ] **Step 12: 跑测试**

Run: `uv run pytest tests/test_agent_state.py tests/test_agent_refund_flow.py tests/test_agent_graph.py tests/test_agent_retrieval_gate.py tests/test_agent_streaming.py -q`
Expected: PASS。

- [ ] **Step 13: 追记 dev-notes 并提交**

追加「任务 6 · 退款子流程」；记订单号优先级、selected 校验、续跑跳过
分类、清 pending 的 Review Focus。

```bash
git add app/agent/state.py app/agent/nodes.py app/agent/deps.py app/agent/graph.py app/prompts/refund.py tests/agent_fakes.py tests/test_agent_state.py tests/test_agent_graph.py tests/test_agent_retrieval_gate.py tests/test_agent_streaming.py tests/test_agent_refund_flow.py dev-notes/ch06.md
git commit -m "feat(ch06): 退款确定性子流程与槽位续跑" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/agent/state.py app/agent/nodes.py app/agent/deps.py app/agent/graph.py app/prompts/refund.py tests/agent_fakes.py tests/test_agent_state.py tests/test_agent_graph.py tests/test_agent_retrieval_gate.py tests/test_agent_streaming.py tests/test_agent_refund_flow.py dev-notes/ch06.md
```

---

### Task 7: 退款表单事件 `offer_refund`

**Files:**
- Modify: `app/agent/nodes.py`
- Modify: `app/agent/graph.py`
- Modify: `app/prompts/workflow.py`（`AGENT_ADDENDUM` 补业务范围外）
- Modify: `app/agent/react.py`（订单信息与 `REFUND_ADDENDUM`）
- Create/Modify: `tests/test_agent_refund_flow.py`
- Modify: `tests/test_agent_graph.py`

**Interfaces:**
- Consumes: `REFUND_REASONS` / `REFUND_ADDENDUM`（Task 6）、`refund_order` 状态。
- Produces:
  - `Nodes.offer_refund(state) -> dict`。
  - 条件边 `after_agent_key`：`refund_form → offer_refund`，`finalize → finalize_log`。
  - `refund_form` custom 事件：`{"type":"refund_form","order_id":...,"reasons":[...],"note":"提交后由人工审核，最终结果以审核为准。"}`。

- [ ] **Step 1: 写失败测试（节点）**

在 `tests/test_agent_refund_flow.py` 追加：

```python
@pytest.mark.asyncio
async def test_offer_refund_emits_form_for_refund_with_order():
    nodes, events = _nodes()
    update = await nodes.offer_refund({
        "turn_id": "t", "intent": "退款退货",
        "refund_order": {"order_id": "SO1"},
    })
    assert update == {}
    form = [event for event in events if event["type"] == "refund_form"][0]
    assert form["order_id"] == "SO1"
    assert form["reasons"] == list(REFUND_REASONS)

@pytest.mark.asyncio
async def test_offer_refund_skips_for_after_sales_or_missing_order():
    nodes, events = _nodes()
    await nodes.offer_refund({"turn_id": "t", "intent": "售后", "refund_order": {"order_id": "SO1"}})
    await nodes.offer_refund({"turn_id": "t", "intent": "退款退货", "refund_order": None})
    assert not [event for event in events if event["type"] == "refund_form"]
```

- [ ] **Step 2: 写失败测试（图条件边）**

在 `tests/test_agent_graph.py` 的 `test_refund_route_with_order_retrieves_policy_and_agent`
把精确 stage 列表改成含 `offer_refund`：

```python
assert stages == [
    "resolve_coreference", "classify_intent", "route_by_intent",
    "acquire_order", "retrieve_policy", "confidence_gate",
    "agent", "offer_refund", "finalize_log",
]
assert any(
    c["data"].get("type") == "refund_form"
    for c in chunks if c.get("type") == "custom"
)
```

并新增 `test_business_agent_does_not_emit_refund_form` 与
`test_refund_policy_without_order_skips_selector_and_form`：

```python
@pytest.mark.asyncio
async def test_refund_policy_without_order_skips_selector_and_form():
    # needs_order=False、无 refund_order；断言没有 order_select、没有 refund_form，
    # stages 走 acquire_order -> retrieve_policy -> confidence_gate -> agent
    ...
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_agent_refund_flow.py tests/test_agent_graph.py -q`
Expected: FAIL（`offer_refund` 不存在）。

- [ ] **Step 4: 实现 `offer_refund` 与条件边**

`Nodes.offer_refund`：按 spec §6.9 推事件；返回 `{}`；stage。

`graph.py`：

- 加节点 `offer_refund`。
- `agent` 的边改成 `add_conditional_edges("agent", after_agent_key,
  {"refund_form": "offer_refund", "finalize": "finalize_log"})`。
- `offer_refund → finalize_log`。
- `after_agent_key(state)`：
  `intent == "退款退货" and state.get("refund_order") and state.get("gate_status") == "ok"`。

- [ ] **Step 5: 改 Agent Prompt**

`app/prompts/workflow.py` 的 `AGENT_ADDENDUM` 加一条：
「不属于售后业务范围的问题，礼貌说明你能帮什么，不要硬答。」

`app/agent/react.py` 的 `_system_prompt`：

- 若 `state.get("refund_order")`，追加「# 本轮订单信息（系统查询结果，权威数据，不要改写）」
  与字段列表。
- 若 `state.get("exit_route") == "refund"`，追加 `REFUND_ADDENDUM`。
- 不改 token 预算与循环逻辑。

- [ ] **Step 6: 跑测试**

Run: `uv run pytest tests/test_agent_refund_flow.py tests/test_agent_graph.py tests/test_agent_react.py tests/test_prompts_ch05.py -q`
Expected: PASS。

- [ ] **Step 7: 追记 dev-notes 并提交**

追加「任务 7 · 退款表单与 Agent 判断」；记「售后不自动弹表单」「表单是申请
入口不是批准」。

```bash
git add app/agent/nodes.py app/agent/graph.py app/agent/react.py app/prompts/workflow.py tests/test_agent_refund_flow.py tests/test_agent_graph.py dev-notes/ch06.md
git commit -m "feat(ch06): 退款表单事件与 Agent 订单上下文" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/agent/nodes.py app/agent/graph.py app/agent/react.py app/prompts/workflow.py tests/test_agent_refund_flow.py tests/test_agent_graph.py dev-notes/ch06.md
```

---

### Task 8: 流式事件、`ChatRequest.selected_order_id` 与续跑接线

**Files:**
- Modify: `app/schemas.py`
- Modify: `app/agent/streaming.py`
- Modify: `app/routers/chat.py`
- Modify: `tests/test_agent_streaming.py`
- Modify: `tests/test_chat_router.py`
- Modify: `tests/test_schemas.py`

**Interfaces:**
- Consumes: `order_select` / `refund_form` custom 事件（Task 6/7）。
- Produces:
  - `ChatRequest.selected_order_id: str | None`（去空白、1–64 字符）。
  - `TurnInput.selected_order_id: str | None = None`；`_graph_input` 每轮带上。
  - `_FORWARD_EVENTS` 含 `order_select` / `refund_form`。

- [ ] **Step 1: 写失败测试**

`tests/test_schemas.py` 追加：

```python
def test_chat_request_accepts_selected_order_id():
    req = ChatRequest(session_id="s", user_id="u", message="hi", selected_order_id="SO123")
    assert req.selected_order_id == "SO123"

def test_chat_request_rejects_blank_selected_order_id():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s", user_id="u", message="hi", selected_order_id="   ")
```

`tests/test_agent_streaming.py` 追加：

```python
def test_turn_input_selected_order_id_defaults_to_none():
    assert _turn("hi").selected_order_id is None

def test_graph_input_includes_selected_order_id():
    from app.agent.streaming import _graph_input
    turn = _turn("hi")
    turn = TurnInput(**{**turn.__dict__, "selected_order_id": "SO1"})
    assert _graph_input(turn)["selected_order_id"] == "SO1"
```

图事件转发测试：

```python
@pytest.mark.asyncio
async def test_stream_forwards_order_select(write_queue):
    # make_deps 的 understand_query 返回 needs_order=True、无订单；
    # classify_intent 返回 REFUND
    ...
    names = [name for name, _ in events]
    assert "order_select" in names
    assert any(name == "token" and ORDER_SELECT_REPLY in data.get("text", "")
               for name, data in events)
```

`tests/test_chat_router.py` 追加：

```python
@pytest.mark.asyncio
async def test_chat_accepts_selected_order_id(client):
    resp = await client.post("/api/chat", json=_body(
        message="我选择订单 SO1，继续申请退款", selected_order_id="SO1"))
    assert resp.status_code == 200
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_schemas.py tests/test_agent_streaming.py tests/test_chat_router.py -q`
Expected: FAIL（字段不存在 / `TurnInput` 不认参数）。

- [ ] **Step 3: 实现 schema 与透传**

`app/schemas.py`：

```python
OrderId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]

class ChatRequest(BaseModel):
    ...
    selected_order_id: OrderId | None = None
```

`app/agent/streaming.py`：

- `TurnInput` 加 `selected_order_id: str | None = None`。
- `_graph_input` 加 `"selected_order_id": turn.selected_order_id`。
- `_FORWARD_EVENTS` 加 `"order_select"`、`"refund_form"`。

`app/routers/chat.py`：`_turn_dep` 返回加 `selected_order_id=req.selected_order_id`。

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_schemas.py tests/test_agent_streaming.py tests/test_chat_router.py -q`
Expected: PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

追加「任务 8 · 流式与续跑接线」；记「每轮显式传 None，防止隐藏值残留」。

```bash
git add app/schemas.py app/agent/streaming.py app/routers/chat.py tests/test_schemas.py tests/test_agent_streaming.py tests/test_chat_router.py dev-notes/ch06.md
git commit -m "feat(ch06): 流式转发订单卡片与退款表单事件" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/schemas.py app/agent/streaming.py app/routers/chat.py tests/test_schemas.py tests/test_agent_streaming.py tests/test_chat_router.py dev-notes/ch06.md
```

---

### Task 9: 退款提交端点 `POST /api/actions/refund`

**Files:**
- Modify: `app/routers/actions.py`
- Modify: `tests/test_actions_router.py`

**Interfaces:**
- Consumes: `REFUND_REASONS`（Task 6）、`create_ticket` / `run_tool` / `SessionStore`。
- Produces:
  - `POST /api/actions/refund`：`{session_id, user_id, order_id, reason}` → 写 `tickets`（type=售后），返回 `{"message": "退款申请已提交：..."}`。
  - 非法 reason 400；工具失败 502；不写 `messages`；`max_retries=0`。

- [ ] **Step 1: 写失败测试**

`tests/test_actions_router.py` 追加：

```python
def _refund_body(**overrides):
    body = {"session_id": "refund-s1", "user_id": "u1",
            "order_id": "SO123456", "reason": "质量问题"}
    body.update(overrides)
    return body

@pytest.mark.asyncio
async def test_refund_action_writes_ticket(client, sqlite_session_factory):
    resp = await client.post("/api/actions/refund", json=_refund_body())
    assert resp.status_code == 200
    assert "退款申请已提交" in resp.json()["message"]
    tickets = await _tickets(sqlite_session_factory)
    assert len(tickets) == 1
    assert tickets[0].ticket_type == "售后"
    assert "SO123456" in tickets[0].description
    assert "质量问题" in tickets[0].description

@pytest.mark.asyncio
async def test_refund_invalid_reason_returns_400(client):
    resp = await client.post("/api/actions/refund", json=_refund_body(reason="随便"))
    assert resp.status_code == 400

@pytest.mark.asyncio
async def test_refund_tool_failure_returns_502(client, monkeypatch):
    async def broken(*args, **kwargs):
        return ToolOutcome(tool_call_id="c1", name="create_ticket",
                           ok=False, content="工单系统暂时不可用", elapsed_ms=1)
    monkeypatch.setattr("app.routers.actions.run_tool", broken)
    resp = await client.post("/api/actions/refund", json=_refund_body())
    assert resp.status_code == 502

@pytest.mark.asyncio
async def test_refund_no_messages_row(client, sqlite_session_factory):
    resp = await client.post("/api/actions/refund", json=_refund_body())
    assert resp.status_code == 200
    assert await _message_count(sqlite_session_factory) == 0

@pytest.mark.asyncio
async def test_refund_missing_session_creates_conversation(client, store, sqlite_session_factory):
    resp = await client.post("/api/actions/refund", json=_refund_body())
    assert resp.status_code == 200
    assert store.get("refund-s1") is not None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_actions_router.py -q`
Expected: FAIL（404 / 端点不存在）。

- [ ] **Step 3: 实现端点**

`app/routers/actions.py`：

```python
class RefundActionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    order_id: str = Field(min_length=1, max_length=64)
    reason: str

@router.post("/api/actions/refund")
async def refund_action(req, session=Depends(get_session), store=Depends(get_session_store)) -> dict:
    if req.reason not in REFUND_REASONS:
        raise HTTPException(status_code=400, detail="退款原因不在固定类目里")
    # session -> conversation（同 ticket 端点）
    ...
    tool_call = {
        "name": "create_ticket",
        "args": {
            "description": f"退款申请：订单 {req.order_id}；原因：{req.reason}",
            "ticket_type": "售后",
        },
        "id": f"action_{uuid.uuid4().hex[:12]}",
        "type": "tool_call",
    }
    token = set_current_conversation(conversation_id)
    try:
        outcome = await run_tool(create_ticket, tool_call, max_retries=0)
    finally:
        current_conversation_id.reset(token)
    if not outcome.ok:
        raise HTTPException(status_code=502, detail=outcome.content)
    return {"message": "退款申请已提交：" + outcome.content}
```

- [ ] **Step 4: 跑测试**

Run: `uv run pytest tests/test_actions_router.py -q`
Expected: PASS（含既有 ticket 端点 6 条）。

- [ ] **Step 5: 追记 dev-notes 并提交**

追加「任务 9 · 退款提交端点」；记「复用 create_ticket 会置已转人工」
「不写 messages」「max_retries=0」。

```bash
git add app/routers/actions.py tests/test_actions_router.py dev-notes/ch06.md
git commit -m "feat(ch06): 退款提交端点" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- app/routers/actions.py tests/test_actions_router.py dev-notes/ch06.md
```

---

### Task 10: 前端订单卡片与退款表单（Vibe Coding）

**Files:**
- Modify: `static/index.html`
- Create: `tests/dom/order_refund_check.mjs`
- Create: `tests/test_frontend_ch06.py`

**Interfaces:**
- Consumes: SSE `order_select` / `refund_form`；`POST /api/actions/refund`；`ChatRequest.selected_order_id`。
- Produces:
  - `.row.orders` + `.order-card`（订单号、商品、状态、金额、下单/签收日期）。
  - `.row.refund` + 下拉（选项来自 `reasons`）+ 提交按钮 + note。
  - `send(textOverride, extra)` 重构；发送按钮监听改成 `() => send()`。

- [ ] **Step 1: 实现页面（Vibe Coding）**

`static/index.html`：

- `handle` 增加：
  ```js
  } else if (event === "order_select") {
    turn.orderOptions = payload.items || [];
    renderOrderSelect(turn, payload);
    return;
  } else if (event === "refund_form") {
    renderRefundForm(turn, payload);
    return;
  }
  ```
- `renderOrderSelect(turn, payload)`：在 `log` 追加 `.row.orders`；每个 item 一个
  `button.order-card`，显示订单号/商品/状态/金额/日期；点击 `chooseOrder`。
- `chooseOrder(turn, item, payload)`：**async 函数**；`sending` 时忽略；禁用
  同组卡片；系统提示「已选择订单 X」；`await send("我选择订单 " +
  item.order_id + "，继续处理" + (payload.intent || "退款"),
  {selected_order_id: item.order_id})`。DOM 桩的 `click()` 会 await 返回的
  Promise，不 await 会让断言跑在请求完成之前。
- `renderRefundForm(turn, payload)`：在 `log` 追加 `.row.refund`；标题、订单号、
  `<select>`（options = payload.reasons）、提交按钮、note；提交调
  `submitRefund`。
- `submitRefund`：禁用按钮 → `POST /api/actions/refund`（body 带 session/user/
  order_id/reason）→ 成功 `systemNote(payload.message)` 并保持禁用；失败
  `systemNote("提交失败：" + err.message, true)` 并恢复。
- `send` 重构：

  ```js
  async function send(textOverride, extra) {
    const fromInput = textOverride === undefined;
    const text = (fromInput ? input.value : textOverride).trim();
    if (!text || sending) return;
    ...
    if (fromInput) input.value = "";
    ...
    body: JSON.stringify({
      session_id: sessionId, user_id: userId, message: text, ...(extra || {}),
    }),
  }
  ```

- 发送按钮监听改成 `sendBtn.addEventListener("click", () => send());`。
- 样式：卡片/表单在气泡下方，不放进 `turn.el`。

- [ ] **Step 2: 写 DOM 桩**

`tests/dom/order_refund_check.mjs` 复制 `tests/dom/actions_check.mjs` 的
最小 DOM 类，并补：

- VM context 加 `TextEncoder` / `TextDecoder`（页面 `send` 要用）。
- `fetch` 按 URL 分支：
  - `/api/chat`：返回带 `body.getReader()` 的假 SSE（一帧 token + 一帧 done）。
  - `/api/actions/refund`：返回 `{ok: true, json: async () => ({message: "退款申请已提交：T123"})}`。
- 断言：
  1. 初始无 `.orders` / `.refund`；
  2. `handle("order_select", payload, turn)` 渲染 3 张卡片，不发请求；
  3. 点第一张卡片：`/api/chat` 只调用一次，body 含 `selected_order_id` 与合成
     消息；同组卡片全部 `disabled`；出现「已选择订单」；
  4. `handle("refund_form", payload, turn)` 渲染表单；`select` 选项数 =
     `reasons.length`；
  5. 选原因并提交：`/api/actions/refund` 一次，body 带 order_id/reason；
     成功提示，按钮禁用；
  6. `handle("done", ...)` 重绘气泡后，`.orders` / `.refund` 行仍在。

- [ ] **Step 3: 写 pytest 包装**

`tests/test_frontend_ch06.py` 复制 `tests/test_frontend_actions.py` 的
`shutil.which("node")` 跳过逻辑，跑
`tests/dom/order_refund_check.mjs`。

- [ ] **Step 4: 跑 DOM 检查**

Run: `uv run pytest tests/test_frontend_ch06.py -q`
Expected: PASS（或 Node 不在 PATH 时 skip，并人工验证）。

- [ ] **Step 5: Chrome 无头截图**

沿用 `dev-notes/ch01.md` 阶段 12 的截图手法：打开 `static/index.html`，
注入 `order_select` 与 `refund_form` 事件，截图到
`.superpowers/sdd/2026-11-26-ch06-intent-routing/order-selector.png`，
人工确认卡片/表单位置与样式。截图产物不提交。

- [ ] **Step 6: 追记 dev-notes 并提交**

追加「任务 10 · 前端订单卡片与退款表单」；记 DOM 桩扩展点（SSE reader、
TextEncoder）、截图路径、任何视觉返工。

```bash
git add static/index.html tests/dom/order_refund_check.mjs tests/test_frontend_ch06.py dev-notes/ch06.md
git commit -m "feat(ch06): 聊天页订单卡片与退款表单" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- static/index.html tests/dom/order_refund_check.mjs tests/test_frontend_ch06.py dev-notes/ch06.md
```

---

### Task 11: 标注集、ch06 评估与旧评估更新

**Files:**
- Create: `eval/ch06_intent_samples.jsonl`
- Create: `eval/run_ch06_eval.py`
- Create: `tests/test_ch06_eval_data.py`
- Modify: `eval/run_ch05_eval.py`

**Interfaces:**
- Consumes: 生产图 / `default_classify_intent` / `get_chat_model` / 真 MySQL + Milvus。
- Produces:
  - 40+ 条标注样本，字段 `{"text", "intent", "note"}`。
  - `eval.run_ch06_eval` 子命令 `--case intent|multi-turn|refund-coref|picker|refund-form|full`。
  - `run_ch05_eval` 用例 1 改断言 `retrieve_policy`。

- [ ] **Step 1: 写标注集**

`eval/ch06_intent_samples.jsonl` 每行一个 JSON。覆盖矩阵：

- 物流 5 条（含「我的快递怎么还没到」「包裹显示签收但我没收到」）
- 订单 5 条（含「订单还没发货能取消吗」）
- 商品咨询 5 条（含「这款猫粮有 5kg 装吗」「邮费是多少」）
- 退款退货 6 条（含「我要退货，尺码不合适」「退款三天了还没到账」）
- 售后 5 条（含「耳机坏了能修吗」「发票怎么开」）
- 投诉 5 条（含「退款拖了一周，我要投诉」）
- 闲聊 4 条（含「今天天气不错」）
- 其他 7 条（含「帮我写一首诗」「推荐一部电影」「你能帮我订机票吗」）
- 边界对照：物流 vs 订单、退款 vs 售后、退款 vs 投诉、闲聊 vs 其他。
- 不许与 Prompt few-shot 完全重复超过 3 条，避免只是背题。

- [ ] **Step 2: 写数据校验测试**

`tests/test_ch06_eval_data.py`：

```python
def test_samples_are_valid_and_cover_all_intents():
    rows = [json.loads(line) for line in Path("eval/ch06_intent_samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 40
    assert all(set(row) == {"text", "intent", "note"} for row in rows)
    assert all(row["text"].strip() for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)
    counts = Counter(row["intent"] for row in rows)
    assert set(counts) == {intent.value for intent in Intent}
    assert counts["其他"] >= 6
    assert min(counts.values()) >= 4
```

- [ ] **Step 3: 写 `run_ch06_eval.py`**

复用 `eval/run_ch05_eval.py` 的 `check` / `parse_sse` / `_chat` 形状；
检查点文件 `data/checkpoints-ch06-eval.sqlite`，运行前删除。

`--case intent`：

- 用 `default_deps(get_chat_model()).classify_intent` 构造**与生产同一份**
  分类器（会读取 `INTENT_MODEL` / 升级配置）；不要手搓一个绕过配置的分类器；
- 逐条 `await classify(row["text"])`，异常记 parse failure；
- 断言解析率 `== 1.0`、准确率 `>= 0.9`、所有标注为「其他」的样本预测为
  「其他」；打印混淆与失败清单。

`--case multi-turn`：

- 同一 session 三轮：
  1. `订单 1001 的物流到哪了` → `classify_intent` stage 的 intent == 物流；
     `resolve_coreference` stage 的 resolved 含 `1001`。
  2. `我要退款` → intent == 退款退货；resolved 含 `1001`；stages 含
     `acquire_order / retrieve_policy / confidence_gate / agent`；**无**
     `order_select`。
  3. `那物流呢` → intent == 物流；resolved 含 `1001`。

`--case refund-coref`：

- 第一轮 `订单 1001 是什么状态`；
- 第二轮 `这个能退吗` → resolved 含 `1001`、intent 退款退货、stages 走退款
  子流程、回答含政策/订单事实。

`--case picker`：

- 新 session `我要退款` → `order_select` 有 3 项、本轮无 agent；
- 取第一项 `order_id`，发
  `我选择订单 {id}，继续申请退款` + `selected_order_id`；
- 断言 `resolve_coreference` stage 的 `resume=True`、第二轮无
  `classify_intent` stage、stages 走完子流程。

`--case refund-form`：

- `订单 1001 能退吗` → 出现 `refund_form`，reasons 非空；
- `POST /api/actions/refund` → 200 且 `tickets` +1。

`--case full`：全部跑；退出码即结论。

- [ ] **Step 4: 更新 ch05 评估**

`eval/run_ch05_eval.py` 用例 1：

- `check("stage 走 retrieve_policy", "retrieve_policy" in stages)`
- `check("泛政策不弹订单选择器", not any(name == "order_select" for name, _ in events))`
- 其余断言不变。

- [ ] **Step 5: 跑数据校验与单测**

Run: `uv run pytest tests/test_ch06_eval_data.py -q`
Expected: PASS。

- [ ] **Step 6: 跑真实评估（会花钱）**

Run: `uv run python -m eval.run_ch06_eval --case intent`
Expected: 解析率 100%，准确率 ≥90%，其他类全对。

Run: `uv run python -m eval.run_ch06_eval --case full`
Expected: 退出码 0；若失败，按失败清单调 Prompt / 评估数据，不弱化断言。

Run: `uv run python -m eval.run_ch05_eval`
Expected: 五条全过（用例 1 的 stage 断言已更新）。

- [ ] **Step 7: 追记 dev-notes 并提交**

追加「任务 11 · 标注集与真实验收」；记准确率、失败样本、Prompt 调整、
ch05 评估更新。

```bash
git add eval/ch06_intent_samples.jsonl eval/run_ch06_eval.py eval/run_ch05_eval.py tests/test_ch06_eval_data.py dev-notes/ch06.md
git commit -m "test(ch06): 意图标注集与真实验收" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- eval/ch06_intent_samples.jsonl eval/run_ch06_eval.py eval/run_ch05_eval.py tests/test_ch06_eval_data.py dev-notes/ch06.md
```

---

### Task 12: 文档、全量回归与完结交付

**Files:**
- Modify: `CLAUDE.md`
- Modify: `README.md`
- Modify: `dev-notes/ch06.md`
- Possibly modify: `eval/run_rag_eval.py`（仅在真实分类导致 stage 变化时，接受
  `retrieve_knowledge` / `retrieve_policy` 两种，不弱化内容断言）

**Interfaces:**
- Consumes: 全部前序任务。
- Produces: 可演示的 ch06；文档、测试结果、dev-notes 路径。

- [ ] **Step 1: 跑全量单测**

Run: `uv run pytest -q`
Expected: 全绿；记录实际数量（ch05 基线 388 + ch06 新增）。

- [ ] **Step 2: 跑真实评估**

按顺序：

```bash
uv run python -m eval.run_ch06_eval
uv run python -m eval.run_ch05_eval
uv run python -m eval.run_tool_eval
uv run python -m eval.run_rag_eval --case e2e
uv run python -m eval.run_rag_bench --case retrieval   # 可选：确认检索未回归
uv run python -m scripts.smoke_llm
```

Expected: ch06 全过；ch05 五条全过；tool_eval 三条全过；rag_eval e2e 通过；
rag_bench retrieval 无回归。若 `run_rag_eval` 因「邮费是多少」被判成售后而
stage 变化，改成接受 `retrieve_knowledge` 或 `retrieve_policy`，回答内容
断言（99/10）不弱化。

- [ ] **Step 3: 更新 `CLAUDE.md`**

- 章节表加 ch06（已完成）。
- 分支现状：`ch06-intent-routing`（合并后更新）。
- 权威文档表加 spec / plan / dev-notes/ch06.md。
- 常用命令加 `uv run python -m eval.run_ch06_eval`。
- 布局加 `app/agent/understanding.py`、`app/prompts/coreference.py` /
  `expansion.py` / `refund.py`。
- 功能地图新增 ch06 一节（指代消解、意图、退款子流程、槽位、前端、评估）。
- 坑单新增 4–5 条：意图 schema 两字段、订单号 grounding、多查询 RRF 与
  一次回填、续跑 pending 清理、退款表单只对退款退货弹。
- 设计决策表加 ch06 条目；单测数量更新。

- [ ] **Step 4: 更新 `README.md`**

- 当前章节与 ch06 一段。
- SSE 新事件 `order_select` / `refund_form`。
- 验收表、curl 示例、文件树、后续章节范围。

- [ ] **Step 5: 完结留痕**

在 `dev-notes/ch06.md` 追加「任务 12 · 全量回归与完结」：
- 单测数量与全量结果；
- 真实验收结果（逐条）；
- 已知风险（mock 订单、退款单是工单、重复提交、意图长尾）；
- 演示命令。

- [ ] **Step 6: 提交**

```bash
git add CLAUDE.md README.md dev-notes/ch06.md
git commit -m "docs(ch06): 章节文档与全量回归结果" -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" -- CLAUDE.md README.md dev-notes/ch06.md
```

- [ ] **Step 7: 完结交付**

向用户汇报：功能演示命令、测试结果、dev-notes 路径；
随后按 `superpowers:finishing-a-development-branch` 处理分支合并。

---

## 计划自审记录

- **Spec 覆盖**：§1 目标 / 验收 → Task 5–11；§2 非目标 → Global Constraints；
  §3 Context7 → Task 0；§4 图 → Task 6–7；§5 状态 → Task 5–6；§6 节点 →
  Task 5–7；§7 指代 → Task 2/5/6；§8 意图 → Task 3；§9 退款 → Task 4/6/7；
  §10 槽位/API → Task 8/9；§11 SSE/前端 → Task 8/10；§12 配置/装配 → Task
  1/3/4/6；§13 错误 → 各任务测试；§14 测试/评估 → Task 2–11；§15 决策 →
  Global Constraints；§16 风险 → Review Focus / Task 12；§17 交付物 → 各任务。
- **类型一致性**：`QueryUnderstanding`、`build_expanded_queries`、
  `retrieve_multi`、`default_classify_intent`、`ExitRoute.REFUND`、
  `AgentDeps` 字段、`ChatRequest.selected_order_id`、`TurnInput.selected_order_id`、
  `REFUND_REASONS` 全计划同名同签名。
- **Review Focus 五条都有测试**：见开头列表。
- **比例**：计划把「怎么做」留给实现者，只钉签名、文件、断言与关键算法
  （RRF / 续跑 / 订单优先级）；没有逐行转写实现。
