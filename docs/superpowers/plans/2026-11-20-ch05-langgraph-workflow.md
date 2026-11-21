# ch05 · LangGraph Workflow 与主力 ReAct Agent 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `/api/chat` 的对话内核升级为「LangGraph 确定性 Workflow 骨架 + 一个手写 ReAct Agent 节点」，实现七类意图分流、知识类强制检索与证据闸、投诉/闲聊短路、前端双动作按钮、检查点持久化，并用独立裸循环脚本完成祛魅对照。

**Architecture:** 一张 `StateGraph`：`resolve_coreference → classify_intent → route_by_intent`，按 `knowledge / business / complaint / chitchat` 四个出口分流；知识类先 `retrieve_knowledge → confidence_gate`，证据够才进 `agent`；`agent` 是节点内部手写 while 循环，通过 `get_stream_writer()` 实时推 token 与工具事件。状态用 `add_messages` + `AsyncSqliteSaver`，MySQL 仍做消息审计与业务事实源。

**Tech Stack:** Python 3.12、FastAPI、LangChain 1.4.4、LangGraph 1.2.14、`langgraph-checkpoint-sqlite`、aiosqlite、SQLAlchemy 2.x async / MySQL、原生 HTML/CSS/JS。

**Spec:** `docs/superpowers/specs/2026-11-20-ch05-langgraph-workflow-design.md`

## Global Constraints

- 工作分支：`ch05-langgraph-workflow`；**不要直接改 `main`**。
- Python 3.12；所有脚本用 `uv run python -m <module>`，不要按路径运行。
- 硬约束：不用 `create_react_agent` / `create_agent`；ReAct 循环必须手写。
- 应用侧统一 OpenAI 协议；换上游只改 `.env`，代码不动。
- `.env` 不进 git；`.env.example` 与 `app/config.py` 同步，DB 口令保持空。
- 单测永不打真实上游、永不打真库；真实评估才打。
- 所有带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`（Windows GBK）。
- `sql/` 脚本开头 `SET NAMES utf8mb4;`（本计划不新增表）。
- 每完成一个任务：先追记 `dev-notes/ch05.md`，再 commit；不许收尾时一次性补记。
- 涉及 LangGraph / SQLAlchemy / FastAPI 的具体 API，先用 Context7 查当前版本，
  不凭记忆写。
- 新增配置默认值：`CHECKPOINT_DB_PATH=data/checkpoints.sqlite`、`AGENT_MAX_STEPS=5`、
  `AGENT_TOKEN_BUDGET=12000`、`AGENT_MAX_OUTPUT_TOKENS=1024`、
  `AGENT_MAX_TOOL_CALLS_PER_STEP=4`、`INTENT_TIMEOUT_SECONDS=5`。

## Review Focus

1. **Agent 多步循环里某个工具 `not_found/refused`**：工具轨迹必须成对剔除，
   不能留下悬空 `tool_call_id`；一个可用调用都没有时整对不落。
2. **客户端在 Agent 吐字中途断连**：`finally` 里只能同步 `enqueue`；已生成文本
   要落库，检查点里不能留下下一轮会喂给上游的半轮。
3. **并发请求共用一个 `AsyncSqliteSaver` 连接**：两个 thread 同时 `astream`
   不能串状态、不能抛连接错误；这是选型后必须在 Task 2 先验的风险。
4. **知识检索基础设施故障 vs 证据不足**：前者走「知识库暂时不可用」且不写
   低置信度池，后者走固定拒答并写池；两者不能合并。
5. **投诉/闲聊不花模型调用、不自动建单**：假模型一被调用就抛异常也必须通过；
   前端两个按钮互不绑定，都不点继续发消息不得产生任何后端动作。

---

### Task 1: 祛魅热身——裸 ReAct 循环脚本

**Files:**
- Create: `scripts/bare_agent_loop.py`
- Create: `tests/test_bare_agent_loop.py`

**Interfaces:**
- Consumes: `app.tools.ALL_TOOLS`、`app.tools.TOOLS_BY_NAME`、`app.tools.runner.run_tool`、`app.llm.get_chat_model`。
- Produces:
  - `@dataclass class LoopResult: messages: list[BaseMessage]; steps: int; tool_calls: int; final_text: str; stopped: Literal["converged", "max_steps"]`
  - `async def run_loop(model, messages: list[BaseMessage], *, max_steps: int = 5) -> LoopResult`
  - `def main() -> int`，支持 `--fake` / `--message` / `--max-steps`。

- [ ] **Step 1: Write the failing tests**

`tests/test_bare_agent_loop.py`：用一个本地 `ScriptedModel`（`bind_tools` 返回自己、
`ainvoke` 按脚本返回 `AIMessage`）覆盖四条：

```python
async def test_converges_in_one_step():
    model = ScriptedModel([AIMessage("没问题")])
    result = await run_loop(model, [HumanMessage("你好")])
    assert result.stopped == "converged"
    assert result.steps == 1 and result.tool_calls == 0
    assert result.final_text == "没问题"

async def test_executes_tool_and_feeds_result_back():
    model = ScriptedModel([
        AIMessage("", tool_calls=[{"name": "query_order", "args": {"order_id": "1001"}, "id": "c1", "type": "tool_call"}]),
        AIMessage("订单已发货"),
    ])
    result = await run_loop(model, [HumanMessage("查订单 1001")])
    assert result.steps == 2 and result.tool_calls == 1
    assert any(isinstance(m, ToolMessage) for m in result.messages)
    assert result.final_text == "订单已发货"

async def test_multi_step_order_then_logistics():   # 两个不同工具
async def test_stops_at_max_steps():                # 永远吐工具调用
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_bare_agent_loop.py -q`
Expected: FAIL，`ImportError: cannot import name 'run_loop'`。

- [ ] **Step 3: Implement `scripts/bare_agent_loop.py`**

最裸的循环，不 import LangGraph：

```python
while result.steps < max_steps:
    ai = await model.bind_tools(ALL_TOOLS).ainvoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        return LoopResult(..., stopped="converged")
    for call in ai.tool_calls:
        outcome = await run_tool(TOOLS_BY_NAME[call["name"]], call)
        messages.append(ToolMessage(outcome.content, tool_call_id=call["id"]))
return LoopResult(..., stopped="max_steps")
```

`--fake` 用一个内联 `_FakeLoopModel`：先吐 `query_order`，再吐
`query_logistics`，最后吐答案；打印每一步。`--message` 用
`get_chat_model()` 打真上游。`main()` 尾部
`sys.stdout.reconfigure(encoding="utf-8")`。

- [ ] **Step 4: Run tests and demo**

Run: `uv run pytest tests/test_bare_agent_loop.py -q` → PASS。
Run: `uv run python -m scripts.bare_agent_loop --fake` → 能看到
`第 1 步 query_order → 第 2 步 query_logistics → 收敛`。

- [ ] **Step 5: 追记 dev-notes 并提交**

`dev-notes/ch05.md` 追加「任务 1」段：裸循环跑通、步数/工具顺序、`--fake` 输出。

```bash
git add scripts/bare_agent_loop.py tests/test_bare_agent_loop.py dev-notes/ch05.md
git commit -m "feat(ch05): 裸 ReAct 循环热身脚本与单测"
```

---

### Task 2: 依赖、配置与 AsyncSqliteSaver 烟测

**Files:**
- Modify: `pyproject.toml`（主依赖加 `langgraph`、`langgraph-checkpoint-sqlite`、`aiosqlite`；dev 组移除 `aiosqlite`）
- Modify: `app/config.py`
- Modify: `.env.example`
- Modify: `.gitignore`（加 `data/`）
- Create: `tests/test_agent_checkpoint.py`

**Interfaces:**
- Consumes: 无。
- Produces: `settings.checkpoint_db_path / agent_max_steps / agent_token_budget / agent_max_output_tokens / agent_max_tool_calls_per_step / intent_timeout_seconds`。

- [ ] **Step 1: Write the failing checkpoint tests**

`tests/test_agent_checkpoint.py` 用**本地** TypedDict（不依赖 Task 3 的
`ChatState`）建最小图：

```python
async def test_async_sqlite_saver_round_trip(tmp_path):
    path = tmp_path / "ckpt.sqlite"
    # 图 A：value 0 → 1，thread "t1"
    # 图 B：同一 path、新 saver，aget_state 读到 value == 1

async def test_two_threads_do_not_cross_state(tmp_path):
    # asyncio.gather 两个 thread 各跑 5 次，断言各自 state 的 thread 标记正确
```

第二个测试就是 spec §14 风险 1 的预检。若并发失败，**停下问用户**，
不自行换 checkpointer。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agent_checkpoint.py -q`
Expected: FAIL，`ModuleNotFoundError: langgraph.checkpoint.sqlite`。

- [ ] **Step 3: Add dependencies and config**

Run:

```bash
uv add langgraph langgraph-checkpoint-sqlite aiosqlite
```

在 `app/config.py` 加 6 个字段（默认值见 Global Constraints），
`.env.example` 同步并写理由；`.gitignore` 加 `data/`。
装好后先用 `inspect.signature(AsyncSqliteSaver.from_conn_string)` 核对签名；
若它不自动建表，在 runtime 和测试里调用 `await checkpointer.setup()`，
并把结论写进 dev-notes。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_agent_checkpoint.py -q` → PASS。
Run: `uv run python -c "from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver; print('ok')"` → `ok`。
若并发测试失败：记录失败输出，停下来问用户。

- [ ] **Step 5: 追记 dev-notes 并提交**

记录 `AsyncSqliteSaver` 实测结果（单连接并发能否用、是否需要 WAL）。

```bash
git add pyproject.toml uv.lock app/config.py .env.example .gitignore tests/test_agent_checkpoint.py dev-notes/ch05.md
git commit -m "feat(ch05): LangGraph 检查点依赖与 AsyncSqliteSaver 烟测"
```

---

### Task 3: 状态、七类意图与四出口映射

**Files:**
- Create: `app/agent/__init__.py`
- Create: `app/agent/state.py`
- Create: `tests/test_agent_state.py`

**Interfaces:**
- Produces:
  - `class Intent(str, Enum)` 七个值：`物流 / 订单 / 商品咨询 / 退款退货 / 售后 / 投诉 / 闲聊`
  - `class ExitRoute(str, Enum)` 四个值：`knowledge / business / complaint / chitchat`
  - `EXIT_BY_INTENT: dict[str, str]`
  - `def exit_for_intent(intent: str | None) -> str`，未知 → `business`
  - `class ChatState(TypedDict, total=False)`，字段与 spec §5.1 一字不差。

- [ ] **Step 1: Write the failing tests**

```python
def test_exit_by_intent_covers_all_seven():
    assert set(EXIT_BY_INTENT) == {i.value for i in Intent}
    assert set(EXIT_BY_INTENT.values()) == {e.value for e in ExitRoute}

def test_mapping_matches_user_rules():
    assert EXIT_BY_INTENT["商品咨询"] == "knowledge"
    assert EXIT_BY_INTENT["退款退货"] == "knowledge"
    assert EXIT_BY_INTENT["物流"] == "business"
    assert EXIT_BY_INTENT["订单"] == "business"
    assert EXIT_BY_INTENT["售后"] == "business"
    assert EXIT_BY_INTENT["投诉"] == "complaint"
    assert EXIT_BY_INTENT["闲聊"] == "chitchat"

def test_unknown_intent_falls_back_to_business():
    assert exit_for_intent("不存在") == "business"
    assert exit_for_intent(None) == "business"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_agent_state.py -q`
Expected: FAIL，`ModuleNotFoundError: app.agent`。

- [ ] **Step 3: Implement `app/agent/state.py`**

枚举与常量按 spec §5.1；`ChatState` 用
`messages: Annotated[list[AnyMessage], add_messages]`，其余字段为普通键。
`exit_for_intent` 只查表，不调模型。

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_agent_state.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/agent/__init__.py app/agent/state.py tests/test_agent_state.py dev-notes/ch05.md
git commit -m "feat(ch05): ChatState 与七类意图四出口映射"
```

---

### Task 4: 意图 Prompt、固定话术与 Nodes 骨架

**Files:**
- Create: `app/prompts/intent.py`
- Create: `app/prompts/workflow.py`
- Create: `app/agent/deps.py`
- Modify: `app/agent/state.py`（加 `sanitize_messages`）
- Create: `app/agent/nodes.py`（本任务含 `__init__`、`resolve_coreference`、`classify_intent`、`route_by_intent`、`complaint_reply`、`chitchat_reply`、`fallback_reply`、`finalize_log`）
- Create: `tests/agent_fakes.py`
- Create: `tests/test_agent_intent.py`
- Create: `tests/test_prompts_ch05.py`

**Interfaces:**
- Produces:
  - `class IntentClassification(BaseModel)`：`intent: Intent`、`confidence: float`、`reason: str`
  - `INTENT_SYSTEM_PROMPT: str`
  - `COMPLAINT_REPLY / CHITCHAT_REPLY / RETRIEVAL_ERROR_REPLY / AGENT_BUDGET_REPLY / EMPTY_REPLY_OK / EMPTY_REPLY_FAIL: str`
  - `AGENT_ADDENDUM: str`
  - `class AgentDeps`（dataclass，字段见 spec §9.3）
  - `def default_classify_intent(model) -> Callable[[str], Awaitable[IntentClassification]]`
  - `def sanitize_messages(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[str]]`
    （返回保留的消息与被删除消息的 id 列表）
  - `class Nodes`：`__init__(self, deps: AgentDeps, emit: Emit | None = None)`；
    `async def resolve_coreference(state) -> dict`、`classify_intent`、`route_by_intent`、
    `complaint_reply`、`chitchat_reply`、`fallback_reply`、`finalize_log`
  - `def route_key(state) -> str`

- [ ] **Step 1: Write the prompt/wiring tests（非纯 TDD，先钉接线与关键词）**

`tests/test_prompts_ch05.py`：

```python
def test_intent_prompt_lists_all_seven():
    for value in ("物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "闲聊"):
        assert value in INTENT_SYSTEM_PROMPT

def test_fixed_replies_are_exact():
    assert CHITCHAT_REPLY == "您好呀，我是客服小猫～我主要负责订单、物流、退换货和售后咨询，您遇到什么问题可以告诉我。"
    assert "转接人工客服" in COMPLAINT_REPLY and "工单" in COMPLAINT_REPLY
    assert "知识库暂时不可用" in RETRIEVAL_ERROR_REPLY

def test_agent_addendum_mentions_meta_tool():
    assert "suggest_actions" in AGENT_ADDENDUM
```

`tests/agent_fakes.py` 提供 `FakeDeps`（可注入 classify/retrieve/assess/
record_low_confidence 的假实现）与一个供集成测试用的 `keyword_classifier`
（含「投诉」→投诉、「退货」→退款退货、「物流/订单」→业务数据类，其余售后）。
`tests/test_agent_intent.py` 用它：

```python
async def test_classify_intent_returns_structured_output()
async def test_classify_intent_fail_open_on_exception()   # intent == "售后"
async def test_classify_intent_fail_open_on_timeout()     # monkeypatch intent_timeout_seconds=0.01
async def test_route_sets_exit_and_skips_gate_for_non_knowledge()
async def test_route_leaves_gate_status_unset_for_knowledge()
async def test_resolve_coreference_is_passthrough()
async def test_resolve_coreference_removes_dangling_tail()  # AIMessage(tool_calls) 无 ToolMessage
async def test_complaint_reply_returns_two_actions_and_appends_ai_message()
async def test_chitchat_reply_is_exact_and_appends_ai_message()
async def test_fallback_reply_weak_uses_refusal_text_and_appends_ai_message()
async def test_fallback_reply_error_uses_retrieval_error_text_and_appends_ai_message()
async def test_finalize_log_prunes_messages_beyond_limit()  # RemoveMessage 的 id 正确
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_prompts_ch05.py tests/test_agent_intent.py -q`
Expected: FAIL，`ImportError`。

- [ ] **Step 3: Implement prompts, deps, nodes**

- `app/prompts/intent.py`：system prompt 只做七类分类，明确「只输出分类结果，
  不要回答用户」；`IntentClassification` 的 `Field(description=...)` 是 Prompt。
- `app/prompts/workflow.py`：固定文案逐字照 spec §6.6–6.8 / §7.3；
  `AGENT_ADDENDUM` 照 spec §7.1。
- `app/agent/deps.py`：`Emit = Callable[[dict], None]`；`AgentDeps` dataclass；
  `default_classify_intent(model)` 用
  `model.with_structured_output(IntentClassification, method="function_calling")`。
- `app/agent/nodes.py`：`Nodes._stage(name, **fields)` 同时做两件事：
  `logger.info("ch05.node node=%s turn=%s ...", ...)` 与
  `self._emit({"type": "stage", ...})`；`_emit` 默认 `langgraph_emit`
  （`get_stream_writer()` 包 try/except，非图环境 no-op）。每个节点入口都调
  `_stage`；`retrieve_knowledge` 的日志必须带 `node=retrieve_knowledge`，
  这是验收 1 的直接证据。
  `classify_intent` 用 `asyncio.wait_for` + `except Exception` fail-open 到售后。
  `route_by_intent` 写 `exit_route`；非 knowledge 额外写 `gate_status="skipped"`。
  `resolve_coreference` 调 `sanitize_messages(messages[:-1])`，返回
  `RemoveMessage` 与被清理条数；`sanitize_messages` 放在 `app/agent/state.py`。
- 固定出口：
  - `complaint_reply` 返回 `{"reply": COMPLAINT_REPLY,
    "messages": [AIMessage(COMPLAINT_REPLY)], "actions": [两条]}`；
  - `chitchat_reply` 返回 `{"reply": CHITCHAT_REPLY,
    "messages": [AIMessage(CHITCHAT_REPLY)]}`；
  - `fallback_reply` 按 `gate_status` 选 `REFUSAL_REPLY` 或
    `RETRIEVAL_ERROR_REPLY`，同样把 `AIMessage` 放进 `messages`；
  - 三者都不 import 模型、不读库。**固定出口也必须补上 AIMessage**，否则
    下一轮 `sanitize_messages` 会把这一轮当成没回答的半轮丢掉。
- `finalize_log`：写结构化日志；按 `HISTORY_READ_LIMIT` 把超出的旧消息转成
  `RemoveMessage(id=...)`；`reply` 为空时从最后一条不带 tool_calls 的
  `AIMessage` 取；返回 `{"messages": [...], "reply": ...}`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_prompts_ch05.py tests/test_agent_intent.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

记录意图 fail-open 的选择、固定话术原文、sanitize 的尾部规则。

```bash
git add app/prompts/intent.py app/prompts/workflow.py app/agent/deps.py app/agent/nodes.py app/agent/state.py tests/agent_fakes.py tests/test_agent_intent.py tests/test_prompts_ch05.py dev-notes/ch05.md
git commit -m "feat(ch05): 意图识别、固定话术与节点骨架"
```

---

### Task 5: 知识检索节点与置信度闸

**Files:**
- Modify: `app/agent/nodes.py`（加 `retrieve_knowledge`、`confidence_gate`）
- Create: `tests/test_agent_retrieval_gate.py`

**Interfaces:**
- Consumes: `AgentDeps.retrieve(question) -> list[RetrievedChunk]`、
  `AgentDeps.assess(question, hits) -> EvidenceDecision`、
  `AgentDeps.record_low_confidence(*, raw_question, source, reason, conversation_id) -> bool`。
- Produces: 节点返回 `{"candidates": list[dict], "retrieval_error": str | None,
  "gate_status": str, "gate_reason": str | None, "evidence": str | None,
  "citations": list[dict]}`；`def gate_key(state) -> Literal["ok","weak","error"]`。

- [ ] **Step 1: Write the failing tests**

```python
async def test_retrieve_knowledge_stores_dict_candidates()   # asdict 往返，字段齐全
async def test_retrieve_knowledge_timeout_sets_retrieval_error()  # 包一层 wait_for
async def test_gate_ok_builds_evidence_and_citations()       # [1]、citation n=1、emit citations
async def test_gate_not_found_records_retrieval_low_conf()   # source 精确
async def test_gate_refused_uses_decision_source()           # self_check / retrieval_low_conf
async def test_gate_error_skips_assess_and_pool()            # assess 一调就抛，仍通过
async def test_gate_route_mapping()                          # ok/weak/error
```

用 `FakeDeps` 注入假 `retrieve/assess/record_low_confidence`；
`RetrievedChunk` 用真实 dataclass 构造。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agent_retrieval_gate.py -q`
Expected: FAIL，`AttributeError: Nodes has no attribute retrieve_knowledge`。

- [ ] **Step 3: Implement the two nodes**

- `retrieve_knowledge`：`resolved_query` 为空时 `candidates=[]`；否则
  `await asyncio.wait_for(deps.retrieve(question), settings.rag_tool_timeout_seconds)`；
  异常捕获为 `retrieval_error`（`logger.exception`），不写池。
- `confidence_gate`：`retrieval_error` → `gate_status="error"`；
  `candidates` 还原 `RetrievedChunk(**d)` → `await deps.assess(...)`；
  `ok` 时 `build_citations` + `render_evidence`，`emit({"type":"citations", ...})`；
  `not_found/refused` 调 `deps.record_low_confidence`，source 分别
  `retrieval_low_conf` / `decision.source or "self_check"`。
- `gate_key`：`ok → "ok"`；`error → "error"`；其余 → `"weak"`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_agent_retrieval_gate.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/agent/nodes.py tests/test_agent_retrieval_gate.py dev-notes/ch05.md
git commit -m "feat(ch05): 知识检索节点与置信度闸"
```

---

### Task 6: 工具执行、`suggest_actions` 元工具与 ReAct 循环

**Files:**
- Create: `app/agent/tools.py`
- Create: `app/agent/tool_exec.py`
- Create: `app/agent/react.py`
- Modify: `app/agent/nodes.py`（加 `agent`）
- Modify: `tests/agent_fakes.py`（加 `ScriptedChatModel`、工具调用 chunk 助手）
- Create: `tests/test_agent_react.py`

**Interfaces:**
- Produces:
  - `ActionId = Literal["transfer_human", "create_ticket"]`
  - `suggest_actions(...) -> BaseTool`；`AGENT_TOOLS`、`AGENT_TOOLS_BY_NAME`
  - `def wire_tool_call(call: dict) -> dict`
  - `async def execute_tool(tool_call: dict, conversation_id: int, artifacts: TurnArtifacts) -> ToolOutcome`
  - `def build_trace_rows(conversation_id: int, ai_message: AIMessage, outcomes: Sequence[ToolOutcome]) -> list[MessageRow]`
  - `async def run_react_loop(deps, state, emit, *, max_steps=None, token_budget=None, max_tool_calls_per_step=None) -> dict`
  - `Nodes.agent(state) -> dict`

- [ ] **Step 1: Write the failing loop tests**

`tests/agent_fakes.py` 的 `ScriptedChatModel`：

```python
class ScriptedChatModel:
    def __init__(self, scripts: list[list[AIMessageChunk]]):
        self.scripts = list(scripts)
        self.received: list[list[BaseMessage]] = []
        self.bindings: list[list] = []
    def bind_tools(self, tools, **kwargs):
        self.bindings.append(list(tools))
        return self
    async def astream(self, messages, **kwargs):
        self.received.append(messages)
        for chunk in self.scripts.pop(0): yield chunk
```

工具调用 chunk 助手必须按真上游分片：第一片带 `name/id`，后续片
`name=None/id=None`、`args` 为字符串碎片。

`tests/test_agent_react.py` 覆盖：

```python
async def test_single_tool_call_then_answer()          # steps=2, tool_calls=1
async def test_multi_step_order_then_logistics()       # 3 步、两个不同工具
async def test_multiple_tool_calls_in_one_step()       # 一步两个调用，1+2 条轨迹
async def test_extra_tool_calls_truncated()            # max=4，多给丢弃 + warning
async def test_invalid_tool_call_is_fault()            # ok=False、轨迹照写
async def test_unknown_tool_name_returns_failure()     # 不抛 500
async def test_empty_answer_uses_fallback()            # 成功/失败两句
async def test_max_steps_stops_with_transfer_action()  # AGENT_BUDGET_REPLY + actions
async def test_token_budget_stops()                    # token_budget=1
async def test_suggest_actions_intercepted()           # actions 入 state、无 tool 徽章、无轨迹
```

以及 `build_trace_rows` 的独立用例：

```python
def test_trace_rows_pair_usable_tools()
def test_trace_rows_exclude_not_found_and_refused()
def test_trace_rows_exclude_suggest_actions()
def test_trace_rows_all_unusable_is_empty()
def test_trace_rows_include_faults()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agent_react.py -q`
Expected: FAIL，`ImportError: app.agent.react`。

- [ ] **Step 3: Implement tool exec, meta-tool, and loop**

- `app/agent/tools.py`：`suggest_actions` 描述按 spec §7.4；`AGENT_TOOLS` 与
  `AGENT_TOOLS_BY_NAME` 按 spec。
- `app/agent/tool_exec.py`：从旧 `chat.py` 搬 `_execute_tool` / `_wire_tool_call`
  逻辑；`execute_tool` 查 `AGENT_TOOLS_BY_NAME`，`query_faq` 用
  `rag_tool_timeout_seconds` + `max_retries=0`，其余默认超时/重试；
  `set_current_conversation` / `current_turn_artifacts` 在 `finally` reset。
  `build_trace_rows`：过滤 `suggest_actions`、`not_found`、`refused`；
  故障（`ok=False`）保留；assistant 行的 `tool_calls` 只保留可用调用。
- `app/agent/react.py`：按 spec §7.2 的循环；`model.bind_tools(AGENT_TOOLS,
  max_tokens=settings.agent_max_output_tokens).astream(work)`；累加 chunk；
  每步后 `count_tokens_approximately(work)` 检查预算；`emit` 推
  token/tool_start/tool_end/citations/tool_trace/actions；超步数/超预算时
  除 `AGENT_BUDGET_REPLY` 外还要
  `emit({"type": "actions", "items": [{"id": "transfer_human", "label": "转人工"}]})`；
  返回
  `{"messages": produced, "reply": final, "actions": actions, "agent_steps": steps,
  "agent_tool_calls": tool_calls, "approximate_tokens": used}`。
- `Nodes.agent` 调 `run_react_loop(self._deps, state, self._emit)`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_agent_react.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

记录多步/截断/元工具拦截的实测行为；特别记 `invalid_tool_calls` 的 chunk 形状。

```bash
git add app/agent/tools.py app/agent/tool_exec.py app/agent/react.py app/agent/nodes.py tests/agent_fakes.py tests/test_agent_react.py dev-notes/ch05.md
git commit -m "feat(ch05): ReAct 循环、工具执行与 suggest_actions 元工具"
```

---

### Task 7: 图装配与路由集成

**Files:**
- Create: `app/agent/graph.py`
- Modify: `app/agent/deps.py`（加 `default_deps(model)`）
- Create: `tests/test_agent_graph.py`

**Interfaces:**
- Produces:
  - `def build_graph(deps: AgentDeps, checkpointer) -> CompiledStateGraph`
  - `def default_deps(model) -> AgentDeps`（包装 `build_query_plan + retrieve`、
    `assess_evidence`、`record_low_confidence`）

- [ ] **Step 1: Write the failing graph tests**

用 `FakeDeps` + `ScriptedChatModel` + `InMemorySaver` 构图，`graph.astream(
..., stream_mode=["custom","updates"], version="v2")` 收集事件：

```python
async def test_knowledge_route_visits_retrieve_and_gate_then_agent()
async def test_weak_evidence_routes_to_fallback_without_agent()
async def test_business_route_skips_retrieval()             # retrieve 一调就抛，仍通过
async def test_complaint_route_returns_two_actions_without_model()
async def test_chitchat_route_returns_fixed_reply_without_model()
async def test_unknown_intent_fail_open_routes_business()
async def test_checkpoint_accumulates_two_turns()           # 第二轮 messages 不重复历史
async def test_dangling_tail_is_removed_before_agent()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agent_graph.py -q`
Expected: FAIL，`ImportError: build_graph`。

- [ ] **Step 3: Implement `build_graph` / `default_deps`**

节点与条件边严格按 spec §4；`default_deps` 里
`build_query_plan` + `retrieve(strategy=Strategy.HYBRID_RERANK, top_k=settings.rag_rerank_top_n)`
包成一个 `retrieve` callable；`assess` 直接转 `assess_evidence`；
`record_low_confidence` 直接转 `app.rag.low_confidence.record_low_confidence`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_agent_graph.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

记录条件边与 `stream_mode` 的实际 chunk 形状。

```bash
git add app/agent/graph.py app/agent/deps.py tests/test_agent_graph.py dev-notes/ch05.md
git commit -m "feat(ch05): LangGraph 图装配与四出口路由"
```

---

### Task 8: 流式路由、SSE 与 lifespan

**Files:**
- Create: `app/agent/streaming.py`
- Create: `app/agent/runtime.py`
- Modify: `app/routers/chat.py`（重写为 `_turn_dep` + 薄路由）
- Modify: `app/main.py`（lifespan 建检查点与图、挂新路由）
- Modify: `tests/conftest.py`（图/检查点假接线）
- Create: `tests/test_agent_streaming.py`
- Rewrite: `tests/test_chat_router.py`
- Delete: `tests/test_chat_tools.py`（其覆盖迁到 `test_agent_react.py` / `test_agent_streaming.py`）

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class TurnInput: conversation_id: int; session_id: str; user_id: str; user_message: str; turn_id: str; seed_messages: list[BaseMessage]`
  - `async def stream_turn(graph, turn: TurnInput, queue: WriteQueue) -> AsyncIterator[ServerSentEvent]`
  - `@asynccontextmanager async def agent_runtime() -> AsyncIterator[CompiledStateGraph]`
    （内部调 `get_chat_model()`；测试 patch 这个函数即可不碰真模型）
  - `def get_agent_graph(request: Request) -> CompiledStateGraph`

- [ ] **Step 1: Update conftest with graph wiring**

新增 autouse `_no_agent_lifecycle`：patch `app.main.agent_runtime` 为
yielding 一个 `InMemorySaver` + 假 deps 的图，避免 `TestClient` 落
`data/` 文件；`_wired_client` 增加 `app.dependency_overrides[get_agent_graph]`。
新增 `ScriptedChatModel` 驱动的 `client` / `client_with_tools` 等价夹具，
只保留 ch05 需要的字段。

- [ ] **Step 2: Write the failing streaming/router tests**

`tests/test_agent_streaming.py`：

```python
async def test_complaint_stream_has_token_actions_done()
async def test_chitchat_stream_has_exact_reply_and_no_tool_events()
async def test_knowledge_stream_has_stage_events_and_citations()
async def test_tool_round_enqueues_trace_before_citations()
async def test_tool_trace_rows_are_paired()
async def test_error_mid_stream_yields_error_and_persists_partial()
async def test_disconnect_finally_persists_partial()   # 直驱 stream_turn 的等价取消路径
async def test_lifespan_closes_checkpointer_after_queue_drain()
```

`tests/test_chat_router.py` 重写：

```python
async def test_blank_message_returns_400()
async def test_missing_user_id_returns_400()
async def test_context_overflow_returns_400()
async def test_db_failure_returns_503()
async def test_two_turns_share_checkpoint_messages()
async def test_two_sessions_are_independent()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_agent_streaming.py tests/test_chat_router.py -q`
Expected: FAIL，`ImportError: stream_turn` / `get_agent_graph`。

- [ ] **Step 4: Implement streaming, router, lifespan**

- `stream_turn`：按 spec §8.2；`custom` 映射 token/tool_start/tool_end/citations/
  actions/stage；`tool_trace` → `queue.enqueue(rows)` 并清空当前缓冲；
  `updates` 只处理 complaint/chitchat/fallback 的 `reply` 与 `actions`；
  `finally` 投最终 assistant 文本；`done` 带 session_id。
- `_turn_dep`：按 spec §5.3 的顺序（解析 → 读历史/build_context → aget_state →
  写 user → 种子）；`SQLAlchemyError` / checkpointer 读失败 → 503；
  `ContextOverflowError` → 400。
- `app/main.py`：lifespan 用 `AsyncExitStack` 持有 `agent_runtime()`；
  关闭顺序 `queue.drain → close_rag_clients → stack.aclose → engine.dispose`。
- 删除旧 `_stream_reply` / `_wire_tool_call` / `_execute_tool` / `_fallback_reply`。

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_agent_streaming.py tests/test_chat_router.py -q` → PASS。
Run: `uv run pytest -q` → 其余旧单测不回归（允许只发生在 ch02 单轮文件上的删除）。

- [ ] **Step 6: 追记 dev-notes 并提交**

记录 SSE 实际事件顺序、`tool_trace` 入队时机、断连测试手法。

```bash
git add app/agent/streaming.py app/agent/runtime.py app/routers/chat.py app/main.py tests/conftest.py tests/test_agent_streaming.py tests/test_chat_router.py
git rm tests/test_chat_tools.py
git add dev-notes/ch05.md
git commit -m "feat(ch05): 图驱动的 SSE 路由、检查点 lifespan 与集成测试"
```

---

### Task 9: 建工单动作端点

**Files:**
- Create: `app/routers/actions.py`
- Modify: `app/main.py`（include_router）
- Create: `tests/test_actions_router.py`

**Interfaces:**
- Produces: `POST /api/actions/ticket`，请求
  `{session_id, user_id, description, ticket_type?}`，成功 `{"message": str}`。
- Consumes: `SessionStore`、`create_ticket` 工具、`run_tool`、`create_conversation`。

- [ ] **Step 1: Write the failing tests**

```python
async def test_ticket_action_writes_tickets_row(sqlite_session_factory)
async def test_ticket_action_sets_conversation_status_transferred()
async def test_invalid_ticket_type_returns_400()
async def test_tool_failure_returns_502(monkeypatch)
async def test_missing_session_creates_conversation_and_mapping()
async def test_no_messages_row_is_written()   # 动作不是一轮对话
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_actions_router.py -q`
Expected: FAIL，404/ImportError。

- [ ] **Step 3: Implement the endpoint**

`ticket_type: Literal["售后", "投诉", "咨询"] = "售后"`；解析/新建会话；
`set_current_conversation` 后
`run_tool(create_ticket, {...}, max_retries=0)`（**超时重试会重复建单**）；
失败 502，detail 用 `outcome.content`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_actions_router.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/routers/actions.py app/main.py tests/test_actions_router.py dev-notes/ch05.md
git commit -m "feat(ch05): 建工单动作端点"
```

---

### Task 10: 前端双按钮与转人工模拟

**Files:**
- Modify: `static/index.html`
- Create: `tests/dom/actions_check.mjs`（Node 最小 DOM 桩，按 ch01 阶段 11 手法）
- Create: `tests/test_frontend_actions.py`（用 subprocess 跑 Node 桩；`node` 不在 PATH 时
`pytest.skip` 并提示手工验证，不让后端测试环境被前端工具链绑死）

**Interfaces:**
- Consumes: SSE `actions` 事件；`POST /api/actions/ticket`。
- Produces: 页面 `.row.actions` 两个独立按钮；转人工两段本地文案；建工单请求。

- [ ] **Step 1: Write the DOM-stub check（前端例外，不走 TDD，先写行为检查）**

`tests/dom/actions_check.mjs` 读 `static/index.html` 的 `<script>`，用最小 DOM
桩驱动 `handle("actions", ...)` 与按钮点击，断言：

- 渲染两个按钮，`transfer_human` 点击不发 fetch，页面出现
  「已转接人工客服」与「您好，我是客服小猫，请问有什么可以帮您的」；
- `create_ticket` 点击只发一次 `POST /api/actions/ticket`，成功文案显示；
- 点一个不禁用另一个；
- 不发 `actions` 时无按钮；不点按钮发下一条消息不产生动作。

- [ ] **Step 2: Run the check to verify it fails**

Run: `node tests/dom/actions_check.mjs`（或在 `tests/test_frontend_actions.py` 里 subprocess）
Expected: FAIL，页面里没有 `actions` 处理。

- [ ] **Step 3: Implement the front-end**

- `handle` 增加 `actions` 分支：存 `turn.actions`，渲染 `.row.actions`，
  两个按钮各自 state（idle/loading/done/error）。
- `transfer_human`：追加系统样式「已转接人工客服」+ 小猫问候气泡；不发请求。
- `create_ticket`：`fetch("/api/actions/ticket", {method:"POST", ...})`，
  body 用 `session_id / user_id / turn.question / item.ticket_type`；
  成功显示返回消息并禁用自己，失败显示错误并恢复。
- CSS 复用现有按钮/ghost 风格；`stage` 事件忽略。

- [ ] **Step 4: Run checks and screenshot**

Run: `uv run pytest tests/test_frontend_actions.py -q` → PASS。
Run: `uv run uvicorn app.main:app --reload`，Chrome 无头截图确认视觉
（按钮在气泡下方、两个独立、转接文案位置正确）。截图路径记入 dev-notes。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add static/index.html tests/dom/actions_check.mjs tests/test_frontend_actions.py dev-notes/ch05.md
git commit -m "feat(ch05): 聊天页转人工/建工单双按钮"
```

---

### Task 11: ch05 真实验收脚本与旧评估更新

**Files:**
- Create: `eval/run_ch05_eval.py`
- Modify: `eval/run_tool_eval.py`
- Modify: `eval/run_rag_eval.py`
（README / CLAUDE.md 的命令表统一在 Task 12 改）

**Interfaces:**
- Consumes: 真 HTTP `/api/chat`、`/api/actions/ticket`、真实 MySQL。
- Produces: 五条验收的退出码；报告打印。

- [ ] **Step 1: Write the eval script（评估集不是单测，先写用例再跑真机）**

`eval/run_ch05_eval.py` 五条用例与断言：

| # | message | 断言 |
|---|---|---|
| 1 | 退货政策是什么 | `stage` 含 `retrieve_knowledge`；回答含「7」或「七」与「退货」 |
| 2 | 订单 1001 的物流到哪了 | `tool_start` 含 `query_logistics`/`query_order`；回答含工具字段 |
| 3 | 我要投诉 | `actions` 两个独立项；投诉轮后 tickets 计数不变；调建单端点后 +1 |
| 4 | 今天天气怎么样 | 回答逐字等于 `CHITCHAT_REPLY`；无 `tool_start` |
| 5 | 我订单 1001 的物流到哪了？先帮我确认订单信息，再查物流 | 两个不同 `tool_start`；`stage.finalize_log.steps >= 2` |

脚本入口 `uv run python -m eval.run_ch05_eval`，会花钱；结尾 `sys.stdout.reconfigure`。
脚本在 `main()` 里先把 `settings.checkpoint_db_path` 设成
`data/checkpoints-eval.sqlite`、删除旧文件，再进 lifespan（检查点是按会话
累积的，复用旧文件会让第二轮的 thread 状态串味）。

- [ ] **Step 2: Update old assertions**

- `eval/run_tool_eval.py`：删除「恰好 4 条」断言；改为
  `roles[0] == "user"`、最后一条是 assistant、每个 `tool` 行的
  `tool_call_id` 能在某个 assistant `tool_calls` 里找到；`not_found/refused`
  不落轨迹的规则保留。
- `eval/run_rag_eval.py --case e2e`：接受 `stage=retrieve_knowledge` 或
  `query_faq` 徽章；回答仍必须含 99/10。

- [ ] **Step 3: Run the eval against real upstream/DB**

Run: `uv run python -m eval.run_ch05_eval`
Expected: 五条全过，退出码 0；失败则按输出修实现或标定，不改验收口径。
Run: `uv run python -m eval.run_tool_eval` → 三条全过（按新断言）。
Run: `uv run python -m eval.run_rag_eval --case e2e` → 通过。

- [ ] **Step 4: 追记 dev-notes 并提交**

记录五条用例的真实输出、失败与修正、旧断言改了什么。

```bash
git add eval/run_ch05_eval.py eval/run_tool_eval.py eval/run_rag_eval.py dev-notes/ch05.md
git commit -m "test(ch05): 五条真实验收与旧评估断言更新"
```

---

### Task 12: 文档、全量回归与收尾

**Files:**
- Modify: `CLAUDE.md`
- Modify: `README.md`
- Modify: `dev-notes/ch05.md`

- [ ] **Step 1: Update CLAUDE.md**

- 章节表 ch05 标 ✅；分支现状加 `ch05-langgraph-workflow`（合并后再删）。
- 功能地图加 `app/agent/` 一节：图、节点、ReAct、检查点、SSE 新事件、
  `/api/actions/ticket`、`suggest_actions`。
- 坑列表加：`AsyncSqliteSaver` 并发/关闭顺序、`stream_mode` v2 的 chunk 形状、
  `get_stream_writer` 非图环境 no-op、元工具不落轨迹、检查点种子/修复/瘦身、
  建单端点 `max_retries=0`。
- 把「不用 LangGraph」改为「ch01–ch04 不用；ch05 起用 LangGraph，但仍禁用
  `create_react_agent`」。
- 常用命令加 `uv run python -m eval.run_ch05_eval`、
  `uv run python -m scripts.bare_agent_loop --fake`。

- [ ] **Step 2: Update README**

「当前：ch05 …」、ch05 一段、验收表加五条、命令加裸循环与 ch05 eval。

- [ ] **Step 3: Full regression**

Run: `uv run pytest -q` → 全绿；记录实际测试数（旧 ch02 单轮文件删除后数量会变）。
Run: `uv run python -m scripts.smoke_llm` → 上游连通。
Run: `uv run uvicorn app.main:app --reload` → 打开页面手工走五条验收。

- [ ] **Step 4: 追记 finish 段并提交**

`dev-notes/ch05.md` 写 finish：最终单测数、五条验收结果、演示命令、
未做/风险（异步 SQLite 并发、元工具第 6 个工具、引用多轮、重复建单）。

```bash
git add CLAUDE.md README.md dev-notes/ch05.md
git commit -m "docs(ch05): 章节文档、坑单与全量回归结果"
```

---

## Self-Review 记录

- **Spec coverage**：§1 目标 → Task 1–12；§4 图 → Task 7；§5 状态/检查点 →
  Task 2/3/8；§6 节点 → Task 4/5；§7 Agent → Task 6；§8 SSE/前端/端点 →
  Task 8/9/10；§9 配置依赖 → Task 2/7/8；§10 错误 → 各任务测试；§11 测试验收 →
  Task 8/11；§12 裸循环 → Task 1；§13 决策 → 文档与测试；§14 风险 → Task 2 预检
  与 Task 12 finish 段。
- **Step scan**：每个任务 5–6 步；实现步骤只给签名、常量与算法约束，不写完整
  函数体；测试步骤给测试名与关键断言。
- **Type consistency**：`AgentDeps` 字段、`Nodes` 方法、`run_react_loop` 返回值、
  `build_trace_rows` 参数、`TurnInput` 字段在 Task 6/7/8 三处逐字一致。
- **Review Focus**：五条都在 Task 2/6/8/9/10 中有对应测试。
- **Proportion**：计划约 700 行，spec 约 1000 行；没有把实现逐行抄进来。
