# ch05 · LangGraph Workflow 编排与主力 ReAct Agent 设计

2026-11-20。本文件是 ch05 的 spec，**冲突时以它为准**。

覆盖范围：LangGraph 确定性工作流骨架、七类意图到四个出口的硬编码路由、
知识类强制检索与置信度闸、主力 ReAct Agent（多步工具循环、停止条件、
Token 控制）、`suggest_actions` 元工具与前端「转人工 / 建工单」双按钮、
State 贯穿与 `AsyncSqliteSaver` 检查点、祛魅用的裸 ReAct 循环脚本、
ch05 验收脚本与旧单轮断言更新。

**本章明确推翻 ch01–ch04 的「不用 LangGraph」约束**：用户 2026-11-20 明确
指定 LangGraph 为 ch05 技术栈。`不用 create_agent / create_react_agent`
仍然有效——ReAct 循环必须手写，见 §7。

## 1. 目标

把 `/api/chat` 的对话内核从「ch02 单轮工具链」升级成「Workflow 确定性骨架 +
主力 Agent 核心节点」：

1. **祛魅热身**：先用一个不引 LangGraph 的独立脚本手写最裸的 Agent 循环
   （调模型 → 有工具调用就执行并回灌 → 没有就收敛），把循环看清；再用
   LangGraph 重构为图里的一个节点。
2. **确定性图骨架**：`指代消解 → 意图识别 → 按意图分流 →（知识类）知识检索
   → 置信度闸 →（知识/业务/退款退货）主力 Agent → 日志记录`。
3. **分流规则写死在代码里**：七类意图逐一归到 `knowledge / business /
   complaint / chitchat` 四个出口；不靠模型自由发挥。
4. **知识类强制预检索**：商品咨询、退款退货先走 ch03/ch04 的检索器与证据闸门；
   证据够才把检索结果连同问题交给 Agent。退款退货的 Agent 仍可自己调订单工具。
5. **业务数据类不预检索**：物流、订单、售后直接进 Agent，由它自己决定调哪个工具。
6. **投诉不进 Agent**：固定安抚话术 + 把「转人工」「建工单」两个独立选项交给
   前端，由用户自己点；后端不自动执行任何动作。
7. **闲聊不花模型调用**：固定话术直接返回。
8. **主力 Agent 是 ReAct 循环**：简单问题一次工具调用收敛；复杂问题按中间结果
   多走几步；缺信息就追问并停下；有 `AGENT_MAX_STEPS`、`AGENT_TOKEN_BUDGET`、
   `AGENT_MAX_OUTPUT_TOKENS` 三层停止/预算控制。
9. **State 一路贯穿**：会话消息、意图、出口、证据、动作、步数都在 `ChatState`；
   持久化用 LangGraph 官方 `AsyncSqliteSaver`。
10. **两个节点先做最简版**：指代消解原样透传；意图识别一次结构化输出判七类。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 政策类问题，日志里能看到强制检索节点被走到 | 服务端结构化日志出现 `ch05.node node=retrieve_knowledge`；SSE 有 `stage` 事件；`eval.run_ch05_eval` 断言两者之一且回答命中政策原文 |
| 2 | 「订单 1001 的物流到哪了」由 Agent 自己调工具作答 | `tool_start` 出现 `query_order` 或 `query_logistics`；回答含工具返回的状态/单号字段 |
| 3 | 「我要投诉」出现「转人工」「建工单」两个独立按钮；点转人工只在前端显示转接与小猫问候；点建工单才写 `tickets`；都不点继续正常对话 | SSE `actions` 含两个独立项且未自动建单；`POST /api/actions/ticket` 后 `tickets` 新增行；前端两个按钮互不绑定、未点击无副作用 |
| 4 | 闲聊拿到固定话术 | 回答逐字等于 `CHITCHAT_REPLY`；单测断言模型零调用 |
| 5 | 先查订单再查物流的复杂问题，ReAct 不止一步 | 同一轮内连续两个 `tool_start`（不同工具）；`agent_steps >= 2` |

## 2. 非目标

- **指代消解正式版**：本章 `resolve_coreference` 原样透传，不读历史、不调模型。
- **意图识别正式版**：本章只用一条独立 prompt + 结构化输出；不做小模型、
  多标签、置信度校准、用户纠正回路。
- **上下文管理策略升级**：继续用 `trim_messages` 的 token 预算裁剪，不引入
  摘要、长期记忆、分层记忆。
- **MCP 接入**：不引任何 MCP 工具。
- **数据飞轮入库**：低置信度问题仍只写 `low_confidence_questions`；
  不做聚类、审核、自动补知识库。
- **正式置信度检查/可观测平台**：本章复用 ch04 `assess_evidence`；不接
  Langfuse、不做分数标定、不做线上指标看板。
- **多 Agent / 子图协作 / 人工审批节点**：单 Agent 节点；转人工是前端模拟。
- **真实人工客服系统对接**：「已转接人工客服」与小猫问候都是前端效果。
- **工单幂等**：同一会话重复点「建工单」会建多张单；本章不做去重。
- **前端工程化**：仍是单文件、零外部依赖；不引 React/Vue/构建链。

## 3. 技术栈与外部前提

| 项 | 值 |
|---|---|
| Python | 3.12 |
| 编排 | **LangGraph 1.2.14**（已随 `langchain 1.4.4` 传递安装） |
| 检查点 | `langgraph-checkpoint 4.2.0`（已装）+ **`langgraph-checkpoint-sqlite`**（需新增） |
| SQLite 异步驱动 | `aiosqlite`（当前在 dev 组，**提到主依赖**） |
| 模型 | 既有 `LLM_MODEL`（DeepSeek V4 Flash），OpenAI 协议 |
| 检索 | ch04 `app/rag/retrieval.py` + `app/rag/gate.py`（`hybrid_rerank`） |
| 工具 | ch02 `app/tools/` 五个工具原样复用 |
| 数据库 | MySQL 8.0.46 @ `192.168.172.130:3306/mew`（消息审计、工单、低置信度池） |

### 3.1 Context7 核实的接口形状

实现时以本机安装版本为准，下列接口均来自 Context7 的 LangGraph 官方文档：

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.config import get_stream_writer

class State(TypedDict):
    messages: Annotated[list, add_messages]

workflow = StateGraph(State)
workflow.add_node("node", node_fn)
workflow.add_conditional_edges("node", route_fn, {"a": "a_node", "b": "b_node"})
workflow.add_edge(START, "node")
workflow.add_edge("node", END)
graph = workflow.compile(checkpointer=checkpointer)

# 异步流式；custom 事件来自节点里的 get_stream_writer()
async for chunk in graph.astream(
    inputs, config, stream_mode=["custom", "updates"], version="v2"
):
    if chunk["type"] == "custom": ...
    elif chunk["type"] == "updates": ...

# 检查点生命周期（AsyncSqliteSaver 用 async context manager 持有连接）
async with AsyncSqliteSaver.from_conn_string(path) as checkpointer:
    ...
```

**本机已核实的版本事实（2026-11-20）**：

- `uv run python -c "import langgraph"` → 可用；`langgraph 1.2.14`、
  `langgraph-checkpoint 4.2.0` 已安装。
- `AsyncSqliteSaver` 当前 **Missing**：`ModuleNotFoundError: langgraph.checkpoint.sqlite`，
  必须先 `uv add langgraph-checkpoint-sqlite`。
- `CompiledStateGraph.astream` 签名含 `stream_mode` / `version`；
  `get_stream_writer`、`InMemorySaver` 可用。
- Context7 明确 `langgraph-checkpoint-sqlite` **面向实验与本地工作流**；
  生产级持久化官方推荐 Postgres/Mongo。本项目没有 Postgres/Mongo，
  用户明确选择 `AsyncSqliteSaver`；这是本章接受的取舍（见 §14）。

**实现前必须用 Context7 再核实的点**（若与文档不符，停下来问）：

- `AsyncSqliteSaver.from_conn_string` 的真实签名与关闭方式；
- 单个 `AsyncSqliteSaver` 连接在并发 `astream` 下的安全性（是否需要每个
  thread 一个连接、是否需要 WAL）；
- `stream_mode=["custom","updates"]` + `version="v2"` 的 chunk 形状；
- `get_stream_writer()` 在 async 节点、嵌套任务中的可用性。

## 4. 总体架构

```text
START
  ↓
resolve_coreference        # 原样透传，只写日志
  ↓
classify_intent            # 一次 LLM 结构化输出，七类意图
  ↓
route_by_intent            # 纯代码查表写 exit_route
  ├── knowledge ─→ retrieve_knowledge → confidence_gate
  │                                       ├─ ok   ─→ agent
  │                                       └─ weak/error ─→ fallback_reply → finalize_log
  ├── business ───────────────────────────────────→ agent
  ├── complaint ─────────────────────────────────→ complaint_reply → finalize_log
  └── chitchat ──────────────────────────────────→ chitchat_reply → finalize_log
agent ─(ReAct 收敛 / 超步数 / 超预算)──────────────→ finalize_log
  ↓
finalize_log               # 结构化日志 + RemoveMessage 瘦身
  ↓
END
```

**为什么是「一张图 + 一个 Agent 节点」而不是「Agent 子图」**：

- 用户要的是「Workflow 确定性编排做骨架，主力 Agent 作为骨架里的核心节点」；
  一条 while 循环封在节点里，最直接地表达这个语义。
- Agent 的步数预算是我们自己的 `AGENT_MAX_STEPS`，不依赖 LangGraph 的
  `recursion_limit`；子图的条件边会把一个简单循环拆成四个节点，流式事件的
  过滤与错误收尾都会变复杂。
- `create_react_agent` / `create_agent` 仍然禁用：循环必须可见、可改、可测。

**依赖方向**：

```
app/routers/chat.py  →  app/agent/（runner / streaming / state）
app/agent/           →  app/rag/、app/tools/、app/repositories/、app/llm.py、app/prompts/
app/rag/、app/tools/ 不得 import app/agent/
```

`app/main.py` 只负责装配：lifespan 建检查点与图，挂路由，不写业务。

## 5. 状态与持久化

### 5.1 `ChatState`

`app/agent/state.py`：

```python
class Intent(str, Enum):
    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    CHITCHAT = "闲聊"

class ExitRoute(str, Enum):
    KNOWLEDGE = "knowledge"
    BUSINESS = "business"
    COMPLAINT = "complaint"
    CHITCHAT = "chitchat"

EXIT_BY_INTENT: dict[str, str] = {
    Intent.PRODUCT.value: ExitRoute.KNOWLEDGE.value,
    Intent.REFUND.value: ExitRoute.KNOWLEDGE.value,
    Intent.LOGISTICS.value: ExitRoute.BUSINESS.value,
    Intent.ORDER.value: ExitRoute.BUSINESS.value,
    Intent.AFTER_SALES.value: ExitRoute.BUSINESS.value,
    Intent.COMPLAINT.value: ExitRoute.COMPLAINT.value,
    Intent.CHITCHAT.value: ExitRoute.CHITCHAT.value,
}

class ChatState(TypedDict, total=False):
    # 入口
    turn_id: str
    session_id: str
    user_id: str
    conversation_id: int
    user_message: str

    # 会话（检查点持久化）
    messages: Annotated[list[AnyMessage], add_messages]

    # 节点产物
    resolved_query: str
    intent: str
    intent_confidence: float
    intent_reason: str
    exit_route: str
    candidates: list[dict]        # RetrievedChunk 的 dict 形态；不存 dataclass
    retrieval_error: str | None
    gate_status: str | None       # ok / not_found / refused / error / skipped
    gate_reason: str | None
    evidence: str | None
    citations: list[dict]
    actions: list[dict]           # [{"id": ..., "label": ..., "ticket_type": ...}]
    reply: str | None
    agent_steps: int
    agent_tool_calls: int
    approximate_tokens: int
    error: str | None
```

`messages` 用 `add_messages` 而不是 `operator.add`：它负责给无 id 的消息补 id、
按 id 去重，并且能让 `RemoveMessage` 生效（§5.4）。

**状态里只放可序列化的值**：`RetrievedChunk` 是 frozen dataclass，直接进检查点
会依赖序列化器的类型支持；检索节点先 `dataclasses.asdict` 成 dict，闸门节点再
还原成 `RetrievedChunk` 交给 `assess_evidence`。这是本章唯一一处「出状态再入
状态」的转换，必须有单测。

### 5.2 检查点

- 实现：`langgraph.checkpoint.sqlite.aio.AsyncSqliteSaver`，官方 sqlite 包。
- 路径：`CHECKPOINT_DB_PATH`，默认 `data/checkpoints.sqlite`。启动时创建父目录；
  目录/文件不可写**直接报错**，不静默退回 `InMemorySaver`——那会让「重启后状态
  没了」变成只有线上才发现的偶发问题。
- 生命周期：`app/main.py` 的 lifespan 用 `AsyncExitStack` 持有 async context manager：

```python
stack = AsyncExitStack()
checkpointer = await stack.enter_async_context(
    AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path)
)
app.state.agent_graph = build_graph(...)
try:
    yield
finally:
    await queue.drain()
    try:
        await close_rag_clients()
    finally:
        await stack.aclose()
        await engine.dispose()
```

关闭顺序：**写队列 drain → 关 RAG → 关检查点 → dispose 引擎**。检查点放在
写队列之后关，保证已产生的图状态先落盘，再关连接。

- `thread_id = str(conversation_id)`。`conversation_id` 是 MySQL 主键，天然稳定；
  `session_id` 只是入口映射，重启会换，不能当 thread id。
- 单测一律 `InMemorySaver`，不落文件；`tests/conftest.py` 的 `_wired_client`
  覆盖 `get_agent_graph`，用假模型 + 假 classifier/retriever/assessor 构图。

### 5.3 首轮种子、修复与瘦身

**种子**：`_turn_dep` 在依赖阶段完成：

1. 解析/创建 `conversation_id`；
2. 从 MySQL 读 `recent()`，`build_context()` 做预算检查（400 仍在这里）；
3. `await graph.aget_state(config)`：检查点读失败 → 依赖阶段直接 503，
   **此时还没写 user 消息**，不会留下一条没打到图里的孤儿行；
4. `await append_many(user)` 落本轮 user（沿用 ch02 的「请求进来就落库」）；
5. 根据第 3 步决定图输入 `messages`：
   - 检查点里 `messages` 为空 → `messages = context[1:]`（去掉
     `build_context` 拼的 SystemMessage，即历史 + 本轮 user）；
   - 已有消息 → `messages = [HumanMessage(req.message)]`，不重复灌历史。
6. 无论哪种情况，`user_message / session_id / user_id / conversation_id /
   turn_id` 都作为图输入传入；`turn_id` 为本次请求新生成的 uuid，用于日志串联。

**顺序不能挪**：先 `build_context` 再写 user（否则新写的 user 会被 `recent`
读回来，上下文里出现两遍）；先 `aget_state` 再写 user（否则检查点故障会留下
孤儿 user 行）。

**修复**：`resolve_coreference` 的第一步跑 `sanitize_messages(messages[:-1])`
（最后一条是本轮 user，永远保留）：

- 丢掉尾部没有对应 `ToolMessage` 的 `AIMessage(tool_calls)` 及其后的
  `ToolMessage` 残片；
- 丢掉尾部只有 user、没有回答的半轮（上次进程被杀）；
- 保留最后一个完整轮的结尾。

它只动尾部，不重排中间消息；每条丢弃都记 warning，并返回对应
`RemoveMessage(id=...)` 让检查点同步瘦掉。检查点每步都会写，所以进程死在
Agent 循环中时，下一次请求必须先修——否则下一轮会把悬空 tool_call 喂给上游，
协议违规的报错会出现在离事故很远的地方。

**瘦身**：`finalize_log` 返回：

```python
{"messages": [RemoveMessage(id=m.id) for m in messages[:-HISTORY_READ_LIMIT]]}
```

只删最早的消息，保留最近 `HISTORY_READ_LIMIT` 条；消息没有 id（理论上
`add_messages` 都会补）时跳过并 warning。检查点不无限长，Agent 单次输入再按
`CONTEXT_TOKEN_BUDGET` 裁剪。**两层都要有**：只裁剪输入不瘦身，SQLite 文件会
随会话无限增长；只瘦身不裁剪，一个超长会话仍可能一次塞爆模型窗口。

### 5.4 Agent 的上下文裁剪

Agent 节点的输入不是整段 `state["messages"]`：

```python
system_text = build_agent_system_prompt(evidence)   # 主 Prompt + 证据
available = max(
    256,
    settings.context_token_budget
    - count_tokens_approximately([SystemMessage(system_text)]),
)
trimmed = trim_messages(
    state["messages"],
    max_tokens=available,
    token_counter="approximate",
    strategy="last",
    start_on="human",
    allow_partial=False,
)
work = [SystemMessage(system_text), *trimmed]
```

- 证据/System Prompt 的 token 从预算里扣掉，不能只裁历史。
- `start_on="human"` 保证裁剪后的列表不以 assistant/tool 开头，避免协议违规。
- 当前轮 user 天然在尾部；`trim_messages(strategy="last")` 不会先删它。
- 裁剪不写回状态——检查点保留完整历史，只是每次调模型的输入受预算约束。

## 6. 节点契约

所有节点是 `async def node(state: ChatState) -> dict`，只返回增量；日志统一
`logger.info("ch05.node node=<name> turn=%s ...", state["turn_id"], ...)`。

### 6.1 `resolve_coreference`

- 先跑 `sanitize_messages(messages[:-1])`，把上次中断留下的悬空 tool_call /
  半轮以 `RemoveMessage` 清掉（§5.3）；最后一条本轮 user 不动。
- 返回 `{"resolved_query": state["user_message"], "messages": [RemoveMessage...]}`。
- 不调模型、不读库；日志记录 `user_message` 长度与被清理的条数。
- 正式版（后续章节）会用最近几轮把「那它呢」补全；本章明确不做。

### 6.2 `classify_intent`

- 一次 `with_structured_output(IntentClassification, method="function_calling")`
  调用，prompt 在 `app/prompts/intent.py`。
- `IntentClassification`：

```python
class IntentClassification(BaseModel):
    intent: Intent = Field(description="只能从七个枚举值中选一个")
    confidence: float = Field(ge=0.0, le=1.0, description="0 到 1 的把握程度")
    reason: str = Field(description="一句话说明判断依据")
```

- 只用**当前用户原话**，不塞历史（指代消解本章透传，分类器不假装能处理）。
- `asyncio.wait_for(..., timeout=settings.intent_timeout_seconds)`。
- 任何异常（超时、上游报错、解析失败）→ `intent = 售后`、`confidence=0.0`、
  `reason="分类失败，fail-open 到业务数据类"`，warning。**不重试**：分类失败
  不该把用户卡在入口，Agent 能接手并追问。
- 日志包含 `intent / confidence / reason`。

### 6.3 `route_by_intent`

- 纯代码：`exit_route = EXIT_BY_INTENT[intent]`；未知意图按 `售后`（业务数据类）。
- 返回 `{"exit_route": ..., "gate_status": "skipped"}`；非知识类在日志里
  明确显示闸门被跳过，避免和「知识类但没跑到」混在一起。条件边按
  `state["exit_route"]` 路由：
  - `knowledge → retrieve_knowledge`
  - `business → agent`
  - `complaint → complaint_reply`
  - `chitchat → chitchat_reply`
- 映射表是常量，单测直接断言七类全覆盖、四出口集合正确。

### 6.4 `retrieve_knowledge`

- 只对 `knowledge` 出口执行；`question = state["resolved_query"]`。
- 复用 ch04：`build_query_plan(question)` → `retrieve(question,
  strategy=Strategy.HYBRID_RERANK, top_k=settings.rag_rerank_top_n, plan=plan)`。
- 整体 `asyncio.wait_for(..., timeout=settings.rag_tool_timeout_seconds)`。
- 返回 `{"candidates": [asdict(hit) for hit in hits], "retrieval_error": None}`。
- 异常处理：
  - `RagConfigError` / `RagInconsistentError` / 超时 / 其他异常 →
    `{"candidates": [], "retrieval_error": "..."}`，`logger.exception`。
  - **不把故障伪装成「没查到」**：闸门节点看到 `retrieval_error` 直接
    `gate_status="error"`，走单独的故障话术，不写低置信度池。
- 空结果不是异常：`candidates=[]`，交给闸门判 `not_found` 并写池。

### 6.5 `confidence_gate`

- 只对 `knowledge` 出口执行。
- 若 `retrieval_error` 非空 → `gate_status="error"`，直接返回。
- 从 `candidates` 还原 `RetrievedChunk`，调用 `assess_evidence(question, hits)`。
- 三档结果：
  - `ok` → `build_citations(decision.hits)` + `render_evidence(citations)`，
    把 Citation 转成 SSE 用的 dict（n/chunk_id/category/section_path/question/answer），
    并立刻通过 writer 推一次 `citations` 事件——证据在进 Agent 之前就已经
    确定，不能等到 Agent 收尾才给前端；
  - `not_found` → `gate_status="not_found"`，`record_low_confidence(
    raw_question=question, source="retrieval_low_conf", reason=..., 
    conversation_id=state["conversation_id"])`；
  - `refused` → `gate_status="refused"`，source 用 `decision.source`
    （`retrieval_low_conf` 或 `self_check`），同样写池。
- 写池是尽力而为：`record_low_confidence` 自带 2s 超时与失败 warning，
  不改变闸门结果。
- 条件边：`ok → agent`；`not_found/refused → fallback_reply`；
  `error → fallback_reply`。
- 日志：`gate_status / gate_reason / candidates 数 / top1 rerank 分`。

### 6.6 `complaint_reply`

- 不调模型、不检索、不写库。
- 返回：
  ```python
  {
      "reply": COMPLAINT_REPLY,
      "messages": [AIMessage(COMPLAINT_REPLY)],   # 检查点里也要有这一轮的回答
      "actions": [
          {"id": "transfer_human", "label": "转人工"},
          {"id": "create_ticket", "label": "建工单", "ticket_type": "投诉"},
      ],
  }
  ```
- `COMPLAINT_REPLY`（`app/prompts/workflow.py`）：
  > 非常理解您的心情，给您带来不好的体验我很抱歉。您可以选择转接人工客服，
  > 或者让我帮您建一张工单，由售后同事跟进。您点下面的按钮就行。
- 前端拿到两个独立按钮；**后端不自动转人工、不自动建单**。

### 6.7 `chitchat_reply`

- 不调模型、不检索、不写库。
- 返回固定 `CHITCHAT_REPLY`：
  > 您好呀，我是客服小猫～我主要负责订单、物流、退换货和售后咨询，
  > 您遇到什么问题可以告诉我。
- 返回 `{"reply": CHITCHAT_REPLY, "messages": [AIMessage(CHITCHAT_REPLY)]}`；
- 单测用「一被调用就抛异常」的假模型断言这条路径零模型调用。

### 6.8 `fallback_reply`

- `gate_status in {"not_found", "refused"}` → `REFUSAL_REPLY`（ch04 的固定
  拒答文案，逐字复用）。
- `gate_status == "error"` → `RETRIEVAL_ERROR_REPLY`：
  > 抱歉，知识库暂时不可用，我没法确认这个问题的准确答案。请稍后再试，
  > 或联系人工客服。
- 返回 `{"reply": <选中的文案>, "messages": [AIMessage(<选中的文案>)]}`：
  固定出口也必须把回答追加进检查点，否则下一轮的 `sanitize_messages` 会把
  这一轮当成「只有 user、没有回答的半轮」丢掉。
- 两者都不给 `actions`；页面文案里已经建议人工，但按钮只由投诉/Agent 决定。

### 6.9 `finalize_log`

- 记录结构化日志（示例，字段固定）：
  ```
  ch05.turn turn=<uuid> session=<id> conversation=<id> intent=商品咨询
  exit=knowledge gate=ok steps=2 tool_calls=2 tokens~1830 reply_chars=126
  ```
- 瘦身检查点（§5.3）。
- 返回 `{"reply": state.get("reply")}`（已有则保持）。
- 日志失败只 warning，不影响回答。

## 7. 主力 Agent

### 7.1 Prompt 组装

- 复用 `app/prompts/customer_service.py` 的 `SYSTEM_PROMPT`（品牌/类目注入），
  追加 `app/prompts/workflow.py` 的 `AGENT_ADDENDUM`：

  ```text
  # 本章工作方式
  - 你能查订单、物流、商品和常见问题。需要查就调工具；一次没查全可以接着查，
    最多 {max_steps} 步，不要无限循环。
  - 知识类问题已经附上检索证据时，优先依据证据回答，用 [n] 标注；证据不够就
    直说，不要自己补。
  - 需要用户补充信息时，一次只问一个最关键的问题，然后停下等用户回答，
    不要在同一条回复里继续调工具。
  - 当你判断需要人工介入或需要建工单时，调用 suggest_actions 工具，让用户在
    页面上自己选择；不要代替用户执行，也不要在正文里输出任何内部标记。
  ```

- 证据块作为**独立 SystemMessage** 拼在主 Prompt 之后，内容来自
  `render_evidence(citations)`；没有证据时只有主 Prompt。
- 多个 SystemMessage 合并成一个字符串再发，避免不同上游对多 system 消息的
  兼容差异。

### 7.2 ReAct 循环

`app/agent/react.py`（节点内，不依赖 LangGraph 的 Agent 预构建）：

```text
work = [SystemMessage(system_text), *trimmed_messages]
produced: list[BaseMessage] = []
artifacts = TurnArtifacts()
suggested_actions: list[dict] = []
steps = tool_calls = 0

for step in range(1, AGENT_MAX_STEPS + 1):
    steps = step
    accumulated = None
    preamble_parts = []
    async for chunk in model.bind_tools(AGENT_TOOLS, max_tokens=AGENT_MAX_OUTPUT_TOKENS).astream(work):
        accumulated = chunk if accumulated is None else accumulated + chunk
        if chunk.text:
            preamble_parts.append(chunk.text)
            writer({"type": "token", "text": chunk.text})

    ai = accumulated or AIMessage("")
    if ai.invalid_tool_calls and not ai.tool_calls:
        # 参数解析失败：取第一个非法调用，补 id；推 tool_start/tool_end
        # （ok=False）；回灌「参数无法解析，这次没查成」；按故障落轨迹；
        # 继续下一轮，让模型改参数或如实告诉用户。与 ch02 同口径。
        bad = ai.invalid_tool_calls[0]
        call = ensure_tool_call_id({
            "name": bad.get("name") or "未知工具",
            "args": {},
            "id": bad.get("id"),
            "type": "tool_call",
        })
        outcome = ToolOutcome(
            tool_call_id=call["id"], name=call["name"], ok=False,
            content="工具参数无法解析，这次没有查成。请如实告诉用户暂时查不到。",
            elapsed_ms=0,
        )
        writer({"type": "tool_start", "name": call["name"], "args": {}})
        writer({"type": "tool_end", "name": call["name"], "ok": False,
                "not_found": False, "refused": False, "elapsed_ms": 0})
        produced.append(AIMessage("", tool_calls=[call]))
        produced.append(ToolMessage(outcome.content, tool_call_id=call["id"]))
        work.extend(produced[-2:])
        writer({"type": "tool_trace", "rows": build_failure_trace_rows(call, outcome)})
        continue
    if not ai.tool_calls:
        final_text = "".join(preamble_parts) or fallback_reply_by_last_tool(...)
        produced.append(AIMessage(final_text))
        return {"messages": produced, "reply": final_text, ...}

    calls = ai.tool_calls[:AGENT_MAX_TOOL_CALLS_PER_STEP]
    if len(ai.tool_calls) > len(calls):
        logger.warning(...)   # 多给的丢弃，不执行
    calls = [ensure_tool_call_id(c) for c in calls]
    preamble = "".join(preamble_parts)
    ai_message = AIMessage(preamble, tool_calls=calls)
    work.append(ai_message)
    produced.append(ai_message)

    outcomes = []
    for call in calls:
        tool_calls += 1
        if call["name"] == "suggest_actions":
            # 元工具：执行校验、记录建议、推 actions 事件；不推 tool 徽章、
            # 不落工具轨迹、不进入 tool_trace
            outcome = await execute_tool(call, conversation_id, artifacts)
            suggested_actions = merge_actions(suggested_actions, call["args"])
            writer({"type": "actions", "items": suggested_actions})
        else:
            writer({"type": "tool_start", "name": call["name"], "args": call["args"]})
            outcome = await execute_tool(call, conversation_id, artifacts)
            writer({"type": "tool_end", ...})
        tool_message = ToolMessage(outcome.content, tool_call_id=call["id"])
        work.append(tool_message)
        produced.append(tool_message)
        outcomes.append(outcome)

    # 本轮工具轨迹：可用的调用才落库；not_found/refused 剔除；
    # 一个可用的都没有就整对不落（沿用用户 2026-10-19 的规矩）
    trace_rows = build_trace_rows(ai_message, outcomes)
    if trace_rows:
        writer({"type": "tool_trace", "rows": trace_rows})

    if artifacts.citations:
        writer({"type": "citations", "items": citations_payload(artifacts.citations)})
        artifacts.citations = []   # 推完即清，避免后续工具失败时把旧引用再推一遍

    if count_tokens_approximately(work) > AGENT_TOKEN_BUDGET:
        final_text = AGENT_BUDGET_REPLY
        produced.append(AIMessage(final_text))
        writer({"type": "token", "text": final_text})
        return {...}

# 循环耗尽
final_text = AGENT_BUDGET_REPLY
produced.append(AIMessage(final_text))
writer({"type": "token", "text": final_text})
return {"messages": produced, "reply": final_text, ...}
```

实现细节：

- **累加 chunk**：沿用 ch02 的实测结论——`name` / `id` 只在第一个 chunk 出现，
  后续 chunk 是参数字符串碎片；必须整段累加后再取 `tool_calls`。
- **多工具**：一次回复里最多执行 `AGENT_MAX_TOOL_CALLS_PER_STEP` 个；多给的
  截断并 warning（不是静默丢，日志里有名字）。截断后的 `AIMessage.tool_calls`
  也只保留已执行的，保证协议闭合。
- **非法工具调用**：`invalid_tool_calls` 且没有有效调用时，按故障回灌
  「参数无法解析，这次没查成」；推 `tool_start/tool_end`（`ok=False`），
  照 ch02 的规矩**故障照写**。与有效调用同时出现时，执行有效调用，非法项
  丢弃并 warning。
- **未知工具名**：`execute_tool` 返回 `ok=False` 的人话，不抛 500。
- **上下文变量**：每次工具执行前 `set_current_conversation(conversation_id)`、
  `current_turn_artifacts.set(artifacts)`，`finally` reset；复用工具层契约。
- **收敛条件**：没有 `tool_calls` 即收敛；`max_steps` / token 预算 / 模型异常
  是另外三条出口。
- **空回答**：模型一个字没吐时，按上一次工具成败选 ch02 的两句兜底话术：
  成功 → 「抱歉，我没能把这条信息整理清楚，您可以换个说法再问我一次。」；
  失败 → 「抱歉，这项信息这次没有查到，建议稍后再试或联系人工客服。」。
  这两句在 `app/prompts/workflow.py` 里定义，逐字复用 ch02 文案。
- **`suggest_actions` 元工具**：见 §7.4。它不落工具轨迹、不推徽章；
  `build_trace_rows` 必须显式跳过它，否则会把一个纯 UI 动作写进业务工具轨迹。

### 7.3 停止条件与 Token 控制

| 控制 | 配置 | 行为 |
|---|---|---|
| 最大步数 | `AGENT_MAX_STEPS=5` | 到顶后回 `AGENT_BUDGET_REPLY` + `transfer_human` 建议 |
| Token 预算 | `AGENT_TOKEN_BUDGET=12000` | 每步后估算 `work`，超了同上 |
| 输出上限 | `AGENT_MAX_OUTPUT_TOKENS=1024` | 每次模型调用 `max_tokens` |
| 单步工具数 | `AGENT_MAX_TOOL_CALLS_PER_STEP=4` | 多给的截断并 warning |
| 输入裁剪 | `CONTEXT_TOKEN_BUDGET=4000` | `trim_messages` 从尾部裁，规则同 §5.4 |

`AGENT_BUDGET_REPLY`：

> 这个问题需要查的信息比较多，我先帮您查到这里。如果还需要继续处理，
> 建议转人工客服跟进。

超步数/超预算时 `actions = [{"id": "transfer_human", "label": "转人工"}]`，
由后端确定性给出（不是模型判断）；前端仍只展示、不自动执行。

### 7.4 `suggest_actions` 元工具

`app/agent/tools.py`：

```python
ActionId = Literal["transfer_human", "create_ticket"]

@tool
async def suggest_actions(
    actions: list[ActionId],
    reason: str,
    ticket_type: Literal["售后", "投诉", "咨询"] = "售后",
) -> str:
    """把「转人工 / 建工单」的建议交给前端，由用户自己点。

    这不是查询工具：不查任何数据、不写库、不代表已执行。
    只在判断需要人工介入或建工单时调用；调用后继续用正常文字回答。
    """
    return "已记录建议，前端会显示对应按钮；不要在正文里再输出内部标记。"
```

- 组成：`AGENT_TOOLS = [*ALL_TOOLS, suggest_actions]`；
  `AGENT_TOOLS_BY_NAME = {**TOOLS_BY_NAME, "suggest_actions": suggest_actions}`。
  `ALL_TOOLS` 保持五个不变；`suggest_actions` 只对 Agent 可见，不进工具注册表
  的历史语义。Agent 的工具执行器必须查 `AGENT_TOOLS_BY_NAME`，查
  `TOOLS_BY_NAME` 会把元工具误判成未知工具。
- 执行器拦截：不推 `tool_start/tool_end`、不落工具轨迹、不写 MySQL；只把
  `actions` 合并去重后推 `actions` SSE 事件。
- `actions` 事件的 item 至少含 `{"id": "transfer_human", "label": "转人工"}`；
  含建工单时带 `ticket_type`，供前端调建单端点。
- 参数非法（pydantic 校验失败）→ `run_tool` 返回 `ok=False`，模型看到失败，
  不推 actions；warning。
- 元工具的调用本身会留在图状态 `messages` 里（模型下一轮看得到）；
  MySQL 不落它。这是刻意的不对称：MySQL 审计业务数据，元工具只影响 UI。

## 8. SSE、路由与前端

### 8.1 事件契约

沿用 ch01–ch04 的事件名，新增 `stage` 与 `actions`：

| 事件 | data | 说明 |
|---|---|---|
| `stage` | `{"node": "...", "intent"?: "...", "exit"?: "...", "gate"?: "...", "step"?: n}` | 节点入口推一次；页面忽略，评估脚本/排查用 |
| `token` | `{"text": "..."}` | 逐 token |
| `tool_start` | `{"name": "...", "args": {...}}` | 每个业务工具调用一次 |
| `tool_end` | `{"name", "ok", "not_found", "refused", "elapsed_ms"}` | 与 ch02 同形 |
| `citations` | `{"items": [{"n","chunk_id","category","section_path","question","answer"}]}` | 证据可用后推 |
| `actions` | `{"items": [{"id","label","ticket_type"?}]}` | 投诉节点或元工具产生 |
| `done` | `{"session_id": "..."}` | 正常结束 |
| `error` | `{"message": "..."}` | 流开始后的故障 |

**不推给前端**的内部事件：`tool_trace`（工具轨迹落库）。

事件顺序：

- 知识类：`stage(resolve_coreference) → stage(classify_intent) →
  stage(route_by_intent) → stage(retrieve_knowledge) → stage(confidence_gate)
  → citations → stage(agent) → [tool_start → tool_end → citations]* → token*
  → stage(finalize_log) → done`。
- 投诉：`stage(...) → stage(complaint_reply) → token(固定话术) → actions →
  stage(finalize_log) → done`。
- 闲聊：`stage(...) → stage(chitchat_reply) → token(固定话术) →
  stage(finalize_log) → done`。
- 弱证据：`... → stage(confidence_gate) → stage(fallback_reply) →
  token(拒答) → done`。

### 8.2 路由

`app/routers/chat.py` 保留三段结构，但不写业务：

- `_turn_dep`：会话解析、历史读取、`build_context` 预算检查、写 user 消息、
  `graph.aget_state` 决定种子（§5.3）。DB 失败 503、超预算 400，仍在这里，
  **必须在响应开始之前**。
- `stream_turn(graph, turn, queue, req)`（`app/agent/streaming.py`）：
  - `config = {"configurable": {"thread_id": str(turn.conversation_id)}}`；
  - `async for chunk in graph.astream(input, config, stream_mode=["custom","updates"], version="v2")`；
  - `custom`：token/tool_start/tool_end/citations/actions/stage 转 SSE；
    `tool_trace` → `queue.enqueue(rows)` 并清空当前可见缓冲（前言行已落库，
    与 ch02 同一手法）；
  - `updates`：固定话术节点（complaint/chitchat/fallback）的 `reply` 作为
    一个 token 事件推给前端；`update` 里有 `actions` 时同时推 `actions`
    事件（投诉节点的两个按钮走这条路，不依赖 writer）；agent 节点不重复推
    （它的 token/actions 已在 custom 里）；
  - 每个节点入口调用统一助手 `emit_stage(writer, node, **fields)`，底层
    `get_stream_writer()`；在非图运行环境（节点单测直调）拿不到 writer 时
    no-op，不抛异常；
  - `finally`：把当前可见缓冲里剩下的最终 assistant 文本 `enqueue`；空文本不投。
- 生成器风格仍是 **async generator + `response_class=EventSourceResponse`**，
  不能写成 `return EventSourceResponse(gen())`（ch01 坑 1）。
- 断连：`CancelledError` 继续向上抛；`finally` 只做同步 `enqueue`。

**旧代码退场**：`_stream_reply`、`_wire_tool_call`、`_execute_tool`、
`_fallback_reply` 从 `chat.py` 移走/删除。`_execute_tool` 与 `_wire_tool_call`
的等价实现迁到 `app/agent/tool_exec.py`，路由不再认识工具。

### 8.3 `POST /api/actions/ticket`

请求：

```json
{
  "session_id": "...",
  "user_id": "...",
  "description": "用户投诉：收到商品破损",
  "ticket_type": "投诉"
}
```

- `session_id → conversation_id` 走 `SessionStore`；映射不存在时**新建一条
  conversation**（`user_id` 必填），并 `store.set`，保证页面停留很久后按钮仍可用。
- 设置 `current_conversation_id`，用 ch02 的 `create_ticket` 工具（经
  `run_tool`）写 `tickets` 表并把会话置「已转人工」。
- `ticket_type` 只允许 `售后 / 投诉 / 咨询`，默认 `售后`；非法值 400。
- 成功返回 `{"message": "<工具返回的工单号句>"}`；工具失败返 502，
  detail 用工具回灌的人话。
- **不写 `messages` 表**：这是用户点击产生的动作，不是一轮对话；写进去会让
  下一轮模型把它当成自己说过的话，也会和检查点状态分叉。工单事实在 `tickets`
  表，会话状态在 `conversations.status`。
- 转人工**没有后端端点**：按需求纯前端模拟。

### 8.4 前端

`static/index.html` 单文件，Vibe Coding，不套 TDD。新增：

- `actions` 事件：存进 `turn.actions`，渲染在机器人气泡**下方**一行
  `.row.actions`（不在气泡内部，避免 `done` 的 `renderAnswer` 重绘擦掉）。
- 每个按钮独立：
  - `transfer_human`：点击后只禁用自己，追加一条系统样式「已转接人工客服」；
    再追加一条客服小猫气泡「您好，我是客服小猫，请问有什么可以帮您的」。
    不发网络请求。
  - `create_ticket`：点击后只禁用自己（loading），
    `POST /api/actions/ticket`，body 带 `session_id / user_id /
    description=turn.question / ticket_type`；成功追加一条系统/客服气泡显示
    返回的工单消息，保持禁用；失败显示错误、恢复可点。
- 两个按钮**互不绑定**：点一个不影响另一个；都不点、继续发消息不触发任何动作，
  旧按钮留在页面上，用户想点再点。
- `stage` 事件：忽略；不改变页面。
- 引用、来源面板、👍/👎 反馈、工具徽章逻辑保持不变；`suggest_actions` 不产生
  工具徽章。

## 9. 配置、依赖与装配

### 9.1 新增配置（`app/config.py` + `.env.example`）

| 字段 | 默认 | 说明 |
|---|---|---|
| `checkpoint_db_path` | `data/checkpoints.sqlite` | LangGraph 检查点文件；父目录启动时创建 |
| `agent_max_steps` | `5` | ReAct 最大步数 |
| `agent_token_budget` | `12000` | Agent 循环内累计 token 预算（近似值） |
| `agent_max_output_tokens` | `1024` | 每次模型调用的 `max_tokens` |
| `agent_max_tool_calls_per_step` | `4` | 单步最多执行的工具调用数 |
| `intent_timeout_seconds` | `5` | 意图识别超时 |

`.env.example` 同步以上字段并写明理由；`.gitignore` 加 `data/`。
**不要把 `data/checkpoints.sqlite` 提交进 git**。

### 9.2 依赖（`pyproject.toml`）

- 显式加 `langgraph`（虽然 `langchain` 已传递依赖，但我们直接 import，必须声明）；
- 加 `langgraph-checkpoint-sqlite`；
- `aiosqlite` 从 `[dependency-groups].dev` 移到主依赖（检查点生产路径需要）。
- 安装后立即跑 `uv run python -c "from langgraph.checkpoint.sqlite.aio import
  AsyncSqliteSaver"` 与一个最小 `from_conn_string` 烟测；版本不兼容就停下来问，
  不自行换库。

### 9.3 装配

`app/agent/graph.py`：

```python
@dataclass
class AgentDeps:
    model: BaseChatModel
    classify_intent: Callable[[str], Awaitable[IntentClassification]]
    retrieve: Callable[[str], Awaitable[list[RetrievedChunk]]]
    assess: Callable[[str, Sequence[RetrievedChunk]], Awaitable[EvidenceDecision]]
    record_low_confidence: Callable[..., Awaitable[bool]]

def build_graph(deps: AgentDeps, checkpointer) -> CompiledStateGraph:
    builder = StateGraph(ChatState)
    builder.add_node("resolve_coreference", resolve_coreference)
    # ...八个节点 + 条件边，见 §4
    builder.add_edge(START, "resolve_coreference")
    builder.add_edge("finalize_log", END)
    return builder.compile(checkpointer=checkpointer)
```

- 生产 deps 用 `get_chat_model()`、`build_query_plan + retrieve`、
  `assess_evidence`、`record_low_confidence`。
- 单测注入假函数，图本身用 `InMemorySaver` 编译；同一张图跑真逻辑，只换外部依赖。
- `app/main.py` 在 lifespan 构建 runtime；`get_agent_graph(request)` 返回
  `request.app.state.agent_graph`，测试用 `dependency_overrides` 覆盖。
- `conftest.py` 的 autouse fixture 需要 patch 掉 lifespan 里的检查点/RAG 预热，
  避免 `TestClient` 用例落 `data/` 文件或连 Ollama。

## 10. 错误处理与边界

| 场景 | 行为 |
|---|---|
| 意图识别失败/超时 | fail-open 到 `售后`（业务数据类），warning；不重试 |
| 知识检索基础设施故障 | `gate_status="error"` → `RETRIEVAL_ERROR_REPLY`；`logger.exception`；不写低置信度池 |
| 知识检索无命中/证据不足 | `not_found/refused` → `REFUSAL_REPLY`；写 `low_confidence_questions`（尽力而为） |
| 工具参数校验失败 | `ok=False` 回灌，让模型改参数；不重试 |
| 工具超时/异常 | `ok=False` 回灌「没查到，别猜」；按 `tool_max_retries` 重试 |
| `query_faq` | 15s 超时、`max_retries=0`（ch04 契约不变） |
| Agent 模型异常 | 向上抛 → `error` SSE；`finally` 落已生成部分 |
| Agent 超步数/超预算 | 固定兜底 + `transfer_human` 选项；不抛错 |
| 空回答 | 按上一次工具成败选兜底话术，不推空 token |
| 客户端断连 | `CancelledError` 透传；`finally` 同步 `enqueue`；检查点保留已完成的步骤 |
| 检查点读取失败（依赖阶段） | 503，不写 user 消息；不静默退回「没有历史」 |
| 检查点写入失败（流开始后） | 向上抛 → `error` SSE；启动时不静默退回内存 |
| 建工单端点重复点击 | 会建多张单；本章接受（前端点击后禁用，但不做服务端幂等） |
| 会话映射过期后点建单 | 新建 conversation 并记映射；不要求先发消息 |

## 11. 测试与验收

### 11.1 单测（不打真上游、不打真库）

新增/改写：

- `tests/test_agent_state.py`：七类意图全覆盖、四出口映射、未知意图兜底。
- `tests/test_agent_intent.py`：结构化输出接线、超时/异常 fail-open。
- `tests/test_agent_nodes.py`：知识类强制检索、闸门三档、故障话术分流、
  投诉/闲聊不调模型（假模型抛异常）。
- `tests/test_agent_react.py`：单步收敛、多步工具、单步多工具、截断、
  非法工具调用、未知工具、空回答、超步数、超预算、`suggest_actions` 拦截。
- `tests/test_agent_checkpoint.py`：同一 thread 两轮消息累积；新图实例
  （同一 SQLite tmp_path）能读到旧状态；尾部半轮修复；`RemoveMessage` 瘦身。
- `tests/test_agent_streaming.py`：SSE 事件序列、`tool_trace` 落库顺序、
  固定话术只推一次、断连 `finally` 落最终文本。
- `tests/test_actions_router.py`：`/api/actions/ticket` 成功写 `tickets`、
  非法 `ticket_type` 400、工具失败 502、映射缺失时新建 conversation。
- `tests/test_chat_router.py` / `tests/test_chat_tools.py`：**重写**为
  ch05 图入口的集成测试；ch02 单轮编排的旧断言退场（用户已确认）。
- 其余 ch01–ch04 单测保持通过；`tests/conftest.py` 增加图与检查点的假接线。

### 11.2 真实评估

新增 `eval/run_ch05_eval.py`（真上游 + 真库 + 真 HTTP，`-m` 运行，会花钱）：

| # | 用例 | 断言 |
|---|---|---|
| 1 | 「退货政策是什么」 | `stage` 含 `retrieve_knowledge`；回答命中政策原文；日志/事件二者至少一个可证 |
| 2 | 「订单 1001 的物流到哪了」 | `tool_start` 含 `query_logistics` 或 `query_order`；回答含工具数据 |
| 3 | 「我要投诉」 | `actions` 含两个独立项；该轮未建工单；调 `/api/actions/ticket` 后 `tickets` 新增一行 |
| 4 | 「今天天气怎么样」 | 回答逐字等于 `CHITCHAT_REPLY`；无 `tool_start` |
| 5 | 「我订单 1001 的物流到哪了？先帮我确认订单信息，再查物流」 | 连续两个 `tool_start`、不同工具；`stage.finalize_log.agent_steps >= 2` |

更新旧评估：

- `eval/run_tool_eval.py`：不再要求「恰好 4 条落库」；改为工具轨迹成对、
  至少 user + assistant 两条，且每个 `tool` 行都有对应的 `tool_call_id`。
  ch04 的 `not_found/refused` 不落工具轨迹仍保留。
- `eval/run_rag_eval.py --case e2e`：知识类现在走强制预检索，可能不出现
  `query_faq` 工具徽章；改为断言 `stage=retrieve_knowledge` + 回答命中 99/10，
  或出现 `query_faq` 徽章也接受。
- `eval/run_rag_bench.py`、`eval/run_chat_eval.py`、`eval/run_prompt_probe.py`
  不改；若 prompt 变更导致 probe 失败，按语义更新 probe 的期望词，不弱化断言。

### 11.3 前端验证

沿用 `dev-notes/ch01.md` 阶段 11/12 的手法：

- Node 最小 DOM 桩驱动页面真实脚本：断言 `actions` 渲染两个按钮、点转人工不
  发请求且显示两段文案、点建工单发一次 POST、两个按钮互不禁用、都不点继续
  发消息无副作用。
- Chrome 无头截图：确认按钮样式、转接文案与小猫问候的视觉位置。

### 11.4 验收标准映射

| 验收 | 覆盖 |
|---|---|
| 1 政策类强制检索 | `test_agent_nodes` + `eval.run_ch05_eval` 用例 1 + `stage`/日志 |
| 2 订单物流 Agent 调工具 | `test_agent_react` + `eval.run_ch05_eval` 用例 2 |
| 3 投诉双按钮、分开执行 | `test_agent_nodes`（投诉不调模型/不建单）+ `test_actions_router` + 前端 DOM 桩 + `eval.run_ch05_eval` 用例 3 |
| 4 闲聊固定话术 | `test_agent_nodes`（模型零调用）+ `eval.run_ch05_eval` 用例 4 |
| 5 复杂问题多步 | `test_agent_react`（多步）+ `eval.run_ch05_eval` 用例 5 |

## 12. 祛魅热身：`scripts/bare_agent_loop.py`

- **独立可运行脚本，不 import LangGraph**，用最裸的 `while` 表达：

```text
messages = [system, user]
for step in range(max_steps):
    ai = model.bind_tools(ALL_TOOLS).ainvoke(messages)
    messages.append(ai)
    if not ai.tool_calls:
        print(ai.content); return
    for call in ai.tool_calls:
        outcome = await run_tool(ALL_TOOLS_BY_NAME[call["name"]], call)
        messages.append(ToolMessage(outcome.content, tool_call_id=call["id"]))
print("达到最大步数")
```

- 两种运行模式：
  - `uv run python -m scripts.bare_agent_loop --fake`：用 `FakeToolModel` 的
    等价假模型，零成本打印「第 1 步调 query_order → 第 2 步调 query_logistics
    → 收敛」；用于演示与 CI。
  - `uv run python -m scripts.bare_agent_loop --message "订单 1001 的物流到哪了"`：
    打真上游，打印每步的工具调用与最终答案。
- 脚本只复用 `app/tools` 与 `app/llm`，**不复用 `app/agent` 的图**；它是
  「重构前」的参照物，允许与生产 Agent 有少量重复。重复的部分是刻意的：
  让人看到 LangGraph 只是把这个循环放进了图节点，没有魔法。
- 不进入生产路径；不加路由、不写库。
- 单测 `tests/test_bare_agent_loop.py` 用假模型驱动，断言循环步数、工具执行
  顺序、收敛条件、最大步数停止。

## 13. 已定设计决策（改之前先读理由）

| 决策 | 理由 |
|---|---|
| **用 LangGraph 做骨架，但 Agent 循环手写** | 用户明确要 Workflow 确定性编排 + 核心 Agent 节点；不用 `create_react_agent` 是为了让循环可见、可测、可加停止条件 |
| **一张图 + 单个 Agent 节点，不做子图** | 步数预算是自己的；子图会让流式过滤与错误收尾复杂化，收益只是图可视化更细 |
| **分流表是常量，不让模型决定出口** | 用户要求「分流规则写死在代码里」；模型只负责七类意图，出口是确定性映射 |
| **意图识别失败 fail-open 到售后** | 分类失败不该卡住用户；售后属于业务数据类，Agent 能接手并追问 |
| **知识类强制预检索，不让 Agent 先决定查不查** | 用户明确要求；证据闸门在进 Agent 之前，避免 Agent 先流式答完才发现证据不足 |
| **置信度闸复用 ch04 `assess_evidence`** | 重排分已被 ch04 实测证明不可分；复用同一口径，避免第二套阈值 |
| **检索故障与证据不足分开** | 「库挂了」和「库里没有」对用户和运维是两件事；故障不写低置信度池 |
| **投诉/闲聊不进 Agent、不花模型调用** | 用户明确要求；固定话术可复现、零延迟、零成本 |
| **转人工纯前端、建工单才走后端** | 用户明确要求两者分开；转人工本章没有真实系统可接 |
| **`suggest_actions` 用元工具而不是正文标记** | 标记会被流式吐给用户；元工具让 Agent 的判断变成确定性事件，不污染正文 |
| **元工具不落 MySQL、不推工具徽章** | 它不是业务查询；MySQL 审计业务数据，UI 通道只影响页面 |
| **`AsyncSqliteSaver` 做检查点** | 用户明确选择；官方 sqlite 包、零外部服务；生产级 Postgres 留给有 Postgres 的章节 |
| **thread_id = conversation_id** | 会话身份稳定；session_id 重启即换，不能当持久化键 |
| **MySQL 仍是消息审计源，检查点是图状态源** | 沿用 ch02 的落库与评估口径；两者用途不同，允许检查点领先于异步写队列 |
| **首轮种子只在检查点为空时灌历史** | 否则每轮都会把 MySQL 历史再追加一遍，消息翻倍 |
| **尾部半轮在入口修复** | 进程死在 Agent 循环中会留下悬空 tool_call；不修复下一轮上游协议违规 |
| **检查点瘦身 + 输入裁剪两层** | 一层管存储不无限增长，一层管单次请求不超模型窗口 |
| **`finalize_log` 只写 Python 日志** | 用户要求「日志记录」节点；正式可观测（Langfuse/指标）留给后续章节 |

## 14. 风险与后续

1. **`AsyncSqliteSaver` 的并发行为未实测**。官方定位是实验/本地工作流；
   单连接在并发 `astream` 下可能需要锁或每 thread 连接。实现第一步先写
   并发烟测（两个 thread 同时跑），跑不通就停下来问，不自行换库。
2. **`get_stream_writer` 在 async 节点里的行为**需要首个任务验证。若 custom
   事件在 `stream_mode=["custom","updates"]` 下不可用，退路是
   `stream_mode="messages"` + `metadata["langgraph_node"]` 过滤；这属于实现
   细节，不改整体架构。
3. **检查点状态与 MySQL 消息可能短暂分叉**：写队列异步落库，检查点同步写。
   本章接受；以检查点为图状态源，MySQL 为审计源。若将来需要强一致，再引入
   统一写入层。
4. **`suggest_actions` 让 Agent 工具清单变成 6 个**：可能增加模型误调概率。
   通过工具描述与 Prompt 约束；评估里观察；不行再改成回答后判定。
5. **元工具调用留在检查点、不落 MySQL**：重放/审计时两边会少一条。这是
   刻意的；若后续审计要求全量，再补一条 `tool_calls` 审计通道。
6. **状态瘦身只按条数**：超长单条消息仍可能超过预算；Agent 的 `trim_messages`
   会处理输入，但检查点仍存原文。后续可加按字符/token 的瘦身。
7. **指代消解透传、意图识别简单版**：多轮指代（「那它呢」）本章会分类不稳；
   这是用户明确划出的范围，正式版在后续章节。
8. **重复建单**：前端点击后禁用，但刷新/重新点会建多张；服务端幂等留给
   工单系统正式化时做。
9. **Agent 多次调用 `query_faq` 时引用以最后一次为准**：前端 `[n]` 只映射
   最近一次 `citations` 事件；本章不合并多轮引用。知识类已预检索，Prompt
   要求优先用证据，正常情况下不会重复检索；正式版可在最后一轮统一重编号。

## 15. 交付物

| 交付物 | 路径 |
|---|---|
| Spec | `docs/superpowers/specs/2026-11-20-ch05-langgraph-workflow-design.md` |
| 实施计划 | `docs/superpowers/plans/2026-11-20-ch05-langgraph-workflow.md` |
| 开发留痕 | `dev-notes/ch05.md`（每阶段追加，不集中补记） |
| 图与状态 | `app/agent/state.py`、`graph.py`、`nodes.py`、`react.py`、`tool_exec.py`、`streaming.py`、`tools.py` |
| Prompt | `app/prompts/intent.py`、`app/prompts/workflow.py` |
| 热身脚本 | `scripts/bare_agent_loop.py` |
| 路由 | `app/routers/chat.py`（重写）、`app/routers/actions.py`（新增） |
| 前端 | `static/index.html`（新增动作按钮与交互） |
| 评估 | `eval/run_ch05_eval.py`；更新 `eval/run_tool_eval.py`、`eval/run_rag_eval.py` |
| 配置 | `app/config.py`、`.env.example`、`pyproject.toml`、`.gitignore` |
| 文档 | `CLAUDE.md`（ch05 状态、模块、命令、LangGraph 约束的章节适用范围） |
