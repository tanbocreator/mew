# ch06 · 指代消解、意图识别与退款确定性子流程设计

2026-11-26。本文件是 ch06 的 spec，**冲突时以它为准**。

覆盖范围：把 ch05 的占位分流器做成正式版——多轮指代消解与 Query 改写、
七类 + 「其他」的 LLM 意图识别（四件套 Prompt、强制 JSON、降级路）、
退款退货 / 售后的确定性子流程（订单数据 → Query 扩写 → 多查询检索 →
强制政策证据 → Agent 判断）、订单选择器与退款表单两个前端槽位组件。

**本章明确修改 ch05 的两处行为**：

1. 意图分类失败不再 fail-open 到「售后」，改为 fail-open 到「其他」；
2. 「售后」意图不再直接进 Agent，改为和「退款退货」一起走退款确定性子流程。

修改理由见 §15，不是实现时的临时起意。

## 1. 目标

1. **指代消解正式版**：结合最近对话历史，把「它能退吗」「那物流呢」
   补全成脱离上下文也能看懂的完整问题；问题已完整、指代已明确时
   原样透传，不强行改写。
2. **Query 改写并入同一次调用**：口语模糊问法归一成标准问法；改写结果
   同时作为检索的 canonical query，避免图里再改写一次。
3. **Query 扩写只在退款 / 售后子流程做**：把一句问题泛化成 3–5 条侧重点
   不同的检索查询（强制 JSON，字段只有 `queries`），多条一起检索后
   去重合并。**只扩检索侧，索引侧知识仍只存一份**。
4. **意图识别走 LLM Prompt 路线**：七类 + 「其他」；强制 JSON，字段只有
   `intent` 和 `confidence`；枚举选择题 + 边界 few-shot + 拿不准归「其他」。
   默认用主模型；保留「小模型先判、低置信度升级主模型重判一次」的降级路。
5. **退款 / 售后确定性子流程**：先拿订单数据，再做 Query 扩写并强制检索
   政策条款，最后只把「这一单能不能退」交给主力 Agent 判断。
6. **槽位处理**：缺订单号不让模型猜，执行阶段推订单选择器让用户点选；
   退款原因不追问，用户提交退款单时从固定类目里自选；需求澄清留在
   主力 Agent。
7. **前端配套**：订单选择器是聊天流里可点选的订单卡片；退款单是带
   固定类目下拉的简单表单。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 多轮对话：物流 → 退款 → 物流，每轮意图判对、指代补全对 | `eval.run_ch06_eval --case multi-turn` 逐轮断言 `stage.classify_intent.intent` 与 `stage.resolve_coreference.resolved`；单测覆盖补全规则 |
| 2 | 意图 JSON 稳定可解析；拿不准的怪问题落到「其他」 | `eval/ch06_intent_samples.jsonl` 标注集跑真实分类器，解析率 100%、准确率 ≥90%；怪问题断言 `其他` |
| 3 | 问「这个能退吗」，先补全指代，再走退款子流程拿订单和政策 | HTTP 多轮：第一轮给出订单，第二轮「这个能退吗」断言 resolved 含订单号、stage 走 `acquire_order → retrieve_policy → confidence_gate → agent`，回答含政策/订单事实 |
| 4 | 浏览器里不带订单号问退款，弹订单选择器；点选后子流程接着走完 | 后端 `order_select` 事件 + 续跑 HTTP 用例；前端 Node DOM 桩断言卡片渲染/点选/发送 `selected_order_id`；Chrome 截图肉眼确认 |

## 2. 非目标

- **微调小模型 / BERT 做意图分类**：不做；只用 Prompt + 结构化输出。
- **跨会话记忆**：不做；槽位待办只存在当前会话的 LangGraph 检查点里。
- **真实订单系统 / 退款系统**：订单仍是确定性 mock；退款单落 `tickets`
  （`ticket_type=售后`），不是真实退款状态机，也没有审核/打款流程。
- **订单选择器的真实归属校验**：演示环境信任前端回传的 `order_id`；
  真实系统应校验订单归属，本章不做。
- **退款单服务端幂等**：重复提交会建多张单；前端提交后禁用，服务端幂等
  留给退款系统正式化。
- **意图置信度校准 / 多标签 / 用户纠正回路**：只输出单标签 + 置信度。
- **知识库重建 / 索引侧拆存多份**：明确禁止；扩写只发生在查询侧。
- **页面展示指代补全结果**：补全结果写 stage 事件与服务端日志，供评估和
  排查；页面不额外展示，避免噪音。
- **LangGraph 子图 / `create_react_agent`**：仍然禁用；Agent 循环手写。

## 3. 技术栈与 Context7 核实点

| 项 | 值 |
|---|---|
| Python | 3.12 |
| 编排 | 现有 LangGraph 1.x（ch05 已装），只新增节点与条件边 |
| 模型 | 现有 `LLM_MODEL`（OpenAI 协议）；意图可选 `INTENT_MODEL` 小模型 |
| 检索 | ch04 `hybrid` + `bge-reranker-v2-m3`；新增多查询 RRF 合并 |
| 数据库 | 现有 MySQL / `tickets`；无新表 |
| 前端 | 现有单文件 `static/index.html`，零外部依赖 |

**实现前必须用 Context7 核实的点**（与文档不符就停下来问，不自行换库）：

- 当前 LangChain 版本 `with_structured_output(..., method="function_calling")`
  对嵌套 `list[str]` / `str | None` 字段的支持；
- `ChatOpenAI` 是否支持按实例覆盖 `model`（用于 `INTENT_MODEL`），以及
  `get_chat_model` 增加可选 `model` 参数后的行为；
- LangGraph 条件边在节点返回 `None` 值（用于清除 pending 状态）时的
  状态合并语义；
- FastAPI SSE 的 `ServerSentEvent(data=dict)` 自动 JSON 编码（ch01 已踩过，
  新事件沿用同一手法，不再二次 `json.dumps`）。

## 4. 总体架构

```text
START
  ↓
resolve_coreference          # 指代消解 + Query 改写 + 槽位识别
  ├─ 续跑（selected_order_id + awaiting_slot） ─────────────→ acquire_order
  └─ 正常
       ↓
     classify_intent         # 七类 + 其他；只输出 intent / confidence
       ↓
     route_by_intent         # 常量表：知识 / 退款 / 业务 / 投诉 / 闲聊
       ├─ knowledge（商品咨询）→ retrieve_knowledge → confidence_gate
       │                                            ├─ ok → agent
       │                                            └─ weak/error → fallback_reply
       ├─ refund（退款退货 / 售后）→ acquire_order
       │      ├─ 缺订单且需要 → order_wait（order_select 事件）→ finalize_log
       │      └─ 有订单 / 不需要 → retrieve_policy → confidence_gate
       │                                            ├─ ok → agent
       │                                            └─ weak/error → fallback_reply
       ├─ business（物流 / 订单 / 其他）→ agent
       ├─ complaint → complaint_reply → finalize_log
       └─ chitchat → chitchat_reply → finalize_log
  ↓
agent
  ├─ 退款退货 + 有具体订单 + gate ok → offer_refund → finalize_log
  └─ 其他 → finalize_log
  ↓
finalize_log
  ↓
END
```

**为什么仍是「一张图」**：ch05 已确定「确定性骨架 + Agent 节点」，本章只是在
骨架上加一条确定性分支和两个 UI 节点；不引入子图，不引入 LangGraph 的
interrupt/Command（槽位续跑用检查点里的 pending 字段 + 下一次 `/api/chat`
显式回填，见 §10）。

**依赖方向不变**：

```
app/routers/chat.py → app/agent/
app/agent/          → app/rag/、app/tools/、app/repositories/、app/llm.py、app/prompts/
app/rag/、app/tools/ 不得 import app/agent/
```

## 5. 状态与持久化

### 5.1 `ChatState` 新增字段

```python
class ChatState(TypedDict, total=False):
    # ... ch05 已有字段保持不变 ...

    # 查询理解
    resolved_query: str             # ch05 已有，现在是补全后的完整问题
    query_keywords: list[str]       # 检索侧同义词
    order_id: str | None            # 理解结果里的订单号（已 grounding）
    needs_order: bool               # 是否必须结合具体订单才能回答

    # 退款子流程
    refund_order: dict | None       # lookup_order 的结果；检查点只存 dict
    awaiting_slot: str | None       # "order_id" 表示在等用户选订单
    pending_intent: str | None      # 等槽位时的意图
    pending_query: str | None       # 等槽位时的原问题（补全前）
    resume_refund: bool             # 本轮是否从槽位续跑
    selected_order_id: str | None   # 本轮输入里的隐藏回填值
```

`ExitRoute` 新增 `REFUND = "refund"`。

### 5.2 检查点与续跑

- 继续用 `AsyncSqliteSaver`，`thread_id = conversation_id`；不变。
- `pending_*` / `awaiting_slot` 随状态持久化。进程重启后同一会话仍能续跑。
- 每一轮 `_graph_input` **必须显式带上 `selected_order_id`**（没有就是
  `None`），避免上一轮的隐藏值残留到下一轮。
- `resolve_coreference` 正常路径把 `awaiting_slot / pending_intent /
  pending_query / resume_refund` 显式置 `None`/`False`，清掉过期待办；
  续跑路径只置 `resume_refund=True`，由 `acquire_order` 取完订单后清空。
- 用户不点卡片、改问别的问题：正常路径清 pending，按新意图走；旧卡片
  留在页面上，再点也只会当作一次新的槽位回填。

### 5.3 检查点瘦身

`finalize_log` 的 `HISTORY_READ_LIMIT` 瘦身逻辑不变。`refund_order` 是
状态字段，不参与消息瘦身；它只保留当前一笔订单，下一轮成功取新订单时覆盖。

## 6. 节点契约

所有节点仍是 `async def node(state: ChatState) -> dict`，只返回增量；
日志沿用 `ch05.node node=<name> turn=%s ...`，并继续通过 `stage` 事件
暴露评估所需字段。

### 6.1 `resolve_coreference`

**正常路径**：

1. `sanitize_messages(messages[:-1])` 修复上一轮尾部残轮（ch05 逻辑不变）；
2. 从 `messages[:-1]` 里取最近 `COREFERENCE_HISTORY_MESSAGES` 条**纯文本**
   `HumanMessage` / `AIMessage`（有 `tool_calls` 的 assistant 消息跳过），
   拼成「用户 / 客服」转写；
3. 调 `deps.understand_query(user_message, history, selected_order_id=None)`；
4. 返回：
   ```python
   {
       "resolved_query": understanding.resolved_query,
       "query_keywords": understanding.keywords,
       "order_id": understanding.order_id,
       "needs_order": understanding.needs_order,
       "refund_order": None,
       "resume_refund": False,
       "awaiting_slot": None,
       "pending_intent": None,
       "pending_query": None,
       "messages": [RemoveMessage(...)],
   }
   ```
5. `stage` 字段：`resolved`、`order_id`、`needs_order`、`removed`。

`refund_order` 每轮正常路径都清空：订单数据只在当前轮有效，避免上一轮的
订单泄漏进新一轮的 Agent 上下文。

**续跑路径**（条件：`awaiting_slot == "order_id"` 且本轮输入
`selected_order_id` 非空 且 `pending_intent` 非空）：

1. 同样先跑 `sanitize_messages(messages[:-1])`，返回需要清理的
   `RemoveMessage`（与正常路径一致）；`refund_order` 不在这一步清空，
   由 `acquire_order` 取完新订单后覆盖；
2. `question = pending_query or user_message`；
3. 用 `question` + 历史 + `selected_order_id=<已选订单>` 再调一次
   `understand_query`，把「这个能退吗」补成「订单 X 能退吗」；
4. 强制覆盖 `order_id = selected_order_id`、`needs_order = True`；
   若 `resolved_query` 不含已选订单号，追加「（订单 X）」；
5. 跳过意图分类，直接写：
   ```python
   {
       "resolved_query": ...,
       "query_keywords": ...,
       "order_id": selected_order_id,
       "needs_order": True,
       "intent": pending_intent,
       "intent_confidence": 1.0,
       "intent_reason": "槽位回填，跳过意图分类",
       "exit_route": ExitRoute.REFUND.value,
       "resume_refund": True,
       "messages": [RemoveMessage(...)],
   }
   ```
6. `stage` 字段：`resume=True`、`resolved`、`order_id`。

**失败**：`understand_query` 内部 fail-open；续跑路径的 fail-open 结果必须是
「原问题 + （订单 X）」，不能丢掉已选订单。

**改名说明**：节点名保留 `resolve_coreference`，不改成 `understand_query`，
避免 ch05 评估断言和文档大面积改名；行为扩展写在 spec 里。

### 6.2 `classify_intent`

- 输入是 `resolved_query`（为空才退回 `user_message`）。
- 调用 `deps.classify_intent(question)`，整体 `asyncio.wait_for`，超时预算
  `INTENT_TIMEOUT_SECONDS + INTENT_ESCALATION_TIMEOUT_SECONDS`（默认 10s），
  覆盖可选的一次升级重判。
- 成功返回 `intent` / `intent_confidence` / `intent_reason`（reason 只进
  日志，不再来自模型）。
- 失败（超时、上游异常、解析失败）→ `intent="其他"`、`confidence=0.0`、
  `reason="分类失败，fail-open 到其他"`，warning；**不重试**。
- `stage` 字段：`intent`、`confidence`。

### 6.3 `route_by_intent`

纯代码查表：

```python
EXIT_BY_INTENT = {
    Intent.PRODUCT.value:     ExitRoute.KNOWLEDGE.value,
    Intent.REFUND.value:      ExitRoute.REFUND.value,
    Intent.AFTER_SALES.value: ExitRoute.REFUND.value,
    Intent.LOGISTICS.value:   ExitRoute.BUSINESS.value,
    Intent.ORDER.value:       ExitRoute.BUSINESS.value,
    Intent.OTHER.value:       ExitRoute.BUSINESS.value,
    Intent.COMPLAINT.value:   ExitRoute.COMPLAINT.value,
    Intent.CHITCHAT.value:    ExitRoute.CHITCHAT.value,
}
```

- 未知意图 / None → `business`。
- `gate_status="skipped"` 只给 `business / complaint / chitchat`；`knowledge`
  与 `refund` 留给闸门节点写。
- 条件边按 `exit_route` 路由；`route_key` 的合法集合包含 `refund`。

### 6.4 `retrieve_knowledge`

- 行为同 ch05，只改一处：不再内部 `build_query_plan`，直接用
  `resolve_coreference` 产出的 `QueryPlan`：
  ```python
  plan = QueryPlan(canonical=question, keywords=state.get("query_keywords", []))
  hits = await asyncio.wait_for(
      deps.retrieve(question, plan),
      timeout=settings.rag_tool_timeout_seconds,
  )
  ```
- 故障 / 空结果语义不变。

### 6.5 `acquire_order`

**输入**：`selected_order_id`（本轮输入）、`order_id`（理解结果）、
`needs_order`、`refund_order`（上一轮可能已有）。

**订单号优先级**：

1. `selected_order_id`（用户刚点选的卡片，最高优先）；
2. `order_id`（用户原话/历史里 grounding 过的订单号）；
3. 都没有 → 缺订单。

**有订单号**：

- 若来自 `selected_order_id`，校验它出现在 `list_orders_for_user(user_id)`
  里；不在则 warning 并当作缺订单（防止过期卡片）。
- `order = lookup_order(order_id)`（纯 mock，不走 `run_tool`，不推工具徽章）。
- 返回：
  ```python
  {
      "refund_order": order,
      "awaiting_slot": None,
      "pending_intent": None,
      "pending_query": None,
  }
  ```
- `stage` 字段：`order_id`、`waiting=False`。

**缺订单且 `needs_order`**：

- `orders = list_orders_for_user(user_id, limit=settings.order_picker_limit)`；
- 空列表：返回固定文案 `NO_ORDER_REPLY` + `transfer_human` 动作建议，
  同时通过 writer 推 `{"type": "token", "text": NO_ORDER_REPLY}` 与
  `{"type": "actions", "items": [{"id": "transfer_human", "label": "转人工"}]}`，
  走 `finalize_log`（不弹空选择器）；
- 非空：
  ```python
  {
      "reply": ORDER_SELECT_REPLY,
      "messages": [AIMessage(ORDER_SELECT_REPLY)],
      "refund_order": None,
      "awaiting_slot": "order_id",
      "pending_intent": state.get("intent"),
      "pending_query": state.get("resolved_query") or state.get("user_message"),
  }
  ```
  同时通过 writer 推：
  - `{"type": "token", "text": ORDER_SELECT_REPLY}`
  - `{"type": "order_select", "items": [...], "intent": "...", "question": "..."}`

  事件 item 字段：`order_id / product / status / amount / created_at / signed_at`。

- `stage` 字段：`waiting=True`、`orders=len(orders)`。

**缺订单且不需要订单**（泛政策问题）：

- 返回 `{"refund_order": None}`，继续 `retrieve_policy`；
- 不弹选择器。

**为什么内部取订单不走模型工具**：这一跳是确定性的；让模型再决定「查不查
订单」既慢又可能忘。订单数据由节点直接放进 `refund_order`，Agent 只拿结果
做判断。

### 6.6 `retrieve_policy`

- `question = resolved_query or user_message`；`order = refund_order`。
- `queries = await deps.expand_queries(question, order)`；扩写内部 fail-open
  到 `[question]`。
- `plan = QueryPlan(canonical=question, keywords=state.get("query_keywords", []))`。
- `hits = await asyncio.wait_for(deps.retrieve_multi(queries, plan),
  timeout=settings.refund_retrieval_timeout_seconds)`。
- 返回：
  ```python
  {"candidates": [asdict(hit) for hit in hits], "retrieval_error": None}
  ```
- 异常：`{"candidates": [], "retrieval_error": "ClassName: ..."}`，
  `logger.exception`；**不把故障伪装成没查到**。
- `stage` 字段：`queries=len(queries)`、`candidates`、`order_id`。

### 6.7 `confidence_gate`

- 完全复用 ch05：`retrieval_error` → `error`；`assess_evidence` 三档；
  `ok` 生成 citations/evidence 并推 `citations` 事件；`not_found/refused`
  写低置信度池；自评异常 fail-open。
- `question` 用 `resolved_query`（续跑时是补全后的完整问题，不是「这个能退吗」）。
- 条件边不变：`ok → agent`，`weak/error → fallback_reply`。

### 6.8 `agent`

- 复用 ch05 `run_react_loop`，只改系统 Prompt 组装：
  - 主 Prompt + `AGENT_ADDENDUM`（不变）；
  - 若有 `refund_order`，追加：
    ```text
    # 本轮订单信息（系统查询结果，权威数据，不要改写）
    - 订单号：...
    - 商品：...
    - 品类：...
    - 状态：...
    - 下单时间：...
    - 签收时间：...（为空表示尚未签收）
    - 金额：...
    ```
  - `AGENT_ADDENDUM` 增补一条：「不属于售后业务范围的问题，礼貌说明你能
    帮什么，不要硬答。」（服务「其他」出口）
  - `REFUND_ADDENDUM`（仅退款子流程，拼在证据块之后）：
    ```text
    # 退款 / 售后判断
    - 本轮已经拿到订单信息和政策证据。你只需要判断这一单是否符合
      退款 / 退货 / 售后条件，不要重新查订单。
    - 结论必须能追溯到证据编号 [n] 或订单字段；证据没写的条件不要补。
    - 签收时间为空表示尚未签收，不要假设签收日期；不要编造政策天数。
    - 不要追问退款原因，原因由退款表单收集。
    - 还需要用户补充信息时（例如是否拆封、是否影响二次销售），
      一次只问一个最关键的问题。
    ```
- Agent 仍然拿到全部工具；Prompt 要求「不要重新查订单」，评估里观察是否
  真的收敛。若实测反复重查，再考虑在退款路径限制工具集（见 §16 风险）。
- `react.py` 通过 `state.get("exit_route") == "refund"` 判断是否拼
  `REFUND_ADDENDUM`——泛政策问题（`refund_order` 为空）也属于退款子流程，
  同样要遵守「不追问原因、只依据证据」的规则。

### 6.9 `offer_refund`

- 触发条件（`after_agent_key` 纯代码）：
  `intent == 退款退货` 且 `refund_order` 非空 且 `gate_status == "ok"`。
- 节点只做一件事：通过 writer 推
  ```python
  {
      "type": "refund_form",
      "order_id": refund_order["order_id"],
      "reasons": REFUND_REASONS,
      "note": "提交后由人工审核，最终结果以审核为准。",
  }
  ```
- 不写消息、不写库、不改 `reply`；推完直接 `finalize_log`。
- `stage` 字段：`order_id`。
- **售后不自动弹退款表单**：售后可能有维修/发票等诉求，自动弹「申请退款」
  会误导；售后用户如果明确要退款，下一轮会被判成退款退货并弹表单。

### 6.10 固定出口与 `finalize_log`

`complaint_reply` / `chitchat_reply` / `fallback_reply` 行为不变；
`finalize_log` 行为不变，只多记一个 `awaiting` 字段（可选）。

## 7. 指代消解与 Query 改写

### 7.1 结构化输出

`app/agent/understanding.py`：

```python
@dataclass(frozen=True)
class QueryUnderstanding:
    resolved_query: str
    keywords: list[str]
    order_id: str | None
    needs_order: bool

class QueryUnderstandingDraft(BaseModel):
    resolved_query: str = Field(...)
    keywords: list[str] = Field(default_factory=list, ...)
    order_id: str | None = Field(default=None, ...)
    needs_order: bool = Field(default=False, ...)
```

字段描述会进入 JSON schema，是 Prompt 的一部分。

### 7.2 Prompt 规则（`app/prompts/coreference.py`）

1. 把当前问题结合历史补成一句独立、完整、标准的中文售后问题；
   已经完整、指代明确时**原样返回**，不许为了改写而改写。
2. 只使用用户原话和历史里出现的信息；不许编造订单号、商品名、金额、日期。
3. `order_id` 只能填用户原话或历史里**逐字出现**的订单号；没有就 null。
4. 问题必须结合某一张具体订单才能回答时 `needs_order=true`
   （「这个能退吗」「我的订单到哪了」「我要退款」）；
   泛政策 / 泛商品问题为 false（「退货政策是什么」「运费谁出」）。
5. 历史里最近讨论的订单/商品可以补进当前问题（「它能退吗」→
   「订单 1001 能退吗」；「那物流呢」→「订单 1001 的物流到哪了」）。
6. `keywords` 是检索用同义词，最多 8 个，不要整句，不要编实体。
7. 给了 `selected_order_id` 时，把它视为用户已确认的订单号，补进问题并
   填入 `order_id`。

Prompt 内置 5 条 few-shot：

- 历史讨论订单 1001，当前「这个能退吗」→「订单 1001 能退吗」，order_id=1001，
  needs_order=true；
- 当前「退货政策是什么」→ 原样，order_id=null，needs_order=false；
- 历史讨论「全价冻干猫粮」，当前「那它多少钱」→「全价冻干猫粮多少钱」，
  order_id=null，needs_order=false；
- 无历史，当前「我要退款」→「我要申请退款」，order_id=null，needs_order=true；
- 当前「订单 1001 的退款什么时候到账」→ 原样，order_id=1001，
  needs_order=true。

### 7.3 Grounding 守卫

`resolve_query` 在返回前做一次确定性校验：

- 把当前问题 + 最近历史转写拼成一段文本；
- 若 `order_id` 不是这段文本的子串 → 丢弃 `order_id`，warning；
- 若 `order_id` 非空 → 强制 `needs_order=True`。

这不是模型能力的一部分，是防幻觉的硬闸；测试里必须有「模型返回了
历史里不存在的订单号，被丢弃」的用例。

### 7.4 超时与失败

- `COREFERENCE_TIMEOUT_SECONDS=6`，一次结构化调用，不重试。
- 失败 / 超时 / 空 `resolved_query` → 返回原话、空关键词、无订单、
  `needs_order=False`，warning。
- **续跑路径的 fail-open 特殊**：必须返回「原问题 + （订单 X）」，
  不能丢掉已选订单。

## 8. Intent 识别

### 8.1 枚举与结构化输出

```python
class Intent(str, Enum):
    LOGISTICS = "物流"
    ORDER = "订单"
    PRODUCT = "商品咨询"
    REFUND = "退款退货"
    AFTER_SALES = "售后"
    COMPLAINT = "投诉"
    CHITCHAT = "闲聊"
    OTHER = "其他"

class IntentClassification(BaseModel):
    intent: Intent = Field(description="用户的意图，只能从八个枚举值中选一个")
    confidence: float = Field(ge=0.0, le=1.0, description="0 到 1 的把握程度；拿不准给低分")
```

**字段只有两个**：`reason` 从 schema 删除；节点的 `intent_reason` 由代码
填（成功时可为空/固定串，失败时写 fail-open 原因）。

### 8.2 Prompt 四件套（`app/prompts/intent.py`）

1. **枚举选择题**：
   - 物流：包裹走到哪、什么时候到、快递单号、配送进度；
   - 订单：订单状态、金额、下单时间、修改或取消订单；
   - 商品咨询：商品参数、型号、规格、库存、使用方法、配送与运费；
   - 退款退货：退款、退货、换货的流程与政策，退款到账；
   - 售后：维修、质量问题、发票或其他售后处理；
   - 投诉：表达不满、要求赔偿、投诉服务或商品；
   - 闲聊：与售后无关的寒暄、天气、闲聊；
   - 其他：不属于以上任何一类、问题不明确、或在客服业务范围外。
2. **边界 few-shot**（至少 8 条）：
   - 「我的快递怎么还没到」→ 物流；
   - 「订单还没发货，能取消吗」→ 订单；
   - 「这款猫粮有 5kg 装吗」→ 商品咨询；
   - 「我要退货，尺码不合适」→ 退款退货；
   - 「退款三天了还没到账」→ 退款退货；
   - 「耳机坏了能修吗」→ 售后；
   - 「你们客服态度太差了，我要投诉」→ 投诉；
   - 「今天天气不错」→ 闲聊；
   - 「帮我写一首诗」→ 其他。
3. **强制 JSON**：只输出 `intent` 和 `confidence`，不回答用户、不解释
   分类体系、不抽槽位。
4. **「其他」兜底**：拿不准、跨类、业务范围外一律选「其他」，不要硬塞进
   业务意图；「其他」会进 Agent 做需求澄清。

### 8.3 输入

- 分类输入是 `resolved_query`，不是原话；「它能退吗」必须先补全再判。
- 不把历史塞进分类 Prompt；历史信息已经体现在 resolved_query 里。

### 8.4 降级路

- 默认 `INTENT_MODEL` 为空 → 主模型直接判，不升级。
- 配了 `INTENT_MODEL`（小模型）→ 先小模型判；`confidence <
  INTENT_ESCALATION_THRESHOLD`（默认 0.6）时，用
  `INTENT_ESCALATION_MODEL`（为空则 `LLM_MODEL`）重判一次。
- 第二次失败 / 超时 → 保留第一次结果，warning。
- 每次调用各自 `INTENT_TIMEOUT_SECONDS` / `INTENT_ESCALATION_TIMEOUT_SECONDS`
  超时；节点外层总预算为两者之和。
- 日志记录两轮结果（模型、intent、confidence、是否升级）。

### 8.5 失败

- 任何失败 → `intent="其他"`、`confidence=0.0`，走 business 出口让 Agent
  澄清；**不再 fail-open 到售后**（理由见 §15）。
- 不重试；分类失败不能把用户卡在入口。

## 9. 退款 / 售后确定性子流程

### 9.1 订单数据

`app/tools/order.py`：

- 新增 `lookup_order(order_id: str) -> dict`，成为 mock 订单的唯一数据源；
  `query_order` 改为直接返回 `lookup_order(order_id)`。
- 新增 `list_orders_for_user(user_id: str, limit: int = 3) -> list[dict]`：
  按 `user_id` 用 `rng_for("user_orders", user_id)` 派生 3 个不重复的
  `SOxxxxxx` 订单号，再逐个 `lookup_order`。
- 订单字段在原有 `order_id / status / amount / created_at / tracking_no`
  基础上增加：
  - `signed_at: str | None`：`status == "已签收"` 时等于最后一条物流轨迹的
    日期，否则 `None`；
  - `category: str`：从固定品类池派生（宠物食品 / 宠物用品 / 服饰 /
    数码配件 / 家居）；
  - `product: str`：从固定商品名池派生，供订单卡片显示。
- **旧字段不漂移的约束已在收尾修改**：`status / created_at / signed_at`
  与物流轨迹共用 `_mock.mock_order_timeline`，`amount` 用独立
  `rng_for("order_amount", order_id)`。详见 §9.1.1。
- `list_orders_for_user` / `lookup_order` **不注册进 `ALL_TOOLS`**；
  模型看不见它们，只有确定性节点调用。

#### 9.1.1 订单 / 物流时间线（2026-11-27 收尾修改）

原 §9.1 要求「status / amount / created_at 仍来自原来的
`rng_for("order", order_id)`，同一 order_id 的旧字段与 ch02–ch05 完全
一致」。这与「订单/物流日期自洽」冲突：旧实现两边各自播种，实测会出现
「11-26 下单、11-23 已签收」，模型会在回答里主动指出（ch05 验收实测）。

本章收尾明确修改：

- `status / created_at / signed_at` 改由
  `_mock.mock_order_timeline(order_id)` 派生：下单日 6–20 天前，第一条
  轨迹在下单后第 1 天，进度 2–5 → 已发货 / 运输中 / 已签收；已签收时
  `signed_at` = 最后一条轨迹日期；
- `amount` 改由独立的 `rng_for("order_amount", order_id)` 派生，不再复用
  旧 `rng_for("order")` 流；
- `query_order` 的**字段集合与语义不变**，但同一 order_id 的具体值可能与
  ch02–ch05 不同；旧的「旧字段完全一致」约束从本章起失效。

理由：mock 数据自洽优先于值不漂移；ch02–ch05 的评估不依赖这些具体值。
这是本章第三处对 ch05 行为的明确修改（前两处见 §1）。

### 9.2 Query 扩写

`app/rag/query_understanding.py` 新增：

```python
class QueryExpansionDraft(BaseModel):
    queries: list[str] = Field(default_factory=list, ...)

async def build_expanded_queries(
    question: str,
    order: dict | None = None,
    *,
    model=None,
    timeout: float | None = None,
    max_queries: int | None = None,
) -> list[str]: ...
```

Prompt（`app/prompts/expansion.py`）规则：

1. 把一句退款/售后问题泛化成 3–5 条侧重点不同的检索查询；
2. 覆盖不同维度：政策条款、适用条件、运费/到账时间、例外商品；
   给了订单信息时，把状态/品类/签收时间作为检索维度；
3. 保留订单号、金额、日期、型号等实体，一个字符都不改；
4. **不回答问题、不编造政策内容或数字**；
5. 只输出 JSON，字段只有 `queries`。

清洗：

- 去空、去重（保序）、去掉首尾空白；
- 确保原问题（canonical）在第一位；模型没给就补上；
- 截断到 `QUERY_EXPANSION_MAX_QUERIES`（默认 4）；
- 失败 / 超时 / 空输出 → `[question]`，warning。

### 9.3 多查询检索与合并

`app/rag/retrieval.py` 新增：

```python
async def retrieve_multi(
    queries: Sequence[str],
    *,
    plan: QueryPlan,
    top_k: int | None = None,
    category: str | None = None,
    embedder=None,
    store=None,
    session_factory=None,
    reranker=None,
) -> list[RetrievedChunk]: ...
```

流程：

1. 清洗查询列表；只有一条时直接走现有 `retrieve(..., strategy=HYBRID_RERANK,
   plan=...)`，避免重复实现。
2. 多条时，对每条查询并行执行 `dense + BM25` 的 `hybrid_search`
   （每条 `limit=settings.rag_fusion_top_k`、`rrf_k=settings.rag_rrf_k`、
   同一 `expr`）；canonical 那条的 BM25 查询串额外拼 `plan.keywords`，
   扩写查询只用自己的文本。
3. 跨查询做第二层 RRF：对每个查询结果列表，按名次累加
   `1 / (settings.rag_rrf_k + rank + 1)`，按 chunk id 去重；按合并分倒序
   （同分按 id 升序）。
4. 一次 `_backfill` 从 MySQL 取正文；仍然是「Milvus 只给 id + 顺序，
   MySQL 是权威」。
5. 用 `plan.canonical` 做一次 `_rerank`，截断到 `rag_rerank_top_n`。
6. 单条查询失败：warning 后跳过；全部失败才抛异常，由节点记
   `retrieval_error`。

**索引侧零改动**：知识仍然只存一份，扩写只存在于查询侧；不重建集合、
不加字段、不改 `vector_text`。

### 9.4 证据闸门与 Agent

- `retrieve_policy` → `confidence_gate`：三档语义与 ch04/ch05 完全一致；
  证据不足写低置信度池，检索故障不写池、不伪装成没查到。
- `agent` 拿到 `refund_order` + evidence；系统 Prompt 见 §6.8。
- Agent 只判断「这一单能不能退 / 换」；政策没写的条件不补；
  不追问退款原因。
- `offer_refund` 只在退款退货 + 具体订单 + gate ok 时推表单；表单是
  「申请入口」，不表示系统已批准。

## 10. 槽位、续跑与 API

### 10.1 `ChatRequest`

```python
class ChatRequest(BaseModel):
    session_id: str
    user_id: str
    message: Message
    selected_order_id: OrderId | None = None   # OrderId 去空白、1–64 字符
```

- `selected_order_id` 只由订单卡片点击时回传；普通消息不带。
- `TurnInput` 增加同名字段；`_graph_input` 每轮都显式传。

### 10.2 续跑时序

```text
第 1 轮：用户「我要退款」
  → resolve_coreference: needs_order=true, order_id=null
  → classify_intent: 退款退货
  → route_by_intent: refund
  → acquire_order: 无订单 + needs_order → 推 order_select，结束本轮
  → 检查点记住 awaiting_slot=order_id, pending_intent=退款退货,
    pending_query=我要退款

第 2 轮：用户点订单卡片
  → 前端发 message="我选择订单 SO123456，继续申请退款"
    + selected_order_id="SO123456"
  → resolve_coreference: 命中续跑 → 用 pending_query + 已选订单再补全
    （resolved_query="订单 SO123456 我要申请退款"），跳过分类，
    intent=退款退货, exit_route=refund
  → acquire_order: 取订单 → retrieve_policy → confidence_gate → agent
  → offer_refund: 推 refund_form
  → finalize_log → done
```

### 10.3 槽位状态规则

- `awaiting_slot="order_id"` 只在选择器那轮写入；`acquire_order` 成功取
  订单后置 `None`。
- 正常轮 `resolve_coreference` 把 `awaiting_slot / pending_intent /
  pending_query` 置 `None`，防止用户改问别的问题后旧待办复活。
- 续跑轮如果订单无效（不在 `list_orders_for_user` 里），
  `acquire_order` 重新弹选择器并刷新 pending。
- 检查点读不到 / pending 丢失：退化成普通轮，靠当前消息里的订单号走
  `understanding.order_id`，仍能完成。

### 10.4 `POST /api/actions/refund`

请求：

```json
{
  "session_id": "...",
  "user_id": "...",
  "order_id": "SO123456",
  "reason": "质量问题"
}
```

- `reason` 必须属于 `REFUND_REASONS`（后端常量，见 §12），否则 400。
- `order_id` 去空白后非空，最大 64 字符。
- `session_id → conversation_id` 走 `SessionStore`；映射不存在时新建
  conversation 并记映射（同 `/api/actions/ticket`）。
- 设置 `current_conversation_id`，用 `run_tool(create_ticket, ...,
  max_retries=0)` 写 `tickets`：`ticket_type="售后"`，`description` 形如
  `退款申请：订单 SO123456；原因：质量问题`。
- 成功返回 `{"message": "退款申请已提交：" + 工具返回句}`；
  工具失败 502；DB 失败 503。
- **不写 `messages`**：这是用户点击动作，不是一轮对话。
- `create_ticket` 会把会话置「已转人工」（现有工具语义，本章沿用）。

## 11. SSE、路由与前端

### 11.1 事件契约

沿用 ch01–ch05 事件，新增两个：

| 事件 | data | 说明 |
|---|---|---|
| `order_select` | `{"items": [{"order_id", "product", "status", "amount", "created_at", "signed_at"}], "intent": "...", "question": "..."}` | 缺订单时推；页面渲染订单卡片 |
| `refund_form` | `{"order_id": "...", "reasons": ["质量问题", ...], "note": "..."}` | 退款退货 + 具体订单 + gate ok 时推；页面渲染退款表单 |
| `stage` | 增加 `resolved` / `order_id` / `needs_order` / `resume` / `waiting` / `queries` 等字段 | 页面忽略；评估/排查用 |

`_FORWARD_EVENTS` 增加 `order_select` / `refund_form`；`tool_trace` 仍是
内部事件。

事件顺序示例（退款 + 选择器）：

```text
stage(resolve_coreference)
stage(classify_intent)
stage(route_by_intent)
stage(acquire_order) [waiting=true]
token(请选择订单...)
order_select(items)
stage(finalize_log)
done
```

续跑：

```text
stage(resolve_coreference) [resume=true]
stage(acquire_order)
stage(retrieve_policy)
stage(confidence_gate)
citations
stage(agent)
token*
refund_form
stage(offer_refund)
stage(finalize_log)
done
```

### 11.2 路由

- `app/routers/chat.py` 仍只做依赖阶段 + 转发；新增 `selected_order_id`
  透传，不写业务。
- `app/agent/streaming.py` 的 `_graph_input` 带 `selected_order_id`；
  `custom` 事件转发新增两类；`finally` 落最终 assistant 文本逻辑不变。
- `acquire_order` 用 **custom `token`** 推固定提示，不加入
  `_FIXED_REPLY_NODES`，避免同一段文本出现两条产生路径。
- `offer_refund` 只推 custom `refund_form`，不写文本、不写库。

### 11.3 前端（`static/index.html`）

**订单卡片**：

- `order_select` → 在机器人气泡下方追加 `.row.orders`，每个 item 一个
  `.order-card` 按钮；显示订单号、商品、状态、金额、下单/签收日期。
- 点击：
  - 若 `sending`，忽略；
  - 标记当前卡片选中，禁用同组所有卡片；
  - 追加系统提示「已选择订单 X」；
  - 调 `send("我选择订单 X，继续处理" + intent, {selected_order_id: X})`，
    复用 `/api/chat`，自动发下一轮。
- 卡片行在气泡外，`done` 的 `renderAnswer` 不会擦掉。

**退款表单**：

- `refund_form` → 追加 `.row.refund`，含标题、订单号、`<select>`（选项来自
  `reasons`）、提交按钮和 `note`。
- 提交：禁用按钮 → `POST /api/actions/refund` →
  成功显示工单号并保持禁用；失败显示错误、恢复可点。
- 表单行同样在气泡外。

**`send` 重构**：

```js
async function send(textOverride, extra) {
  const fromInput = textOverride === undefined;
  const text = (fromInput ? input.value : textOverride).trim();
  if (!text || sending) return;
  ...
  if (fromInput) input.value = "";
  ...
  body: JSON.stringify({session_id, user_id, message: text, ...(extra || {})})
}
```

- 解释器/输入框/发送按钮的既有禁用逻辑不变。
- **发送按钮监听必须改成 `sendBtn.addEventListener("click", () => send())`**：
  改成带参函数后，直接把 `send` 当监听器会把 `Event` 当成 `textOverride`。
- `stage` 仍忽略；引用、来源面板、反馈、工具徽章不变。
- 前端按仓库例外走 Vibe Coding，不套 TDD；验证用 Node DOM 桩 +
  Chrome 无头截图。

## 12. 数据、配置与装配

### 12.1 新增配置（`app/config.py` + `.env.example`）

| 字段 | 默认 | 说明 |
|---|---|---|
| `coreference_history_messages` | `10` | 指代消解读取的最近纯文本消息条数 |
| `coreference_timeout_seconds` | `6` | 指代消解单次调用超时 |
| `intent_model` | `""` | 空 = 直接用主模型；非空 = 小模型先判 |
| `intent_escalation_model` | `""` | 空 = 用 `LLM_MODEL`；仅在小模型模式下生效 |
| `intent_escalation_threshold` | `0.6` | 低于该置信度升级重判 |
| `intent_escalation_timeout_seconds` | `5` | 升级重判单次超时 |
| `query_expansion_timeout_seconds` | `3` | Query 扩写超时 |
| `query_expansion_max_queries` | `4` | 扩写查询上限（含原问题） |
| `refund_retrieval_timeout_seconds` | `20` | 多查询检索 + 重调整体 deadline |
| `order_picker_limit` | `3` | 订单选择器最多展示几张 |

`.env.example` 同步以上字段并写明「默认大模型；成本吃紧时再配小模型」。
**不新增依赖**。

### 12.2 常量

`app/prompts/refund.py`：

```python
REFUND_REASONS = (
    "质量问题",
    "尺码/型号不合适",
    "不喜欢/不想要",
    "发错货/少发漏发",
    "七天无理由",
    "其他",
)

ORDER_SELECT_REPLY = "为了确认这一单是否符合条件，请选择要处理的订单。"
NO_ORDER_REPLY = "没有查到您可以处理的订单。需要的话，我可以帮您转人工核实。"
```

固定类目由后端常量单一来源，通过 `refund_form` 事件下发给前端；
前端不硬编码。

### 12.3 `AgentDeps`

新增依赖字段（仍用 dataclass 注入，单测可替换）：

```python
@dataclass(frozen=True)
class AgentDeps:
    model: BaseChatModel
    understand_query: Callable[..., Awaitable[QueryUnderstanding]]
    classify_intent: Callable[[str], Awaitable[IntentClassification]]
    expand_queries: Callable[[str, dict | None], Awaitable[list[str]]]
    retrieve: Callable[[str, QueryPlan], Awaitable[list[RetrievedChunk]]]
    retrieve_multi: Callable[[Sequence[str], QueryPlan], Awaitable[list[RetrievedChunk]]]
    assess: Callable[[str, Sequence[RetrievedChunk]], Awaitable[EvidenceDecision]]
    record_low_confidence: Callable[..., Awaitable[bool]]
```

`default_deps(model)` 装配：

- `understand_query`：`resolve_query`（`app/agent/understanding.py`）；
- `classify_intent`：`default_classify_intent(primary, escalation, threshold, ...)`；
  primary 默认是传入的主模型；
- `expand_queries`：`build_expanded_queries`（`app/rag/query_understanding.py`）；
- `retrieve` / `retrieve_multi`：`app/rag/retrieval.py`；
- `assess` / `record_low_confidence` 原样。

`get_chat_model(model: str | None = None)`：增加可选 model 覆盖，配置校验
逻辑不变；用于 `INTENT_MODEL` / `INTENT_ESCALATION_MODEL`。

### 12.4 文件变更清单

| 文件 | 变更 |
|---|---|
| `app/agent/state.py` | 新增 `ExitRoute.REFUND`、8 类映射、状态字段 |
| `app/agent/graph.py` | 新增节点与条件边 |
| `app/agent/nodes.py` | `resolve_coreference` 扩展；新增 `acquire_order` / `retrieve_policy` / `offer_refund`；`classify_intent` fail-open 目标改「其他」；`retrieve_knowledge` 用传入 plan |
| `app/agent/understanding.py` | 新增指代消解函数 |
| `app/agent/deps.py` | 新依赖与装配 |
| `app/agent/react.py` | 系统 Prompt 注入订单信息 + 退款 addendum；`AGENT_ADDENDUM` 补「其他」 |
| `app/agent/streaming.py` | 透传 `selected_order_id`；转发新事件 |
| `app/prompts/intent.py` | 七类 + 其他、四件套、schema 两字段 |
| `app/prompts/coreference.py` | 新增 |
| `app/prompts/expansion.py` | 新增 |
| `app/prompts/refund.py` | 新增固定类目与文案 |
| `app/prompts/workflow.py` | `AGENT_ADDENDUM` 补业务范围外说明 |
| `app/rag/query_understanding.py` | 新增 `QueryExpansion` / `build_expanded_queries` |
| `app/rag/retrieval.py` | 新增 `retrieve_multi` |
| `app/tools/order.py` | `lookup_order` / `list_orders_for_user`；`query_order` 复用 |
| `app/routers/chat.py` | `selected_order_id` 透传 |
| `app/routers/actions.py` | 新增 `/api/actions/refund` |
| `app/schemas.py` | `ChatRequest.selected_order_id` |
| `app/config.py` / `.env.example` | 新增配置 |
| `static/index.html` | 订单卡片、退款表单、`send` 重构 |
| `eval/` | 新增标注集与 `run_ch06_eval.py`；更新 ch05/rag 评估 |
| `tests/` | 新增/更新见 §14 |

## 13. 错误处理与边界

| 场景 | 行为 |
|---|---|
| 指代消解失败/超时 | 原话 + 空关键词 + 无订单；warning；不阻断 |
| 指代结果里的订单号未 grounding | 丢弃订单号，warning；需要时走选择器 |
| 分类失败/超时 | `其他`，进 business 让 Agent 澄清；不重试 |
| 小模型置信度低、升级失败 | 保留小模型结果；warning |
| 扩写失败/超时 | 退回 `[原问题]` 单查询 |
| 多查询里部分检索失败 | 用成功的查询；全部失败才记 `retrieval_error` |
| 检索基础设施故障 | `gate_status=error` → 故障话术；不写低置信度池 |
| 无命中/证据不足 | `not_found/refused` → 拒答；写低置信度池 |
| 缺订单且需要订单 | 推 `order_select`，本轮不进 Agent；无订单可推时给转人工建议 |
| 用户不选订单改问别的 | 正常路径清 pending，按新意图走 |
| 续跑订单无效 | 重新推选择器并刷新 pending |
| 检查点 pending 丢失 | 退化成普通轮，靠当前消息里的订单号继续 |
| 退款表单重复提交 | 会建多张单；前端提交后禁用；本章接受 |
| 退款端点原因非法 | 400 |
| 退款端点工具失败 | 502；DB 失败 503 |
| Agent 在退款路径反复查订单 | 由 Prompt 约束；评估观察，必要时限制工具集 |
| 客户端断连 | `CancelledError` 透传；`finally` 同步 `enqueue`；检查点保留已完成的步骤 |

## 14. 测试与验收

### 14.1 单测（不打真上游、不打真库）

| 文件 | 覆盖 |
|---|---|
| `tests/test_tools_mock.py`（扩展） | `lookup_order` 与 `query_order` 同源；新增字段；`signed_at` 只在已签收；`list_orders_for_user` 确定、唯一、与 `query_order` 一致 |
| `tests/test_agent_understanding.py`（新） | 原样透传；历史补全；订单号 grounding 丢弃；`needs_order`；失败 fail-open；续跑 hint 与 fail-open |
| `tests/test_agent_intent.py`（更新） | schema 只有两字段；8 类；Prompt 含 few-shot/其他；分类失败 → 其他；升级逻辑（低置信度触发一次、失败保留第一次、未配置不升级） |
| `tests/test_agent_state.py`（更新） | 8 类意图、5 出口、映射逐条、未知兜底 |
| `tests/test_agent_graph.py`（更新） | 新节点/条件边；knowledge / refund / business / complaint / chitchat 五条路径；续跑路径跳过分类 |
| `tests/test_agent_refund_flow.py`（新） | `acquire_order` 三种订单来源；等待事件与 pending 状态；无订单；续跑；`retrieve_policy` 扩写/超时；`offer_refund` 仅退款退货+订单+gate ok |
| `tests/test_rag_retrieval_multi.py`（新） | 单查询快路；多查询 RRF 去重/排序；部分查询失败；全部失败抛错；只 rerank 一次 |
| `tests/test_agent_streaming.py`（更新） | `order_select` / `refund_form` 转发；`selected_order_id` 进图输入；固定提示只推一次 |
| `tests/test_chat_router.py`（更新） | `selected_order_id` 透传；续跑集成 |
| `tests/test_actions_router.py`（更新） | 退款端点成功写 tickets、原因非法 400、工具失败 502、不写 messages |
| `tests/test_frontend_ch06.py` + `tests/dom/order_refund_check.mjs`（新） | 订单卡片渲染/点选发送隐藏字段；退款表单下拉/提交；事件行不被 `done` 擦掉 |
| `tests/conftest.py` / `tests/agent_fakes.py`（更新） | 新 deps 假函数；图接线；续跑 fixture |

### 14.2 真实评估

新增 `eval/run_ch06_eval.py`（真上游 + 真库 + 真 HTTP，`-m` 运行，会花钱），
检查点用独立的 `data/checkpoints-ch06-eval.sqlite`，每次跑前删除。

| 用例 | 断言 |
|---|---|
| `intent` | 跑 `eval/ch06_intent_samples.jsonl`（约 40 条，含边界与怪问题）；JSON 解析率 100%，准确率 ≥90%；怪问题全部 `其他`；打印失败清单 |
| `multi-turn` | 同一 session：物流 → 退款 → 物流；逐轮断言 `stage.intent` 与 `stage.resolved`（含订单号）；退款轮不弹选择器（历史有订单） |
| `refund-coref` | 先给订单 1001 的历史，再问「这个能退吗」；断言 resolved 含 1001、stage 走 acquire_order/retrieve_policy/confidence_gate/agent、回答含政策/订单事实 |
| `picker` | 新 session「我要退款」；断言 `order_select` 3 项、本轮无 agent；取第一张订单，带 `selected_order_id` 续跑；断言 `resume=true`、子流程走完、跳过分类 |
| `refund-form` | 具体订单退款轮出现 `refund_form`；POST `/api/actions/refund` 后 tickets +1 |
| `full` | 以上全部；退出码即结论 |

更新旧评估：

- `eval/run_ch05_eval.py` 用例 1（退货政策）：现在走退款子流程，
  断言 `retrieve_policy` 而不是 `retrieve_knowledge`；不得出现
  `order_select`（泛政策不需要订单）。其余四条不变。
- `eval/run_rag_eval.py --case e2e`：若「邮费是多少」被判成商品咨询，
  保持不变；若被判成售后而走 `retrieve_policy`，接受两种 stage 之一，
  回答仍须命中 99/10，不弱化内容断言。
- `eval/run_rag_bench.py`、`eval/run_tool_eval.py`：不改断言；运行确认
  订单新增字段不影响既有输出。

### 14.3 前端验证

沿用 `dev-notes/ch01.md` 阶段 11/12：

- Node 最小 DOM 桩驱动页面真实脚本：
  - `order_select` 渲染 3 张卡片；
  - 点卡片只发一次 `/api/chat`，body 含 `selected_order_id` 和合成消息；
  - 同组卡片全部禁用；
  - `refund_form` 渲染下拉与提交按钮，提交发一次 `/api/actions/refund`；
  - `done` 的重绘不擦掉卡片/表单。
- Chrome 无头截图：确认卡片、表单、系统提示的视觉位置。

### 14.4 验收映射

| 验收 | 覆盖 |
|---|---|
| 1 多轮意图与指代 | `test_agent_understanding` + `test_agent_graph` + `eval.run_ch06_eval --case multi-turn` |
| 2 JSON 稳定 / 其他兜底 | `test_agent_intent` + `eval.run_ch06_eval --case intent` |
| 3 这个能退吗 | `test_agent_refund_flow` + `eval.run_ch06_eval --case refund-coref` |
| 4 订单选择器 | `test_agent_refund_flow` + `test_frontend_ch06` + DOM 桩 + `eval.run_ch06_eval --case picker` + 截图 |

## 15. 已定设计决策（改之前先读理由）

| 决策 | 理由 |
|---|---|
| **订单列表用确定性 mock，不建 orders 表** | 仓库没有订单库；现有 `query_order`/`query_logistics` 就是按入参播种的 mock。新建表会把「接真实订单系统」这件没做的事伪装成做了 |
| **选择器只在需要具体订单时弹** | 泛政策问题（「退货政策是什么」）弹订单选择器是错的；`needs_order` 由指代消解一次判出 |
| **退款单落 `tickets`（type=售后）** | 不新增表、不改 ENUM、立刻可查；真实退款状态机不是本章范围 |
| **意图分类失败 fail-open 到「其他」** | 「售后」现在会进退款子流程；分类器挂掉时把用户推进要订单的子流程比让 Agent 澄清更糟 |
| **售后也进退款子流程** | 用户明确要求；售后同样是高频、容错低、需要订单+政策证据的场景 |
| **指代消解与改写合并为一次调用** | 用户要求「一并处理」；分开调两次会把延迟翻倍，且改写结果本来就要用于检索 |
| **意图 schema 只有 intent / confidence** | 用户明确要求；`reason` 只增加输出 token，不参与路由 |
| **默认主模型，降级路配置化** | 用户要求先把准确率做上去；小模型是成本吃紧时的开关，不是默认路径 |
| **扩写只在退款/售后子流程、检索侧** | 用户明确要求；索引侧拆存多份会稀释 dense 召回，且改一次知识要重建 |
| **多查询 RRF 合并 + 一次重排** | 多条查询的分数不可直接比较；RRF 只看名次，不需要归一化；一次重排控制延迟 |
| **槽位续跑走 `/api/chat` + 隐藏字段** | 不新增 SSE 端点；检查点本来就能存 pending；前端点卡片 = 一轮真实对话，历史可追溯 |
| **续跑仍做一次指代补全** | 「这个能退吗」在选订单后要变成「订单 X 能退吗」；否则检索和 Agent 拿到的还是模糊问题 |
| **退款表单只在退款退货 + 具体订单 + gate ok 时推** | 售后可能是维修/发票，自动弹退款会误导；表单是申请入口，不是批准 |
| **Mock 订单补 signed_at / category / product** | 政策是「签收 7 天内」「例外商品」；没有签收时间和品类，Agent 的「能不能退」只能猜 |
| **指代补全只进 stage/日志，不上页面** | 页面展示「我理解成……」会制造噪音；评估和排查有事件与日志 |
| **不引入 LangGraph interrupt / 子图** | ch05 已定「一张图 + 手写循环」；pending 字段 + 下一轮回填足够，且流式收尾不变 |

## 16. 风险与后续

1. **意图准确率**：7 类 + 其他靠 Prompt 与 few-shot；标注集 40 条可能过拟合，
   真实长尾仍需观察。不达标先调 Prompt/few-shot，不换模型路线。
2. **指代消解误补全**：可能把上一轮的订单错误地补进当前问题。已加
   「订单号必须逐字出现」的 grounding；仍需在 multi-turn 评估里看。
3. **扩写延迟**：3–5 条查询的嵌入 + hybrid 检索 + 一次重排；已并行、已设
   20s deadline。真实评估里若超时，先调 `refund_retrieval_timeout_seconds`
   或减少 `query_expansion_max_queries`，不改架构。
4. **双 RRF 的可解释性**：每条查询内部一次 RRF、跨查询再一次 RRF；排序
   语义比单查询复杂。评估里保留失败清单与调试输出。
5. **Agent 在退款路径仍可调工具**：Prompt 要求不要重查订单，但模型可能
   不听话；若实测反复查单，再限制退款路径的工具集（这是行为收窄，不是
   换技术栈）。
6. **退款表单重复提交**：没有服务端幂等；前端提交后禁用。与 ch05 建工单
   同一取舍。
7. **退款单不是真实退款**：只是 `tickets` 里一条 `售后` 工单；审核、打款、
   状态流转都不在本章。
8. **订单归属未校验**：演示环境信任前端回传；真实系统必须补。
9. **`其他` 出口依赖 Agent 澄清**：如果 Agent 不擅长拒答业务范围外问题，
   页面会答得跑偏；靠 System Prompt 与评估约束。

## 17. 交付物

| 交付物 | 路径 |
|---|---|
| Spec | `docs/superpowers/specs/2026-11-26-ch06-intent-routing-design.md` |
| 实施计划 | `docs/superpowers/plans/2026-11-26-ch06-intent-routing.md` |
| 开发留痕 | `dev-notes/ch06.md`（每阶段追加，不集中补记） |
| 指代消解 | `app/agent/understanding.py`、`app/prompts/coreference.py` |
| 意图识别 | `app/prompts/intent.py`、`app/agent/deps.py`、`app/llm.py` |
| Query 扩写 | `app/prompts/expansion.py`、`app/rag/query_understanding.py`、`app/rag/retrieval.py` |
| 图与节点 | `app/agent/state.py`、`graph.py`、`nodes.py`、`react.py`、`streaming.py` |
| 订单 mock | `app/tools/order.py` |
| 路由/端点 | `app/routers/chat.py`、`app/routers/actions.py`、`app/schemas.py` |
| 前端 | `static/index.html` |
| 评估 | `eval/ch06_intent_samples.jsonl`、`eval/run_ch06_eval.py`；更新 `eval/run_ch05_eval.py` 等 |
| 配置 | `app/config.py`、`.env.example` |
| 文档 | `README.md`、`CLAUDE.md`、`dev-notes/ch06.md` |
