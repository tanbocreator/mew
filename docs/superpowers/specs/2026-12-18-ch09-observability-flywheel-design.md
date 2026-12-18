# ch09 · 可观测性与数据飞轮设计

2026-12-18。本文件是 ch09 的 spec，**冲突时以它为准**。

覆盖范围：给客服系统装上**眼睛**（Langfuse 全链路 trace + 按意图的成本统计）与**数据飞轮**（置信度闸 + 三入口入池 + 标准化/查重/待审队列 + 审核写回知识库）+ **自动化评估流水线**（指标趋势落表）。

**本章明确修改 ch04–ch08 的六处行为**：

1. 知识类路径的 `confidence_gate` 从「最简版闸门（`assess_evidence`，含一次 LLM 自评）」升级为**确定性 `evidence_confidence` 阈值闸**；不再在知识类路径调 LLM 自评。ch04 自评保留在 `query_faq` 工具路径（`self_check` 入口不变）；退款子流程保持 ch06 规则不动。
2. 低置信度问题池 `low_confidence_questions` 落池时统一带 `retrieved_chunks` 召回快照；接受第三个入口 `user_feedback`；`matched_review_id` 回填归并落点。
3. `ChatState` 新增 `retrieval_snapshot`；每轮入口清空 `candidates / citations / retrieval_snapshot`；`POST /api/feedback` 落 👎 时从检查点尽力回捞快照。
4. SSE `done` 事件新增 `turn_id` 字段（服务端本轮编号）；resume 流的 `done` 也带原轮 `turn_id`。
5. `app/llm.py::get_chat_model` 给 `ChatOpenAI` 加 `stream_usage=True`，让流式生成在 trace 里带 token usage（实现时真上游验证，上游不接受则停下报告）。
6. `app/agent/graph.py::build_graph` 在编译时按需挂 Langfuse `CallbackHandler`；请求根 span 由 `app/tracing.py` 包住整个 `graph.astream`。

修改理由见 §16。

## 1. 目标

1. **接 Langfuse**：自部署 Langfuse（VM `192.168.172.130:3000`，v4.99.0，前置已完成）；设环境变量；在 LangGraph 编译时挂一次回调。每条请求的完整 trace 树——每个节点的 prompt、工具调用、检索结果、token 消耗和耗时——都能在 UI 上铺开看。
2. **Cost Control**：意图识别结果打进 trace 元数据（`intent / intent_confidence`）；能按意图维度汇总 token 花销，看出钱花在哪类问题上。
3. **数据飞轮闭环**：三个入口（检索证据置信度低 / 生成自评不足 / 用户 👎）都送进 `low_confidence_questions`，各标来源；落池带当轮召回片段快照（Top 几条原文+得分）；👎 事后落池从该会话当轮检索结果尽力回捞，没走检索才留空。
   - 正式置信度检查：`evidence_confidence` 由精排 Top1 分、有效证据数量、Top1-Top2 分差计算；阈值拿 ch04 评估集校准；闸的位置不动（知识类检索后、进 Agent 前），拦下就兜底话术并落池。
   - ch04 自评入口已落池，确认接进飞轮即可。
   - 👎 从纯前端采集接到后端。
4. **飞轮流水线**：问题标准化（口语 → 标准 FAQ 式问题 + 示例答案备查）→ 对「待审队列」查重（模型判断是否同一个意思，是则合并累加出现次数）→ 入 `review_queue`（一行一个去重缺口；归并落点记回 `low_confidence_questions.matched_review_id`）→ 人工后台审核 → 通过的走 ch03 落库流程写入知识库。
5. **自动化评估流水线**：复用 ch04 评估集与指标（检索段 Recall@K / MRR、生成段 Faithfulness）定期跑；每轮分数落 `eval_runs`；按时间连成趋势，下滑一眼可见。
6. **前端配套**：待审队列做成简单后台管理页（列出标准化问题、出现次数、示例答案；点通过/驳回；点开详情看到归并的用户原话与当时召回片段）；同页展示评估趋势。前端按 Vibe Coding 做，不套 brainstorm / TDD / code review。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | Langfuse 里能点开任意一条请求，看到完整链路 | `eval.run_ch09_eval --case trace` 真 HTTP 一轮后查 Langfuse Observations API：根 span metadata 有 intent、树里有节点/工具/retrieval 子 span、generation 有 token；人工在 UI 复核 |
| 2 | 问一个知识库没有的问题，拿到兜底话术，且该问题出现在待审队列里；审核页点开能看到用户原话和当时召回片段 | `eval.run_ch09_eval --case loop` 前半段：兜底 → 等后台流水线 → 待审队列出现标准化问题 → 详情含原话与 `retrieved_chunks` |
| 3 | 后台审核页点通过后，同一个问题再问就能答对——飞轮转完一整圈 | `eval.run_ch09_eval --case loop` 后半段：审核通过 → 再问不兜底、回答含核准答案 |
| 4 | 聊天页对一条回答点 👎，这条用户问题落进问题池，标准化查重后出现在待审队列里 | `eval.run_ch09_eval --case feedback`：调 `/api/feedback` 👎 → 池内 `user_feedback` 行 → 流水线归并进待审队列；无检索轮次 `retrieved_chunks` 为 NULL |
| 5 | 能拿出按意图汇总的 token 花销统计，哪类意图最烧钱看得出来 | `eval.run_ch09_eval --case cost-by-intent`：几种意图各打几轮 → `scripts.cost_by_intent` 输出排序表 |
| 6 | 评估流水线至少跑两轮，能看到指标趋势对比 | `eval.run_ch09_eval --case eval-trend` 真跑两轮 → `eval_runs` 两行 → 趋势 API 按时间返回两轮；管理页趋势区块对比 |

## 2. 非目标

- 低置信度问题按主题归类的微调分类器（下一步的事）。
- 管理页登录鉴权（沿用当前系统无登录、`user_id` 前端声明的内部工具口径）。
- 评估轮次的跨进程互斥（重复跑只是多一条 `eval_runs` 记录）。
- 不改 ch04 评估集、历史报告口径与 `RAG_RERANK_MIN_SCORE=0` 的既有决策。
- 不建订单库、不接真实退款系统（前章范围不变）。

## 3. 技术栈与 Context7 核实点

- Langfuse：开源、自部署（官方 compose v4.99.0，见 `deploy/langfuse.md`）。
- Python SDK：`langfuse==5.3.0`（前置已装）。
- 核实过并实测的 API（2026-12-16 ~ 12-18）：
  - v3+ 的 LangChain 集成：`from langfuse.langchain import CallbackHandler`；客户端用 `Langfuse(public_key=..., secret_key=..., base_url=...)` 初始化；v4 的 `update_current_trace` 已拆解为 `propagate_attributes(...)` + span `update(metadata=...)`。
  - LangGraph：`graph.compile().with_config({"callbacks": [handler]})` 可挂回调；在 Langfuse 自定义根 span 上下文内运行图，LangGraph/节点/自定义子 span 会正确嵌套在根 span 下（已实测 `events_full` 父子关系）。
  - 根 span 上后置 `update(metadata={...})` 会覆盖根 observation 的 metadata（需传完整字典），trace 级 metadata 可见（已实测 Observations API 读回 `intent`）。
  - 自部署 v4 是 **events_only** 模式：`GET /api/public/traces` 不可用；读路径用 **Observations API v2**（`GET /api/public/v2/observations`，`fields=core,basic,usage,metadata,trace_context`，cursor 分页，实时）与 **Metrics API v2**（`GET /api/public/v2/metrics`）。
  - Metrics API v2 的维度**不含 metadata**，且 metadata 过滤作用于 observation 级 metadata（子 observation 不继承根 span 后置 metadata）；因此按意图汇总 token 走 Observations API v2 + 本地按 trace 归并（见 §6）。
  - Langfuse 自部署实例的 OpenAPI 文档在 `/api/openapi.yaml`（v4.36+）。
  - LangChain `ChatOpenAI` 支持 `stream_usage=True`（`langchain-openai>=1.7` 参数存在；流式时请求 `stream_options.include_usage`）。

## 4. 总体架构

### 4.1 模块布局

```
app/config.py              ← 新增 ch09 配置字段（§13.1）
app/tracing.py             ← 新增：Langfuse client/handler、turn_trace、update_trace_metadata、trace_span、flush
app/llm.py                 ← ChatOpenAI 加 stream_usage=True
app/agent/graph.py         ← 编译时挂 CallbackHandler（启用时）
app/agent/streaming.py     ← turn_trace 包裹；done 带 turn_id；stream_resume 带原 turn_id/user_id
app/agent/nodes.py         ← confidence_gate 改确定性 evidence_confidence；检索/闸门打 trace span；
                             写入 retrieval_snapshot；classify_intent 写 trace metadata；resolve_coreference 清快照
app/agent/state.py         ← ChatState 加 retrieval_snapshot
app/agent/deps.py          ← 移除 assess 依赖（不再有节点调 LLM 自评）
app/agent/react.py / tools/runner.py
                           ← TurnArtifacts 加 retrieval_snapshot；agent 节点把它带回 state
app/rag/confidence.py      ← 新增：evidence_confidence 计算（纯函数）
app/rag/evidence.py        ← 新增 snapshot_hits(hits, limit)
app/rag/gate.py            ← 保留 assess_evidence（query_faq 工具与评估用）；不改其语义
app/rag/low_confidence.py  ← record_low_confidence 接受 retrieved_chunks / user_feedback
app/rag/retrieval.py       ← retrieve() 包 trace_span（只在活跃 turn trace 内生效）
app/rag/build.py           ← 新增 add_reviewed_chunk：审核通过的 FAQ 走 ch03 落库流程
app/repositories/low_confidence.py
                           ← insert_low_confidence 支持 retrieved_chunks / user_feedback
app/repositories/review_queue.py  ← 新增
app/repositories/eval_runs.py     ← 新增
app/repositories/knowledge.py     ← 按 (category, questions, answer) 查重 / 删除 pending 辅助
app/flywheel.py            ← 新增：后台轮询 worker + 单条处理
app/prompts/flywheel.py    ← 新增：标准化 / 查重 Prompt 与结构化输出模型
app/routers/feedback.py    ← 新增：POST /api/feedback
app/routers/review.py      ← 新增：待审队列列表/详情/通过/驳回
app/routers/eval_runs.py   ← 新增：GET /api/eval/runs
app/schemas.py             ← FeedbackRequest / ReviewApproveRequest
app/models.py              ← ReviewQueue / EvalRun / LowConfidenceQuestion 两列
app/main.py                ← 挂路由、/admin 静态页、lifespan 启停 flywheel worker 与评估调度、tracing flush
scripts/cost_by_intent.py          ← 新增
scripts/calibrate_evidence_confidence.py ← 新增
eval/run_eval_pipeline.py          ← 新增（CLI --manual + run_round）
eval/run_ch09_eval.py              ← 新增（验收脚本）
eval/ch09_flywheel_samples.jsonl   ← 新增（标注样例）
static/admin.html          ← 新增（Vibe Coding）
```

依赖方向保持单向：`tracing` 不 import `agent` / `rag`；`routers/` 不被下层 import；`flywheel` 只依赖 prompts、llm、repositories、models、tracing（不依赖 routers）。

### 4.2 一轮请求的数据流（新增部分用 ★）

```
POST /api/chat
  └ _turn_dep（不变：写 user、上下文、tool_snapshot…）
  └ stream_turn
      └ ★ turn_trace(user_id, conversation_id=str, turn_id, input=user_message)
          └ graph.astream（编译时挂了 Langfuse CallbackHandler）
              resolve_coreference ★ 清空 candidates / citations / retrieval_snapshot
              classify_intent ★ 写 trace metadata: intent, intent_confidence
              retrieve_knowledge ★ 检索 span + retrieval_snapshot
              acquire_order / retrieve_policy ★ 检索 span + retrieval_snapshot
              confidence_gate ★ evidence_confidence 判定；低分 → 落池（带 retrieved_chunks）+ 兜底
              agent ★ 工具(TOOL span，含 query_faq 快照回带) / LLM(GENERATION span，含 usage)
              finalize_log
          └ finally：★ 根 span 记录 output；断连也走（aclosing）
      └ done 事件 ★ 带 turn_id
```

---

## 5. 可观测性（Langfuse）

### 5.1 配置与启用

`app/config.py` 新增（对应 `.env.example` 已有三项）：

```python
langfuse_base_url: str = ""
langfuse_public_key: str = ""
langfuse_secret_key: str = ""
```

**启用条件**：三项都非空。缺任一项，整个 tracing 变成 no-op：不建 client、不挂 handler、`turn_trace` 等只做透传。业务代码不感知是否启用。

**构造 client 必须显式传参**（`Langfuse(public_key=settings.langfuse_public_key, secret_key=..., base_url=settings.langfuse_base_url)`）：pydantic-settings 读 `.env` 不会写进 `os.environ`，靠 SDK 读环境变量会拿不到值。

### 5.2 新模块 `app/tracing.py`

所有函数**尽力而为**：内部捕获 SDK 异常只 log warning，绝不把 tracing 故障抛进对话主路径。

- `tracing_enabled() -> bool`
- `get_langfuse_handler() -> CallbackHandler | None`：启用时懒创建单例 `CallbackHandler()`（SDK v3+ handler 无构造参数；client 由 `get_client()` 单例提供，`Langfuse(...)` 构造即注册）。
- `turn_trace(*, user_id, conversation_id, turn_id, input=None)`：上下文管理器（同步 `with`，在 async 生成器里用）。启用时：
  - 外层 `propagate_attributes(user_id=user_id, session_id=str(conversation_id), trace_name="chat_turn")`；
  - 内层 `client.start_as_current_observation(as_type="span", name="chat_turn", input=input, metadata={"conversation_id": conversation_id, "turn_id": turn_id})`；
  - 把根 span 句柄与 metadata 字典存入模块级 ContextVar（`_trace_ctx`）；退出时把 `output`（可选）写上并结束 span；finally 重置 ContextVar。
  - `stream_turn` / `stream_resume` 用 `with turn_trace(...)` 包住 `async with aclosing(_stream_graph(...))`；客户端断连导致 `aclose()` 时也正常退出上下文。
- `update_trace_metadata(**fields)`：无活跃 trace 或未启用 → no-op；否则合并进内存 metadata 字典并 `root_span.update(metadata=merged)`（**必须传完整字典**：SDK 的 update 会覆盖该 key）。
  - 调用点：`classify_intent` 成功与 fail-open 分支都写 `intent`（八类中文值）、`intent_confidence`；`confidence_gate` 写 `gate_status`、`evidence_confidence`（非知识类路径时省略或 None）；`confirm_ticket` 写 state 里已有的 `intent` / `intent_confidence`（resume 流也能按意图归类）。
- `trace_span(name, input=None, *, metadata=None)`：上下文管理器。**仅当存在活跃 `turn_trace`** 时才创建 `client.start_as_current_observation(as_type="span", ...)`；否则 no-op。退出时若传入 `output_fn` 或 `span.update(output=...)` 可写 output；异常时标 `level="ERROR"` 并重抛。返回的 span 对象在 no-op 时是哑对象（`update` 空实现）。
  - `app/rag/retrieval.py::retrieve` 包一层：`input={"question", "strategy", "top_k", "category"}`；output 为 Top 命中的精简列表 `[{chunk_id, section_path, question, answer, score, rerank_score}]`（answer 截断 300 字，防 trace 过大）。
  - `confidence_gate` 包一层 `evidence_confidence` span：input 为命中的 `[{chunk_id, rerank_score}]`，output 为 `{score, top1, effective_count, count_score, margin, threshold}`。
- `flush_tracing()`：lifespan 关闭时 best-effort `client.flush()`。

### 5.3 图编译挂回调

`app/agent/graph.py::build_graph(deps, checkpointer)`：

```python
graph = builder.compile(checkpointer=checkpointer)
handler = get_langfuse_handler()
if handler is not None:
    graph = graph.with_config({"callbacks": [handler]})
return graph
```

- 仅编译时调用一次工厂（每个编译后的图一份 handler；启用时 handler 内部共享全局 client）。
- 测试用 `InMemorySaver` 调 `build_graph` 时，`tests/conftest.py` 的 autouse fixture 保证 tracing 关闭（`settings.langfuse_*` 置空或 monkeypatch `tracing_enabled` 为 False），单测不会发任何网络请求；另用假 handler 测「启用时挂上」的分支。

### 5.4 一轮请求的 trace 树

实测嵌套关系（CallbackHandler 产生的 span 会挂在当前 OTel 上下文里）：

```
chat_turn（SPAN，根：input=用户消息，metadata={conversation_id, turn_id, intent, intent_confidence, gate_status, evidence_confidence}）
└ LangGraph（CHAIN）
  ├ resolve_coreference（CHAIN）→ 其内部 LLM（GENERATION：input=prompt，output=结构化结果，usage）
  ├ classify_intent（CHAIN）→ LLM GENERATION
  ├ retrieve_knowledge（CHAIN）
  │   └ retrieve（SPAN：input=查询/策略/top_k，output=Top 命中原文+分数）
  ├ confidence_gate（CHAIN）
  │   └ evidence_confidence（SPAN：input=候选分数，output=各信号+总分）
  ├ agent（CHAIN）→ LLM GENERATION（流式，带 usage）/ TOOL（工具名、入参、结果）
  │      └ query_faq 内的 retrieve（SPAN）
  └ finalize_log（CHAIN）
```

- 节点名 = 图节点名；prompt 在 GENERATION 的 input（ChatOpenAI 回调捕获消息列表）；耗时取各 span 的 latency；token 在 GENERATION 的 usage。
- 工具调用由 `engine.execute` 里的 `tool.ainvoke` 走 LangChain 回调产生 TOOL observation；MCP 工具同样适用（langchain-mcp-adapters 返回的 BaseTool）。实现后用 `--case trace` 验证真实树。

### 5.5 意图 metadata 与成本控制

- `classify_intent` 拿到结果后（包括 fail-open 的「其他/0.0」）调用 `update_trace_metadata(intent=..., intent_confidence=...)`。
- 根 span metadata 是 trace 级 metadata 的落点（Observations API 读根 span 的 metadata 即得）。
- 成本统计见 §6（Observations API v2 按 trace 归并）。

### 5.6 token usage

- `app/llm.py::get_chat_model` 构造 `ChatOpenAI(..., stream_usage=True)`。
- 影响面：所有用 `get_chat_model` 的地方（意图、指代、Agent 流式、工具内 LLM、摘要、评估等）流式时都会请求 usage；非流式请求不受影响。
- 实现时用真上游跑一条 `chat` 请求验证 generation span 的 usage 非零；若上游拒绝 `stream_options` 或 usage 恒为 0，**停下向用户报告**，不自作主张改用估算或换方案。

### 5.7 边界与失败处理

- Langfuse 不可达 / 超时：SDK 异步批量导出失败只影响 tracing 自身；tracing 函数全部 try/except 吞掉 SDK 异常并 warning，**不得**让对话报错或变慢（客户端初始化只在启用时发生一次）。
- 断连：`aclose()` 走 `turn_trace` 的 finally，已产生的 span 照常结束导出。
- 后台摘要 / 评估脚本 / 校准脚本里的 LLM 调用不在 `turn_trace` 上下文内 → 不产生聊天 trace（`trace_span` 也只在活跃 turn_trace 内生效）。如需排查这些任务看日志。
- 中断流 resume：根 span 名仍为 `chat_turn`，input 记为 `{"resume": decision}`，user_id 取请求里的 `user_id`；`turn_id` 用检查点 state 里的原轮编号。

---

## 6. 按意图的 token 花销统计

新脚本 `scripts/cost_by_intent.py`（`uv run python -m scripts.cost_by_intent`）：

- 参数：`--days N`（默认 7）或 `--from/--to`（ISO 时间）。鉴权用 `settings.langfuse_public_key/secret_key/base_url`（Basic auth：username=public key，password=secret key；实测可用）。
- 数据获取：`GET {base_url}/api/public/v2/observations`，参数 `fields=core,basic,usage,metadata,trace_context`、`limit=1000`、按 `meta.cursor` 翻页，过滤时间范围 `fromStartTime/toStartTime`（按 OpenAPI 参数名，实现时以 `/api/openapi.yaml` 为准）；用 `httpx.AsyncClient`。
- 归并口径：
  1. 按 `traceId` 分组；从 `isRootObservation=true`（或 `parentObservationId is null`）的根 observation 的 `metadata.intent` 取意图（缺失归为「未知」）。
  2. 对该 trace 内所有 `type=GENERATION` 的 observation 累加 `usageDetails`（input/output/total，缺 total 用 input+output）与 `totalCost`（缺省 0）。
  3. 输出每意图：`请求数（trace 数）`、`input tokens`、`output tokens`、`total tokens`、`cost`、`平均 total tokens/请求`，按 total tokens 降序打印；另输出各意图占比，一眼看出哪类最烧钱。
- 纯 stdlib + httpx；不写库、不建表。未配置 Langfuse 时打印提示并退出码 1。

---

## 7. 证据置信度与闸门

### 7.1 信号与公式（`app/rag/confidence.py`，纯函数）

```python
@dataclass(frozen=True)
class EvidenceConfidence:
    score: float              # 0..1
    top1: float
    top2: float
    effective_count: int
    count_score: float
    margin: float
    threshold: float
```

输入 `hits: Sequence[RetrievedChunk]`：

1. `scores = [h.rerank_score for h in hits if h.rerank_score is not None]`（保持检索返回顺序）。
   - 无 `scores`（无候选或重排降级），或 `scores[0] <= 0`（精排分为 0）：`score=0.0`、信号全 0。
2. `top1 = scores[0]`；`top2 = scores[1] if len(scores) >= 2 else 0.0`。
3. `effective_count` = `scores` 中 `>= top1 * 0.5` 的条数（含 top1 本身）。
4. 常量（模块级，带注释）：
   - `EVIDENCE_COUNT_RATIO = 0.5`
   - `EVIDENCE_COUNT_CAP = 3`
   - `W_TOP1 = 0.5`、`W_COUNT = 0.25`、`W_MARGIN = 0.25`
5. 归一：
   - `count_score = min(effective_count, 3) / 3`
   - `margin = min(max((top1 - top2) / top1, 0.0), 1.0)`（`top1 <= 1e-9` 时 `0.0`；只有一条证据时 `top2=0` → margin=1）
   - `score = min(max(0.5*top1 + 0.25*count_score + 0.25*margin, 0.0), 1.0)`
6. 阈值 `threshold = settings.evidence_confidence_threshold`；**`score >= threshold` 判过**。

### 7.2 闸门行为（`Nodes.confidence_gate`）

顺序与位置完全不动：`retrieve_knowledge` / `retrieve_policy` → `confidence_gate` → `agent` / `fallback_reply`。

- `retrieval_error`：原样返回 `gate_status="error"`（不写池、不算分）。`stage` 发 `gate="error"`。
- `refund_order` 且 `hits` 非空：**ch06 规则不变**——直接 `gate_status="ok"`（退款政策证据交给 Agent 结合订单事实判断），不算 `evidence_confidence`。
- 其余（知识类）：
  - `hits` 为空 → `gate_status="not_found"`，`reason="hybrid_rerank 无命中"`；写池 `source="retrieval_low_conf"`，`retrieved_chunks=[]`（检索过但空，区别于「没走检索」的 NULL）；回 `REFUSAL_REPLY`。
  - 计算 `EvidenceConfidence`；`score < threshold` → `gate_status="refused"`，`gate_reason` 形如
    `evidence_confidence=0.412 < 阈值 0.520（top1=0.310, 有效证据=2, 分差=0.342）`；写池 `source="retrieval_low_conf"`，`retrieved_chunks=snapshot_hits(hits, low_confidence_snapshot_top_n)`，`reason=gate_reason`；回 `REFUSAL_REPLY`。
  - `score >= threshold` → `gate_status="ok"`，`gate_reason` 记录同样格式的分数串；`build_citations` / `render_evidence` / SSE `citations` 与现在一致。
- `stage("confidence_gate", gate=..., candidates=..., evidence_confidence=<float|None>)`（新增可选字段，不破坏既有评估断言）。
- 调 `update_trace_metadata(gate_status=..., evidence_confidence=...)`；`trace_span` 记信号明细。
- **不再调 LLM 自评**：`confidence_gate` 不再用 `AgentDeps.assess`，该依赖字段与默认装配一并移除；`tests/agent_fakes.py` 与相关用例改断言新闸门。
- `app/rag/gate.py::assess_evidence` 保留原样：`query_faq` 工具路径（Agent 在问知识类问题时可能调）与 ch04 评估脚本继续用它，`self_check` / `retrieval_low_conf` 两种 source 语义不变。

### 7.3 校准（不拍脑袋定阈值）

脚本 `scripts/calibrate_evidence_confidence.py`：

1. 复用 `eval/rag_bench.jsonl` 40 题（`answerable=true` 34 题为正例，`false` 6 题为负例）与 plan 缓存（缺失时调用 `build_query_plan` 并写回 `eval/.cache/query_plans.jsonl`）。
2. 每题跑 `retrieve(query, strategy=Strategy.HYBRID_RERANK, top_k=10, category=..., plan=...)`，用 §7.1 算 `score`。
3. 阈值候选 0.00→1.00 步长 0.01；对每个阈值算：
   - `TPR = 通过的负例? 否`：正例通过率 = 正例中 `score >= t` 的比例；`FPR` = 负例中 `score >= t` 的比例；
   - `Youden J = TPR - FPR`；并列时优先 FPR 更低（更愿意拦负例），再并列取更高阈值（更保守）。
4. 输出选定阈值、`34 正 / 6 负` 的混淆矩阵（通过/拦截 × 正/负）、分桶（A/B/C/D/E）通过率、以及全阈值扫描表前若干行；写 `eval/results/ch09-confidence-calibration.json`（已 gitignore）并打印到终端。
5. 结果落地：`app/config.py` 的 `evidence_confidence_threshold` 默认值与 `.env.example` 的 `EVIDENCE_CONFIDENCE_THRESHOLD` 写成校准值（实现期初始占位 0.5，校准 Task 必须替换为实测值），校准矩阵写入 `dev-notes/ch09.md` 与本 spec 的实现备注；若校准显示正负例仍不可分（如任一阈值 J ≤ 0），任务里如实记录并停下来向用户报告，不硬凑数字。
6. 依赖：Ollama + Milvus + MySQL + 重排模型；无 CUDA 机器用 `RERANK_DEVICE=cpu` 跑。脚本可重复跑、只读知识库。

### 7.4 错误边界

- `retrieve` 抛错 → `retrieval_error`（与现在一致），闸门 outcome `error`，不写池。
- `rerank_score` 缺失（降级）：`compute_evidence_confidence` 返回 score 0（按 refused 处理，写池 reason 注明无精排分）。
- 写池是兼容壳既有规矩：best-effort、2s 超时、失败只 warning，不把「拒答」变成「工具故障」。

---

## 8. 三入口入池与召回快照

### 8.1 快照格式

`app/rag/evidence.py::snapshot_hits(hits, limit) -> list[dict]`（纯函数）：

```json
[
  {
    "chunk_id": 12,
    "section_path": "配送与运费|运费标准",
    "question": "运费怎么算？",
    "answer": "订单实付满 99 元免运费……",
    "score": 0.031,
    "rerank_score": 0.412
  }
]
```

- 取 `hits[:limit]`，`limit = settings.low_confidence_snapshot_top_n`（默认 5）；`answer` 原样（不截断——审核要看原文；仅 trace span 里的 output 截断 300 字）。
- 没走检索：`retrieved_chunks = None`（DB NULL）。
- 检索跑了但零命中：`[]`。

### 8.2 三入口

| 入口（`source`） | 触发点 | `retrieved_chunks` |
|---|---|---|
| `retrieval_low_conf` | 知识类 `confidence_gate`：`not_found` 或 `evidence_confidence < 阈值` | `[]`（无命中）/ `snapshot_hits(hits)` |
| `self_check` | `query_faq` 工具路径自评 `useful=false`（`assess_evidence` 返回 refused、source=self_check） | `snapshot_hits(decision.hits)` |
| `user_feedback` | `POST /api/feedback` 且 `rating="down"` | 检查点 `retrieval_snapshot`（尽力回捞，§8.4） |

- `query_faq` 的 `not_found` 分支：`source="retrieval_low_conf"`（沿用现状）、`retrieved_chunks=[]`。
- `record_low_confidence(...)` 新增关键字参数 `retrieved_chunks: list[dict] | None = None`；`ALLOWED_SOURCES` / 仓储 `_ALLOWED_SOURCES` 加 `"user_feedback"`；仓储 `insert_low_confidence` 落 JSON 列。

### 8.3 数据模型与仓储

`sql/06_schema.sql` 已应用（前置）：`low_confidence_questions` 加 `retrieved_chunks JSON NULL`、`matched_review_id BIGINT UNSIGNED NULL`（FK→`review_queue.id` ON DELETE SET NULL，索引 `idx_matched_review_id`）。

`app/models.py::LowConfidenceQuestion`：
- `retrieved_chunks: Mapped[list | None] = mapped_column(JSON, nullable=True)`
- `matched_review_id: Mapped[int | None] = mapped_column(BIGINT_ID, ForeignKey("review_queue.id", ondelete="SET NULL"), nullable=True)`
- `__table_args__` 增加 `Index("idx_lcq_matched_review_id", "matched_review_id")`（ORM 索引名与 SQLite 兼容：SQLite 索引名全局唯一，不能与已有 `idx_created_at` 撞名；MySQL DDL 里索引名保持 `idx_matched_review_id`）。

### 8.4 👎 后端接口与检查点回捞

**State 侧**：
- `ChatState` 新增 `retrieval_snapshot: list[dict] | None`。
- `resolve_coreference`（每轮入口）返回清空字段：`candidates: []`、`citations: []`、`retrieval_snapshot: None`、`retrieval_error: None`（防上一轮串到这一轮；退款/知识路径随后会重新写入）。
- `retrieve_knowledge` / `retrieve_policy`：检索成功后返回 `retrieval_snapshot = snapshot_hits(hits, limit)`（空结果 `[]`；失败的 error 分支保持 `None` 或 `[]`？取 `None`：没成功拿到检索结果，不冒充「没检索」——按 `retrieval_error` 分支不覆盖快照，入口清空后即 None）。
- `app/tools/runner.py::TurnArtifacts` 加 `retrieval_snapshot: list[dict] | None = None`；`query_faq` 每次检索完成后写入 `artifacts.retrieval_snapshot = snapshot_hits(hits, limit)`（ok / refused / not_found 都写，not_found 为 `[]`）。
- `react.py` 的 `agent` 节点结束时：若 `artifacts.retrieval_snapshot is not None`，把 `retrieval_snapshot` 一并放进节点返回的 state 更新；否则不返回该键（保留知识/退款路径已写入的快照）。`confirm_ticket` 续跑同样走 agent 续跑，不覆盖已有快照。

**接口** `POST /api/feedback`（`app/routers/feedback.py`，请求模型 `FeedbackRequest`）：

```json
{"conversation_id": 1, "user_id": "u1", "turn_id": "服务端done返回的turn_id", "rating": "down", "question": "用户问题原文"}
```

- 校验：`rating` 只接受 `"up" | "down"`；`question` 去空白后不能空（400）。
- 归属：`get_for_user(session, conversation_id, user_id)` 为 None → 404「会话不存在」。
- `rating="up"` → 直接返回 `{"recorded": false}`，不写池（👍 仍由前端本地记录）。
- `rating="down"`：
  1. 尝试读检查点：`graph.aget_state({"configurable": {"thread_id": str(conversation_id)}})`；异常只 warning，不影响落池（快照留空）。
  2. `state_match = state 存在且 state.values.get("turn_id") == req.turn_id`。
  3. `raw_question = state.values.get("user_message")` if state_match 且非空，否则 `req.question.strip()`。
  4. `snapshot = state.values.get("retrieval_snapshot")` if state_match 且为 list → 按传入原样存（`[]` 或快照）；否则 `None`（turn 对不上 / 该轮没走检索）。
  5. `insert_low_confidence(session, conversation_id=..., raw_question=raw_question, source="user_feedback", reason="用户反馈未解决（👎）", retrieved_chunks=snapshot)`；DB 失败 → 503。
  6. 返回 `{"recorded": true, "pool_id": id}`。
- 幂等：不加服务端去重（前端点一次锁一次；如果重复落池，流水线查重会把同一问题累加进同一条 review_queue）。

**SSE `done` 带 `turn_id`**：
- `_stream_graph` 的 `done` payload 增加 `"turn_id": turn_id`。
- `stream_resume`：`ResumeTurn` 增加 `user_id` 与 `turn_id`（`_resume_dep` 从 `snapshot.values.get("turn_id")` 取原轮编号；缺失时退回 `resume-<uuid>`），使 resume 后的 `done` 也带原轮 turn_id，👎 回捞对得上；根 span 的 user_id 也用它。

**前端**（Vibe Coding 阶段做）：`turn` 对象保存 `done.payload.turn_id`；点 👎 时在保存 localStorage 的同时 `fetch("/api/feedback", {method:"POST", ...})`（`conversation_id` 取 `activeConversationId`，`user_id`、`turn_id`、`rating:"down"`、`question: turn.question`）；请求失败不阻断页面、不影响「已反馈」锁定。

---

## 9. 飞轮流水线

### 9.1 后台 worker（`app/flywheel.py`）

- 类 `FlywheelWorker(session_factory, model_factory, *, poll_interval, batch_size, timeout)`：`start()` 起 asyncio 后台任务，`stop()` 取消并等待退出（Swallow CancelledError）；lifespan 启动时 `start()`（`settings.flywheel_enabled` 为真时），关闭时在**引擎 dispose 之前** `await worker.stop()`。
- 循环：每 `flywheel_poll_interval_seconds`（默认 3s）执行 `process_pending_once()`：
  - 查 `low_confidence_questions WHERE matched_review_id IS NULL ORDER BY id`（取足够覆盖 batch 的行数，Python 侧跳过仍在冷却期的行）；取前 `flywheel_batch_size`（默认 5）条未冷却行逐条处理。
  - 单条处理见 9.2–9.4；处理完立即进入下一条；无待处理行就 sleep 到下一轮。
- 测试友好：`process_pending_once` / `process_row` 是独立纯异步函数，可注入 `session_factory`、`model_factory`（返回假模型）直接驱动；conftest autouse fixture 将 `settings.flywheel_enabled=False`，现有 lifespan 测试不会起真 worker。

### 9.2 标准化（Prompt：`app/prompts/flywheel.py`）

- 结构化输出 `GapNormalization`（`with_structured_output(..., method="function_calling")`，沿用全仓习惯）：
  - `normalized_question: str`（必填，标准 FAQ 式一句话问法）
  - `suggested_answer: str`（必填，示例答案草稿，备查）
- 输入构造 `render_normalize_input(row)`：用户原话、入池来源（`source`）、`reason`；若 `retrieved_chunks` 非空，附上 Top 3 片段参考（question / answer 各截断 300 字、带 score）。
- Prompt 约束：
  - 标准问题：去掉情绪与口语冗余，保留商品/型号等关键实体词，不改变原意、不扩大问题；订单号、手机号等个人数据不必保留（标准化问题描述的是知识缺口，不是工单）；一条问句，不带「请问」等客套。
  - 示例答案：只作备查草稿；有参考片段时以片段为据、不超出片段；无片段时给通用草稿、不编造具体数字/时效/政策条款；不确定时在答案里写「待人工补充依据」。
- 超时 `flywheel_llm_timeout_seconds`（默认 15s）；空白输出视为失败。

### 9.3 查重与归并

- 取待审候选：`review_queue WHERE review_status='待审' ORDER BY id LIMIT flywheel_dedupe_candidate_limit`（默认 100，新增配置）；字段 `id, normalized_question`。
- 无候选 → 直接按新问题入队（不调查重模型）。
- 有候选 → 结构化输出 `GapDedupe`：
  - `is_duplicate: bool`
  - `matched_id: int | None`（**只能**从候选列表里选）
- Prompt 约束：判断新问题与候选中是否「同一个意思/同一知识缺口」；同义改写、口语 vs 书面都算重复；只是相关或同主题但不同问题不算；必须返回候选里的整数 id，没有就 `is_duplicate=false, matched_id=null`。
- 校验：`is_duplicate=true` 且 `matched_id` 不在候选 id 集合里 → 当作「不重复」（记 warning，防模型幻觉给的 id 合并到不存在/错误行）；`is_duplicate=false` → 新问题（忽略 matched_id）。
- 落库（LLM 调用**之后**，一个短事务；`app/repositories/review_queue.py`）：
  - 命中重复：`UPDATE review_queue SET occurrence_count = occurrence_count + 1 WHERE id = matched_id`；`UPDATE low_confidence_questions SET matched_review_id = matched_id WHERE id = row_id`；commit。
  - 新问题：`INSERT review_queue(normalized_question, ai_suggested_answer, occurrence_count=1, review_status='待审')` 拿 id；`UPDATE low_confidence_questions SET matched_review_id = new_id WHERE id = row_id`；commit。
  - 两条写同一事务，任一步失败整体回滚（`matched_review_id` 保持 NULL 下轮重试）。
- 并发说明：单进程单 worker 顺序处理，无并发查重竞态；不以「唯一键」防重（DDL 没有）；若有第二个进程并发跑，可能多出一行重复，属已知接受边界。

### 9.4 失败与重试

- 模型超时/异常/结构化解析失败/DB 异常：log warning，`matched_review_id` 留 NULL；内存冷却 `attempts[row_id]` 指数退避（`min(10 * 2**(attempts-1), 300)` 秒），到点后下一轮轮询重试；成功后清掉该行冷却记录；进程重启冷却清空（下轮即重试）。
- 单条失败不影响批内其他行；循环本身异常只 log，不让后台任务死掉。
- 不落额外状态表（DDL 没有；表结构不改）。

---

## 10. 待审队列审核与知识库写入

### 10.1 数据模型与仓储

`app/models.py`：

- `ReviewQueue`（`review_queue`）：`id` BIGINT_ID PK；`normalized_question` String(512) not null；`ai_suggested_answer` Text；`occurrence_count` Integer default 1；`review_status` Enum("待审","通过","驳回") default "待审"；`approved_answer` Text；`created_at` DateTime server_default now；`updated_at` DateTime server_default now / onupdate now。索引名 ORM 侧用 `idx_review_queue_status`（避免 SQLite 与 `idx_status` 撞名；MySQL DDL 里是 `idx_review_status`）。
- `EvalRun`（`eval_runs`）：`id` BIGINT_ID PK；`triggered_by` Enum("定时","手动") default "定时"；`dataset_size` Integer not null；`metrics` JSON not null；`created_at` DateTime server_default now。ORM 索引名 `idx_eval_runs_created_at`（同上，MySQL DDL 里是 `idx_created_at`）。
- 中文 ENUM 一律 Python 侧 `default=`（沿用 `models.py` 现有规矩）。

仓储 `app/repositories/review_queue.py`（写函数自带 commit）：
- `list_queue(session, status: str | None = None, limit=100)`：按 `id` 倒序（新在前）；status 为空返回全部。
- `get_gap(session, gap_id)`。
- `list_merged_raw(session, gap_id)`：`low_confidence_questions WHERE matched_review_id = gap_id ORDER BY id`。
- `create_gap(session, normalized_question, ai_suggested_answer) -> int`。
- `increment_occurrence(session, gap_id) -> None`。
- `mark_approved(session, gap_id, approved_answer, *, normalized_question: str | None = None)`；`mark_rejected(session, gap_id)`。
- `count_by_status(session)`（管理页可选展示计数）。

### 10.2 审核 API（`app/routers/review.py`）

| 方法/路径 | 行为 |
|---|---|
| `GET /api/review/queue?status=待审` | 列表：`{"items":[{id, normalized_question, ai_suggested_answer, occurrence_count, review_status, approved_answer, created_at, updated_at}]}`；`status` 为空返回全部；非法值 400 |
| `GET /api/review/queue/{id}` | 单条 + `raw_questions`: `[{id, raw_question, source, reason, retrieved_chunks, created_at}]`（来自 `matched_review_id=id`）；不存在 404 |
| `POST /api/review/queue/{id}/approve` | body `{normalized_question?: str, approved_answer: str}`；`approved_answer` 去空白必填（否则 400），`normalized_question` 若给则非空且 ≤512；仅 `待审` 可操作（否则 409）；执行 §10.3；成功返 `{id, review_status: "通过", chunk_id, vector_id}`；落库失败 502（状态保持 待审） |
| `POST /api/review/queue/{id}/reject` | 仅 `待审` 可操作（否则 409）；置 `驳回`；返 `{id, review_status: "驳回"}` |

### 10.3 通过 → ch03 落库流程（`app/rag/build.py::add_reviewed_chunk`）

新函数 `add_reviewed_chunk(session_factory=None, *, question: str, answer: str, embedder=None, store=None) -> tuple[int, str]`（返回 `(chunk_id, vector_id)`）：

- 固定块属性（与 ch03 FAQ 落库同形）：
  `ChunkDraft(category="人工审核", questions=question, answer=answer, section_path=None, content_type="faq", is_key_clause=False)`；向量文本仍用 `vector_text(category, questions, answer)`（ch03 唯一口径）。
- 精确去重：按 `(category, questions, answer)` 查 `knowledge_chunks`：
  - 已有且 `vectorize_status='done'` → 直接返回该行 `(id, vector_id)`（幂等，重复点通过不插重复块）；
  - 已有 `pending` → 复用它继续向量化；
  - 没有 → `insert_single_chunks` 插一条 `pending`。
- 向量化：取该 pending 行的 `ChunkRow` → `embedder.embed_documents([vector_text(...)])` → `store.upsert([VectorDocument(id=row.id, vector=vec, text=..., category=..., content_type=...)])` → `mark_vectorized(session, [(row.id, str(row.id))])`；**与 ch03 相同的顺序**（upsert 成功后再置 done）。
- 失败清理：本次新插的 pending 行在嵌入/upsert 失败时用 `delete_chunks_by_ids` 删掉后重抛（不留下永不完成的垃圾 pending）；复用旧 pending 行失败时不删（留给 `build_knowledge --vectorize-only` 续做）。
- `insert_single_chunks` / `vectorize` 原语与注入点沿用 ch03 单测写法（假 embedder / 假 vector store / SQLite 内存库），单测不打 Ollama/Milvus。
- 审核通过后再次提问：新块进 MySQL + Milvus，走正常 hybrid_rerank 检索；`--case loop` 验收回答不再兜底。若新块仍过不了置信度阈值，排查问题/答案文案与检索分数并在评估中记录，不私自调低阈值。

---

## 11. 后台管理页（Vibe Coding，不进 TDD / code review）

- `GET /admin` → 返回 `static/admin.html`（`app/main.py` 新增 FileResponse 路由，同 `/`）；零依赖单文件，风格与 `static/index.html` 一致。
- 页面两区块：
  1. **待审队列**：表格列出 `待审` 的标准化问题、出现次数、示例答案摘要、操作按钮（通过/驳回）。点一行展开详情（或侧栏）：
     - 归并进来的用户原话列表（原话、来源 badge、原因、时间）；
     - 每条原话的召回片段快照（章节 / 问 / 答 / score / rerank_score），为空显示「该轮无检索快照」或「检索无命中」；
     - 审核表单：可编辑标准化问题、可编辑核准答案（默认填 `ai_suggested_answer`），「通过」调 approve、「驳回」调 reject；成功后刷新列表、失败显示错误信息不静默。
     - 可切换查看 `待审/通过/驳回` 状态（用 `?status=` 参数）。
  2. **评估趋势**（§12.3）：见 12.3。
- 实现走前端 Vibe Coding：用户描述效果 → 直接改 `static/admin.html`；验证用 Node 最小 DOM 桩驱动页面真实脚本（验行为）+ Chrome 无头截图读图（验视觉），同 ch01 手法。

---

## 12. 自动化评估流水线

### 12.1 每轮流水线（`eval/run_eval_pipeline.py`）

- 复用：
  - 数据集：`eval/rag_bench.jsonl` 40 题（34 `answerable=true` + 6 负例）；
  - 计划缓存：`eval.run_rag_bench.load_items` / `load_plan_cache` / `build_plans`（同一份 `eval/.cache/query_plans.jsonl`）；
  - 检索：`app.rag.retrieval.retrieve(Strategy.HYBRID_RERANK, top_k=10)`；
  - 指标函数：`eval.metrics.recall_at_k`、`mrr_at_k`、`claim_faithfulness`；
  - 生成/裁判 prompt 与结构化模型：`eval.run_rag_bench` 里的 `render_system_message`、`FAITH_JUDGE_SYSTEM_PROMPT`、`render_faith_prompt`、`FaithCheck`、`citation_validity` 及 ch04 生成口径（证据 → `assess_evidence` 闸 → 生成 → 裁判判 claim 支持）。
- 每轮步骤（`async def run_round(triggered_by: Literal["定时","手动"], *, session_factory=None, ...) -> RoundResult`）：
  1. 载入 40 题与 plans。
  2. 检索段：40 题各跑一次 `hybrid_rerank`；对 34 道可答题用 `parse_expected` 算 `r1/r3/r5/r10/mrr` 并求均值。任一卷题检索异常 → 本轮失败（不写表）。
  3. 生成段：34 道可答题按 ch04 口径生成并裁判，求平均 `faithfulness`；**不写 `faith_cases`、不落低置信度池**（无副作用，只算分）；任一题检索/闸门/生成/裁判失败 → 本轮失败（不写表）。
  4. 组装 `metrics = {"recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr_at_10", "faithfulness"}`（均为 0–1 float，保留 4 位）；`dataset_size = 40`。
  5. 写 `eval_runs` 一行（`triggered_by`, `dataset_size`, `metrics`），返回并打印本轮分数表。
- 失败：抛 `EvalRoundError` 带失败清单；调用方 log warning，不写 `eval_runs`，不打印「成功」。下轮/下次重跑。
- 复用 `eval/run_rag_bench.py` 时不改其既有默认行为（若为复用做小幅抽取/参数化，ch04 的 `--case full` 行为与报告口径必须不变）。

### 12.2 触发与调度

- 手动：`uv run python -m eval.run_eval_pipeline --manual` → `triggered_by="手动"`；打印本轮 metrics 与写入的 eval_run id；退出码 0 成功 / 1 失败。
- 定时：`app/main.py` lifespan 启动 `EvalScheduler`（`app/eval_scheduler.py` 或放在 `eval/run_eval_pipeline.py` 提供类）：`settings.eval_schedule_enabled=True` 时起 asyncio 任务，**先睡一个间隔**（避免每次重启都跑），之后每 `eval_schedule_interval_hours`（默认 24h）调 `run_round("定时")`；异常只 log warning 继续下一轮；关闭时随 lifespan 退出（在引擎 dispose 之前）。
- 不做跨进程互斥；手动与定时可能并发，最坏只是多一条记录。

### 12.3 `eval_runs` 与趋势 API

- 仓储 `app/repositories/eval_runs.py`：`insert_eval_run(session, triggered_by, dataset_size, metrics) -> int`（自带 commit）、`list_eval_runs(session, limit=30)`（按 `id` 倒序取最新 N 条后按时间正序返回）。
- `GET /api/eval/runs?limit=30`（`app/routers/eval_runs.py`）：返回 `{"runs":[{id, triggered_by, dataset_size, metrics, created_at}]}`，按 `created_at` 升序（旧→新）；`limit` 范围 1..100（非法 400）。
- 管理页「评估趋势」区块：
  - 表格每轮一行：时间、触发方式、各指标（两三位小数）；
  - 最新一行相对上一行每个指标显示 ▲/▼ + 差值，**下滑标红**（颜色+符号不单靠颜色）；
  - 每个指标一条零依赖内联 SVG 迷你折线；结合 `runs` 数组渲染；空数据/单轮时显示提示文案。

---

## 13. 配置与文件变更

### 13.1 新增配置（`app/config.py` + `.env.example` 同步；本机 `.env` 填值）

| 配置（字段 / 环境变量） | 默认 | 说明 |
|---|---|---|
| `langfuse_base_url` / `LANGFUSE_BASE_URL` | `""` | Langfuse 自部署地址（本地 `.env` 已填） |
| `langfuse_public_key` / `LANGFUSE_PUBLIC_KEY` | `""` | 项目公钥（`.env.example` 留空） |
| `langfuse_secret_key` / `LANGFUSE_SECRET_KEY` | `""` | 项目密钥（`.env.example` 留空） |
| `evidence_confidence_threshold` / `EVIDENCE_CONFIDENCE_THRESHOLD` | 0.5（校准后替换为实测值） | 知识类闸门阈值 |
| `low_confidence_snapshot_top_n` / `LOW_CONFIDENCE_SNAPSHOT_TOP_N` | 5 | 落池快照条数 |
| `flywheel_enabled` / `FLYWHEEL_ENABLED` | true | 后台轮询 worker 开关 |
| `flywheel_poll_interval_seconds` / `FLYWHEEL_POLL_INTERVAL_SECONDS` | 3.0 | 轮询间隔 |
| `flywheel_batch_size` / `FLYWHEEL_BATCH_SIZE` | 5 | 每轮处理条数 |
| `flywheel_llm_timeout_seconds` / `FLYWHEEL_LLM_TIMEOUT_SECONDS` | 15.0 | 单次标准化/查重 LLM 超时 |
| `flywheel_dedupe_candidate_limit` / `FLYWHEEL_DEDUPE_CANDIDATE_LIMIT` | 100 | 查重候选上限 |
| `eval_schedule_enabled` / `EVAL_SCHEDULE_ENABLED` | true | 评估定时任务开关 |
| `eval_schedule_interval_hours` / `EVAL_SCHEDULE_INTERVAL_HOURS` | 24.0 | 评估间隔小时 |

`.env.example` 每项带中文注释；三项 Langfuse 保持空；数值项写默认值并注明阈值需由校准脚本产出。

### 13.2 文件变更清单

新增：`app/tracing.py`、`app/rag/confidence.py`、`app/flywheel.py`、`app/prompts/flywheel.py`、`app/repositories/review_queue.py`、`app/repositories/eval_runs.py`、`app/routers/feedback.py`、`app/routers/review.py`、`app/routers/eval_runs.py`、`app/eval_scheduler.py`、`scripts/cost_by_intent.py`、`scripts/calibrate_evidence_confidence.py`、`eval/run_eval_pipeline.py`、`eval/run_ch09_eval.py`、`eval/ch09_flywheel_samples.jsonl`、`static/admin.html`。

修改：`app/config.py`、`app/llm.py`、`app/agent/graph.py`、`app/agent/streaming.py`、`app/agent/nodes.py`、`app/agent/state.py`、`app/agent/deps.py`、`app/agent/react.py`、`app/tools/runner.py`、`app/tools/faq.py`、`app/rag/retrieval.py`、`app/rag/evidence.py`、`app/rag/low_confidence.py`、`app/rag/build.py`、`app/repositories/low_confidence.py`、`app/repositories/knowledge.py`、`app/schemas.py`、`app/models.py`、`app/main.py`、`.env.example`、`tests/conftest.py`、`tests/agent_fakes.py`、既有 gate/streaming/repo 测试。

已有：`sql/06_schema.sql`（前置已提交应用）、`deploy/langfuse.md`、`pyproject.toml`/`uv.lock`（langfuse 5.3.0）、`.env.example` 三项 Langfuse、`dev-notes/ch09.md`。

---

## 14. 错误处理与边界

- **Tracing 永远不阻断对话**：所有 tracing 函数 best-effort，SDK 抛错只 warning。
- **闸门**：`retrieval_error` → error 不写池；无命中 → `not_found` 写池 `[]`；分数不足 → `refused` 写池带快照；写池失败只 warning（既有规矩）。
- **👎 接口**：会话不存在 404；参数不合法 400；检查点读取失败降级为快照 NULL 仍落池；落池 DB 失败 503。
- **飞轮 worker**：单条失败退避重试、不写 `matched_review_id`；LLM 返回不存在的 `matched_id` 当新问题；循环异常不退出。
- **审核**：非待审状态操作 409；通过时向量化失败 502 且审核状态保持 待审、新建 pending 行清理掉；重复点通过（状态已通过）409；精确去重保证不重复插知识块。
- **评估**：任一卷题失败整轮不写 `eval_runs`；调度器异常只 warning 等下轮；`EvalSchedule` 先睡后跑，不在启动瞬间打上游。
- **关闭顺序**：lifespan finally：停 flywheel worker → 停 eval scheduler → 写队列 drain → 摘要 drain → 关 RAG → 关检查点 → flush Langfuse → engine dispose（新任务都必须赶在引擎 dispose 前收尾）。
- **测试环境**：conftest autouse 关闭 tracing、关闭 flywheel/eval scheduler，既有单测不打网络/真服务。

---

## 15. 测试与验收

### 15.1 单测（不打真上游、不打真库、不连真 Langfuse / MCP）

- `tests/test_tracing.py`：未配置全 no-op；启用时 `get_langfuse_handler` 返回 handler（monkeypatch 假 client/handler 不联网）；`update_trace_metadata` 合并完整字典；`trace_span` 无活跃 trace 时 no-op；`graph.build_graph` 启用时挂回调 / 关闭时不挂；异常不外泄。
- `tests/test_evidence_confidence.py`：空 hits、单条、多条、top1 为零、margin 截断、有效证据条数边界、阈值等号通过、公式常数。
- `tests/test_agent_retrieval_gate.py` 等既有 gate 测试改造：knowledge 路径 `score >= 阈值` ok、低于阈值 refused + 落池带快照、无命中 not_found + `[]`、检索故障 error、退款路径不变；不再注入 `assess`；`stage` 带 `evidence_confidence`。
- `tests/test_low_confidence*`：仓储/封装接受 `retrieved_chunks`、`user_feedback`；`query_faq` 三条路径（not_found/refused/ok）快照行为；ORM 新列 SQLite 往返；state 每轮清空快照；`agent` 节点带回 query_faq 快照。
- `tests/test_feedback_api.py`：归属 404、👍 不落池、👎 落池（检查点 turn_id 匹配取 state.user_message + 快照、无检索轮次 NULL、turn_id 不匹配 NULL、检查点异常降级仍落池）、空问题 400。
- `tests/test_flywheel_pipeline.py`（假模型 + SQLite 内存库）：标准化入队、查重命中累加 `occurrence_count`、未命中新建、候选为空跳过查重、模型乱给 id 当新问题、LLM/DB 失败不写 `matched_review_id` 并退避、空结果失败。
- `tests/test_review_api.py`：列表/详情（含原话与快照字段）/通过（假 embedder + 假 vector store 走 ch03 落库、chunk 落 MySQL 且 Milvus upsert 被调、状态变通过、写 approved_answer）/驳回/非待审 409/向量化失败 502 且状态仍待审且清理 pending/重复通过 409/幂等 key 已存在不重复插。
- `tests/test_eval_pipeline.py`：注入假检索（返回构造 hits）与假模型，算 metrics 正确、写 `eval_runs`；某题失败整轮不写；`triggered_by` 正确；趋势 API 升序返回与 limit 校验。
- `tests/test_streaming.py` 扩展：`done` 带 `turn_id`；resume 的 done 带原轮 turn_id；`AgentDeps` 无 assess。
- 既有 642 条全部适配后通过（改断言不删有效覆盖）；新增测试总数在 finish 阶段校准进 CLAUDE.md。

### 15.2 校准与标注样例（非单测代码任务）

- 阈值校准：`uv run python -m scripts.calibrate_evidence_confidence`（真检索 40 题；无 GPU 用 `RERANK_DEVICE=cpu`）→ 选定阈值 + 混淆矩阵 + 分桶通过率，写 `.env.example`/config 默认值、dev-notes；记录实际运行数字。
- 标准化/查重 Prompt：`eval/ch09_flywheel_samples.jsonl` 标注样例（口语原话 → 期望标准问题必含关键词；若干同义对期望重复、不同义对期望不重复）；`uv run python -m eval.run_ch09_eval --case flywheel` 打真模型验证（解析率 100%、判重全对或记录偏差并调 Prompt 后复跑）。

### 15.3 `eval/run_ch09_eval.py`（真上游 + 真库 + 真服务）

| case | 验什么 |
|---|---|
| `trace` | 真 HTTP 一轮对话后，用 Observations API v2（按 sessionId=conversation_id 或时间窗）查 trace：有根 span `chat_turn`、`LangGraph`、节点、retrieval 子 span、generation 带 usage，根 metadata 有 `intent` / `intent_confidence` |
| `cost-by-intent` | 打几轮不同意图（如商品咨询、物流、闲聊）→ 调 `scripts.cost_by_intent` 出按意图汇总表，断言包含多意图且 token 求和 > 0、排序输出正常 |
| `loop` | 验收 2+3 全流程：问知识库没有的问题 → 兜底话术 → 等后台 worker 处理 → `GET /api/review/queue` 出现标准化问题 → 详情含原话与 `retrieved_chunks` → `POST approve` 写核准答案 → 再问同一问题不再兜底且回答含核准答案 |
| `feedback` | 验收 4：真实聊一轮拿 `done.turn_id` → `POST /api/feedback` rating=down → 池内出现 `user_feedback` 行且快照符合当轮检索 → 等流水线 → 待审队列出现（或累加）；另一条无检索轮次（闲聊）👎 → 快照 NULL |
| `eval-trend` | 验收 6：真跑 `eval.run_eval_pipeline` 两轮（手动）→ `eval_runs` 至少两行 → `GET /api/eval/runs` 返回按时间升序的分数，可对比 |
| `flywheel` | 15.2 的标准化/查重标注集真上游验证 |

- 前置：MySQL（`sql/06_schema.sql` 已应用）、Ollama、Milvus、两个 MCP Server、Langfuse 自部署、真上游。
- 脚本按现有 eval 脚本惯例：`sys.stdout.reconfigure(encoding="utf-8")`、退出码即结论、不打真服务的前置检查给出清晰报错。

### 15.4 前端验证（Vibe Coding）

- 管理页：Node 最小 DOM 桩驱动 `static/admin.html` 内联脚本（列表渲染、点开详情、点通过/驳回调对应接口、趋势表格与 ▼ 标红），Chrome 无头截图读图验视觉。
- 聊天页 👎 改动：Node DOM 桩验证点击 👎 发起 `/api/feedback` 请求且仍写 localStorage、锁定反馈按钮。

---

## 16. 已定设计决策（改之前先读理由）

| 决策 | 理由 |
|---|---|
| Langfuse 自部署开源版（v4.99.0，VM 上 Docker；`TELEMETRY_ENABLED=false`） | 用户要求链路数据不出自家服务器；前置已部署并冒烟 |
| SDK 5.3.0 + `langfuse.langchain.CallbackHandler` + v4 `propagate_attributes` / span `update(metadata=...)` | Context7 与本地实测的当前 API；v2 写法已不适用 |
| **编译时挂回调** + 自建根 span `chat_turn` 包住 `graph.astream` | 用户明确要求编译时挂一次；实测只有自建根 span 才能让 `intent` 后置写进 trace 级 metadata，且 LangGraph/节点/子 span 正确嵌套 |
| `intent` metadata 在 `classify_intent` 节点内写回根 span | 意图进 trace 用于成本统计；根 span update 传完整字典（SDK 覆盖语义） |
| 按意图 token 统计走 Observations API v2 + 本地按 trace 归并 | Metrics API v2 不支持 metadata 分组，且子 observation 不继承根 metadata（实测） |
| `trace_span` 只在活跃 `turn_trace` 内生效 | 避免评估/校准脚本的检索调用污染 Langfuse 或产生孤立 trace |
| `stream_usage=True` | 流式 generation 需要它才带 usage；真上游验证（不接受则停下问用户） |
| 置信度闸：确定性多信号加权分 + 评估集校准阈值（用户选 A） | ch04 已证单看 top1 不可分；单分数可记录可比较；省掉每轮 LLM 自评的延迟与费用 |
| 知识类不再调 LLM 自评，`self_check` 只在 `query_faq` 工具路径 | 「三个入口」要求保留自评入口；同时去掉知识类双闸的重复开销；退款路径保持 ch06 规则 |
| 权重先验固定（0.5/0.25/0.25）、只校准阈值 | 34 正 6 负样本小，拟合权重易过拟合；阈值校准可复跑、可审计 |
| 校准目标 Youden J、并列优先拦负例 | 宁可多拦一道（兜底+入池可人工补）也不放过答不了的问题 |
| 快照 `retrieved_chunks`：Top 5、原文不截断；无检索 NULL、检索空 `[]` | 审核人要分清「有但没检到」与「没走检索」；原文是其判断依据 |
| 👎 快照回捞读 LangGraph 检查点（用户选 A） | 零新表、利用已有 state；`done` 带 `turn_id` 对齐当轮；每轮入口清空防串轮 |
| 业务轮 query_faq 快照经 `TurnArtifacts` 带回 state | 业务轮也可能走 `query_faq` 检索，不丢这一入口的快照 |
| 飞轮流水线应用内后台轮询（用户选 A） | 要求「问完出现在待审队列」自动发生；轮询重启可续、失败可重试、对话零延迟 |
| 查重只和 `待审` 队列比、模型返回非法 id 当新问题 | 需求原话「和待审队列里已有问题」；防模型幻觉合并到错行 |
| 归并与 `matched_review_id` 同一事务提交 | 避免半截状态导致重复处理或丢失落点 |
| 通过写知识库复用 ch03 原语（`category="人工审核"`, `content_type="faq"`） | 「走 ch03 落库流程」= MySQL pending → BGE-M3 → Milvus upsert → done；不新建平行写路径 |
| 审核通过同步向量化，失败清理新建 pending 行、状态保持待审 | 保证审核页点通过后立即可答（验收 3）；失败可重试且不留垃圾 |
| 管理页无鉴权、`/admin` 静态页 | 沿用系统当前无登录口径；本期只做内部后台 |
| 评估只跑生产策略 `hybrid_rerank` + 生成段同 ch04 口径、不写 faith_cases | 控制每轮时间与成本；保留与 ch04 报告可比性；定时跑不能污染人工台账 |
| 评估任一卷题失败整轮不写表 | 半截数据的趋势线会误导判断 |
| 评估定时器应用内（先睡后跑）+ CLI 手动（用户选 A） | 应用自包含、无需外部 cron；重启不立刻烧上游 |
| 阈值/配置全部进 `.env.example`（Langfuse 密钥留空） | 配置文档单一来源；密码不落仓库（既有硬约束） |

---

## 17. 风险与后续

1. **校准样本小**（6 个负例）：阈值可能偏乐观；保留校准脚本可复跑，验收时用 `--case loop`、ch04/ch05 既有评估复核真实对话表现；若正负不可分（J ≤ 0）如实报告。
2. **新审核块能否过新闸门**：验收 3 依赖新 FAQ 的 rerank 分够高；若被新阈值拦下，按 `--case loop` 的诊断输出排查（不私下调阈值）。
3. **DeepSeek 流式 usage**：若上游不支持 `stream_options.include_usage`，token 列会空——实现时先验证，失败即停下问用户。
4. **VM 资源**：Langfuse 六容器 + Milvus + MySQL 同机（前置部署时约剩 7GB 磁盘）；长期运行需留意 ClickHouse 日志/数据增长；部署文档已记录。
5. **定时评估成本**：每轮约 34×3 次 LLM 调用 + 40 次检索；默认 24h 一次，可用 `EVAL_SCHEDULE_ENABLED=false` 关闭；验收用手动两轮。
6. **飞轮 LLM 成本/延迟**：每条新问题 2 次 LLM 调用；轮询顺序处理不堵对话；失败退避避免打爆上游。
7. **重复/并发**：单进程 worker 无并发；多进程部署时查重可能产生重复行（未加唯一键）——已知边界，后续如需横向扩展再补锁/唯一约束。
8. **后续**（不在本章）：低置信度问题主题归类微调分类器、管理页鉴权、评估趋势告警推送。

---

## 18. 交付物

- 代码与配置（§13.2 清单）；`sql/06_schema.sql` 已应用；
- 部署与文档：`deploy/langfuse.md`（已有）、本 spec、实施计划 `docs/superpowers/plans/2026-12-18-ch09-observability-flywheel.md`；
- 评估与脚本：`eval/run_ch09_eval.py`、`eval/ch09_flywheel_samples.jsonl`、`eval/run_eval_pipeline.py`、`scripts/calibrate_evidence_confidence.py`、`scripts/cost_by_intent.py`；
- 前端：`static/admin.html` + 聊天页 👎 接线；
- 过程留痕：`dev-notes/ch09.md`（每阶段追记：关键原话 / 关键产出 / 拒绝或纠偏 / 翻车与返工）；
- 收尾：README / CLAUDE.md 同步 ch09 现状（状态表、命令、架构、决策、坑），全量 `uv run pytest -q` 通过，验收 1–6 真实验收结果记录。
