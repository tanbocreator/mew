# ch07 · 会话上下文管理设计

2026-12-05。本文件是 ch07 的 spec，**冲突时以它为准**。

覆盖范围：把 ch01 的「按 token 简单裁剪」升级成三层上下文管理——
最近原文（层 1）、规则截短（层 2）、后台异步摘要（层 3）；从模型窗口
倒推的 token 预算；`model_ctx` / `history_ctx` 可观测；多会话侧栏与两个
只读接口。

**本章明确修改 ch05/ch06 的三处行为**：

1. `finalize_log` 不再把检查点瘦身到 `HISTORY_READ_LIMIT` 条，State 保留
   完整历史；模型视图另行整理。
2. 模型视图的历史部分改从 `messages` 表读取（锚点是 `messages.id`），
   State 负责完整历史/检查点与当前轮；两者互不影响。
3. 证据、订单事实、退款附加规则移出 System Prompt，和摘要一起合成一条
   挂在当前用户消息之后；System 段每轮完全一致，保住前缀缓存。

修改理由见 §17，不是实现时的临时起意。

## 1. 目标

1. **三层历史**：按离当前轮的远近切成三段。层 1 原文不动；层 2 用户原话
   不动、客服答复只留开头几十字、工具结果换成一行标识；层 3 由后台摘要
   一段段压缩。两个锚点划边界，降级只挪 id、不搬数据。
2. **后台异步摘要**：层 2 按截短后用量超预算时，在后台起一次摘要任务，
   把这一批压成新的一段追加进 `conversation_summaries`，边界追到层 1 起点。
   全程不阻塞当前轮回复；旧段不回炉、不参与合并。
3. **固定顺序装配**：静态 System（人设、红线、工具定义）打头；接层 2 截短
   对话；接层 1 原文；接当前用户这句话；早期梗概 + 检索证据合成**一条**
   挂在这句之后。梗概绝不能单独占一条 System。
4. **窗口倒推预算**：扣掉系统提示、检索证据、注入梗概、输出预留、
   用户输入上限、ReAct 瞬时峰值、安全余量，剩余才是历史预算；历史预算取
   「想留住的轮数 × 每轮稳态占用」和「窗口实际匀得出来的」的较小值；
   层 1 七成、层 2 三成。启动自检并报警。
5. **历史双轨**：对话历史落 `conversations` / `messages`；State 的
   `messages` 用 `add_messages`，完整历史靠 checkpoint 保留；调模型前
   另外整理一份裁过、带摘要的精简版。两者各走各的。
6. **可观测**：`model_ctx` 打摘要全文 + 滑窗逐条消息 + 窗口条数 + token
   估算；`history_ctx` 每轮必打（含闲聊/兜底轮）；摘要任务触发/开始/完成/
   跳过/失败全部留痕；降级打 `层1 降级 X→Y`。
7. **多会话页面**：会话侧栏（新在前、首问预览、已摘要标记）、点击切换并
   回载历史、新对话不丢旧会话；两个只读接口；侧栏失败静默降级。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 连续聊 20 轮以上，token 不爆、系统不崩 | `eval.run_ch07_eval --case default-20`：全部 200，无 400/异常，日志无硬溢出 |
| 2 | 演示配置下看到完整级联：层 1 降级 → 层 2 触发摘要 → 新段落库；再问「最开始那个订单后来怎么说」能靠梗概答对 | `eval.run_ch07_eval --case demo-cascade`：grep `layer1_demote`、`summary trigger`、`summary done 第N段`；回答含订单号与诉求；摘要行/投影含订单号 |
| 3 | 默认窗口下聊 20 轮，不触发任何降级和摘要 | `default-20`：该会话日志无 `layer1_demote` / `summary trigger` / `summary done` |
| 4 | 摘要生成不阻塞当轮回复；`grep model_ctx / history_ctx` 能看到实际上下文 | `nonblocking` 用慢摘要假模型证明 SSE 先完成；单测 `caplog` 断言；真实日志 grep |
| 5 | 前端侧栏能开多个会话对照、切回旧会话历史完整回载、能接着聊 | `sidebar-api` 验后端；Node DOM 桩验侧栏加载/切换/新对话/失败降级；Chrome 截图肉眼确认 |

## 2. 非目标

- **语义检索捞历史**：不做；本章只做滑窗 + 摘要。
- **主题重要度 / 关键事实抽取层**：不做；理论篇三种选法里的另外两层按需再上。
- **跨会话长期记忆、用户画像**：不做。
- **摘要的语义去重 / 回炉重写**：明确禁止；一段一行只追加。
- **真实多用户鉴权**：仍然只按 `user_id` 查询参数隔离；没有登录态。
- **历史回载引用按钮 / 工具徽章 / 反馈条**：引用快照本来就没落库，
  工具徽章是当轮瞬时 UI；历史只还原 user/assistant 文本。
- **同会话并发两轮的正确性**：写队列屏障只保证已入队的上一轮；并发轮次
  不在本章验收范围。
- **检查点归档 / 压缩**：State 保留完整历史，SQLite 随会话增长，本章接受。

## 3. 技术栈与 Context7 核实点

技术选型沿用现有栈，不新增组件：

- LangGraph `StateGraph` + `add_messages` reducer + `AsyncSqliteSaver` 检查点。
- LangChain `BaseChatModel` / `ChatOpenAI`（摘要调用与 Agent 调用）。
- MySQL + SQLAlchemy 2.x 异步；`messages` 自增 id 作为层锚点。
- FastAPI SSE（沿用 `@router.post(..., response_class=EventSourceResponse)`）。

**实现前必须用 Context7 MCP 核实的点**（不凭记忆写 API）：

1. LangGraph `add_messages` 的更新语义、`RemoveMessage` 行为、
   `graph.aget_state` 的返回结构、`AsyncSqliteSaver` 的生命周期。
2. `ChatOpenAI` 单次摘要调用如何限制输出 token（`bind(max_tokens=...)` /
   `ainvoke(..., max_tokens=...)` 在锁定版本里的实际签名）。
3. SQLAlchemy 异步侧 `with_for_update`、相关子查询 / `EXISTS` 在 MySQL 与
   SQLite 测试库上的写法。
4. FastAPI SSE 的 `done` 事件 payload 扩展（现有坑 1 已踩过，不重复踩）。

## 4. 总体架构

### 4.1 四个存储角色

| 存储 | 职责 |
|---|---|
| `messages` | 消息行与自增 id 的权威源。层边界、摘要覆盖区间、侧栏历史都锚它 |
| `conversations` | 会话状态 + `summary` 注入投影 + 两个锚点 |
| `conversation_summaries` | 分段摘要 append-only 事实源，`from_msg_id`/`upto_msg_id` 记录覆盖闭区间 |
| LangGraph State / checkpoint | 完整对话历史（`add_messages`）、当前轮 user、工具结果、节点产物 |

### 4.2 为什么模型视图的历史部分从 MySQL 读

DDL 的锚点是 `BIGINT UNSIGNED` = `messages.id`。当前轮新生成的 assistant /
tool 消息在调模型时还没有自增 id，若用 State 消息做边界就必须做
「State 消息 UUID ↔ MySQL id」的额外映射与回写。直接：

- 历史部分从 `messages` 读（带 id，天然可比较）；
- 当前轮 user / 工具结果从 State 拼；
- 每轮开头加写队列屏障，保证上一轮已入队消息落库后再读。

State 仍保留完整历史与检查点（需求 5），只是它不是模型视图的历史来源。

### 4.3 一轮的数据流

```
_turn_dep（响应开始前）
  1 定会话：显式 conversation_id（校验归属）或 session→conversation 映射
  2 await write_queue.wait_writes(timeout=WRITE_BARRIER_TIMEOUT_SECONDS)
  3 读 conversations：summary / summary_upto_msg_id / layer1_from_msg_id
  4 读 messages：id > summary_upto 的**最近 N 条**（尾部，
    N=CONVERSATION_HISTORY_LIMIT）
  5 算预算；预算不足 / 当前 user 超 MAX_USER_INPUT_TOKENS → 400
  6 分层规划：层 1 超预算 → 降级一批；层 2 超预算 → 触发后台摘要
  7 打 history_ctx 日志
  8 写本轮 user 行 → current_user_msg_id；touch conversations.updated_at
  9 检查点为空才用 MySQL 历史 + 当前 user 种子；否则只传当前 user
 10 TurnInput 带上 history_ctx / 锚点 / 预算 / current_user_msg_id

图内
  resolve_coreference / classify_intent：吃 history_ctx（摘要 + 滑窗文本）
  Agent：deps.load_history() 读 messages 行 → 层 2 截短 + 层 1 原文
         + 当前 user（State）+ 摘要/证据合并消息（当前 user 之后）
         → model_ctx 日志 → 逐 step astream
```

## 5. 数据模型与 DDL

### 5.1 两个 DDL 文件

按用户 2026-12-05 给出的两段原样落盘：

- `sql/ch07-context.sql`：给 `conversations` 加 `summary` 与
  `summary_upto_msg_id`。
- `sql/ch07-layers.sql`：给 `conversations` 加 `layer1_from_msg_id`，
  新建 `conversation_summaries`。

两个文件都要 apply；`ALTER TABLE ... ADD COLUMN` 不是幂等的，同一个库
只跑一次。`sql/ch07-layers.sql` 内容如下（用户原文）：

```sql
SET NAMES utf8mb4;

ALTER TABLE conversations
  ADD COLUMN layer1_from_msg_id BIGINT UNSIGNED NULL
    COMMENT '层1(原文)起点;此 id 之后原样,之前渲染成半压形态'
    AFTER summary_upto_msg_id;

CREATE TABLE IF NOT EXISTS conversation_summaries (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL,
  seq             INT             NOT NULL COMMENT '第几段,从 1 开始',
  from_msg_id     BIGINT UNSIGNED NOT NULL COMMENT '这段覆盖的消息区间,闭区间',
  upto_msg_id     BIGINT UNSIGNED NOT NULL,
  content         TEXT            NOT NULL,
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_conv_seq (conversation_id, seq),
  KEY idx_conv_upto (conversation_id, upto_msg_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='分段摘要,一段一行只追加';
```

`sql/ch07-context.sql` 同样以 `SET NAMES utf8mb4;` 开头，内容如下
（用户原文）：

```sql
SET NAMES utf8mb4;

ALTER TABLE conversations
  ADD COLUMN summary             TEXT            NULL
    COMMENT '最近几段梗概拼成的投影,拼装时跟证据一起挂在用户那句之后'
    AFTER status,
  ADD COLUMN summary_upto_msg_id BIGINT UNSIGNED NULL
    COMMENT '摘要已覆盖到哪条消息,滑窗从其后接原文'
    AFTER summary;
```

列顺序按用户原文（`summary` 在 `status` 后，`summary_upto_msg_id` 在
`summary` 后），不自行调整。

### 5.2 锚点语义（按 DDL 注释）

- `id <= summary_upto_msg_id`：已进摘要，模型只看 `conversations.summary`。
- `summary_upto_msg_id < id <= layer1_from_msg_id`：层 2，渲染成半压形态。
- `id > layer1_from_msg_id`：层 1，原文。**排他边界**：`layer1_from` 是
  层 2 的最后一条，层 1 从它的下一条开始。
- 两个锚点都为 `NULL`：全部历史都是层 1。
- 规格里任何「层 1 起点」的说法都按这条排他语义实现，不再按含头解释。

### 5.3 ORM 映射

`app/models.py`：

- `Conversation.summary: Mapped[str | None] = mapped_column(Text)`。
- `Conversation.summary_upto_msg_id: Mapped[int | None] = mapped_column(BIGINT_ID)`。
- `Conversation.layer1_from_msg_id: Mapped[int | None] = mapped_column(BIGINT_ID)`。
- 新模型 `ConversationSummary`：`id`、`conversation_id`（FK + index）、
  `seq`、`from_msg_id`、`upto_msg_id`（均 `BIGINT_ID`）、`content`（Text）、
  `created_at`；`UniqueConstraint("conversation_id", "seq", name="uk_conv_seq")`。
- SQLite 测试库由 `Base.metadata.create_all` 建表；MySQL 生产表以 SQL
  文件为准。`BIGINT_ID` 继续承担跨方言主键/外键。

### 5.4 `summary` 投影

- `conversations.summary` 是注入用投影，格式 `第1段：...\n第2段：...`，
  只追加、不改写。
- `conversation_summaries` 是事实源；投影可由它按 `seq` 重建。
- 摘要任务成功时，插行、追投影、推 `summary_upto_msg_id` 在**一个事务**
  里完成；任一步失败则整体回滚，锚点不动。

## 6. Token 估算与预算

### 6.1 估算口径

新增 `app/context/tokens.py`，全章唯一口径：

```
estimate_text_tokens(text) =
    ceil(CJK 字符数 × 1.0 + 其他字符数 / 4.0)

estimate_message_tokens(message) =
    estimate_text_tokens(渲染后的正文 / tool_calls) + 3
```

- CJK 字符按 1 token/字；ASCII 及其他按 4 字符/token；每条消息加 3 token
  协议开销。
- `truncate_to_tokens(text, limit)` 用同一口径截断，截断处加省略标记。
- **估算器与预算常量是一组校准**：只改估算比例、不改 `CONTEXT_SYSTEM_RESERVE_TOKENS`
  等常量，净效果会反向（历史预算变小/变大与预期相反）。改任何一边都要
  重跑 `test_context_budget.py` 的演示数字与 `demo-cascade` 评估。
- 旧的 `count_tokens_approximately`（默认 4 字符/token，中文严重低估）
  不再用于上下文预算与 Agent 循环；`build_context` 一并退役。

### 6.2 预算公式

`app/context/budget.py`：

```
react_peak     = AGENT_MAX_STEPS × TOOL_RESULT_MAX_TOKENS
evidence       = effective_rerank_top_k × CONTEXT_EVIDENCE_TOKENS_PER_CHUNK
summary        = max(CONTEXT_SUMMARY_RESERVE_TOKENS, estimate(summary 投影))
fixed          = MAX_OUTPUT_TOKENS + MAX_USER_INPUT_TOKENS + react_peak
               + CONTEXT_SYSTEM_RESERVE_TOKENS + evidence + summary
               + CONTEXT_SAFETY_MARGIN_TOKENS
window_avail   = MODEL_CONTEXT_WINDOW − fixed
history_budget = min(CONTEXT_KEEP_TURNS × CONTEXT_TURN_TOKENS, window_avail)
layer1_budget  = int(history_budget × 0.7)
layer2_budget  = int(history_budget × 0.3)
effective_rerank_top_k = RERANK_TOP_K if > 0 else RAG_RERANK_TOP_N
```

说明：

- 启动自检用空摘要（`summary=400`）算基线；请求时用实际投影 token 重算，
  投影变大时历史预算自动缩小。
- `layer1_budget` / `layer2_budget` 用 `int()` 独立取整，按 Python 浮点
  行为，演示配置得到 3954 / 1695，不是四舍五入。
- 若 `window_avail <= 0`、`history_budget <= 0` 或 `layer1_budget <= 0`：
  启动打 `上下文预算不足`（带完整分解）；请求路径返回 400。

### 6.3 演示配置的精确数字

```
MODEL_CONTEXT_WINDOW=18000
MAX_OUTPUT_TOKENS=2000
MAX_USER_INPUT_TOKENS=2000
MAX_AGENT_STEPS=3
TOOL_RESULT_MAX_TOKENS=1200
RERANK_TOP_K=5

react_peak = 3 × 1200 = 3600
evidence   = 5 × 200 = 1000
fixed      = 2000 + 2000 + 3600 + 3094 + 1000 + 400 + 256 = 12350
window_avail = 18000 − 12350 = 5650
history    = min(60×1000, 5650) = 5650
layer1     = int(5650 × 0.7) = 3954
layer2     = int(5650 × 0.3) = 1695
```

这组数进 `tests/test_context_budget.py` 钉死。默认配置
`MODEL_CONTEXT_WINDOW=131072`、`CONTEXT_KEEP_TURNS=60`、
`CONTEXT_TURN_TOKENS=1000` 时历史预算取 60000、层 1 42000，20 轮正常对话
不应触发降级/摘要（验收 3）。

`CONTEXT_KEEP_TURNS` / `CONTEXT_TURN_TOKENS` 是起步值，允许在
`default-20` 实测后**只上调**以留出更多层 1 空间；只要两者乘积仍大于
5650，演示配置的 min 仍取窗口匀出的 5650，验收 2 的数字不变。下调会
改变默认窗口的验收 3，必须重跑评估。

### 6.4 启动自检与请求期校验

- lifespan 里 `configure_logging()` 之后、建图之前算一次基线，打：

  ```
  context_budget window=... output=... user_input=... react_peak=...
                 system=... evidence=... summary=... safety=...
                 history=... layer1=... layer2=...
  ```

  同时打一眼「实际静态 System + 工具定义的估算 token」与配置预留的对比；
  实际值超过预留时 warning（预留是保守值，超过说明它不再保守）。
- 预算不足：`logger.error("上下文预算不足 ...")`，进程仍可启动，请求期
  统一 400，便于改 `.env` 后直接看日志。
- 请求期在 `_turn_dep` 里用实际摘要投影重算；`history_budget <= 0` 或
  当前用户估算超过 `MAX_USER_INPUT_TOKENS` 都返 400（流开始前）。

## 7. 分层规划

新增 `app/context/layers.py`。

### 7.1 输入与分组

- 输入：`_turn_dep` 读出的消息行（`id > summary_upto`，带 `id`）、两个锚点、
  当前预算。当前 user 尚未写入，不参与本轮分层。
- 行转 LangChain 消息时把 `db_id` 放 `additional_kwargs`，便于日志与测试。
- 按 `HumanMessage` 起点切成**完整轮次组**：一组是 `H → A` 或
  `H → A(tool_calls) → Tool* → A`。工具组永不拆开。
- 层 2 = 组内消息 id 全部落在 `(summary_upto, layer1_from]`；层 1 =
  组起点 id > `layer1_from`。
- 开头若出现非 Human 的孤儿行（崩溃残留），跳过并 warning；整个历史按
  现有 `sanitize_messages` 的尾部残缺规则清尾。

### 7.2 层 1 降级

- 层 1 原文估算 > `layer1_budget` 时，从层 1 最老的完整轮次组开始，整组
  移到层 2；每移一组重算。
- 新的 `layer1_from_msg_id` = 最后一组被移出组的最后一条消息 id；只 UPDATE
  这一列，不搬正文。
- 至少保留 `CONTEXT_MIN_RAW_TURNS`（默认 2）个完整轮次在层 1；若最后一组
  自己就超预算，保留它并打 `layer1_overflow`，不拆组。
- 日志：`layer1_demote conversation=... 层1 降级 X→Y turns_moved=... layer1_from=...`。
- 锚点更新用一个短事务提交；失败按 DB 故障 503。后续写本轮 user 是另一个
  短事务，两者不要求同一事务——锚点先落住不影响正确性，用户消息失败则整轮
  不开始。

### 7.3 层 2 截短与触发

截短规则（只用于模型视图，不改 DB 正文）：

- `HumanMessage`：原话不动。
- `AIMessage`：正文只留前 `CONTEXT_ASSISTANT_PREFIX_CHARS`（默认 40）个字，
  加 `…`；`tool_calls` 数组原样保留，保证与后面的 `ToolMessage` 闭合。
- `ToolMessage`：正文换成一行 `[工具结果已省略：约 N 字]`，保留
  `tool_call_id`。
- 其他角色：按原样保留并 warning。

触发：

- `layer2_tokens > layer2_budget` 且层 2 非空、`layer1_from_msg_id` 非空。
- 触发日志：`summary trigger conversation=... 层2 约 N token > 预算 M`。
- 摘要覆盖区间：`from_msg_id` = 层 2 第一条消息 id；`upto_msg_id` =
  `layer1_from_msg_id`（层 2 最后一条）。两者都是闭区间。
- 同一会话已有摘要在飞：`summary skip reason=inflight`，不重复起。
- 层 2 空或没有 `layer1_from`：不触发。

### 7.4 锚点失效兜底

- `summary_upto` 找不到对应行是正常的（查询就是 `id > summary_upto`），
  按数值比较即可。
- `summary_upto >= layer1_from`：非法，按「层 2 为空」处理，打 warning，
  不猜。
- `layer1_from` 指向的行被删/被清尾：仍按 `id > layer1_from` 比较；若
  分组起点落在半轮，跳过该组并 warning。

## 8. 后台摘要

新增 `app/prompts/summary.py` 与 `app/context/summary.py`。

### 8.1 任务管理器

`SummaryTaskManager`：

- 构造参数：`session_factory`、`model`、超时、最大输出 token、最大字符数。
- `trigger(conversation_id, messages, from_msg_id, upto_msg_id) -> bool`：
  - 已有在飞任务 → `summary skip reason=inflight`，返回 False。
  - 消息为空/没有用户文本/边界为空 → `summary skip reason=...`。
  - `asyncio.create_task` 起任务，记录在集合里，返回 True；**不 await**。
- `_run`：
  1. `summary start conversation=... from=... upto=... messages=...`；
  2. 渲染本批对话（只本批，不带旧摘要）；
  3. 调主模型，带 `summary_max_output_tokens` 与
     `summary_timeout_seconds`；
  4. 取文本、strip；空 → 视为失败；超 `summary_max_chars` 截断到句末/硬截
     加 `…`；
  5. 一个事务完成插行 + 追投影 + 推 `summary_upto_msg_id`；
  6. `summary done conversation=... 第N段 chars=... elapsed_ms=...`。
- 失败/超时/取消：`summary fail conversation=... elapsed_ms=... error=...`；
  不插行、不挪锚点；下一轮层 2 仍超预算会再触发。
- `drain()`：等所有在飞任务到总超时；等不完取消并 warning。lifespan 在
  写队列 drain 之后、关 RAG/检查点/引擎之前调用。

### 8.2 摘要 Prompt

`SUMMARY_SYSTEM_PROMPT` 规则（纯 Prompt，验证走评估集）：

- 只提炼事实与诉求：问过哪款商品/型号、报过的订单号/手机号等标识、
  用户明确提出的诉求、尚未解决的问题。
- 对话里没出现的内容一个字都不许编。
- 寒暄、客套、重复表达全部删掉。
- 用第三人称陈述，长度控制在几十到一两百字。
- 输出只有摘要正文，不要标题、不要解释。

输入渲染：

```
第1轮
用户：...
客服：...
工具结果：...（截断到一行/少量字符）

第2轮
...
```

- 只渲染本批层 2 消息；**不带 `conversations.summary` 旧投影**。
- `tool` 消息只取一行/截断，避免工具长文本淹没事实。
- 旧摘要只作为主模型的背景，不参与合并；新段独立成行。

### 8.3 原子完成

`app/repositories/summaries.py::append_and_advance`：

- 若现有 `summary_upto_msg_id` 已 ≥ 本次 `upto_msg_id`，说明区间已被覆盖：
  直接拒绝（ValueError），不追加重复段；
- 事务内取 `max(seq)+1`；
- 插 `conversation_summaries(conversation_id, seq, from_msg_id, upto_msg_id, content)`；
- 读 `conversations` 行，`summary = 旧投影 + "\n第{seq}段：{content}"`
  （首次无前导换行）；
- `summary_upto_msg_id = upto_msg_id`；
- 全部成功才 commit；任一步失败回滚。
- 并发：本章只保证进程内同一会话单任务；跨进程由
  `uk_conv_seq` 兜底（撞号失败即回滚）。

### 8.4 非阻塞

- `trigger` 只建 task；当前轮继续走图、继续流式。
- 摘要最早被下一轮看到；同轮 Agent 仍用层 2 截短视图。
- 单测用「慢摘要假模型 + 聊天流」证明回复先完成；真实评估按日志时间顺序
  与 `elapsed_ms` 佐证。

## 9. 上下文装配

新增 `app/context/assembly.py`；主 Agent 在 `run_react_loop` 里调用。

### 9.1 System 段

```
render_system_message().content + "\n\n" + AGENT_ADDENDUM.format(max_steps=...)
```

- 不含证据、订单事实、退款附加规则；这些每轮可能变的内容移到 §9.3。
- 工具定义仍由 `bind_tools(AGENT_TOOLS)` 提供，属于静态前缀。
- 每轮 System 逐字一致（同一 max_steps 下），前缀缓存不被证据/订单破坏。

### 9.2 历史段

由 `deps.load_history(conversation_id, summary_upto, layer1_from, before_id=current_user_msg_id)`
从 `messages` 读行并转消息：

- `load_history` 取 `after_id < id < before_id` 的**最近 N 条**
  （N=`CONVERSATION_HISTORY_LIMIT`），避免摘要长期失败时把整段历史读进内存。
- 层 2：按 §7.3 截短。
- 层 1：原文；工具结果已在执行时按 `TOOL_RESULT_MAX_TOKENS` 截断。
- 当前 user：`state["messages"][-1]`（本轮输入的 HumanMessage）。
- `AGENT_TOKEN_BUDGET` 比较的是 `used - initial_used`（ReAct 循环新增量），
  不是整个上下文的绝对值——ch07 的历史预算远大于 12k，拿绝对值和 12k 比
  会把所有用工具的业务轮打成预算兜底。
- 历史加载失败：降级为「State 历史尾部 + 新估算器从尾部裁剪」并打
  `history_fallback` warning，不让整轮直接失败。

### 9.3 摘要/证据合并消息

若以下任一非空，生成**一条** `HumanMessage`：

```
（以下是系统补充信息，不是用户新说的话）

# 早期对话梗概
{conversations.summary}

# 本轮知识库检索结果
{evidence}

# 本轮订单信息（系统查询结果，权威数据，不要改写）
{format_order_facts(order)}

{REFUND_ADDENDUM}
```

- 位置：当前 user 之后。
- 角色必须是 `HumanMessage`；**不能是 SystemMessage**。上游模板会把所有
  system 上提合并渲染，工具定义会被挤到可变内容之后，前缀缓存整段作废。
- 只拼非空段；全空则不生成。
- 旧摘要只在这里作为背景，不参与新摘要生成。

### 9.4 最终顺序

```
[SystemMessage(静态 system)]
[层2 截短消息 ...]
[层1 原文消息 ...]
[当前 user]
[摘要/证据/订单/退款合并 HumanMessage]（若有）
```

ReAct 后续 step 在末尾追加新的 `AIMessage(tool_calls)` / `ToolMessage`。

### 9.5 工具结果截断

- `app/agent/tool_exec.py::execute_tool` 在 `run_tool` 返回后按
  `TOOL_RESULT_MAX_TOKENS` 截断 `ToolOutcome.content`，加
  `\n[工具结果过长，已截断]`；返回 `dataclasses.replace` 的新 outcome。
- `build_trace_rows` 与 `ToolMessage` 都使用截断后的内容，因此 State、
  MySQL、模型视图三处一致；代价是审计里也看不到尾部。

### 9.6 硬溢出兜底

- 装配完成后若 `estimate(system+history+user+dynamic) + MAX_OUTPUT_TOKENS`
  超过 `MODEL_CONTEXT_WINDOW`：从层 1 最老的完整轮次组开始丢，直到装下，
  打 `context_hard_trim`；当前 user 与合并消息永不丢。
- 仍装不下：打 error 并继续（上游报错可见），不静默改用户消息。
- 正常情况下预算规划应保证不会走到这里；它是最后的保险丝。

## 10. State、检查点与写队列屏障

### 10.1 ChatState 新增字段

`app/agent/state.py`：

```python
history_ctx: dict[str, Any]          # {"summary": str, "text": str, "count": int, "tokens": int}
summary_upto_msg_id: int | None
layer1_from_msg_id: int | None
history_budget: int
layer1_budget: int
layer2_budget: int
current_user_msg_id: int | None
```

- `history_ctx` 是已渲染好的摘要 + 滑窗文本，早节点直接用；不塞消息对象，
  避免检查点里再存一份历史。
- 锚点与预算是小字段，随 State 走；`_graph_input` 每轮显式传（None 也传），
  防上一轮残留。

### 10.2 检查点

- `finalize_log` 删除 `RemoveMessage` 瘦身逻辑；State 保留完整历史。
- `resolve_coreference` 仍保留尾部残缺清理（`sanitize_messages`）与
  `RemoveMessage`，保证协议不悬空；这只影响 State，不影响 MySQL 视图。
- 检查点为空时，`_turn_dep` 用 `messages` 行（上限
  `CONVERSATION_HISTORY_LIMIT`，默认 500）+ 当前 user 种子；已有状态只传
  当前 user。「完整历史」指此后不再每轮瘦身；超过种子上限的更早历史仍在
  MySQL 与摘要里，检查点无法凭空恢复。
- `thread_id` 仍是 `conversation_id`。

### 10.3 写队列屏障

`app/write_queue.py`：

- 队列元素增加内部 `_Barrier(asyncio.Event)`；worker 遇到它只 `set()`。
- `async def wait_writes(timeout: float) -> bool`：同步 `put_nowait` 一个
  barrier，等 event；超时/队列满返回 False 并 warning。
- `_turn_dep` 在读历史前调用；**失败返 503**（收尾评审修正：继续写本轮
  user 会让上一轮迟到的行拿到更大 id，按 id 分组会把旧答案错配到新问题；
  宁可让客户端稍后重试）。
- 屏障成功后 `await session.commit()` 结束屏障前的读事务，再以
  `populate_existing=True` 重读 conversation，保证看到屏障期间摘要任务
  提交的投影/锚点。
- 注释写明：保证的是**已入队**的写入；同会话并发两轮不在保证范围。

## 11. 早期节点：history_ctx、指代消解、意图

### 11.1 history_ctx

`_turn_dep` 用分层规划读到的历史行（`id > summary_upto`）取最后
`COREFERENCE_HISTORY_MESSAGES`（默认 10）条纯文本 Human/AI：

- 跳过 `ToolMessage` 与带 `tool_calls` 的 `AIMessage`；
- 渲染成 `用户：...` / `客服：...` 行；
- 与 `conversations.summary` 一起放进 `history_ctx`；
- 记录 `count` 与估算 `tokens`；
- 每轮必打 `history_ctx` 日志（含闲聊/投诉/兜底轮，因为发生在路由前）。

### 11.2 指代消解

- `resolve_query` 增加参数：`history_text: str`、`summary: str | None`。
- Prompt 顺序：早期梗概 → 最近对话 → 当前问题；问题已完整时仍原样透传。
- 订单号 grounding 的 haystack = 当前原话 + history_text + summary；幻觉
  订单号仍丢弃，`needs_order` 不丢（坑 20）。
- fail-open 与槽位续跑规则不变；`selected_order_id` 仍最权威。

### 11.3 意图识别

- `default_classify_intent` 的 callable 增加 `history_ctx` 参数；Prompt
  在「当前问题」前加：
  ```
  早期对话梗概：...
  最近对话：
  用户：...
  客服：...
  ```
- schema 仍然只有 `intent / confidence`（用户明确要求）。
- 无历史时 Prompt 退化成与 ch06 等价的输入，42 条标注集必须仍 ≥90%；
  多轮评估按 `stage.intent` 断言。
- 失败 fail-open 到「其他」不变；`stage` 仍在分类之后发，带
  `intent/confidence`（坑 18）。

## 12. 可观测

### 12.1 日志文件

新增 `app/logging_setup.py`：

- `LOG_FILE=log/app.log`（默认）；`log/` 进 `.gitignore`。
- lifespan 里配置：根 logger INFO + 控制台 + `RotatingFileHandler`
  （UTF-8、10MB、3 个备份）；目录建不出来只 warning，不阻断启动。
- 重复进入 lifespan（测试）不重复加 handler：按 `baseFilename` 去重。
- 格式：`%(asctime)s %(levelname)s %(name)s %(message)s`。

### 12.2 `history_ctx`

每轮一次，`_turn_dep` 里：

```
history_ctx conversation=... turn=... window_count=... tokens~...
summary:
{summary 投影全文}

window:
[user] ...
[assistant] ...
```

- 与真正送进指代消解/意图的文本同源，不另拼一份。
- 闲聊轮也有（路由前）。

### 12.3 `model_ctx`

Agent 每次 `bound.astream(work)` 前：

```
model_ctx conversation=... turn=... step=...
window_count=... tokens~...
summary:
{summary 投影全文}

messages:
[0] role=system id=- tokens~... content=...
[1] role=user id=... tokens~... content=...
...
```

- 逐条打 role / db_id / content / tool_calls / 估算；多行原样，不 JSON 包装。
- 摘要全文原样打；窗口条数与总估算在首行，便于 grep。
- 每次 step 都打（work 会随工具结果增长），用 step 区分。

### 12.4 降级与摘要生命周期

固定可 grep 的关键词：

- `layer1_demote ... 层1 降级 X→Y`
- `summary trigger ... 层2 约 N token > 预算 M`
- `summary start ...`
- `summary done ... 第N段 ...`
- `summary skip ... reason=...`
- `summary fail ... error=...`
- `context_budget ...`
- `上下文预算不足 ...`
- `history_fallback` / `context_hard_trim` / `layer1_overflow`

## 13. API 与前端

### 13.1 仓储

`app/repositories/messages.py`：

- `MessageRow` 增加可选 `id`、`created_at`（放在现有字段之后，兼容位置参数）。
- `append_many` 返回插入行的自增 id 列表（现有调用方可忽略）。
- `list_for_conversation(conversation_id, limit)`：正序，供侧栏历史。
- `list_after(conversation_id, after_id, before_id=None, limit=None)`：
  供模型视图（`id > summary_upto`，可选 `id < current_user_msg_id`）。
- `first_user_content(conversation_id)`：侧栏首问预览。

`app/repositories/conversations.py`：

- `get_for_user(conversation_id, user_id)`：归属校验。
- `list_for_user(user_id, limit)`：`updated_at DESC, id DESC`；带
  `preview`（相关子查询取首条 `role='user'` 内容）与 `summarized`
  （`EXISTS conversation_summaries`）。
- `update_layer1_from(conversation_id, msg_id)`。
- `touch(conversation_id)`：每轮 user 写入后刷 `updated_at`。

`app/repositories/summaries.py`：

- `append_and_advance(...)`（§8.3）。
- `list_for_conversation(conversation_id)`：按 seq，供审计/未来重建。

### 13.2 只读接口

新增 `app/routers/conversations.py`：

`GET /api/conversations?user_id=...`

```json
{
  "items": [
    {
      "id": 12,
      "preview": "订单 1001 的物流到哪了",
      "updated_at": "2026-12-05T10:00:00",
      "summarized": true,
      "status": "进行中"
    }
  ]
}
```

- `user_id` 必填，去空白后非空；缺失/空白走 400。
- 新在前：`updated_at DESC, id DESC`；上限 `CONVERSATION_LIST_LIMIT=50`。
- `preview` 服务端截断到 30 字 + `…`；没有用户消息时给 `""`。

`GET /api/conversations/{conversation_id}/messages?user_id=...`

```json
{
  "items": [
    {"id": 101, "role": "user", "content": "...", "created_at": "..."},
    {"id": 102, "role": "assistant", "content": "...", "created_at": "..."}
  ]
}
```

- 归属不匹配/不存在统一 404（不泄露是否存在）。
- 按 id 正序；上限 `CONVERSATION_HISTORY_LIMIT=500`。
- 返回所有角色；前端只渲染 content 非空的 user/assistant。

### 13.3 ChatRequest 与 done

`app/schemas.py`：

- `ChatRequest` 增加 `conversation_id: int | None = Field(default=None, ge=1)`。
- 传了：`_turn_dep` 校验归属并直接用该 conversation；同时更新
  session→conversation 映射。不传：沿用 `SessionStore`，没有就新建。
- 归属不匹配/不存在：404。

`app/agent/streaming.py`：

- `done` 事件 data 增加 `conversation_id`：
  `{"session_id": ..., "conversation_id": ...}`。

### 13.4 前端（`static/index.html`）

布局：

- `body` 横向分为左侧 `<aside id="sidebar">` 与右侧聊天主区（现有
  `header / #log / footer` 原样搬进主区）。
- 侧栏顶部：「新对话」按钮；下面会话列表。
- 每项：首问预览（服务端已截断）、时间（`MM-DD HH:mm`）、`已摘要` 徽章；
  当前项高亮；列表滚动。
- 窄屏：侧栏可折叠/隐藏，聊天区优先；不引入外部依赖。

行为：

- 页面加载 `loadConversations()`；失败静默（侧栏空，聊天照常）。
- 点旧会话：`activeConversationId = id`、换新 `sessionId`、清空聊天区、
  `GET` 历史并重绘 user/assistant 气泡；之后每轮带 `conversation_id`。
- 「新对话」：`activeConversationId = null`、换新 `sessionId`、清空聊天区；
  第一条消息发出后由 `done` 回填新 id 并刷新侧栏。
- 每次 `done` 后刷新侧栏（可选，失败静默），更新预览/时间/已摘要。
- 历史重绘只还原 user/assistant 文本；工具徽章、引用按钮、反馈条不重建
  （引用快照未落库）。历史气泡不挂反馈按钮。
- 侧栏加载失败不影响发送/流式；不弹全局错误。

## 14. 配置与文件变更

### 14.1 新增配置（`app/config.py` + `.env.example`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_CONTEXT_WINDOW` | `131072` | 上游模型窗口；按实际模型改 |
| `MAX_OUTPUT_TOKENS` | `2000` | 上下文预算里的输出预留 |
| `MAX_USER_INPUT_TOKENS` | `2000` | 当前用户输入上限；超出 400 |
| `TOOL_RESULT_MAX_TOKENS` | `1200` | 单个工具结果截断上限 |
| `RERANK_TOP_K` | `0` | >0 时覆盖 `RAG_RERANK_TOP_N`（检索与预算共用） |
| `CONTEXT_KEEP_TURNS` | `60` | 「想留住的轮数」 |
| `CONTEXT_TURN_TOKENS` | `1000` | 「每轮稳态占用」估算 |
| `CONTEXT_SYSTEM_RESERVE_TOKENS` | `3094` | 静态 system + 工具定义预留（校准值） |
| `CONTEXT_EVIDENCE_TOKENS_PER_CHUNK` | `200` | 每条证据的预留 |
| `CONTEXT_SUMMARY_RESERVE_TOKENS` | `400` | 摘要投影的保底预留 |
| `CONTEXT_SAFETY_MARGIN_TOKENS` | `256` | 安全余量 |
| `CONTEXT_MIN_RAW_TURNS` | `2` | 层 1 至少保留的完整轮数 |
| `CONTEXT_ASSISTANT_PREFIX_CHARS` | `40` | 层 2 客服答复保留字数 |
| `SUMMARY_TIMEOUT_SECONDS` | `20` | 摘要任务超时 |
| `SUMMARY_MAX_OUTPUT_TOKENS` | `300` | 摘要单次输出上限 |
| `SUMMARY_MAX_CHARS` | `400` | 摘要段最大字符数 |
| `WRITE_BARRIER_TIMEOUT_SECONDS` | `2` | 写队列屏障超时 |
| `LOG_FILE` | `log/app.log` | 空 = 不写文件 |
| `CONVERSATION_LIST_LIMIT` | `50` | 侧栏最多返回多少会话 |
| `CONVERSATION_HISTORY_LIMIT` | `500` | 在线上下文/历史接口/种子最多读多少条（尾部） |

配置命名说明：

- `MAX_OUTPUT_TOKENS` 是**预算预留**；`AGENT_MAX_OUTPUT_TOKENS` 仍是
  单次生成的硬上限，两者不合并。演示配置只影响预算，不改变生成上限；
  要让生成也用 2000，显式设 `AGENT_MAX_OUTPUT_TOKENS=2000`。
- `RERANK_TOP_K` 是新入口，`RAG_RERANK_TOP_N` 保留为回退；两者都影响
  检索条数与证据预留。
- `HISTORY_READ_LIMIT`、`CONTEXT_TOKEN_BUDGET`、`MIN_KEEP_TURNS` 随旧的
  `build_context` 退役；`.env.example` 删除或标注废弃。

### 14.2 文件变更清单

新增：

- `app/context/__init__.py`
- `app/context/tokens.py`
- `app/context/budget.py`
- `app/context/layers.py`
- `app/context/assembly.py`
- `app/context/summary.py`
- `app/prompts/summary.py`
- `app/repositories/summaries.py`
- `app/routers/conversations.py`
- `app/logging_setup.py`
- `sql/ch07-context.sql`
- `sql/ch07-layers.sql`
- `eval/run_ch07_eval.py`
- `eval/ch07_summary_samples.jsonl`（标注样例）
- `tests/test_context_tokens.py`
- `tests/test_context_budget.py`
- `tests/test_context_layers.py`
- `tests/test_context_assembly.py`
- `tests/test_context_summary.py`
- `tests/test_repositories_context.py`
- `tests/test_conversations_router.py`
- `tests/dom/sidebar_check.mjs` / `tests/test_frontend_sidebar.py`
- `dev-notes/ch07.md`

修改：

- `app/config.py` / `.env.example`：§14.1。
- `app/models.py`：锚点列与 `ConversationSummary`。
- `app/repositories/messages.py`：id、查询、append 返回 id。
- `app/repositories/conversations.py`：列表、归属、锚点、touch。
- `app/routers/chat.py`：`_turn_dep` 新流程、屏障、预算、分层、history_ctx。
- `app/routers/__init__.py` / `app/main.py`：挂新路由、日志、摘要管理器。
- `app/agent/state.py`：§10.1。
- `app/agent/deps.py`：`load_history`、intent 历史参数。
- `app/agent/understanding.py`：history_text/summary。
- `app/prompts/intent.py`：历史块。
- `app/agent/react.py`：装配、model_ctx、截断、估计算法。
- `app/agent/nodes.py`：早节点输入、finalize_log 不瘦身。
- `app/agent/tool_exec.py`：工具结果截断。
- `app/agent/streaming.py`：done 带 conversation_id。
- `app/write_queue.py`：屏障。
- `app/memory.py`：`build_context` 退役；`rows_to_langchain` 带 db_id。
- `static/index.html`：侧栏与历史。
- `tests/conftest.py` / 现有测试：新依赖、签名、行为更新。
- `.gitignore`：`log/`。
- `README.md` / `CLAUDE.md`：章节状态、命令、分支、验收结果。

**依赖方向不变**：`app/context/` 只 import config / repositories / prompts /
models；`routers/` 不被下层 import；`main.py` 只装配。

## 15. 错误处理与边界

| 场景 | 行为 |
|---|---|
| 预算不足（启动/请求） | 启动 `上下文预算不足` error；请求 400，流不开始 |
| 当前 user 超 `MAX_USER_INPUT_TOKENS` | 400，提示缩短后重试 |
| 检查点读取失败 | 503（沿用 ch05） |
| DB 故障（读历史/写 user/更新锚点） | 503 |
| 写队列屏障超时/队列满 | 503「消息写入繁忙」；不写本轮 user（收尾评审修正，防旧行错配新问题） |
| 历史加载失败（Agent） | 降级到 State 尾部 + 新估算器裁剪；打 `history_fallback` |
| 摘要模型失败/超时/空 | `summary fail`，不插行、不挪锚点；下轮重试 |
| 摘要任务在飞 | `summary skip reason=inflight` |
| 摘要投影超预算 | 历史预算自动缩小；`context_budget` 日志可见 |
| 层 1 最后一组仍超预算 | `layer1_overflow`，保留不拆 |
| 装配仍超模型窗口 | `context_hard_trim` 丢最老完整轮次；仍装不下 error 并继续 |
| 归属不匹配的历史/续聊 | 404，不泄露存在性 |
| 侧栏接口失败 | 前端静默；聊天不受影响 |
| 同会话并发两轮 | 不在本章保证范围；文档写明 |

## 16. 测试与验收

### 16.1 单测（不打真上游、不打真库）

- **tokens**：CJK/ASCII 混合估算、消息开销、截断边界、空串。
- **budget**：演示配置 5650/3954/1695；默认配置取较小值；摘要投影变大
  时历史缩小；预算不足的分解与错误。
- **layers**：完整轮次/工具组不拆；层 1 降级；层 2 截短；触发条件；
  锚点 NULL/非法兜底；`layer1_overflow`。
- **assembly**：顺序固定；System 不随证据/订单变化；摘要/证据合并消息是
  HumanMessage 且在 user 之后；层 2 规则；硬溢出兜底。
- **summary**：慢假模型下非阻塞；成功原子更新行/投影/锚点；失败不挪锚点；
  inflight skip；长度截断；`append_and_advance` 拒绝已覆盖区间；
  `caplog` 断言生命周期关键词。
- **repositories**：`append_and_advance` 原子性；`list_for_user` 的
  preview/summarized/排序；`get_for_user` 在另一 session 提交后能刷新；
  `list_after` / `list_recent_after` 边界与尾部语义；`touch` 时间递增。
- **router**：`conversation_id` 续聊/越权 404；预算 400；用户输入 400；
  屏障失败 503 且不写 user；屏障期间提交的摘要能在重读中看到；
  `done` 带 conversation_id；首个 user 落库 id 传给 State。
- **agent**：大初始上下文（>12k）不会把 `AGENT_TOKEN_BUDGET` 提前耗尽；
  `used - initial_used` 只算循环增量；工具截断。
- **early nodes**：coref 吃摘要+滑窗、grounding 含摘要；intent 吃同一份
  历史、schema 不变、失败 fail-open。
- **logging**：`history_ctx` / `model_ctx` 内容与条数；启动预算日志。
- **frontend DOM**：侧栏加载、切换回载、新对话、加载失败静默。

现有单测（收尾后 587 条）中涉及 `build_context`、`finalize_log` 瘦身、
Agent 裁剪、`classify_intent` 签名、`done` payload 的用例已同步改；
不保留旧行为。

### 16.2 真实评估（真上游 + 真库 + 真 HTTP）

`eval/run_ch07_eval.py`：

| case | 内容 |
|---|---|
| `default-20` | 默认配置，同一会话 20 轮；全部 200；该会话无降级/摘要日志 |
| `demo-cascade` | 演示配置，同一会话 20+ 轮；grep `layer1_demote`、`summary trigger`、`summary done 第N段`；再问「最开始那个订单后来怎么说」，断言回答含订单号/诉求；查 `conversation_summaries` / `conversations.summary` 含订单号 |
| `summary-quality` | 读 `eval/ch07_summary_samples.jsonl`（标注对话 + 必含事实 + 不得出现项），跑摘要 Prompt；断言订单号/诉求命中、无编造；输出供人复核 |
| `sidebar-api` | 建两个会话；GET 列表（新在前、preview、summarized）；GET 历史（正序）；越权 404 |
| `nonblocking` | 慢摘要假模型；聊天 SSE 先完成，摘要任务后完成；日志顺序/耗时佐证 |

`default-20` 与 `demo-cascade` 都要断言进程没有异常、没有 400、没有
`context_hard_trim`。

### 16.3 前端验证

- Node DOM 桩（`tests/dom/sidebar_check.mjs`）：侧栏渲染、点击切换回载、
  新对话清空、加载失败静默、发送带 `conversation_id`。
- Chrome 无头截图 + 读图：两侧栏会话对照、已摘要徽章、切回历史。
- 手工：刷新页面后从侧栏切回旧会话继续聊（显式 `conversation_id`）。

### 16.4 验收映射

| 验收 | 证据 |
|---|---|
| 1 | `default-20` + `demo-cascade` 20+ 轮全部 200，无硬溢出 |
| 2 | `demo-cascade` 日志级联 + 召回问题回答 + 摘要表/投影 |
| 3 | `default-20` 无降级/摘要日志 |
| 4 | `nonblocking` + `caplog` + 真实日志 grep |
| 5 | `sidebar-api` + DOM 桩 + Chrome 截图 |

## 17. 已定设计决策（改之前先读理由）

| 决策 | 理由 |
|---|---|
| **锚点用 MySQL `messages.id`，不用 State UUID** | 用户 2026-12-05 给的 DDL 就是 BIGINT UNSIGNED；新消息在调模型时没有自增 id，用 DB 行做历史视图最直接 |
| **模型视图历史从 MySQL 读，State 保留完整历史** | 锚点可比较、摘要区间可用 SQL 表达；State 仍满足 `add_messages` 与检查点要求；当前轮从 State 拼 |
| **每轮写队列屏障** | 上一轮最终 assistant 经队列异步落库；不屏障会读到缺一条的历史 |
| **停止 `finalize_log` 瘦身** | 需求 5 明确「State 里的完整历史靠 checkpoint 落盘留着」；代价是 SQLite 增长，本章接受 |
| **`conversations.summary` 投影 + append-only 分段表** | 注入只读一列；事实源可审计/重建；一段一行避免同一事实反复有损压缩 |
| **摘要不合并旧段** | 滚动重写会让早期事实被压多次；旧段只作背景 |
| **触发看截短后 token，不看条数** | 工具结果体积差异大，条数不反映用量；用户确认工具结果仍落消息表，但触发口径仍是 token |
| **层 1 七成 / 层 2 三成，独立 `int()` 取整** | 与演示数字 3954/1695 对齐；`int(5650*0.7)` 的浮点行为要保留 |
| **`layer1_from` 排他边界** | 按 DDL 注释：`id > layer1_from` 才是层 1；实现与注释一致 |
| **静态 System，证据/订单/退款移到 user 之后** | 上游模板把所有 system 上提；System 每轮变会让工具定义落到可变内容后，前缀缓存整段作废 |
| **合并消息用 HumanMessage，且只一条** | 不能用 System；多条会浪费协议开销，一条足够 |
| **工具结果执行时截断，三处存同一版** | 保证层 1 原文不因单条工具结果爆窗；代价是审计丢尾部 |
| **摘要后台 asyncio task，不引 worker/队列** | 单进程直连上游的既有架构；任务只写摘要，不承担消息落库 |
| **历史预算 = min(想留轮数×稳态, 窗口匀出)** | 用户明确公式；默认配置取前者，演示配置取后者 |
| **默认 `CONTEXT_KEEP_TURNS=60` / `TURN_TOKENS=1000`** | 让默认窗口下 20 轮留在层 1 的 70% 内，满足验收 3；实测后只允许上调，乘积仍 > 5650 时演示数字不变 |
| **`MAX_OUTPUT_TOKENS` 与 `AGENT_MAX_OUTPUT_TOKENS` 分开** | 前者是预算预留，后者是生成硬上限；合并会改变既有生成行为 |
| **`RERANK_TOP_K` 覆盖 `RAG_RERANK_TOP_N`** | 演示配置用新名字；保留旧变量向后兼容 |
| **意图分类吃 history_ctx** | 用户确认「共用」；多轮意图与指代使用同一份摘要+滑窗，行为一致 |
| **历史回载只还原 user/assistant 文本** | 引用/工具徽章/反馈是当轮瞬时 UI，未落库；不伪造历史 |
| **侧栏接口失败静默** | 多会话是增强功能，不能把聊天主路径拖下水 |

## 18. 风险与后续

- **检查点增长**：State 不瘦身，SQLite 随会话线性增长。后续章可做归档/
  压缩；本章接受。
- **写队列屏障**：只保证已入队写入；同会话并发两轮可能交错。后续可加
  会话级锁或 409。
- **DB 视图省略 `not_found/refused` 工具对**：符合 ch05 不落库规矩，但模型
  后续不再看到它们；若将来需要，得先改落库策略。
- **工具截断丢审计尾部**：需要完整工具结果时应关小
  `TOOL_RESULT_MAX_TOKENS` 的影响面或改为只截模型视图、DB 存全文；本章
  选择三处一致，简单可验证。
- **`CONTEXT_SYSTEM_RESERVE_TOKENS=3094` 是校准值**：改 Prompt、工具集、
  max_steps 都要重跑预算测试与 `demo-cascade`。
- **摘要投影增长**：投影越大历史预算越小；极端长会话可能把历史压到很小，
  日志会显示。后续可做投影压缩/只注入最近 N 段，但会牺牲最早事实。
- **DDL 非幂等**：两个 `ALTER TABLE` 一个库只跑一次；README 要写清楚。
- **MySQL/SQLite 差异**：`with_for_update`、相关子查询、`EXISTS` 都要在
  SQLite 测试库上验；生产 DDL 以 SQL 文件为准。
- **`ALTER TABLE` 在 MySQL 8 的列顺序/COMMENT**：按用户 DDL 原样执行，
  不自行改列序。

## 19. 交付物

- 功能演示命令：`uv run uvicorn app.main:app --reload`、
  `uv run python -m eval.run_ch07_eval --case demo-cascade`、
  `--case default-20`、`--case nonblocking`、`--case sidebar-api`。
- 测试结果：`uv run pytest -q` 全绿；真实验收 case 输出与日志证据。
- `dev-notes/ch07.md`：按阶段追记（brainstorm 定稿、计划评审、每个任务、
  code review、finish），记录关键原话、关键产出、拒绝/纠偏、翻车与返工。
