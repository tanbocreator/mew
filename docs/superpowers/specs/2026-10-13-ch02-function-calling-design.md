# ch02 · Function Calling 工具链设计

2026-10-13。本文件是 ch02 的 spec，**冲突时以它为准**。

覆盖范围：工具层、落库、聊天入口编排、聊天页徽章。
数据层的表结构以 [`sql/01_schema.sql`](../../../sql/01_schema.sql) 为准（教程给定，
`2026-10-12` 那份数据层 spec 的表结构部分已作废，其 §5 落库思路被本文档 §4 取代）。

## 1. 目标

给 ch01 的纯对话链路装上**查数据的能力**：模型自己决定调哪个工具，拿到真实数据再组织回答。

1. 项目基建转正式：FastAPI + SQLAlchemy 的分层骨架，MySQL 在 Docker 里（已就绪）。
2. 五个业务工具：`query_order` / `query_product` / `query_logistics` / `query_faq` / `create_ticket`。
3. 工具基础设施：注册管理、参数 Schema 校验、执行错误处理、超时重试、结果回灌。
4. 接进现有 SSE 聊天入口，**只做单轮**（模型调一次工具就收敛）。
5. 聊天记录（含工具调用与结果）落 `conversations` / `messages` 表。
6. 聊天页在气泡里显示这轮调了哪个工具（工具徽章）。

## 2. 非目标

- **多轮自动循环的 Agent Loop**：只做单轮。模型调一次工具、拿一次结果就必须收敛。
- **向量检索 / RAG**：`query_faq` 就是 SQL `LIKE`，漏召回是本章**故意保留**的（见 §9.2 验收 3）。
- 鉴权与用户体系：`user_id` 是页面生成的访客标识，不是登录用户。
- 真实订单 / 商品 / 物流系统对接：工具内部按入参 mock，**不为它们建表**。
- 不做 `conversations.status` 的完整状态机流转（只有 `create_ticket` 触发的那一次变更）。

## 3. 技术栈与运行环境

| 项 | 值 |
|---|---|
| Python / 包管理 | 3.12 / uv（既有） |
| Web | FastAPI 0.143（既有） |
| LLM | LangChain 1.4.4 + langchain-openai 1.7.0（既有） |
| ORM | **SQLAlchemy 2.0 异步**（新增），驱动 **aiomysql**（新增） |
| 库 | MySQL 8.0.46 @ `192.168.172.130:3306/mew`（Docker，已建四张表） |
| 测试用库 | SQLite 内存（`aiosqlite`，dev 依赖） |

**为什么是 aiomysql 而不是 asyncmy**：纯 Python，Windows 上不需要编译工具链。性能差距对本章规模无意义。

## 4. 架构

### 4.1 依赖方向（沿用 ch01 的单向规矩）

```
config.py → db.py → models.py → repositories/ → tools/ → memory.py → routers/ → main.py
```

`repositories/` 不被 `tools/` 之外的下层 import；`routers/` 不被任何下层 import；
`main.py` 只做装配 + lifespan，不写业务。

### 4.2 目录

```
app/
  config.py              ← 加 DB_* / TOOL_* / HISTORY_READ_LIMIT
  db.py                  ← 引擎、async_sessionmaker、Base、get_session 依赖（唯一建引擎处）
  models.py              ← 四张表的 ORM 映射（通用 JSON / Enum 类型）
  repositories/
    conversations.py     ← 取或建会话、改状态
    messages.py          ← 追加、读最近 N 条
    faq.py               ← 关键词检索
    tickets.py           ← 建单、生成工单号
  write_queue.py         ← 收尾写入的队列 + worker（唯一走队列的地方）
  tools/
    __init__.py          ← ALL_TOOLS / TOOLS_BY_NAME 注册表
    runner.py            ← 超时、重试、错误包装、current_conversation 上下文
    order.py / product.py / logistics.py / faq.py / ticket.py
  prompts/customer_service.py   ← 重写「能力边界」（见 §8）
  memory.py              ← SessionStore 从"存历史"改成"存会话映射"，build_context 不动
  routers/chat.py        ← 编排：定工具 → 执行 → 回灌 → 收敛
  main.py                ← 装配 + lifespan（起 worker、退出 drain + dispose）
sql/02_seed.sql          ← 种子数据
eval/run_tool_eval.py    ← 三条验收
```

### 4.3 会话身份：`session_id → conversation_id`

库里 `conversations` 没有 `session_id` 列（教程 DDL 如此），所以映射放内存：

- 首轮请求（依赖阶段）`get_or_create`：没有映射就插一条 `conversations`，
  `user_id` 取请求体里的访客标识，`status` 默认「进行中」。
- 映射表就是改造后的 `SessionStore`：仍是 `session_id → X` 的 dict，仍是
  「`max_sessions` 上限 + TTL + LRU 淘汰」那三道防线，只是 X 从消息列表变成了
  `conversation_id`。
- **进程重启映射就没了**，同一个 `session_id` 会开出一条新的 `conversations`。
  这是刻意接受的：聊天页本来就是「刷新即换新会话」，落库是为了留档与倒查，
  不是为了让会话跨重启续上。

### 4.4 落库时机（全章最讲究的一处）

ch01 有一条实测过的决策：**生成器里全程同步，`await` 只在 `astream` 上**——断连时
`finally` 里的 `await` 会被立刻再次取消。这条决定了下面两种写法并存：

| 时机 | 位置 | 能不能 await | 写法 |
|---|---|---|---|
| 建会话（首轮） | 依赖阶段，响应开始前 | ✅ | `await` 建，拿到 `conversation_id` |
| user 消息 | 同上 | ✅ | `await` 直接写——请求一进来就落库 |
| `assistant(tool_calls)` | 生成器里 | ❌ | `put_nowait` 投队列 |
| `tool` 结果 | 生成器里 | ❌ | `put_nowait` 投队列 |
| 最终回答 | `finally` | ❌ | `put_nowait` 投队列 |

依赖阶段在响应体开始发送之前，取消管不到它——所以**只有响应开始之后的写入才需要队列**。

### 4.5 写队列

- `asyncio.Queue`，容量上限（如 1000 条消息）；**满了就丢弃并记 warning**：
  宁可丢审计日志也不能拖着聊天一起慢下来。这是刻意的取舍，不是遗漏。
- worker 是**同事件循环上的一个后台任务**（不用线程），循环 `await` 消费、成批
  `commit`。单 worker 天然保证同一会话内消息顺序不乱。
- **进程退出要 drain**：lifespan 里投一个哨兵，`await` worker 收尾，再
  `engine.dispose()`。不 drain 就丢最后几条。

## 5. 接口契约

### 5.1 `POST /api/chat` 的变化

请求体加一个字段：

```json
{"session_id": "...", "user_id": "visitor-xxxx", "message": "订单 1001 的物流到哪了"}
```

`user_id` 由聊天页生成并存在 `localStorage`，长度与 `session_id` 同样限制 64。

**`user_id` 是必填的**，不给默认值（比如默认成 `"anonymous"`）。理由：`conversations.user_id`
是 `NOT NULL`，兜底默认值会让"页面忘了传"变成一个查不出来的静默错误——落库的每一行都写着
`anonymous`，而没人知道是漏传还是真是匿名用户。必填的话，漏传当场就是 400。

代价：ch01 的 chat 单测与 `eval/run_chat_eval.py` 都要补上这个字段（见 §8 的变更表）。

### 5.2 SSE 事件（在 ch01 三个事件上加两个）

| 事件 | 时机 | data |
|---|---|---|
| `token` | 逐 token | `{"text": "..."}` |
| **`tool_start`** | 模型决定了工具、执行前 | `{"name": "query_order", "args": {...}}` |
| **`tool_end`** | 工具执行完 | `{"name": "...", "ok": true, "elapsed_ms": 12}` |
| `error` | 同 ch01 | `{"message": "..."}` |
| `done` | 同 ch01 | `{"session_id": "..."}` |

事件名带 `_start` / `_end` 而不是复用一个 `tool`：聊天页要按「起徽章 / 收徽章」两个动作响应，
同名事件靠字段区分的写法会让前端多一层状态判断。

### 5.3 工具签名（**它就是要送给模型的 JSON Schema**）

**硬约束：形参里一个依赖都不能塞。** 不收 `session`、不收 `conversation_id`、不收仓储对象——
塞进去它们就会出现在 JSON Schema 里，模型会开始给这些参数编值。
工具需要的东西（数据库会话、当前会话 id）走模块内部与 contextvar（见 §6.5）。

| 工具 | 形参 | 返回 | 说明 |
|---|---|---|---|
| `query_order` | `order_id: str` | 订单状态、金额、下单时间、快递单号 | mock |
| `query_product` | `product_id: str` | 名称、价格、库存、规格 | mock |
| `query_logistics` | `order_id: str` | 物流轨迹列表 | mock |
| `query_faq` | `question: str` | 命中的问答对列表 | 查 `faq` 表 |
| `create_ticket` | `description: str`, `ticket_type: Literal['售后','投诉','咨询']` | 工单号、状态 | 写 `tickets` + 会话置「已转人工」 |

**`query_logistics` 收的是订单号不是快递单号**——这是"只做单轮"逼出来的：
拿快递单号当参数，模型必须先调 `query_order` 才能拿到它，那就成了两轮。参数必须是
用户在一句话里能直接给出的东西。

## 6. 工具基础设施

### 6.1 注册表

`app/tools/__init__.py` 暴露 `ALL_TOOLS` 与 `TOOLS_BY_NAME`。路由绑定模型、编排执行、
测试断言工具清单，都从这同一处拿——避免"新加了工具但忘了绑"这类漂移。

### 6.2 参数校验失败：不重试，回灌

`@tool` 自带 pydantic 校验。校验失败**不重试**（同样的参数重试一百次也是同样的结果），
把错误信息当成工具结果回灌给模型，让它改参数重问或者老实说不确定。

### 6.3 超时与重试

`asyncio.wait_for(tool.ainvoke(...), timeout)`。**只对超时和工具内部异常重试**，
上限配在 `.env`（`TOOL_TIMEOUT_SECONDS` / `TOOL_MAX_RETRIES`）。mock 工具不会超时，
这条是给将来接真实系统 API 留的位置——真实接口才是会抖的那个。

### 6.4 错误回灌

工具挂了也回灌一条「工具执行失败」的消息，让模型组织诚实的回答。
这是 ch01「宁可答不上来也不编」的延续：**失败必须变成话说出来，不能变成沉默或幻觉**。

### 6.5 `create_ticket` 怎么知道当前会话

用 `contextvars.ContextVar`：路由在执行工具前把 `conversation_id` 设进去，工具读它。
不放进签名是为了 §5.3 那条硬约束；不用参数传递是因为工具一旦要接收它，
它就会进 JSON Schema。

**工单号生成**：`T` + `YYYYMMDD` + 3 位序号（如 `T20260701008`）。序号取当天已有单数 + 1。
并发下可能撞号——`ticket_no` 是主键，靠唯一约束兜底，撞了重试一次。

## 7. 编排：单轮工具链

### 7.1 第一轮：`bind_tools`，token 照推

第一轮把工具绑给模型，**模型吐的文本照常逐 token 推给用户**（它可能先说一句"我看一下您的订单"）。
不缓冲的理由：无工具的轮次（寒暄、业务内问答）行为与 ch01 一模一样，零回归；
有工具的轮次像真人客服先应一声，比"卡住 → 突然冒徽章 → 出答案"自然。

代价记在这里：有工具的轮次，用户会先看到一段前言。若实测发现模型在调工具前吐大段废话，
再改成"第一轮缓冲、不推给用户"。

### 7.2 执行 + 状态帧

第一轮结束若拿到 `tool_calls`：

1. 推 `tool_start`；
2. 取第一个工具调用执行（只做单轮，多个调用时也只执行第一个——其余丢弃并记日志）；
3. 推 `tool_end`（带 `ok` 与耗时）。

### 7.3 第二轮：摘掉工具，回灌收敛

把 `AIMessage(tool_calls)` 与 `ToolMessage(content=结果, tool_call_id=...)` 追加进消息列表，
**第二轮不 `bind_tools`**，逐 token 推它的输出作为最终回答。

摘掉工具而不是"绑着但忽略"：这是对"只做单轮"最硬的保证——模型压根无从再调。
「历史里带 `tool_calls` 但不传 tools 参数」是否符合协议，列为待实测项（§12）。

### 7.4 落库的内容

一轮问「订单 1001 的物流到哪了」产生了四条消息，全部入库：

```
user        "订单 1001 的物流到哪了"
assistant   tool_calls=[{id, type, function:{name:"query_order", arguments:"{...}"}}]
tool        "..."  tool_call_id=<上一条的 id>
assistant   "您的订单已发货，预计明天送达……"   （最终回答）
```

`tool_calls` 列存**原样 OpenAI 线格式**（`function.arguments` 是 JSON 字符串，不是对象），
与本项目"应用侧统一说 OpenAI 协议"的硬约束一致；读回来时 `json.loads(arguments)`
即可还原成 `AIMessage.tool_calls`。

### 7.5 历史读取

依赖阶段按 `conversation_id` 取最近 `HISTORY_READ_LIMIT` 条（`ORDER BY id DESC LIMIT n`
再反转），还原成 LangChain 消息（`user`→`HumanMessage`、`assistant`→`AIMessage`、
`tool`→`ToolMessage`），交给 ch01 那个 `build_context` 裁剪——**裁剪逻辑一行不改**。

条数必须在 SQL 侧限死：内存版的历史本来就有上限（`SESSION_MAX_TURNS`），
全量读回来等于把这个上限搬到了 DB 侧。

## 8. Prompt 变更（**本章最容易埋雷的地方**）

ch01 的「能力边界」写死了：

> 你没有接入订单系统、物流系统或支付系统，因此：不能查询订单状态、物流进度、退款到账情况

**ch02 必须整段重写**，否则就是 Prompt 明令禁止模型调工具。新的边界是：

1. **能查**：订单、物流、商品可以查，用工具查。
2. **只能依据工具返回的结果说**：工具返回什么就说什么；工具没返回的、返回里没有的字段，
   一律不许补——这是原来那条"不许编造"的等价物，只是从"你不许查"改成了"你必须查，但只能信查到的"。
3. **工具失败要如实说**：查不到就说查不到，不要用常识凑一个像样的答案。
4. **建单前先确认**：`create_ticket` 只在用户明确要求转人工/投诉、或问题确实需要人工介入时调用，
   且在调之前先跟用户确认一句。
5. **不念技术细节**：不要跟用户说工具名、参数、JSON 这些东西。

连带要改的（**这是对 ch01 的接口变更**）：

| 文件 | 现状 | 要改成 |
|---|---|---|
| `eval/run_prompt_probe.py` | 探针①断言模型**不得**说出任何物流节点、必须说"查不到" | 改成：**没有工具结果时**不得编造；有工具时应当调工具 |
| `tests/test_prompts.py` | `test_system_message_forbids_order_lookup` 断言 prompt 里有"不能/无权" | 断言改为"只能依据工具返回的结果"这层意思 |
| `tests/test_chat.py` / `eval/run_chat_eval.py` | 请求体只有 `session_id` + `message` | 补上必填的 `user_id` |
| `README.md` / `CLAUDE.md` | 写着"本章没有工具调用" | ch02 完成后同步 |

## 9. 测试与验证策略

### 9.1 单测（不打真实上游、不打真库）

沿用 ch01 的口径，两条都不破：

- **编排层**：`FakeChatModel` 吐**真的**带 `tool_calls` 的 `AIMessageChunk`，
  配假仓储，断言事件序列（`tool_start` → `tool_end` → `token` → `done`）、
  断言工具失败时回灌的内容、断言摘掉工具的第二轮。
- **仓储层**：SQLite 内存库（`aiosqlite`）跑同一套 ORM 模型——所以模型里的列类型用
  通用 `JSON` / `Enum`，MySQL 与 SQLite 两边都能落。方言差异（ENUM 的实际行为、
  `LIKE` 的大小写敏感）只在真库验收里覆盖。
- **工具层**：mock 工具是纯函数，直接单测；`query_faq` / `create_ticket` 用 SQLite 仓储测。

### 9.2 三条验收（`eval/run_tool_eval.py`，打真实上游 + 真库）

| # | 问题 | 期望 |
|---|---|---|
| 1 | 「订单 1001 的物流到哪了」 | 模型选中工具、事件流里有 `tool_start`/`tool_end`、回答基于工具返回的数据 |
| 2 | 「退货政策是什么」 | `query_faq` 命中种子数据并作答 |
| 3 | 「邮费是多少」 | **查不到**——关键词查表的漏召回，是预期结果，记下来留给 ch03 的向量检索 |

脚本跑完再查一次库，断言这四条消息（user / assistant(tool_calls) / tool / assistant）
真的落进了 `messages`——**验收同时验落库**，这是 ch02 比 ch01 多出来的一层。

### 9.3 种子数据 `sql/02_seed.sql`

- `faq`：若干条，**必须包含"退货政策"相关、必须不包含"邮费/运费"相关**——
  验收 3 的漏召回应是设计出来的，不是撞出来的。
- `conversations` / `messages`：一两轮示例，供查询演示。

## 10. 错误处理

| 情况 | 行为 |
|---|---|
| 依赖阶段 DB 读/写失败 | **503**，不静默降级成"没有历史"——多轮上下文是已承诺的功能，假装还能聊比明确报错更糟 |
| 工具超时 / 异常 | 重试到上限后，回灌「工具执行失败」，由模型如实告知 |
| 工具参数校验失败 | 不重试，错误原样回灌 |
| 第二轮仍想要工具 | 已摘掉工具，模型无从调用；若返回空内容，用一句兜底话术而不是推空 `token` |
| 队列满 | 丢弃 + warning 日志，不阻塞聊天 |
| 进程退出 | lifespan drain 队列 + `engine.dispose()` |

## 11. 交付物与演示命令

```bash
uv run uvicorn app.main:app --reload     # 起服务，浏览器开 http://localhost:8000/
uv run pytest -q                         # 单测（不打上游、不打真库）
uv run python -m eval.run_tool_eval      # 三条验收（打真实上游 + 真库，会花钱）
uv run python -m eval.run_prompt_probe   # 重写后的 Prompt 边界探针
```

外加：`dev-notes/ch02.md` 逐阶段留痕、`README.md`/`CLAUDE.md` 同步。

## 12. 待实测确认项

1. `tool.ainvoke(tool_call)` 是否直接返回 `ToolMessage`（官方文档只演示了 `invoke`）。
2. 第二轮不 `bind_tools`、但历史里带 `tool_calls`，DeepSeek 是否接受这种消息序列。
3. `aiomysql` 在 Python 3.12 / Windows 上的安装与 `?charset=utf8mb4` 连接。
4. DeepSeek 流式返回时 `AIMessageChunk.tool_call_chunks` 的累积行为（ch01 只用过
   `with_structured_output` 的非流式路径，没绑过工具）。
5. `uvicorn --reload` 下 lifespan 的 drain 是否会丢最后几条。
6. 中文 ENUM（`进行中`/`售后`）经 aiomysql 写入读出是否无乱码。

## 13. `.env` 模板变化

```
# ── 数据库（Docker 里的 MySQL）──
DB_HOST=192.168.172.130
DB_PORT=3306
DB_USER=root
DB_PASSWORD=
DB_NAME=mew

# ── 工具 ──
TOOL_TIMEOUT_SECONDS=5
TOOL_MAX_RETRIES=1

# ── 会话历史（从库里读回多少条参与裁剪）──
HISTORY_READ_LIMIT=40
```

## 14. 已完成的实测及其出处

- **建表 + 冒烟**（2026-10-13）：四张表建在 `192.168.172.130` 的 `mew`，
  `SHOW CREATE TABLE` 结构正确；事务内插一轮带工具往返的消息与一张中文工单，
  中文 ENUM 无乱码、外键生效、默认值正确，验完回滚。见 `dev-notes/ch02.md` 阶段 0。
