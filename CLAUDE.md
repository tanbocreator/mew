# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 这是什么

电商智能客服系统，**按章推进**——每一章是一个能独立验收的闭环，不是按层堆叠。
面向人的总览（快速开始、验收结果、关键取舍）在 `README.md`；本文件只写给改代码的人。

| 章 | 主题 | 状态 |
|---|---|---|
| **ch01** | **纯对话链路**：SSE 流式对话 + Prompt 模板 + 结构化提取 + 最简多轮上下文 | ✅ 已完成 |
| **ch02** | **Function Calling 工具链**：四张表落库 + 五个工具 + 单轮工具链编排 | ✅ **已完成**（12 个任务 + 评审修复） |
| ch03+ | Agent 循环 / 向量检索 / Langfuse | 未开始 |

### 分支现状（仓库**没有配置远程**）

```
main                     ← 真身：ch01 + ch02 全部实现，工作在这里
ch01-pure-conversation   ← 历史台阶（ch01 实现 + 误带的 ch02 spec），不再用
```

`ch02-function-calling` 已合并进 main 后删除（快进合并，合并后 142 个单测全绿）。
后续章节从 `main` 开新分支。

### 权威文档（改代码前先读）

| 文档 | 是什么 |
|---|---|
| `docs/superpowers/specs/2026-10-10-ch01-pure-conversation-design.md` | ch01 的 spec，**冲突时以它为准** |
| `docs/superpowers/specs/2026-10-12-ch02-data-layer-design.md` | ch02 数据层设计（四张表） |
| `docs/superpowers/specs/2026-10-13-ch02-function-calling-design.md` | ch02 工具链 spec，**ch02 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-14-ch02-function-calling.md` | 12 个任务的实施计划，是 spec 的论证 |
| `dev-notes/ch01.md` · `dev-notes/ch02.md` | 逐阶段开发留痕，翻车与返工都在里面，**排查问题先看它** |

## 常用命令

```bash
uv sync                                  # 装依赖（Python 3.12，uv 非打包布局）
uv run uvicorn app.main:app --reload     # 起服务；聊天页在 http://localhost:8000/

uv run pytest -q                         # 全部单测，142 个，不碰真实上游、不碰真库
uv run pytest tests/test_db.py -q        # 单个文件
uv run pytest 'tests/test_db.py::test_name' -q   # 单条用例

# 未配置 lint / formatter（pyproject 里没有 ruff / black / mypy），别自创检查命令

# 连通性冒烟
uv run python -m scripts.smoke_llm       # 上游模型
uv run python -m scripts.smoke_db        # MySQL：版本 + 中文 ENUM 往返 + 回滚，连不上就是配置错

# 真实模型验收（会花钱打上游），都必须在仓库根目录用 -m 形式跑
uv run python -m eval.run_extraction_eval   # 提取准确率，≥90% 才退出码 0
uv run python -m eval.run_prompt_probe      # System Prompt 硬边界
uv run python -m eval.run_chat_eval         # 验收 1（流式）+ 验收 2（多轮续接）
uv run python -m eval.run_tool_eval         # ch02 三条工具链验收（真上游 + 真库）

uv run python -m <任何脚本>                 # ⚠️ 一律用 -m，见下「六个坑」
```

**建库灌数据**（库在 Docker @192.168.172.130，口令只在本机 `.env`）：

```bash
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/02_seed.sql   # 7 条 FAQ
```

## 硬约束

1. **技术栈定死**：Python 3.12 + FastAPI + LangChain + **SQLAlchemy 2.x 异步 / MySQL**，
   **单进程直连上游**，应用侧统一说 OpenAI 协议，地址 / 模型名 / 密钥全在 `.env`。
   不用 LiteLLM、**不用 LangGraph、不用 `create_agent`**，不引任何中间网关。
   换 GPT / Claude / DeepSeek / Ollama **只改 `.env`，代码一行不动**——这是这套设计的前提。
2. **涉及具体库、框架、API 的用法，先用 Context7 MCP 查最新官方文档再动手**，不要凭记忆写。
   版本对不上的 API 是返工重灾区（本项目已实测踩到 `fastapi.sse` 的用法差异）。
3. **`.env` 不进 git**。**DB 口令只写本地 `.env`，`.env.example` 里保持空**——
   连不上就是配置错误，模板里不许放任何"看起来能连"的假默认。
   改配置项时**必须同步更新 `.env.example`**，它是新同学唯一的配置文档。
4. **发现选型矛盾或走不通时，停下来问**，不要自行换方案。**换库属于选型变更，必须用户明示。**
5. 本仓库是独立项目仓库，`rm -rf *` 之类的破坏性操作需要先确认。
6. `sql/` 每个脚本开头写 `SET NAMES utf8mb4;`；`sql/` 里的表结构是**教程版本**，不追求生产级 DDL。

## 布局与依赖方向

```
app/config.py        ← 配置唯一来源（pydantic-settings）
   ↓
app/db.py            ← 全仓库唯一的建引擎处 + Base + get_session 依赖
   ↓
app/models.py        ← 四张表的 ORM 映射
   ↓
app/repositories/    ← 仓储层（conversations / messages / faq / tickets）
   ↓
app/tools/           ← 工具层：注册表 + runner（重试/超时/not_found）+ 五个工具
app/write_queue.py   ← 响应开始后的写入队列（后台 worker 落库）
app/llm.py           ← 模型工厂，把配置翻译成一个 ChatOpenAI
app/prompts/         ← Prompt 模板（customer_service.py / extraction.py）
app/memory.py        ← 会话存储 + token 预算裁剪
app/schemas.py       ← 请求体与提取结果模型
   ↓
app/routers/         ← chat.py（SSE）/ extract.py
   ↓
app/main.py          ← 只做装配：建 app、挂路由、异常处理器、静态页
```

**依赖单向，不许反向。** `routers/` 不被任何下层 import，`main.py` 只做装配不做业务——
这是为了后续章节能插进来而不动已有代码。

`eval/` 跑真实验收，`tests/` 是单测，两者**不共用代码路径**是刻意的：
单测不打上游也不打真库，评估打真实上游，混在一起会导致单测变慢变贵。

## 功能地图：实现了什么、怎么实现

### ch01 · 纯对话链路

**1. SSE 流式对话 `POST /api/chat`** —— `app/routers/chat.py`

请求分两段，界限是「HTTP 状态码有没有发出去」：

- **依赖阶段** `_turn_dep`：`session_id → conversation_id`（没有就建会话）→ 读最近
  `HISTORY_READ_LIMIT` 条历史 → `build_context` 裁剪 → **`await` 落库本轮 user**。
  超预算返 400，DB 失败返 503。
- **流式阶段** `_stream_reply`：`astream` 逐 chunk 推 `event: token`；上游异常推
  `event: error`，正常结束推 `event: done`；收尾统一在 `finally` 投写队列（断连也写）。

**2. Prompt 模板与能力边界** —— `app/prompts/customer_service.py`

模板化 System Prompt（品牌名 / 类目可注入）。核心不是话术，是**能力边界**：ch02 起从
「不能查」改成「必须用工具查、只信工具返回、查不到直说」；禁止承诺金额/时效、禁止
编造单号、不许提工具名。内容正确性由 `eval.run_prompt_probe` 验证，不做单测。

**3. 结构化提取 `POST /api/extract`** —— `app/routers/extract.py`

`with_structured_output(AfterSalesInfo, method="function_calling")` + `ainvoke`。
上游失败返 502；输出不符合 schema 返 500 并带回原始输出。`app/schemas.py` 的
`Field(description=...)` 和枚举**就是 Prompt**；`app/prompts/extraction.py` 补
schema 表达不了的规则（没提订单号必须 null，不许编）。

**4. 多轮上下文** —— `app/memory.py`

- `SessionStore`：内存 `session_id → conversation_id`，两道上限
  （`MAX_SESSIONS` / `SESSION_TTL_SECONDS`），惰性淘汰 + LRU，读也算活动；
  重启丢映射是刻意接受的。
- `rows_to_langchain`：库里原样 OpenAI 线格式 → LangChain 消息，
  `function.arguments` 要 `json.loads` 回对象。
- `build_context`：`trim_messages` 按预算从尾部裁；**轮次下限优先于预算**，
  连下限都放不下才 400；当前轮 user 永不参与裁剪。

### ch02 · Function Calling 工具链

**5. 四张表与仓储** —— `app/models.py`、`app/repositories/`

`conversations` / `messages` / `faq` / `tickets`。跨方言要点集中在 `models.py`
（`BIGINT_ID` 的 `with_variant`、中文 ENUM 默认值给在 Python 侧）。仓储统一
「一个函数一个完整短事务，写函数自带 commit」。细节：

- `recent()` 按自增 id 倒序取 N 条再反转——秒级时间戳分不出同一轮里几条消息的先后。
- FAQ 检索：`question` / `answer` 任一列 LIKE，通配符必须转义，空关键词返空。
- 工单号 `T + YYYYMMDD + 3 位当天序号`，并发撞号靠主键约束兜底，rollback 后重试一次。

**6. 五个工具** —— `app/tools/`

| 工具 | 实现要点 |
|---|---|
| `query_order` / `query_product` | 确定性 mock：`hashlib` 播种（不能用内置 `hash()`），同入参同结果 |
| `query_logistics` | 收**订单号**不收快递单号（单轮约束）；轨迹时序严格递增 |
| `query_faq` | 真查表；没命中抛 `ToolNotFound` → `ok=True, not_found=True` |
| `create_ticket` | 真写库：先建单、再置会话「已转人工」；`conversation_id` 走 `ContextVar`，不进签名 |

`run_tool` 外壳：超时/异常重试；参数校验失败不重试；`ToolNotFound` 不重试、
不渲染成故障；所有失败变成一句给模型读的人话（「别凭常识推测」）；缺
`tool_call_id` 时补一个。

**7. 单轮工具链编排** —— `app/routers/chat.py`

```
第 1 轮 bind_tools(5 个) → token 照推
   └ 有 tool_call → tool_start → 执行第一个（多给的丢弃 + warning）→ tool_end
       → 「前言 + tool_call」和「工具结果」整对落库
           └ not_found 时整对不落库，只留 user + 最终回答
第 2 轮 不绑工具，回灌结果 → token 流；一个字没吐则按成败说兜底话术
```

`invalid_tool_calls` 按**故障**处理（推两个事件 + 回灌「参数无法解析」），否则
页面是一张空白回复卡。第二轮**摘掉工具**是「只做单轮」最硬的保证。

**8. 消息落库与写队列** —— `app/write_queue.py`、`app/main.py`

响应开始前 user 直接 `await` 写库；开始后一律 `put_nowait` 投队列（断连时
`finally` 里的 `await` 会被再次取消）。队列满 / 落库失败丢弃并记 `dropped`。
关停顺序：先 `drain()` 再 `engine.dispose()`。

**9. 聊天页面** —— `static/index.html`

单文件零依赖。手写 SSE 解析（`fetch + getReader`，`EventSource` 只支持 GET）；
`sessionId` 刷新即换、`userId` 存 localStorage 跨会话稳定；流式渲染用
`appendChild` 文本节点；工具徽章区分已完成 / 没查到 / 失败；出错不自动重发。

### 验收脚本各自验什么

| 脚本 | 验什么 |
|---|---|
| `scripts.smoke_llm` / `scripts.smoke_db` | 上游、MySQL 连通性 |
| `eval.run_extraction_eval` | 提取准确率 ≥90%（字段级） |
| `eval.run_prompt_probe` | Prompt 边界两头：没工具不许编、有工具必须真查 |
| `eval.run_chat_eval` | 流式多 chunk + 多轮续接 |
| `eval.run_tool_eval` | 真上游 + 真库 + 真 HTTP：工具事件序列、命中落 4 条、没找到落 2 条 |
| `uv run pytest -q` | 142 个单测，不打上游、不打真库 |

## 六个坑（都已踩过一次，别再踩）

1. **`fastapi.sse` 的两种用法只有一种对。**
   必须用装饰器形式 `@router.post(..., response_class=EventSourceResponse)` + async generator
   handler；`return EventSourceResponse(gen())` 会在运行时炸 `AttributeError`。
   另：`ServerSentEvent(data=dict)` **会自动 JSON 编码**，再 `json.dumps` 一次会静默双重编码。

2. **脚本一律 `uv run python -m <module>`，不要 `uv run python path/to/script.py`。**
   本项目是 uv 非打包布局（`pyproject.toml` 里**没有** `[build-system]`），按路径运行会把
   `sys.path[0]` 设成脚本所在目录，`import app` 直接 `ModuleNotFoundError`。

3. **Windows 控制台默认 GBK**，脚本里打印 `✓` / `✗` 这类符号会 `UnicodeEncodeError`。
   所有带输出的脚本结尾都有 `sys.stdout.reconfigure(encoding="utf-8")`，照抄即可。

4. **SQLAlchemy 异步的两处依赖别漏**（ch02 实测返工两次）：
   - 必须装 **`sqlalchemy[asyncio]`**，裸 `sqlalchemy` 不带 `greenlet`，一 await 就炸；
   - MySQL 8 的 **`caching_sha2_password`** 认证需要 **`cryptography`**（列为主依赖，不是可选）。

5. **跨方言的类型差异集中在 `app/models.py`**：
   - 主键必须 `BIGINT_ID = BigInteger().with_variant(Integer, "sqlite")`——
     SQLite 只有 `INTEGER PRIMARY KEY` 才自增、才回填 id，声明 BIGINT 直接炸；
   - 中文 ENUM 两边都落得住，但**默认值给在 Python 侧**（`default=`），不依赖 DDL 的
     `server_default`；
   - 连接串上的 `?charset=utf8mb4` 必须带（MySQL 客户端默认 latin1，中文 ENUM 写进去就是乱码）。

6. **`str(URL)` 会把口令渲染成 `***`。**
   `app/db.py` 用 `URL.create(...)` 拼连接串，但 SQLAlchemy 的 `URL.__str__`
   默认 `hide_password=True`（防日志泄露）。直接 `str(url)` 去连库就是拿星号当口令，
   症状是"口令明明对却认证失败"。必须 `render_as_string(hide_password=False)`。

## 测试约定

- `pytest`，配置在 `pyproject.toml` 的 `[tool.pytest.ini_options]`，`testpaths = ["tests"]`。
- **pytest-asyncio 是 STRICT 模式**：异步测试必须显式加 `@pytest.mark.asyncio`，
  异步 fixture 用 `@pytest_asyncio.fixture`。
- **单测永不打真实上游、永不打真库**。`tests/conftest.py` 提供 `FakeChatModel`（产出真实的
  `AIMessageChunk`）与 `client` / `store` fixtures，通过 `app.dependency_overrides` 注入；
  fixture 退出时 `dependency_overrides.clear()`。仓储测试跑 **SQLite 内存库**。
- **跳过高层的假替代**：测试用假模型，但假模型吐的是真的 LangChain 消息对象，
  路由、SSE 序列化、裁剪逻辑走的全是生产代码路径。
- 断连路径的自定义测试**不走 HTTP**——`TestClient` 没法在流中途掐断，
  所以直接驱动 `_stream_reply` 并让它抛 `asyncio.CancelledError`。

## 已经定下来的设计决策（改之前先读理由）

这些都在代码注释和 dev-notes 里有完整论证，**不要在没有理由的情况下推翻**：

| 决策 | 一句话理由 |
|---|---|
| 当前轮的 user 消息**不参与** token 裁剪 | 它是「请求本身」，不是可权衡的历史；裁剪只能删历史 |
| 生成器里全程同步、`await` 只在 `astream` 上 | 客户端断连时 `finally` 里的 `await` 会被立刻再次取消，写不进东西 |
| 断连也要把 user + 已生成的部分写回历史 | 否则用户重发时看到自己的上一条出现了两次 |
| 会话**两道**上限（`MAX_SESSIONS` / `SESSION_TTL_SECONDS`） | ch01 的 `SESSION_MAX_TURNS` 随落库退场，历史读取由 `HISTORY_READ_LIMIT` 在 SQL 侧限死；剩下两道管「不停换 session」与「建了不回来」 |
| **查不到 ≠ 失败**：`ok=False` 是没跑成，`not_found=True` 是跑了没查到 | 后者不重试、不标红，且**这一对工具轨迹不落库**；故障照写，因为故障有诊断价值（用户 2026-10-19 的规矩） |
| `LLM_EXTRA_BODY` 这个 JSON 逃生口 | 厂商私有参数（如 DeepSeek 的 `thinking`）必须能关掉；留空则请求体是纯 OpenAI 协议 |
| 参数校验失败返 **400** 而不是 FastAPI 默认的 422 | spec §10 把「参数错误」和「上下文超预算」都定为 400——对客户端它们是同一件事：没打到上游，改请求再试 |
| `app/schemas.py` 里的 `Field(description=...)` 和枚举 | **它们是 Prompt 的一部分**，会进入送给模型的 JSON schema。改描述等于改 Prompt，要重跑评估 |
| **工具的形参就是送给模型的 JSON Schema** | `session` / `conversation_id` / 仓储对象一律不得出现在函数签名里；要传的靠 `contextvars.ContextVar` |
| **响应体开始发送之后的写入一律 `put_nowait` 投队列** | 那时 HTTP 状态码已经发出去了；队列满就丢弃 + warning，绝不在流里 await 数据库 |
| 依赖阶段 DB 失败返 **503**，不静默降级成"没有历史" | 静默降级会让"查不到历史"和"库挂了"永远分不出来 |
| 编排第二轮**摘掉工具**回灌，而不是"绑着但忽略" | 绑着就等于再给模型一次胡说八道的机会；摘掉才是真的收敛 |
| `query_logistics` 收**订单号**不收快递单号 | 模型手上只有订单号；多一次查表换快递单号是多余的一跳 |
| `create_ticket` 用 `contextvars.ContextVar` 拿 `conversation_id` | 见上「工具形参」——它是隐式上下文，不是模型该填的参数 |

## 工作方式

用户要求走 **Superpowers 流程**（brainstorm → 写计划 → 执行 → code review → finish）：

- 执行用 **executing-plans 的内联模式**（每任务自己写、自己测，最后整分支一次 code review）。
- 产出**不是可单测代码**的任务（纯 Prompt、评估集、数据类），把 TDD 那步换成**拿标注样例或评估集跑一遍验证**。
- **聊天页面是例外**：`static/index.html` 用 Vibe Coding 直接做，不套 brainstorm / TDD / code review。
- 每完成一个阶段就往**当章**的 `dev-notes/ch0N.md` **追记一段**（关键原话、关键产出、拒绝与纠偏、翻车与返工），
  **不许收尾时一次性补记**。
- 后端验证手法：Node 最小 DOM 桩驱动页面真实脚本（验行为）、Chrome 无头截图 + 读图（验视觉），
  见 `dev-notes/ch01.md` 阶段 11/12。
