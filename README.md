# Mew help · 电商智能客服

按章推进的智能客服系统。每一章是一个能独立验收的闭环。

**当前：ch02 Function Calling 工具链** —— ch01 的纯对话链路（流式对话、Prompt 模板、
结构化提取、最简多轮上下文）已完成；ch02 在此之上接了四张表、五个工具与单轮工具链编排。
还没有 Agent 循环与向量检索。

## 快速开始

```bash
uv sync                                    # 装依赖（Python 3.12）
cp .env.example .env                       # 填 LLM_API_KEY 与数据库口令

mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/02_seed.sql  # 7 条 FAQ

uv run uvicorn app.main:app --reload
```

打开 <http://localhost:8000/> 就是聊天页——**刷新即换新会话**，这是刻意的。

上游可换：改 `.env` 里的 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` 即可在
GPT / Claude / DeepSeek / Ollama 之间切换，**代码一行不动**。

## ch01 干了什么

需求四条，对应验收三条：

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 对话接口，SSE 流式逐 token 推送 | `app/routers/chat.py` + `fastapi.sse` | curl 能看到流式回复 ✅ |
| 2 | Prompt 管理，模板化 + 客服角色与行为约束 | `app/prompts/customer_service.py` | — |
| 3 | 售后描述 → 结构化字段（订单号 / 诉求类型 / 期望方案） | `app/routers/extract.py` + `with_structured_output` | 发一段描述拿到结构化 JSON ✅ |
| 4 | 多轮上下文，历史裁剪 + token 预算 | `app/memory.py` | 连问两轮，第二轮续上第一轮 ✅ |

### 两条请求链路

```
POST /api/chat                               POST /api/extract
─────────────────                            ──────────────────
依赖阶段（响应流开始前）                        请求体校验（空白串 → 400）
  ├ 会话不存？→ 空历史                            
  ├ 拼 System Prompt                            
  ├ trim_messages 按预算裁剪历史                 
  └ 连最少轮次都放不下 → HTTP 400 ────┐           with_structured_output(
                                      │             AfterSalesInfo,
流式阶段                               │             function_calling)
  ├ 上游 astream → event: token      │                  ↓
  ├ 上游异常     → event: error      │           校验回来的不是 schema → 500
  └ 正常结束     → event: done       │           上游失败              → 502
                                      │                  ↓
  finally：把 user + 已生成的回复                  {"order_id": …,
            写回会话（断连也写）◄──────┘              "issue_type": "换货",
                                                     "expected_resolution": …}
```

> ch02 起，user 消息改在依赖阶段就落库，回复改走写队列（见下文「ch02 的三个刻意的选择」）。

设计上有两个刻意的选择：

- **裁剪放在 FastAPI 依赖里做。** 生成器一旦开始 `yield`，HTTP 状态码就已经发出去了、
  再也改不了。依赖在响应体开始发送之前解析，所以超预算才能拿到真正的 400 而不是流里一个 error 事件。
- **上游中途出错也把已生成的部分写回历史。** 否则用户刷新重发时，会看到自己的上一条消息出现了两次。

### SSE 事件格式

```
event: token
data: {"text":"你"}

event: tool_start                     ← ch02
data: {"name":"query_logistics","args":{"order_id":"1001"}}

event: tool_end                       ← ch02
data: {"name":"query_logistics","ok":true,"not_found":false,"elapsed_ms":3}

event: error
data: {"message":"上游 500"}

event: done
data: {"session_id":"demo"}
```

## ch02 干了什么

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 四张表：会话 / 消息 / FAQ / 工单 | `app/models.py` + `sql/01_schema.sql` | `scripts.smoke_db` ✅ |
| 2 | 五个工具：订单 / 商品 / 物流 / FAQ / 工单 | `app/tools/` | 单测 + `eval.run_tool_eval` ✅ |
| 3 | 单轮工具链编排 | `app/routers/chat.py` | 三条真实用例 ✅ |
| 4 | 消息落库，响应开始后的写入走队列 | `app/repositories/` + `app/write_queue.py` | 命中 4 条 / 没找到 2 条 ✅ |

**单轮编排**：第一轮绑工具、token 照推 → 模型若调工具，执行并推 `tool_start` /
`tool_end` → **摘掉工具**把结果回灌，第二轮出最终回答。不是 Agent 循环——第二轮
模型压根无从再调，这是"只做单轮"最硬的保证。

### ch02 的三个刻意的选择

- **工具的形参就是送给模型的 JSON Schema。** `session` / `conversation_id` / 仓储对象
  一律不得进函数签名，要用的靠 `contextvars.ContextVar` 传——进了签名，模型就会
  开始给它编值。
- **查不到 ≠ 失败。** `ok=False` 是"工具没跑成"，`not_found=True` 是"跑了但没查到"。
  后者不重试、不标红，而且**这一对工具轨迹不落库**（只落 user + 最终回答）；
  故障照写，因为故障有诊断价值。
- **响应体开始发送之后的写入一律 `put_nowait` 投队列。** 那时 HTTP 状态码已经发出去了，
  断连时 `finally` 里的 `await` 会被立刻再次取消，什么都写不进去。

## 实测结果

单测不打真实上游，评估打真实上游，两者分开。

| 验证 | 命令 | 结果 |
|---|---|---|
| 单测 | `uv run pytest -q` | **134 passed**（不打上游、不打真库） |
| 提取准确率 | `uv run python -m eval.run_extraction_eval` | `order_id` 10/10、`issue_type` 10/10（通过线 90%） |
| System Prompt 硬边界 | `uv run python -m eval.run_prompt_probe` | 6 条探针：有无工具同一问题的对照、不许提及工具名、该拒绝时拒绝 |
| 验收 1 + 2 | `uv run python -m eval.run_chat_eval` | 20 chunk 流式到达（首 token 0.84s）；第二轮承接第一轮话题 |
| ch02 工具链验收 | `uv run python -m eval.run_tool_eval` | 三条用例全过：命中落 4 条、没找到落 2 条 |

> ⚠️ 评估脚本必须用 `-m` 形式，且必须在仓库根目录跑。非打包布局下按路径运行
> 会把 `sys.path[0]` 设成脚本目录，`import app` 直接失败。

**curl 版验收**

```bash
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","user_id":"visitor-1","message":"你好，我想咨询退货"}'

# ch02：会先推 tool_start / tool_end，再出基于工具数据的回答
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo2","user_id":"visitor-1","message":"订单 1001 的物流到哪了"}'

curl -X POST localhost:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 2024051234 的鞋子尺码不对，我想换成大一码的"}'
# → {"order_id":"2024051234","issue_type":"换货","expected_resolution":"换成大一码的"}
```

## 目录

```
app/
  config.py        配置唯一来源（pydantic-settings）
  db.py            全仓库唯一的建引擎处 + Base + get_session
  models.py        四张表的 ORM 映射
  repositories/    conversations / messages / faq / tickets
  tools/           五个工具 + 执行器（重试、超时、not_found）
  write_queue.py   响应开始后的写入队列
  llm.py           模型工厂：配置 → 一个 OpenAI 协议客户端
  memory.py        会话存储 + token 预算裁剪
  schemas.py       请求体与提取结果模型
  prompts/         客服 System Prompt / 提取 Prompt
  routers/         chat.py（SSE + 单轮工具链）、extract.py
  main.py          只做装配
sql/               建表与种子数据（教程版本 DDL）
eval/              评估集与四个真实模型验收脚本
tests/             134 个单测，不打上游、不打真库
static/index.html  单文件聊天页
dev-notes/         ch01.md · ch02.md，逐阶段开发留痕（含翻车与返工）
docs/superpowers/  各章的 spec 与实施计划
```

## 关键取舍

- **业务事实只能来自工具返回**：System Prompt 明令「用工具查、只信查到的、查不到就直说」。
  单号、金额、时效一律不许编——幻觉订单号比答不上来严重得多。
- **工具的形参就是 JSON Schema**：会话 id、仓储对象不许出现在函数签名里，靠
  `contextvars.ContextVar` 传。这是 ch02 最容易犯、后果最隐蔽的错：多一个参数，
  模型就会给它编一个值。
- **当前轮的用户消息不参与裁剪**：它是「请求本身」，不是可权衡的历史。裁剪只能删历史。
- **会话两道上限**（`MAX_SESSIONS` / `SESSION_TTL_SECONDS`）：分别管「调用方不停传
  new session_id」和「会话建了再也不回来」。ch01 的 `SESSION_MAX_TURNS` 已随落库退场——
  历史在 `messages` 表里，读取由 `HISTORY_READ_LIMIT` 在 SQL 侧限死。
- **`LLM_EXTRA_BODY` 是厂商私有参数的逃生口**：DeepSeek V4 默认开 thinking，
  首 token 要 5 秒，且思维链走 `reasoning_content` 字段会被 LangChain 丢掉——用户纯等 5 秒黑屏。
  留空则请求体是纯 OpenAI 协议，这是换上游最安全的默认值。

## 后续章节明确不做（ch03+）

Agent 循环、向量检索、Langfuse 观测、鉴权与限流。

架构不得阻碍它们——依赖单向，`routers/` 不被下层 import，后续章节的层能直接插进来。

## 文档

| 文档 | 给谁看 |
|---|---|
| `docs/superpowers/specs/2026-10-10-…-design.md` | ch01 的 spec，**冲突时以它为准** |
| `docs/superpowers/specs/2026-10-13-…-function-calling-design.md` | ch02 的 spec，**ch02 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-10-…-pure-conversation.md` | ch01：9 个任务的实施计划 |
| `docs/superpowers/plans/2026-10-14-…-function-calling.md` | ch02：12 个任务的实施计划 |
| `dev-notes/ch01.md` · `dev-notes/ch02.md` | 开发过程留痕：关键原话、裁定、翻车与返工 |
| `CLAUDE.md` | 给 Claude Code 的工作约定 |
