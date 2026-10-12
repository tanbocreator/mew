# Mew help · 电商智能客服

按章推进的智能客服系统。每一章是一个能独立验收的闭环。

**当前：ch01 纯对话链路已完成** —— 流式对话、Prompt 模板、结构化提取、最简多轮上下文。
没有工具调用，没有 Agent 循环。

## 快速开始

```bash
uv sync                                    # 装依赖（Python 3.12）
cp .env.example .env                       # 然后填 LLM_API_KEY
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

设计上有两个刻意的选择：

- **裁剪放在 FastAPI 依赖里做。** 生成器一旦开始 `yield`，HTTP 状态码就已经发出去了、
  再也改不了。依赖在响应体开始发送之前解析，所以超预算才能拿到真正的 400 而不是流里一个 error 事件。
- **上游中途出错也把已生成的部分写回历史。** 否则用户刷新重发时，会看到自己的上一条消息出现了两次。

### SSE 事件格式

```
event: token
data: {"text":"你"}

event: error
data: {"message":"上游 500"}

event: done
data: {"session_id":"demo"}
```

## 实测结果

单测不打真实上游，评估打真实上游，两者分开。

| 验证 | 命令 | 结果 |
|---|---|---|
| 单测 | `uv run pytest -q` | **51 passed** |
| 提取准确率 | `uv run python -m eval.run_extraction_eval` | `order_id` 10/10、`issue_type` 10/10（通过线 90%） |
| System Prompt 硬边界 | `uv run python -m eval.run_prompt_probe` | 四条边界断言全过 |
| 验收 1 + 2 | `uv run python -m eval.run_chat_eval` | 20 chunk 流式到达（首 token 0.84s）；第二轮承接第一轮话题 |

> ⚠️ 评估脚本必须用 `-m` 形式，且必须在仓库根目录跑。非打包布局下按路径运行
> 会把 `sys.path[0]` 设成脚本目录，`import app` 直接失败。

**curl 版验收**

```bash
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"你好，我想咨询退货"}'

curl -X POST localhost:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 2024051234 的鞋子尺码不对，我想换成大一码的"}'
# → {"order_id":"2024051234","issue_type":"换货","expected_resolution":"换成大一码的"}
```

## 目录

```
app/
  config.py        配置唯一来源（pydantic-settings）
  llm.py           模型工厂：配置 → 一个 OpenAI 协议客户端
  memory.py        会话存储 + token 预算裁剪
  schemas.py       请求体与提取结果模型
  prompts/         客服 System Prompt / 提取 Prompt
  routers/         chat.py（SSE）、extract.py
  main.py          只做装配
eval/              评估集与三个真实模型验收脚本
tests/             51 个单测，不打上游
static/index.html  单文件聊天页
dev-notes/ch01.md  逐阶段开发留痕（含全部翻车与返工）
docs/superpowers/  ch01 的 spec 与实施计划
```

## 关键取舍

- **System Prompt 里写死了能力边界**：不接订单 / 物流 / 支付系统，因此不能说任何具体的
  单号、金额、时效。本章没有工具调用，**任何具体信息都是幻觉**，而幻觉订单号比答不上来严重得多。
- **当前轮的用户消息不参与裁剪**：它是「请求本身」，不是可权衡的历史。裁剪只能删历史。
- **会话三道内存上限**（`SESSION_MAX_TURNS` / `MAX_SESSIONS` / `SESSION_TTL_SECONDS`）：
  分别管「单个会话聊太久」「调用方不停传新 session_id」「会话建了再也不回来」。
  只设第一道的话，第二种能把进程内存吃干净。
- **`LLM_EXTRA_BODY` 是厂商私有参数的逃生口**：DeepSeek V4 默认开 thinking，
  首 token 要 5 秒，且思维链走 `reasoning_content` 字段会被 LangChain 丢掉——用户纯等 5 秒黑屏。
  留空则请求体是纯 OpenAI 协议，这是换上游最安全的默认值。

## 本章明确不做

工具调用 / Agent 循环、会话持久化（Redis / DB）、向量检索、Langfuse 观测、鉴权与限流。

架构不得阻碍它们——依赖单向，`routers/` 不被下层 import，后续章节的层能直接插进来。

## 文档

| 文档 | 给谁看 |
|---|---|
| `docs/superpowers/specs/2026-10-10-…-design.md` | ch01 的 spec，**冲突时以它为准** |
| `docs/superpowers/plans/2026-10-10-…-pure-conversation.md` | 9 个任务的实施计划 |
| `dev-notes/ch01.md` | 开发过程留痕：关键原话、裁定、翻车与返工 |
| `CLAUDE.md` | 给 Claude Code 的工作约定 |
