# CLAUDE.md

本文件为 Claude Code（claude.ai/code）在本仓库中工作时提供指导。

## 这是什么

电商智能客服系统，**按章推进**——每一章是一个能独立验收的闭环，不是按层堆叠。

| 章 | 主题 | 状态 |
|---|---|---|
| **ch01** | **纯对话链路**：SSE 流式对话 + Prompt 模板 + 结构化提取 + 最简多轮上下文 | ✅ 已完成 |
| ch02+ | 工具调用 / Agent 循环 / 会话持久化 / 向量检索 / Langfuse | 未开始 |

ch01 的分支是 `ch01-pure-conversation`，**13 个提交，尚未合回 `main`**，仓库**没有配置远程**。
`main` 上只有三个文档提交（spec、spec 修订、实施计划）。

设计与计划文档（改代码前先读，它们是权威）：

- `docs/superpowers/specs/2026-10-10-ch01-pure-conversation-design.md` —— ch01 的 spec，**冲突时以它为准**
- `docs/superpowers/plans/2026-10-10-ch01-pure-conversation.md` —— 9 个任务的实施计划，是 spec 的论证
- `dev-notes/ch01.md` —— 逐阶段开发留痕，翻车与返工都在里面，**排查问题先看它**

## 常用命令

```bash
uv run uvicorn app.main:app --reload     # 起服务；聊天页在 http://localhost:8000/

uv run pytest -q                         # 全部单测，51 个，不碰真实上游
uv run pytest tests/test_memory.py -q    # 单个文件

# 真实模型验收（会花钱打上游），三个都必须在仓库根目录用 -m 形式跑
uv run python -m eval.run_extraction_eval   # 提取准确率，≥90% 才退出码 0
uv run python -m eval.run_prompt_probe      # System Prompt 硬边界
uv run python -m eval.run_chat_eval         # 验收 1（流式）+ 验收 2（多轮续接）
uv run python -m scripts.smoke_llm          # 上游连通性冒烟

uv run python -m <任何脚本>                 # ⚠️ 一律用 -m，见下「三个坑」
```

## 硬约束

1. **技术栈定死**：Python 3.12 + FastAPI + LangChain，**单进程直连上游**，应用侧统一说 OpenAI
   协议，地址 / 模型名 / 密钥全在 `.env`。不用 LiteLLM，不引任何中间网关。
   换 GPT / Claude / DeepSeek / Ollama **只改 `.env`，代码一行不动**——这是这套设计的前提，
   破坏它就等于破坏了 ch01 的核心卖点。
2. **涉及具体库、框架、API 的用法，先用 Context7 MCP 查最新官方文档再动手**，不要凭记忆写。
   版本对不上的 API 是返工重灾区（本项目已实测踩到过 `fastapi.sse` 的用法差异）。
3. **`.env` 不进 git**（已在 `.gitignore`）。`.env.example` 是要提交的模板，
   改配置项时**必须同步更新它**——它是新同学唯一的配置文档。
4. **发现选型矛盾或走不通时，停下来问**，不要自行换方案。
5. 本仓库是独立项目仓库，`rm -rf *` 之类的破坏性操作需要先确认。

## 布局与依赖方向

```
app/config.py      ← 配置唯一来源（pydantic-settings）
   ↓
app/llm.py         ← 模型工厂，把配置翻译成一个 ChatOpenAI
   ↓
app/prompts/       ← Prompt 模板（customer_service.py / extraction.py）
app/memory.py      ← 会话存储 + token 预算裁剪
app/schemas.py     ← 请求体与提取结果模型
   ↓
app/routers/       ← chat.py（SSE）/ extract.py
   ↓
app/main.py        ← 只做装配：建 app、挂路由、异常处理器、静态页
```

**依赖单向，不许反向。** `routers/` 不被任何下层 import，`main.py` 只做装配不做业务——
这是为了后续章节（工具层、Agent 层）能插进来而不动已有代码。

`eval/` 是跑真实验收的脚本，`tests/` 是单测，两者**不共用代码路径**是刻意的：
单测不打上游，评估打真实上游，混在一起会导致单测变慢变贵。

## 三个坑（都已踩过一次，别再踩）

1. **`fastapi.sse` 的两种用法只有一种对。**
   必须用装饰器形式 `@router.post(..., response_class=EventSourceResponse)` + async generator
   handler；`return EventSourceResponse(gen())` 会在运行时炸 `AttributeError`。
   另：`ServerSentEvent(data=dict)` **会自动 JSON 编码**，再 `json.dumps` 一次会静默双重编码。

2. **脚本一律 `uv run python -m <module>`，不要 `uv run python path/to/script.py`。**
   本项目是 uv 非打包布局（`pyproject.toml` 里**没有** `[build-system]`），按路径运行会把
   `sys.path[0]` 设成脚本所在目录，`import app` 直接 `ModuleNotFoundError`。

3. **Windows 控制台默认 GBK**，脚本里打印 `✓` / `✗` 这类符号会 `UnicodeEncodeError`。
   所有带输出的脚本结尾都有 `sys.stdout.reconfigure(encoding="utf-8")`，照抄即可。

## 测试约定

- `pytest`，配置在 `pyproject.toml` 的 `[tool.pytest.ini_options]`，`testpaths = ["tests"]`。
- **pytest-asyncio 是 STRICT 模式**：异步测试必须显式加 `@pytest.mark.asyncio`。
- **单测永不打真实上游**。`tests/conftest.py` 提供 `FakeChatModel`（产出真实的 `AIMessageChunk`）
  与 `client` / `store` fixtures，通过 `app.dependency_overrides` 注入；fixture 退出时
  `dependency_overrides.clear()`。
- **跳过高层的假替代**：测试用假模型，但假模型吐的是真的 LangChain 消息对象，
  路由、SSE 序列化、裁剪逻辑走的全是生产代码路径。
- 断连路径的自定义测试**不走 HTTP**——`TestClient` 没法在流中途掐断，
  所以直接驱动 `_stream_reply` 并让它抛 `asyncio.CancelledError`。

## 已经定下来的设计决策（改之前先读理由）

这些都在代码注释和 dev-notes 里有完整论证，**不要在没有理由的情况下推翻**：

| 决策 | 一句话理由 |
|---|---|
| System Prompt 写死「不接订单/物流/支付系统」 | 本章无工具调用，任何具体单号/金额/时效都是幻觉，后果比答不上来严重 |
| 当前轮的 user 消息**不参与** token 裁剪 | 它是「请求本身」，不是可权衡的历史；裁剪只能删历史 |
| 生成器里全程同步、`await` 只在 `astream` 上 | 客户端断连时 `finally` 里的 `await` 会被立刻再次取消，写不进东西 |
| 断连也要把 user + 已生成的部分写回历史 | 否则用户重发时看到自己的上一条出现了两次 |
| 会话**三道**上限（`SESSION_MAX_TURNS` / `MAX_SESSIONS` / `SESSION_TTL_SECONDS`） | 三道管三个不同的攻击面，只设第一道，第二种能把进程内存吃干净 |
| `LLM_EXTRA_BODY` 这个 JSON 逃生口 | 厂商私有参数（如 DeepSeek 的 `thinking`）必须能关掉；留空则请求体是纯 OpenAI 协议 |
| 参数校验失败返 **400** 而不是 FastAPI 默认的 422 | spec §10 把「参数错误」和「上下文超预算」都定为 400——对客户端它们是同一件事：没打到上游，改请求再试 |
| `app/schemas.py` 里的 `Field(description=...)` 和枚举 | **它们是 Prompt 的一部分**，会进入送给模型的 JSON schema。改描述等于改 Prompt，要重跑评估 |

## 工作方式

用户要求走 **Superpowers 流程**（brainstorm → 写计划 → 执行 → code review → finish）：

- 产出**不是可单测代码**的任务（纯 Prompt、评估集、数据类），把 TDD 那步换成**拿标注样例或评估集跑一遍验证**。
- **聊天页面是例外**：`static/index.html` 用 Vibe Coding 直接做，不套 brainstorm / TDD / code review。
- 每完成一个阶段就往 `dev-notes/ch01.md` **追记一段**（关键原话、关键产出、拒绝与纠偏、翻车与返工），
  **不许收尾时一次性补记**。
