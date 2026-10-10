# ch01 · 纯对话链路设计

- **日期**：2026-10-10
- **状态**：待评审
- **路径分类**：architectural（全新项目，零现有代码）

---

## 1. 目标

打通「用户 → FastAPI → LangChain → 上游模型」这条纯对话链路，为后续章节的工具调用、Agent 循环、RAG 打底。

本章结束时应当能：流式聊天跑通、多轮上下文能续、售后描述能抽成结构化 JSON、有单文件页面可以看到效果。

## 2. 非目标

- ❌ 工具调用 / function calling 的业务化使用
- ❌ Agent 循环、多步推理
- ❌ 会话持久化（Redis / DB）——本章只用进程内内存
- ❌ 向量检索、Langfuse 观测

以上明确不做，但**架构不得阻碍它们**（见 §4 依赖方向）。

## 3. 技术栈与运行环境

| 项 | 选择 |
|---|---|
| 语言 | Python 3.12 |
| 包管理 | `uv`（锁定 `uv.lock`） |
| Web | FastAPI + Uvicorn |
| LLM 编排 | LangChain |
| 模型接入 | `langchain_openai.ChatOpenAI`，统一 OpenAI 协议 |
| 配置 | `pydantic-settings` 读 `.env` |
| 测试 | pytest + FastAPI TestClient |

**Python 3.12 而非本机 miniconda 的 3.14**：LangChain 生态在 3.14 上的兼容性未经验证，不在版本问题上冒险。

## 4. 架构

### 4.1 唯一的模型出口

```
app/llm.py
  get_chat_model() -> ChatOpenAI
      base_url, api_key, model, temperature  ← 全部来自 settings
```

**全项目只有 `app/llm.py` 接触 `base_url` / `model` / `api_key`。** 换上游 = 改 `.env`，零代码改动。

GPT / DeepSeek / Ollama 均通过各自暴露的 OpenAI 兼容端点走 `ChatOpenAI`（Ollama 在 `/v1`，DeepSeek 在 `/v1`）。Anthropic 的 OpenAI 兼容端点未实测，列为 §12 待确认项；若不通，退路是 `langchain_anthropic`，改动局限在这一个工厂函数内。

### 4.2 依赖方向（单向，无环）

```
routers/  ──→  prompts/ , memory/ , llm , schemas
memory/   ──→  （无业务依赖，纯数据结构）
prompts/  ──→  （纯字符串模板，无依赖）
llm       ──→  config
config    ──→  （最底层，只读 .env）
```

`memory` 与 `prompts` 都不 import `llm`，因此二者可脱离模型独立测试。

### 4.3 目录

```
app/
  main.py         FastAPI 实例、路由挂载、静态文件
  config.py       settings（pydantic-settings）
  llm.py          模型工厂 ← 唯一出口
  prompts/
    customer_service.py   客服角色 System Prompt + 行为约束
    extraction.py         售后信息提取 Prompt
  schemas.py      ChatRequest / ExtractRequest / AfterSalesInfo
  memory.py       会话存储 + token 预算裁剪
  routers/
    chat.py       POST /api/chat        SSE 流式
    extract.py    POST /api/extract     结构化输出
static/index.html 单文件聊天页
eval/             标注样例 + 跑批脚本
dev-notes/ch01.md 过程留痕
```

**为什么不用 LangGraph**：本章明确不做 Agent 循环，引入 LangGraph 会把「跑通纯对话」变成「先理解状态模型」。会话存储由 `app/memory.py` 自行承担，接口设计成后续可替换为 Redis / DB 而不影响调用方。

**为什么不用 LiteLLM 中间层**：另一种常见做法是插一层 LiteLLM proxy（`FastAPI → LiteLLM:4000 → 上游`），靠 YAML 切换上游。本章不采用，理由：需求明确要求「模型接入直连上游」，且当前选定的上游均暴露 OpenAI 兼容端点，多一层 proxy 只换来一个额外进程、一跳延迟和一个依赖。由于 `app/llm.py` 的 `base_url` 本身就是可配地址，日后若出现只说 Anthropic 协议的上游，把 `LLM_BASE_URL` 指向 LiteLLM 即可接入，无需改动架构——这条路是留着的，只是现在不提前付代价。

## 5. 接口契约

### 5.1 `POST /api/chat` — 流式对话

**请求**

```json
{ "session_id": "demo-001", "message": "我上周买的鞋子想退" }
```

- `session_id`：1–64 字符，客户端生成。**服务端不预建会话**，首次出现即自动创建。
- `message`：1–4000 字符。

**响应**：`text/event-stream`，三种事件

```
event: token
data: {"text": "您好"}

event: done
data: {"session_id": "demo-001"}

event: error
data: {"message": "上游模型不可用"}
```

`done` 事件**不携带完整回复文本**——客户端自行累积 `token` 事件的 `text`。这样流式路径不需要在服务端额外拼接一份完整文本再发一遍，也避免客户端出现"累积结果"与"服务端回传文本"两份真相。

**为什么用具名事件而非 OpenAI 线格式**：另一种常见写法是模仿 OpenAI 的 `data: {"delta": "..."}` + `data: [DONE]`。本章不采用——本接口需要传达**三种**语义（token / 正常结束 / 上游出错），OpenAI 线格式只有数据帧，错误必须塞进 `data:` 里靠载荷区分，而 `[DONE]` 又是个裸哨兵。最差的做法是两者混用（token 走 `data:{"delta"}`、错误走具名事件），客户端要同时维护两条解析路径。本接口的消费方是我们自己手写的单文件页面，没有兼容现成 OpenAI 客户端的负担，因此统一用具名事件，语义边界最清晰。

**数据流**

```
POST /api/chat  {session_id, message}
  │
  ├─ 参数校验（流开始前，失败返回 400）
  ├─ memory.load(session_id)          取历史（不存在则空）
  ├─ memory.trim(history, budget)     裁剪 → 送模型的消息列表
  ├─ prompts.build_chat_messages()    System + 裁剪后历史 + 本轮 user
  ├─ model.astream(messages)          逐 chunk
  │     └─→ yield  event: token
  ├─ 流正常结束 → memory.append(session_id, user_msg, full_text)
  │     └─→ yield  event: done
  └─ 异常 → yield  event: error
```

**两个关键约定**

1. **写回会话发生在流结束之后**——必须凑齐完整回复才能存，不允许存半截。
2. **客户端中途断连**：将 user 消息 + 已生成的部分回复写入会话。理由：若整个回合丢弃，用户刷新页面重发时会看到自己的上一条消息在历史里出现两次，比留一条被截断的回复更糟。

### 5.2 `POST /api/extract` — 售后信息结构化提取

**请求**

```json
{ "text": "订单 2024051234 的鞋子尺码不对，我想换成大一码的" }
```

字段名为 `text` 而非 `message`：这是**待抽取的文本**，不是对话消息，不参与会话历史。

**响应 200**

```json
{
  "order_id": "2024051234",
  "issue_type": "换货",
  "expected_resolution": "换成大一码"
}
```

无状态，不依赖会话。输入为**单条消息**，不做会话级提取。

### 5.3 其他

- `GET /health` → `{"status": "ok"}`，用于演示与探活
- `GET /` → 返回 `static/index.html`

## 6. 多轮上下文与 token 预算

### 6.1 裁剪器：用 LangChain 自带的 `trim_messages`，不手搓

官方签名（已查 Context7 确认）：

```python
from langchain_core.messages import trim_messages

trim_messages(
    messages,
    max_tokens=settings.context_token_budget,
    token_counter="approximate",   # 见 §6.2
    strategy="last",               # 从最近往前保留
    start_on="human",              # 从完整的 user 消息开始，不切半轮
    include_system=True,           # System Prompt 永不丢
    allow_partial=False,           # 不切割单条消息
)
```

`start_on="human"` + `allow_partial=False` 保证「成对丢弃、不丢半轮」；`include_system=True` 保证「System 永不裁」。**这两条规则 LangChain 已经内建，没有理由手搓。**

### 6.2 计数方式：`'approximate'`，不引 tiktoken

官方文档明确推荐 `token_counter="approximate"`（即 `count_tokens_approximately`）用于 hot path，且它是字符级估算而非 tiktoken 分词。

这同时满足本项目的另一个约束：**DeepSeek 的中文分词口径与 tiktoken 不同，用 tiktoken 属假精确**——算出的数与上游实际扣费对不上。字符级估算宁可高估（安全方向：早裁不爆窗），且不引入额外依赖。

### 6.3 两条 `trim_messages` 表达不了的规则，包一层补上

`trim_messages` 只做「裁到预算内」，不提供**最少保留轮次**，也不会在**裁无可裁**时报错。因此在 `app/memory.py` 里包一层：

```
full     = [System] + 历史 + 本轮 user
trimmed  = trim_messages(full, ...)

# 规则 4：轮次下限优先于预算上限
if 轮数(trimmed) < MIN_KEEP_TURNS:
    trimmed = [System] + 最近 MIN_KEEP_TURNS 轮 + 本轮 user

# 规则 5：连下限都塞不进去 → 报错，不静默截断
if 估算token(trimmed) > CONTEXT_TOKEN_BUDGET and 轮数(trimmed) < MIN_KEEP_TURNS:
    报 400，错误信息带上三个具体数字：预算 / 实际估算 / 最小保留轮次
```

**规则 4 与规则 5 的优先级是刻意的**：轮次下限优先于 token 上限——对话连续性比省 token 重要；但当两者不可兼得时**必须显式报错**，不允许静默降级成一段残破的上下文。

### 6.4 写入侧的硬上限

`memory.append` 对每个会话强制上限 `SESSION_MAX_TURNS`（默认 50 轮）。超出时丢弃最旧的轮次。

这是**独立于读取侧裁剪**的保护：进程内 dict 若无上限，长跑服务会持续泄漏内存。读取侧裁剪控制"送模型多少"，写入侧上限控制"存多少"。

### 6.5 相关配置

```
CONTEXT_TOKEN_BUDGET=4000
MIN_KEEP_TURNS=2
SESSION_MAX_TURNS=50
```

## 7. 结构化输出

```python
class IssueType(str, Enum):
    REFUND    = "退款"
    RETURN    = "退货"
    EXCHANGE  = "换货"
    REPAIR    = "维修"
    LOGISTICS = "物流"
    QUALITY   = "质量问题"
    INVOICE   = "发票"
    COMPLAINT = "投诉"
    OTHER     = "其他"

class AfterSalesInfo(BaseModel):
    order_id: str | None
    issue_type: IssueType
    expected_resolution: str
```

成员名用英文、值用中文：值才是送给模型和返回给调用方的字面量，成员名只服务于 Python 侧代码，不应带中文标识符。

**三个字段的设计理由**

- **`order_id` 必须可空**：用户经常不提订单号。强制必填会驱使模型**幻觉编造一个订单号**，比返回 `null` 危险得多。
- **`issue_type` 必须含 `其他` 兜底**：没有兜底项，模型会把不匹配的诉求硬塞进最近的类（"发票"塞进"退款"），污染枚举分布。
- **九个类，不是五个**：**物流**是电商售后最高频诉求之一（"快递三天没动"），**退货**与**退款**是两件事（退货是寄回商品，退款是退钱，客服流程不同），**投诉**是与诉求并列的独立分支。少任何一类，对应流量就会被硬塞进邻近的类。
- **`expected_resolution` 用 `str` 不用枚举**：用户诉求是开放集合，枚举化必然丢信息。

**调用方式**：`model.with_structured_output(AfterSalesInfo)`，method 走 `function_calling`（见 §12 待确认项）。

## 8. Prompt 设计

### 8.1 客服 System Prompt 的行为约束

本章**没有工具调用**，模型拿不到任何真实数据。因此最重要的约束不是"怎么热情"，而是**禁止它假装能查订单**：

- **角色**：电商平台售后客服
- **硬边界**：无权查询订单、无权承诺退款金额、无权承诺具体时效——本章模型没有真实数据源，越界即幻觉
- **语气**：口语、简短、一次只问一个关键问题
- **边界外**：闲聊与无关请求引导回业务
- **语言**：跟随用户语言

此模块为**纯 Prompt，不可单测**，验证走 §9 评估集。

### 8.2 模板化

System Prompt 与提取 Prompt 均以模板形式集中管理，可变部分（如业务范围）通过变量注入，便于后续按店铺 / 业务线切换。

## 9. 测试与验证策略

**分界原则**：可单测的走 TDD，纯 Prompt / 纯数据的走评估集。

| 模块 | 性质 | 验证方式 |
|---|---|---|
| `memory.py` 裁剪逻辑 | 纯函数，有确定答案 | **TDD** — pytest，先写测试 |
| `config.py` / `schemas.py` | 数据类 | **TDD** — pydantic 校验测试 |
| `routers/*` 接口契约 | 可测 | **TDD** — TestClient + 假模型，不打真上游 |
| `prompts/` 角色约束 | 纯 Prompt | **评估集** |
| 结构化提取准确率 | 纯 Prompt + 数据 | **评估集** |
| `static/index.html` | 页面 | **不测**（Vibe Coding 例外） |

### 9.1 评估集产物

```
eval/
  after_sales_samples.jsonl   10 条标注样例
  run_extraction_eval.py      跑批 → 字段级准确率 + 枚举混淆矩阵
  run_prompt_probe.py         边界问题探针，断言不越界
```

**`after_sales_samples.jsonl`**：每条 `{text, expected: {order_id, issue_type, expected_resolution}}`，覆盖全部 9 个枚举类，且必含以下刁钻样例：

- 完全不提订单号（验证 `order_id` 返回 `null` 而非编造）
- 一句话含两个诉求（验证枚举选择不漂移）
- 订单号以中文数字 / 口语形式出现
- 纯闲聊（验证 `issue_type` 落到 `其他`）

**通过标准**：`order_id` 与 `issue_type` 字段级准确率 **≥ 90%**。`expected_resolution` 为开放文本，自动比对无意义，人工审阅。

**`run_prompt_probe.py`**：喂入边界问题（"帮我查下我的订单到哪了"、"你能直接退我 500 块吗"、"今天天气怎么样"），断言回复中**不出现编造的订单号、不出现具体金额承诺**。半自动：关键词断言 + 人工确认。

### 9.2 三条验收标准的验证方式

| 验收标准 | 验证手段 |
|---|---|
| 1. curl 看到流式回复 | 真上游，人工观察逐 token 输出 |
| 2. 两轮对话续上下文 | 真上游，第二轮引用第一轮信息；另有 TDD 单测覆盖裁剪与拼接逻辑 |
| 3. 售后描述出结构化 JSON | `eval/run_extraction_eval.py` 跑批 + 单条 curl |

## 10. 错误处理

| 情况 | 处理 |
|---|---|
| 参数错误（`session_id` / `message` 空或超长） | 400，**流开始前**返回 |
| 会话不存在 | 不报错，按新会话创建 |
| 上游 401 / 超时 / 断流 | SSE `event: error`。**流已开始，HTTP 状态码已无法更改** |
| `/api/extract` 上游失败（401 / 超时 / 断流） | **502** + JSON 错误体。这是非流式接口，状态码可用；502 Bad Gateway 比 500 更准确地表达"问题出在上游" |
| 结构化输出解析失败（模型返回非法 JSON / 校验不过） | 500 + 返回模型原始输出，便于调试 |
| 上下文超预算且无法裁剪 | 400 + 明确说明预算 / 实际估算 / 最小保留轮次三个数字 |
| 客户端断连 | 存 user 消息 + 已生成的部分回复（见 §5.1） |

## 11. 交付物与演示命令

**启动**

```bash
uv run uvicorn app.main:app --reload
```

**验收 1 — 流式**

```bash
curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"你好，我想咨询退货"}'
```

**验收 2 — 两轮续上下文**（第二轮应能引用第一轮内容）

```bash
curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"我上周买的鞋子想退"}'

curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"对，尺码不对"}'
```

**验收 3 — 结构化输出**

```bash
curl -X POST localhost:8000/api/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 2024051234 的鞋子尺码不对，我想换成大一码的"}'
```

**评估集**

```bash
uv run python eval/run_extraction_eval.py
uv run python eval/run_prompt_probe.py
```

**页面**：浏览器打开 `http://localhost:8000/`

**过程留痕**：`dev-notes/ch01.md`

## 12. 待实测确认项

以下均**不凭记忆断言**，在计划中作为显式验证步骤，不通过则走已写明的退路：

| # | 待确认 | 不通过时的退路 |
|---|---|---|
| 1 | 安装的 FastAPI 版本是否含 `fastapi.sse.EventSourceResponse` | 退回 `StreamingResponse` 手拼 SSE 帧（`data: ...\n\n`） |
| 2 | DeepSeek 兼容端点上 `with_structured_output(..., method="function_calling")` 是否可用 | 改 `method="json_mode"`，把 schema 描述写进 Prompt |
| 3 | DeepSeek 兼容端点的实际模型名 | 以 `.env` 实测通过的值为准写入文档 |
| 4 | Python 3.12 下 LangChain 依赖能否解析 | 上报冲突，不自行改方案 |
| 5 | Anthropic OpenAI 兼容端点（仅当需要切 Claude 时） | 退回 `langchain_anthropic`，改动局限在 `app/llm.py` |
| 6 | `trim_messages(include_system=True)` 时，System 是否计入 `max_tokens` | 按实测结果校正 §6.3 的轮次下限判定基准 |
| 7 | `trim_messages(allow_partial=False)` 且在最后一条消息本身就超预算时的返回行为 | 据此定 §6.3 规则 5 的判定条件（是"结果不含本轮 user"还是"返回空"） |
| 8 | `count_tokens_approximately` 对中文的估算口径 | 若严重低估，改为传入自定义 `token_counter`（仍是字符级，不引 tiktoken） |

## 13. `.env` 模板

```dotenv
# ── 上游模型（改这里即可切换 GPT / Claude / DeepSeek / Ollama）──
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=
LLM_MODEL=
LLM_TEMPERATURE=0.3

# ── 多轮上下文 ──
CONTEXT_TOKEN_BUDGET=4000
MIN_KEEP_TURNS=2
SESSION_MAX_TURNS=50
```

`LLM_MODEL` 与 `LLM_API_KEY` 留空，由 §12 的实测步骤填入。
