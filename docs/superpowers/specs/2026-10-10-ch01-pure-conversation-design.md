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

**流式写入契约（三条，均经实测确定）**

**1. 只在拿到完整一轮之后写回**——正常结束时才把 user + 完整回复存入会话。

**2. 客户端中途断连**的检测与处理。实测（探针脚本见 §14）确认了四件事：

| 问题 | 实测结果 |
|---|---|
| 响应生成器收到什么异常 | `asyncio.CancelledError`（**不是** `GeneratorExit`） |
| `finally` 还跑不跑 | 跑 |
| `finally` 里能不能 `await` | **不能**——任何 `await` 会被同一个取消作用域立刻再次取消 |
| 上游连接会不会被掐掉 | 会。`astream` 的 `finally` **先于**响应生成器的 `finally` 触发，连接随调用栈展开而释放 |

由此得出三条实现约束，都是不写下来就一定会踩的：

- **持久化必须在 `finally` 里同步完成**。`SessionStore.append` 是同步方法（`threading.Lock`），满足这一条。日后若换成 Redis 这类异步后端，断连路径会**静默失效**——不是报错，是不写，届时需要单独的补偿机制。
- **不得吞掉 `CancelledError`**。它继承自 `BaseException`，`except Exception` 天然捕不到它——这让"上游被取消"成为默认行为。但若有人写成 `except BaseException` 或 `except CancelledError` 又不 re-raise，上游会继续生成到结束，白烧 token 且无人知晓。
- **必须在响应生成器里直接迭代 `model.astream()`**，不要经 `asyncio.Queue` 或后台 task 中转。取消靠调用栈展开传导，中间隔一层任务就传不到上游。

**3. 断连也要写回**：将 user 消息 + 已生成的部分回复写入会话。理由：若整个回合丢弃，用户刷新页面重发时会看到自己的上一条消息在历史里出现两次，比留一条被截断的回复更糟。上游出错（`event: error`）走同一套写回逻辑——已生成的部分同样是"用户已经看到过的内容"。

**唯一不写的情况：回复文本为空。** 这条规则**不区分路径**——断连前一个 token 都没发出、上游立刻报错、模型正常返回空字符串，一视同仁。原因是同一个：空的 AIMessage 进了历史，下一轮 `build_context` 裁剪时会被当成一条**真实回复**计入完整轮数，`min_keep_turns` 的判定基准随之失真。代价是这一轮的 user 消息也不会留在历史里——但这是两害相权：留下一条消息，好过留下一条与它配对不上的空气回复。

三条路径（正常完成 / 上游出错 / 客户端断连）用**同一个 `finally` 收口**，不各写一份：`finally` 在三种情况下都会执行（实测），而 `append` 是同步方法，满足 §5.1 约束二里「`finally` 中不能 `await`」的限制。`done` 事件只在正常完成时发。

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

### 6.4 写入侧的两道上限

`memory` 必须同时限制**每会话轮次**和**会话总数**。只限前者是不够的——那正是容易漏掉的地方：

| 上限 | 配置 | 作用 |
|---|---|---|
| 每会话轮次 | `SESSION_MAX_TURNS`（默认 50） | 单会话超出时丢弃最旧的轮次 |
| 会话总数 | `MAX_SESSIONS`（默认 1000） | 超出时淘汰**最久未活动**的会话（LRU） |

**为什么必须限会话总数**：进程内是 `session_id → 历史` 的 dict。只限每会话轮次的话，1000 个不同 `session_id` 各存 50 轮照样无界增长——一个公网可达的服务，会话数由调用方决定，不由我们决定。**这条上限挡的是"调用方传新 session_id"，不是"同一会话聊太久"。**

另设空闲过期 `SESSION_TTL_SECONDS`（默认 3600）：超过该时长未活动的会话视为可回收。

**淘汰是惰性的，不起后台任务。** 只在需要为新会话腾位置时执行：

```
ensure_capacity():
    1. 先清掉 last_seen 超过 TTL 的会话
    2. 仍然满 → 按 last_seen 从旧到新淘汰，直到腾出空位
```

选惰性而非后台清理线程的理由：没有定时器、没有并发写、行为完全由 store 当前状态决定，因此**可被确定性单测覆盖**。`SessionStore` 接受一个可注入的时钟（默认 `time.monotonic`），测试直接推进时间，不需要 `sleep`。

**默认值的内存上界**（量级估算，用于确认默认值不是拍脑袋）：每会话 50 轮 ≈ 100 条消息，中文消息平均 150 字，CPython 存 CJK 按 2 字节/字符 → 约 30 KB/会话，加对象开销按 50 KB 计。1000 会话 ≈ **50 MB 上界**。

这三条是**独立于读取侧裁剪**的另一道保护：读取侧裁剪控制「送模型多少」，写入侧上限控制「存多少」。

### 6.5 相关配置

```
CONTEXT_TOKEN_BUDGET=4000
MIN_KEEP_TURNS=2
SESSION_MAX_TURNS=50
MAX_SESSIONS=1000
SESSION_TTL_SECONDS=3600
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

**调用方式**：`model.with_structured_output(AfterSalesInfo, method="function_calling")`。

实测确认（§12 #2）：`function_calling` 可用，但**必须同时关掉上游的 thinking 模式**——thinking 模式下上游拒绝强制 `tool_choice`，而 `function_calling` 恰恰要强制它，不关就是每次调用稳定 400。关闭方式走 `.env` 的 `LLM_EXTRA_BODY`（见 §13），不在代码里硬编码厂商参数。

选 `function_calling` 而非同样能跑通的 `json_mode`，理由是 **schema 只有一份事实来源**：枚举定义只存在于本节的 `IssueType`，由 LangChain 从 pydantic 模型自动生成工具 schema 送出去。`json_mode` 要求把 9 个枚举值在 Prompt 里再抄一遍，日后改枚举必然漏改一处。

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
| 客户端断连 | 上游随调用栈展开**自动取消**，不白烧 token；存 user 消息 + 已生成的部分回复，空回复不写（见 §5.1） |
| 会话数超 `MAX_SESSIONS` | 不是错误。先清 TTL 过期会话，仍满则淘汰最久未活动者（见 §6.4） |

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

必须用 `-m` 形式。非打包布局下按路径运行脚本，`sys.path[0]` 是脚本所在目录
`eval/`，`import app` 会直接 `ModuleNotFoundError`。

```bash
uv run python -m eval.run_extraction_eval   # 提取准确率，≥90% 则退出码 0
uv run python -m eval.run_prompt_probe      # System Prompt 硬边界
uv run python -m eval.run_chat_eval         # 验收 1（流式）与验收 2（多轮）
```

**页面**：浏览器打开 `http://localhost:8000/`

**过程留痕**：`dev-notes/ch01.md`

## 12. 待实测确认项

以下均**不凭记忆断言**，在计划中作为显式验证步骤，不通过则走已写明的退路：

| # | 待确认 | 状态 | 不通过时的退路 |
|---|---|---|---|
| 1 | 安装的 FastAPI 版本是否含 `fastapi.sse.EventSourceResponse` | ✅ **已确认有**（fastapi 0.143.0） | 退回 `StreamingResponse` 手拼 SSE 帧 |
| 2 | DeepSeek 兼容端点上 `with_structured_output(..., method="function_calling")` 是否可用 | ✅ **可用，但必须同时关 thinking**——上游默认开 thinking，而 thinking 模式拒绝强制 `tool_choice`，不关就必然 400 | 改 `method="json_mode"`，把 schema 描述写进 Prompt |
| 3 | DeepSeek 兼容端点的实际模型名 | ✅ **`deepseek-v4-pro` / `deepseek-flash`**；`deepseek-chat` 这类旧名已不在列表 | 以 `GET /v1/models` 的返回为准 |
| 4 | Python 3.12 下 LangChain 依赖能否解析 | ✅ **通过**（63 包） | 上报冲突，不自行改方案 |
| 5 | Anthropic OpenAI 兼容端点（仅当需要切 Claude 时） | 未测（本章不需要） | 退回 `langchain_anthropic`，改动局限在 `app/llm.py` |
| 6 | `trim_messages(include_system=True)` 时，System 是否计入 `max_tokens` | 待测（Task 5） | 按实测结果校正 §6.3 的轮次下限判定基准 |
| 7 | `trim_messages(allow_partial=False)` 且在最后一条消息本身就超预算时的返回行为 | 待测（Task 5） | 据此定 §6.3 规则 5 的判定条件 |
| 8 | `count_tokens_approximately` 对中文的估算口径 | 待测（Task 5） | 若严重低估，传入自定义 `token_counter`（仍是字符级，不引 tiktoken） |
| 9 | 客户端断连时生成器的异常类型与清理能力 | ✅ **`CancelledError`；`finally` 会跑但不能 `await`** | 见 §5.1 三条约束 |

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

# ── 会话内存上限（两道上限缺一不可，理由见 §6.4）──
SESSION_MAX_TURNS=50
MAX_SESSIONS=1000
SESSION_TTL_SECONDS=3600
```

`LLM_MODEL` 与 `LLM_API_KEY` 留空，由 §12 的实测步骤填入。

## 14. 已完成的实测及其出处

以下结论**不是推断**，探针脚本留在 `.superpowers/sdd/2026-10-10-ch01-pure-conversation/`（该目录不入库，脚本用完即弃）：

| 探针 | 结论 | 落到哪一节 |
|---|---|---|
| `probe-sse.py` / `probe-sse2.py` | `response_class=EventSourceResponse` + 处理函数本身是 async 生成器，产出的 SSE 帧正确；`data=` 传 dict 与传 `json.dumps(...)` 的线上字节不同（后者双重编码） | §5.1、§12 #1 |
| `probe-sse-chat.py` | 直连上游跑通端到端 SSE | §5.1 |
| `probe-disconnect.py` | 断连时生成器收到 `CancelledError`、`finally` 会跑但不能 `await`、上游 `astream` 先被关闭 | §5.1 三条约束、§10 |
| `scripts/smoke_llm.py` | 上游可用模型名、`with_structured_output` 的 method、`extra_body` 关 thinking | §12 #2/#3、§7 |

**一个必须写下来的写法陷阱**：`return EventSourceResponse(gen())` **不能用**。直接构造走的是 Starlette 的 `StreamingResponse`，它只认 str / bytes chunk，会在流到第一帧时抛 `AttributeError: 'ServerSentEvent' object has no attribute 'encode'`。只能用 `response_class=EventSourceResponse` 装饰器写法。这条已在探针里实际撞到。
