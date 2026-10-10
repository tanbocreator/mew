# ch01 纯对话链路 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 打通「用户 → FastAPI → LangChain → 上游模型」纯对话链路，交付流式对话、结构化提取、单文件聊天页。

**Architecture:** 单进程直连，无中间层。FastAPI 持有 LangChain `ChatOpenAI`，上游切换只改 `.env`。会话存进程内内存，读取时用 LangChain 自带 `trim_messages` 按 token 预算裁剪。所有模型访问经由 `app/llm.py` 一个工厂函数，测试用 FastAPI `dependency_overrides` 注入假模型，不打真上游。

**Tech Stack:** Python 3.12 / uv / FastAPI / LangChain (`langchain-openai`) / pydantic-settings / pytest

**Spec:** `docs/superpowers/specs/2026-10-10-ch01-pure-conversation-design.md`

## Global Constraints

- **Python 3.12**，用 `uv` 管理；提交 `uv.lock`，不提交 `.env`
- **不用 LiteLLM、不用 LangGraph、不用 create_agent**——本章单进程直连上游
- **不引 tiktoken**——token 计数一律用字符级估算
- **不用手搓裁剪器**——一律用 `langchain_core.messages.trim_messages`
- 上游协议：应用侧统一 OpenAI 协议，经 `langchain_openai.ChatOpenAI`
- `IssueType` 固定 **9 个**成员：退款/退货/换货/维修/物流/质量问题/发票/投诉/其他
- SSE 统一**具名事件** `token` / `done` / `error`，不混用 OpenAI 线格式
- `/api/extract` 请求字段名为 **`text`**（不是 `message`）
- 全项目只有 `app/llm.py` 接触 `base_url` / `model` / `api_key`
- 依赖方向单向：`routers → prompts, memory, llm, schemas`；`memory` 与 `prompts` 不 import `llm`
- **空回复不写回历史**——判据是「回复文本是否为空」，不区分正常完成 / 上游出错 / 客户端断连（spec §5.1 约定 3）
- 会话内存**两道上限缺一不可**：`SESSION_MAX_TURNS`（每会话轮次）+ `MAX_SESSIONS`（会话总数），另加 `SESSION_TTL_SECONDS`（spec §6.4）
- 三条收尾路径（正常 / 上游出错 / 断连）共用**同一个 `finally`**，持久化必须是**同步**调用——断连时 `finally` 里任何 `await` 都会被立刻取消
- SSE 路由必须用 **`response_class=EventSourceResponse` 装饰器写法**，处理函数本身是 async 生成器；不得 `return EventSourceResponse(gen())`

## Review Focus

以下五类是 spec 隐含要求、但**没有任何任务的测试覆盖**、且最容易在真人使用时咬人的输入。每一条都在其归属任务里加了测试：

1. **同一 `session_id` 并发两个请求** —— spec 只讲了单请求路径。内存 dict 的读-改-写交错会让历史顺序错乱。期望：不损坏历史，两个回合都完整落盘。
2. **上游流中途抛异常（非客户端断连）** —— spec §10 只说推 `error` 事件，没说已生成的部分要不要落盘。期望：与断连一致，落盘 user + 已生成部分，否则重试会看到重复的 user 消息。
3. **上游一个 chunk 都不吐就结束** —— 空回复。期望：仍推 `done`，不抛异常，但**不写回历史**（空的 AIMessage 会被下一轮裁剪当成一条真实回复计入轮次，见 spec §5.1 约定 3）。
4. **纯空白 `text` 传给 `/api/extract`** —— `min_length=1` 对 `"   "` 无效。期望：422，而不是打上游浪费一次调用。
5. **`session_id` 含 `/`、中文、空格等特殊字符** —— 它只做 dict 键，绝不能参与任何路径拼接。期望：当不透明字符串处理，功能正常。

## 文件结构

| 文件 | 职责 |
|---|---|
| `pyproject.toml` | 依赖与工具配置 |
| `.env.example` | 配置模板（入库）；`.env` 由人手填（不入库） |
| `app/config.py` | pydantic-settings；唯一读环境变量处 |
| `app/llm.py` | 模型工厂 + FastAPI 依赖；唯一接触 base_url/key/model 处 |
| `app/schemas.py` | 请求/响应/提取结果模型 |
| `app/memory.py` | 会话存储 + `build_context` 裁剪包装（纯函数，TDD 重头） |
| `app/prompts/customer_service.py` | 客服 System Prompt 模板 + 消息组装 |
| `app/prompts/extraction.py` | 提取任务 Prompt 模板 |
| `app/routers/chat.py` | `POST /api/chat` SSE |
| `app/routers/extract.py` | `POST /api/extract` |
| `app/main.py` | FastAPI 实例、路由挂载、静态文件 |
| `static/index.html` | 单文件聊天页（Vibe Coding，不测） |
| `eval/` | 标注样例 + 跑批脚本 |
| `tests/` | pytest |

---

### Task 1: 脚手架、环境实测与配置加载

先做这个是因为 **spec §12 的三条未知项必须在写任何业务代码前落地**——尤其 FastAPI 的 SSE 机制，它决定 Task 6 怎么写。

**Files:**
- Create: `pyproject.toml`, `.env.example`, `app/__init__.py`, `app/config.py`, `tests/__init__.py`, `tests/test_config.py`
- Modify: `dev-notes/ch01.md`（追加环境实测结论）

**Interfaces:**
- Produces: `app.config.settings: Settings`，字段 `llm_base_url: str`, `llm_api_key: str`, `llm_model: str`, `llm_temperature: float`, `context_token_budget: int`, `min_keep_turns: int`, `session_max_turns: int`

- [ ] **Step 1: 建项目骨架**

```bash
uv init --python 3.12 --no-workspace
uv add fastapi "uvicorn[standard]" langchain langchain-openai pydantic-settings
uv add --dev pytest pytest-asyncio httpx
```

- [ ] **Step 2: 实测 spec §12 第 4 条——依赖能否在 Python 3.12 下解析**

Run: `uv sync`
Expected: 解析成功。**若报版本冲突，停下上报，不自行改方案**（spec §12 退路：无，需人工裁决）。

- [ ] **Step 3: 实测 spec §12 第 1 条——FastAPI 是否有原生 SSE**

```bash
uv run python -c "from fastapi.sse import EventSourceResponse, ServerSentEvent; print('native-sse: yes')"
```

- **通过** → Task 6 用 `response_class=EventSourceResponse` + `yield ServerSentEvent` 写法。
- **ImportError** → Task 6 改用 `StreamingResponse`，手写 SSE 帧（`f"event: {name}\ndata: {json}\n\n"`），Content-Type 设 `text/event-stream`。

无论哪种，把结论写进 `dev-notes/ch01.md`。

- [ ] **Step 4: 实测消息类与 `trim_messages` 的导入路径**

```bash
uv run python -c "from langchain_core.messages import trim_messages, HumanMessage, AIMessage, SystemMessage; print('langchain_core: ok')"
```

若失败，改试 `from langchain.messages import ...`。**记录实际通过的路径**，后续任务统一使用该路径。

- [ ] **Step 5: 写 `.env.example`**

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

`LLM_MODEL` 留空，由 Task 2 的冒烟步骤实测填入。

- [ ] **Step 6: 写失败测试**

`tests/test_config.py`:

```python
from app.config import Settings


def test_settings_reads_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    s = Settings(_env_file=None)

    assert s.llm_base_url == "http://example.test/v1"
    assert s.llm_api_key == "sk-test"
    assert s.llm_model == "test-model"


def test_settings_context_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")

    assert s.llm_temperature == 0.3
    assert s.context_token_budget == 4000
    assert s.min_keep_turns == 2
    assert s.session_max_turns == 50
```

- [ ] **Step 7: 跑测试确认失败**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 8: 实现 `app/config.py`**

用 `BaseSettings` + `SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")`（已查 Context7 确认的写法）。字段名小写即自动映射到大写环境变量。文件末尾实例化模块级单例 `settings = Settings()`。

- [ ] **Step 9: 跑测试确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: 2 passed

- [ ] **Step 10: 提交**

```bash
git add pyproject.toml uv.lock .env.example app/ tests/ dev-notes/ch01.md
git commit -m "feat: 项目骨架、环境实测与配置加载"
```

---

### Task 2: 模型工厂与连通性冒烟

把上游风险一次性打掉。**这一步不通过，后面所有任务都是空中楼阁。**

**Files:**
- Create: `app/llm.py`, `scripts/smoke_llm.py`
- Modify: `dev-notes/ch01.md`, `.env`（人手填，不入库）

**Interfaces:**
- Consumes: `app.config.settings`（Task 1）
- Produces: `app.llm.get_chat_model() -> ChatOpenAI`

- [ ] **Step 1: 写 `app/llm.py`**

```python
from langchain_openai import ChatOpenAI

from app.config import settings


def get_chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )
```

- [ ] **Step 2: 填 `.env` 并实测 spec §12 第 3 条——DeepSeek 实际模型名**

在 `.env` 填入 `LLM_API_KEY`（环境里已有 `DEEPSEEK_API_KEY` 可用）。模型名先用 `deepseek-chat` 试。

```bash
uv run python -c "
from app.llm import get_chat_model
m = get_chat_model()
print(repr(m.invoke('说三个字').content))
"
```

Expected: 打印模型回复。**失败则换模型名重试**（`deepseek-v3` / `deepseek-v4-pro` 等），直到通过，把实际可用的模型名写进 `.env.example` 的注释。

- [ ] **Step 3: 实测 spec §12 第 2 条——`with_structured_output` 的 method**

`scripts/smoke_llm.py`：用一个临时的两字段 schema 试 `function_calling`，失败则试 `json_mode`。

```python
"""连通性冒烟：真打上游一次，验证 base_url / model / key / 结构化输出 method。"""
from pydantic import BaseModel

from app.llm import get_chat_model


class Probe(BaseModel):
    """冒烟用临时 schema。"""
    city: str
    population: int


def main() -> None:
    model = get_chat_model()
    text = model.invoke("用一句话介绍杭州").content
    print(f"[plain]     {text[:60]}")

    for method in ("function_calling", "json_mode"):
        try:
            out = model.with_structured_output(Probe, method=method).invoke(
                "杭州有多少人口"
            )
            print(f"[structured/{method}] {out}")
            print(f"\n>>> 结论：with_structured_output 走 {method}")
            return
        except Exception as exc:
            print(f"[structured/{method}] 失败：{type(exc).__name__}: {exc}")
    raise SystemExit("两种 method 都不通，停下上报")


if __name__ == "__main__":
    main()
```

Run: `uv run python scripts/smoke_llm.py`
Expected: 打印通过的 method。**把结论写进 `dev-notes/ch01.md`**，Task 7 照此实现。

- [ ] **Step 4: 实测 spec §12 第 1/2 条补充——流式与 `.text`**

```bash
uv run python -c "
from app.llm import get_chat_model
for c in get_chat_model().stream('数到三'):
    print(repr(c.text), end=' | ')
"
```

Expected: 逐 chunk 打印，`c.text` 可用。若 `.text` 报 `AttributeError`，改用 `c.content`，**记录结论**，Task 6 照此实现。

- [ ] **Step 5: 提交**

```bash
git add app/llm.py scripts/smoke_llm.py dev-notes/ch01.md
git commit -m "feat: 模型工厂与上游连通性冒烟"
```

---

### Task 3: 请求与提取 Schema

**Files:**
- Create: `app/schemas.py`, `tests/test_schemas.py`
- Modify: `pyproject.toml`（若需额外依赖）

**Interfaces:**
- Produces:
  - `IssueType(str, Enum)` — 9 个成员
  - `AfterSalesInfo(BaseModel)` — `order_id: str | None`, `issue_type: IssueType`, `expected_resolution: str`
  - `ChatRequest(BaseModel)` — `session_id: str`, `message: str`
  - `ExtractRequest(BaseModel)` — `text: str`

- [ ] **Step 1: 写失败测试**

`tests/test_schemas.py`：

```python
import pytest
from pydantic import ValidationError

from app.schemas import AfterSalesInfo, ChatRequest, ExtractRequest, IssueType


def test_issue_type_has_nine_members():
    assert len(IssueType) == 9
    assert IssueType.OTHER.value == "其他"


def test_after_sales_info_allows_null_order_id():
    info = AfterSalesInfo(
        order_id=None, issue_type=IssueType.REFUND, expected_resolution="退款"
    )
    assert info.order_id is None


def test_after_sales_info_rejects_unknown_issue_type():
    with pytest.raises(ValidationError):
        AfterSalesInfo(
            order_id=None, issue_type="不存在的类型", expected_resolution="x"
        )


def test_chat_request_rejects_blank_message():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="")


def test_chat_request_rejects_overlong_message():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="x" * 4001)


def test_extract_request_accepts_text_field():
    assert ExtractRequest(text="订单 123 要退货").text == "订单 123 要退货"


def test_extract_request_rejects_blank_text():
    """Review Focus #4：纯空白必须被拒，不能打上游浪费一次调用。"""
    with pytest.raises(ValidationError):
        ExtractRequest(text="   ")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_schemas.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.schemas'`

- [ ] **Step 3: 实现 `app/schemas.py`**

- `IssueType(str, Enum)`：成员名英文、值中文，9 个：`REFUND`/`RETURN`/`EXCHANGE`/`REPAIR`/`LOGISTICS`/`QUALITY`/`INVOICE`/`COMPLAINT`/`OTHER`
- `AfterSalesInfo`：三个字段，且**每个字段都要有 `Field(description=...)`** —— 该描述会进入给模型的 JSON schema，是提取准确率的一部分
- `ChatRequest`：`session_id: str = Field(min_length=1, max_length=64)`；`message: str = Field(min_length=1, max_length=4000)`
- `ExtractRequest`：`text: str = Field(min_length=1, max_length=4000)`
- 纯空白校验用 `field_validator` 或 `StringConstraints(strip_whitespace=True, min_length=1)`

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_schemas.py -v`
Expected: 7 passed

- [ ] **Step 5: 提交**

```bash
git add app/schemas.py tests/test_schemas.py pyproject.toml
git commit -m "feat: 请求与提取 Schema"
```

---

### Task 4: Prompt 模板

Prompt **内容**无法单测（走 Task 8 评估集）；但**接线**可以——模板变量名与调用方必须对得上。

**Files:**
- Create: `app/prompts/__init__.py`, `app/prompts/customer_service.py`, `app/prompts/extraction.py`, `tests/test_prompts.py`

**Interfaces:**
- Produces:
  - `app.prompts.customer_service.render_system_message(*, brand_name: str, business_scope: str) -> SystemMessage`
  - `app.prompts.customer_service.DEFAULT_BRAND_NAME: str` / `DEFAULT_BUSINESS_SCOPE: str` — 模板默认值，归 Prompt 文件管，不塞进 config
  - `app.prompts.extraction.EXTRACTION_PROMPT: ChatPromptTemplate` — 输入变量仅 `text`

**不产出 `build_chat_messages`**：消息组装由 Task 5 的 `build_context` 一并承担（它已经接收 `system_prompt` 并负责把它放在首位），再加一层转手是多余的。

- [ ] **Step 1: 写失败测试**

`tests/test_prompts.py`：

```python
from app.prompts.customer_service import render_system_message
from app.prompts.extraction import EXTRACTION_PROMPT


def test_render_system_message_substitutes_variables():
    msg = render_system_message(brand_name="测试商城", business_scope="服饰")
    assert "测试商城" in msg.content
    assert "服饰" in msg.content
    assert "{" not in msg.content  # 占位符已全部替换


def test_system_message_forbids_order_lookup():
    """spec §8.1 的硬边界：本章无工具调用，必须禁止模型假装能查订单。"""
    msg = render_system_message(brand_name="测试商城", business_scope="服饰")
    assert "不能" in msg.content or "无权" in msg.content


def test_extraction_prompt_renders_with_text_only():
    msgs = EXTRACTION_PROMPT.format_messages(text="订单 123 要退货")
    assert "订单 123 要退货" in msgs[-1].content
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_prompts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.prompts'`

- [ ] **Step 3: 实现两个模板**

用 `ChatPromptTemplate.from_messages(...)`（满足需求「用 PromptTemplate 模板化」）。

`customer_service.py` 的 system 提示词必须写清（spec §8.1）：

- 角色：电商平台售后客服
- **硬边界**：无权查询订单、无权承诺退款金额、无权承诺具体时效——因为本章没有工具调用，模型没有任何真实数据源，越界即幻觉
- 语气：口语、简短、一次只问一个关键问题
- 边界外问题引导回业务
- 语言跟随用户

`extraction.py` 的 system 提示词负责约束提取行为（只输出 schema 要求的字段、订单号未提及则留空、不得编造）。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_prompts.py -v`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add app/prompts/ tests/test_prompts.py
git commit -m "feat: 客服与提取 Prompt 模板"
```

---

### Task 5: 会话存储与上下文裁剪

本章 TDD 的重头。`memory.py` 不 import `llm`，完全可脱离模型测试。

**Files:**
- Create: `app/memory.py`, `tests/test_memory.py`
- Modify: `app/config.py`, `.env.example`（新增会话上限三项配置）、`dev-notes/ch01.md`（记录 spec §12 第 6/7/8 条实测结论）

**Interfaces:**
- Consumes: `app.config.settings`（Task 1）
- Produces:
  - `app.memory.ContextOverflowError(Exception)`
  - `app.memory.SessionStore` — `__init__(self, max_turns: int, max_sessions: int, ttl_seconds: float, clock: Callable[[], float] = time.monotonic)`、`append(session_id, user_text, assistant_text) -> None`、`history(session_id) -> list[BaseMessage]`
  - `app.memory.build_context(history: list[BaseMessage], new_user_text: str, *, system_prompt: str, budget: int, min_keep_turns: int) -> list[BaseMessage]` — 超预算抛 `ContextOverflowError`
  - `app.memory.get_session_store() -> SessionStore` — FastAPI 依赖用单例，参数从 `settings` 读

  **四个参数全部必填（`clock` 除外）**，不在签名里写默认值：默认值的唯一来源是 `Settings`，签名再写一份就成了两个事实来源。测试通过下面的 `store()` 辅助函数给值。

  `clock` 可注入是为了让 TTL / LRU **可确定性单测**——测试直接推进假时钟，不 `sleep`。这正是 spec §6.4 选惰性淘汰而非后台清理线程的理由。

- [ ] **Step 1: 写失败测试**

`tests/test_memory.py`：

```python
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.memory import ContextOverflowError, SessionStore, build_context

SYSTEM = "你是客服"


class FakeClock:
    """可推进的假时钟。TTL / LRU 必须能确定性测试，所以时间不能来自真表。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def store(clock=None, **overrides) -> SessionStore:
    """默认值刻意写死在测试里，与 settings 隔离，本机 .env 改动不会串味。"""
    opts = {"max_turns": 50, "max_sessions": 1000, "ttl_seconds": 3600}
    opts.update(overrides)
    return SessionStore(clock=clock or FakeClock(), **opts)


def _turns(n: int) -> list:
    out = []
    for i in range(n):
        out += [HumanMessage(f"问题{i}"), AIMessage(f"回答{i}")]
    return out


class TestSessionStore:
    def test_history_empty_for_unknown_session(self):
        assert store().history("nope") == []

    def test_append_then_history_roundtrips(self):
        s = store()
        s.append("s1", "我要退货", "好的")
        assert [m.content for m in s.history("s1")] == ["我要退货", "好的"]

    def test_sessions_are_isolated(self):
        s = store()
        s.append("s1", "A", "a")
        s.append("s2", "B", "b")
        assert [m.content for m in s.history("s1")] == ["A", "a"]

    def test_max_turns_drops_oldest_pair(self):
        s = store(max_turns=2)
        for i in range(3):
            s.append("s1", f"u{i}", f"a{i}")
        assert [m.content for m in s.history("s1")] == ["u1", "a1", "u2", "a2"]

    def test_special_chars_in_session_id_are_opaque(self):
        """Review Focus #5：session_id 只做 dict 键，不参与路径拼接。"""
        s = store()
        weird = "订单/2024 中文 id"
        s.append(weird, "你好", "您好")
        assert [m.content for m in s.history(weird)] == ["你好", "您好"]

    def test_concurrent_appends_keep_pairs_intact(self):
        """Review Focus #1：并发 append 不能丢轮次、不能拆散 user/assistant 配对。

        一次 append 是"追加两条 + 可能裁剪"的组合操作，不是原子的。
        这条测试要求 append 内部持锁——不加锁时并发线程会交错，
        出现孤立的 user 或 assistant。
        """
        import threading

        s = store(max_turns=10000)

        def worker(w):
            for j in range(50):
                s.append("s1", f"u{w}-{j}", f"a{w}-{j}")

        threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        h = s.history("s1")
        assert len(h) == 4 * 50 * 2  # 一条不丢
        for i in range(0, len(h), 2):
            assert h[i].content.startswith("u")
            assert h[i + 1].content.startswith("a")
            assert h[i].content[1:] == h[i + 1].content[1:]  # 配对未被打散

    # ── 会话总数上限 / TTL / LRU（spec §6.4）──
    # 这组测试挡的是"调用方不停传新 session_id"，不是"同一会话聊太久"。

    def test_evicts_least_recently_used_when_full(self):
        clock = FakeClock()
        s = store(clock, max_sessions=2)

        s.append("s1", "A", "a")
        clock.advance(10)
        s.append("s2", "B", "b")
        clock.advance(10)
        s.history("s1")  # s1 成为最近活动
        clock.advance(10)
        s.append("s3", "C", "c")  # 满了 → 淘汰最久未活动的 s2

        assert s.history("s2") == []
        assert [m.content for m in s.history("s1")] == ["A", "a"]
        assert [m.content for m in s.history("s3")] == ["C", "c"]

    def test_expired_sessions_purged_before_lru(self):
        """先清 TTL 过期的，再动 LRU。

        若顺序反了，会淘汰一个还活跃的会话，却把一个早就过期的留着。
        """
        clock = FakeClock()
        s = store(clock, max_sessions=2, ttl_seconds=100)

        s.append("stale", "A", "a")
        clock.advance(500)  # stale 超 TTL
        s.append("s2", "B", "b")
        clock.advance(10)
        s.append("s3", "C", "c")  # 满了：应清掉 stale，而不是淘汰 s2

        assert s.history("stale") == []
        assert [m.content for m in s.history("s2")] == ["B", "b"]

    def test_eviction_never_drops_the_session_being_written(self):
        """淘汰发生在本轮写入之后。

        否则刚好被淘汰的那个会话，用户下一轮会发现自己的消息没了，
        而这一轮回复已经发出去了——用户看到的和存下来的对不上。
        """
        clock = FakeClock()
        s = store(clock, max_sessions=1, ttl_seconds=10**9)

        s.append("s1", "A", "a")
        clock.advance(10)
        s.append("s2", "B", "b")  # 只剩 1 个位置 → s1 被淘汰，s2 必须在

        assert s.history("s1") == []
        assert [m.content for m in s.history("s2")] == ["B", "b"]


class TestBuildContext:
    def test_includes_system_and_new_user_message(self):
        ctx = build_context(
            [], "你好", system_prompt=SYSTEM, budget=1000, min_keep_turns=2
        )
        assert ctx[0] == SystemMessage(SYSTEM)
        assert ctx[-1] == HumanMessage("你好")

    def test_keeps_min_turns_even_over_budget(self):
        """规则 4：轮次下限优先于 token 上限。"""
        ctx = build_context(
            _turns(10), "新问题", system_prompt=SYSTEM, budget=1, min_keep_turns=2
        )
        # 至少 System + 最近 2 轮（4 条）+ 本轮 user
        assert len(ctx) >= 1 + 4 + 1
        assert ctx[-1] == HumanMessage("新问题")

    def test_never_starts_with_orphan_assistant(self):
        ctx = build_context(
            _turns(5), "新问题", system_prompt=SYSTEM, budget=60, min_keep_turns=1
        )
        assert ctx[1].type == "human"

    def test_trims_within_budget_when_possible(self):
        ctx = build_context(
            _turns(1), "新问题", system_prompt=SYSTEM, budget=10000, min_keep_turns=1
        )
        assert [m.content for m in ctx] == ["你是客服", "问题0", "回答0", "新问题"]

    def test_raises_on_impossible_budget(self):
        """规则 5：连下限都塞不进去 → 报错，不静默截断。"""
        with pytest.raises(ContextOverflowError) as exc:
            build_context(
                [],
                "长" * 5000,
                system_prompt=SYSTEM,
                budget=10,
                min_keep_turns=2,
            )
        msg = str(exc.value)
        assert "10" in msg  # 预算
        assert "5000" in msg or str(len(msg))  # 实际估算
```

- [ ] **Step 2: 补配置字段的测试，然后一起跑确认失败**

`tests/test_config.py` 追加（这两个字段是 spec §6.4 的产物，同样先红后绿）：

```python
def test_settings_session_caps_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.max_sessions == 1000
    assert s.session_ttl_seconds == 3600
```

Run: `uv run pytest tests/test_memory.py tests/test_config.py -v`
Expected: **两个文件都失败** — 前者 `ModuleNotFoundError: No module named 'app.memory'`；后者 `AttributeError: 'Settings' object has no attribute 'max_sessions'`

- [ ] **Step 3: 实测 spec §12 第 6/7/8 条——`trim_messages` 的边界行为**

在实现前先跑一个探针，确定三件事，**结论写进 `dev-notes/ch01.md`**：

```bash
uv run python -c "
from langchain_core.messages import trim_messages, SystemMessage, HumanMessage, AIMessage
msgs=[SystemMessage('S'),HumanMessage('u0'),AIMessage('a0'),HumanMessage('u1')]
print('A 超大预算:', trim_messages(msgs,max_tokens=10000,token_counter='approximate',strategy='last',start_on='human',include_system=True,allow_partial=False))
print('B 极小预算:', trim_messages(msgs,max_tokens=1,token_counter='approximate',strategy='last',start_on='human',include_system=True,allow_partial=False))
print('C 单条超预算:', trim_messages([HumanMessage('长'*2000)],max_tokens=5,token_counter='approximate',strategy='last',start_on='human',include_system=True,allow_partial=False))
"
```

要回答：
- **§12 #6**：System 是否计入 `max_tokens`？（对比 A/B 输出）
- **§12 #7**：`allow_partial=False` 且最后一条本身就超预算时，是返回空还是返回那条？
- **§12 #8**：`approximate` 对中文的估算是否偏低？把 `'长'*2000` 的估算值除以 2000，得到每字 token 数。

- [ ] **Step 4: 实现 `app/memory.py`**

- `SessionStore`：内部 `dict[str, list[BaseMessage]]` + 一个 `dict[str, float]` 记 `last_seen` + 一个 `threading.Lock`。`append` **必须在锁内**完成「追加一对 `HumanMessage`/`AIMessage` + 超 `max_turns` 时从头部丢弃最旧整对（`del lst[:2]`）」的全过程——这是组合操作，不持锁会被并发线程交错拆散配对。`history` 返回副本，避免调用方改到内部列表。
- **`history` 与 `append` 都要刷新 `last_seen`**，否则 LRU 退化成 FIFO——"最久未活动"就成了"最早创建"。
- **淘汰顺序固定为：先清 TTL 过期，再按 `last_seen` 从旧到新淘汰**，且**在写入完成之后**做（见 `test_expired_sessions_purged_before_lru` 与 `test_eviction_never_drops_the_session_being_written`）。淘汰只在 `append` 的新会话创建路径上触发，`history` 不触发淘汰——读操作顺手删别人的会话，会让"读"产生谁都想不到的副作用。
- **时间一律走注入的 `clock()`**，代码里不得直接出现 `time.monotonic()` / `time.time()`。这是 TTL 能被确定性测试的唯一前提。
- **`app/config.py` 新增三个字段**：`max_sessions: int = 1000`、`session_ttl_seconds: int = 3600`（与已有的 `session_max_turns` 并列），`.env.example` 同步补上，注释指向 spec §6.4 说明为什么两道上限缺一不可。
- **`get_session_store()` 从 `settings` 读四个值传给 `SessionStore`**。`SessionStore` 自己**不 import `settings`**——spec §4.2 要求 `memory` 无业务依赖，配置注入是这条依赖方向的落点。
- `build_context` 按 spec §6.3 的三段式实现：先 `trim_messages`，再补轮次下限，最后做溢出判定并抛 `ContextOverflowError`（错误信息含预算 / 实际估算 / 最小保留轮次三个数字）。
- **「轮数」一律指完整轮数**：`min(结果中 HumanMessage 条数, AIMessage 条数)`。半轮（只有 user 没有 assistant）不计入——这是规则 5 判定条件的定义基础，含义必须唯一。
- **规则 5 的判定条件**：`估算token(结果) > budget 且 完整轮数(结果) < min_keep_turns` → 抛 `ContextOverflowError`。
  语义是「**连下限都塞不进去才报错**」，与 spec §6.2 规则 4「无论如何至少保留 MIN_KEEP_TURNS 轮」一致：下限优先于上限，能保住下限时允许超预算通过。
- `trim_messages` 参数照 spec §6.1：`token_counter="approximate"`、`strategy="last"`、`start_on="human"`、`include_system=True`、`allow_partial=False`。
- 轮次下限的判定基准按 Step 3 的实测结论修正（System 若不计入预算，判定时也要相应处理）。

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_memory.py tests/test_config.py -v`
Expected: 17 passed（memory 14 + config 3）

- [ ] **Step 6: 提交**

```bash
git add app/memory.py app/config.py tests/test_memory.py tests/test_config.py .env.example dev-notes/ch01.md
git commit -m "feat: 会话存储、token 预算裁剪与会话内存上限"
```

---

### Task 6: `POST /api/chat` SSE 流式接口

**Files:**
- Create: `app/routers/__init__.py`, `app/routers/chat.py`, `app/main.py`, `tests/conftest.py`, `tests/test_chat_router.py`

**Interfaces:**
- Consumes: `settings`（Task 1）、`get_chat_model`（Task 2）、`ChatRequest`（Task 3）、`render_system_message` / `DEFAULT_BRAND_NAME` / `DEFAULT_BUSINESS_SCOPE`（Task 4）、`SessionStore` / `build_context` / `ContextOverflowError` / `get_session_store`（Task 5）
- Produces: `app.main.app: FastAPI`；`app.routers.chat.router: APIRouter`

**关键设计：裁剪放在 FastAPI 依赖里，不放生成器里。** spec §10 要求超预算返 **400**，而生成器一旦开始 yield，HTTP 状态码就改不了了。FastAPI 的依赖在响应体开始发送**之前**解析，所以在依赖里抛 `HTTPException` 能得到真正的 400。

- [ ] **Step 1: 写 `tests/conftest.py` 的假模型**

假模型用**真实的 `AIMessageChunk`**，这样 `.text` 行为与真模型一致。

```python
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk

from app.llm import get_chat_model
from app.main import app
from app.memory import SessionStore, get_session_store


class FakeChatModel:
    """按预置 token 列表流式吐字；记录收到的消息供断言。"""

    def __init__(self, tokens=("您", "好"), error: Exception | None = None):
        self.tokens = tokens
        self.error = error
        self.received = []

    async def astream(self, messages, **kwargs):
        self.received.append(messages)
        for t in self.tokens:
            yield AIMessageChunk(content=t)
        if self.error:
            raise self.error


@pytest.fixture
def fake_model():
    return FakeChatModel()


@pytest.fixture
def store():
    # 默认值写死在测试里，与 settings 隔离，本机 .env 改动不会串味
    return SessionStore(max_turns=50, max_sessions=1000, ttl_seconds=3600)


@pytest.fixture
def client(fake_model, store):
    app.dependency_overrides[get_chat_model] = lambda: fake_model
    app.dependency_overrides[get_session_store] = lambda: store
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
```

- [ ] **Step 2: 写失败测试**

`tests/test_chat_router.py`：

```python
import asyncio
import json

import pytest

from app.memory import SessionStore, get_session_store
from app.main import app
from app.routers.chat import _stream_reply
from tests.conftest import FakeChatModel


def _events(resp):
    """把 SSE 响应体解析成 [(event, data_dict), ...]。"""
    out = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        out.append((lines.get("event"), json.loads(lines["data"])))
    return out


def test_streams_tokens_then_done(client):
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    evs = _events(resp)
    assert [e for e, _ in evs] == ["token", "token", "done"]
    assert [d["text"] for e, d in evs if e == "token"] == ["您", "好"]
    assert evs[-1][1]["session_id"] == "s1"


def test_writes_turn_back_to_session(client, store):
    client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


def test_second_turn_sees_first_turn(client, fake_model, store):
    """验收标准 2：第二轮能续上第一轮上下文。"""
    client.post("/api/chat", json={"session_id": "s1", "message": "我要退货"})
    client.post("/api/chat", json={"session_id": "s1", "message": "尺码不对"})

    second = fake_model.received[-1]
    assert [m.content for m in second[1:-1]] == ["我要退货", "您好"]


def test_blank_message_returns_422(client):
    resp = client.post("/api/chat", json={"session_id": "s1", "message": ""})
    assert resp.status_code == 422


def test_overflow_returns_400_not_sse(client, monkeypatch):
    """spec §10：超预算必须是 400，不能是流里的 error 事件。

    只压 context_token_budget，min_keep_turns 保持默认的 2。
    空会话 + 3000 字消息 → 完整轮数为 0，达不到下限，且远超预算，
    正是 §6.2 规则 5「连下限都塞不进去」的情形。
    若把 min_keep_turns 也压成 0，「完整轮数 < 0」恒为假，本测试永远不会触发 400。
    """
    from app.config import settings

    monkeypatch.setattr(settings, "context_token_budget", 1)

    resp = client.post(
        "/api/chat", json={"session_id": "s1", "message": "长" * 3000}
    )
    assert resp.status_code == 400
    assert not resp.headers["content-type"].startswith("text/event-stream")


def test_empty_stream_still_emits_done(client, fake_model, store):
    """Review Focus #3：一个 chunk 都不吐也要正常收尾。

    且空回复不写回历史（spec §5.1 约定 3）——否则会留下一条与 user 配不上对的空气回复，
    下一轮裁减时会把它当成一条真实回复计入轮次。
    """
    fake_model.tokens = ()
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    evs = _events(resp)
    assert evs[-1][0] == "done"
    assert store.history("s1") == []


# ── 客户端断连（spec §5.1 三条约束）──
# 用 CancelledError 直接驱动生成器：这正是实测中真实断连时抛出的异常
# （不是 GeneratorExit）。TestClient 无法在流中途断开，所以这里不走 HTTP。

@pytest.mark.asyncio
async def test_disconnect_after_partial_persists_what_user_saw(store):
    """断连时把 user + 已生成的部分回复写回。

    整个回合丢弃的话，用户刷新页面重发时看到的是自己的上一条消息出现了两次。
    """
    model = FakeChatModel(tokens=("您", "好"), error=asyncio.CancelledError())
    agen = _stream_reply(model, [], store, "s1", "你好")

    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


@pytest.mark.asyncio
async def test_disconnect_before_first_token_persists_nothing(store):
    """一个 token 都没发出就断连 → 不写。

    这条是上面那条的边界：不同路径、同一个判据（回复文本是否为空）。
    """
    model = FakeChatModel(tokens=(), error=asyncio.CancelledError())
    agen = _stream_reply(model, [], store, "s1", "你好")

    with pytest.raises(asyncio.CancelledError):
        async for _ in agen:
            pass

    assert store.history("s1") == []


def test_upstream_error_emits_error_and_persists_partial(client, fake_model, store):
    """Review Focus #2：上游中途异常 → 推 error，且已生成部分要落盘。"""
    fake_model.error = RuntimeError("上游 500")
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你好"})
    evs = _events(resp)
    assert evs[-1][0] == "error"
    assert "上游 500" in evs[-1][1]["message"]
    assert [m.content for m in store.history("s1")] == ["你好", "您好"]


def test_two_sessions_are_independent(client, store):
    client.post("/api/chat", json={"session_id": "a", "message": "甲"})
    client.post("/api/chat", json={"session_id": "b", "message": "乙"})
    assert store.history("a")[0].content == "甲"
    assert store.history("b")[0].content == "乙"
```

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_router.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.main'`

- [ ] **Step 4: 实现 `app/routers/chat.py`**

三段：`_context_dep`（依赖里裁剪）、`_stream_reply`（生成器主体，**抽成模块级函数**以便直接测断连）、`chat`（路由，薄薄一层转发）。

```python
async def _context_dep(
    req: ChatRequest, store: SessionStore = Depends(get_session_store)
) -> list[BaseMessage]:
    system_prompt = render_system_message(
        brand_name=DEFAULT_BRAND_NAME, business_scope=DEFAULT_BUSINESS_SCOPE
    )
    try:
        return build_context(
            store.history(req.session_id),
            req.message,
            system_prompt=system_prompt.content,
            budget=settings.context_token_budget,
            min_keep_turns=settings.min_keep_turns,
        )
    except ContextOverflowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/chat", response_class=EventSourceResponse)
async def chat(
    req: ChatRequest,
    context: list[BaseMessage] = Depends(_context_dep),
    model=Depends(get_chat_model),
    store: SessionStore = Depends(get_session_store),
):
    async for event in _stream_reply(
        model, context, store, req.session_id, req.message
    ):
        yield event
```

**`_stream_reply` 的控制流必须是这个形状**——三条收尾路径共用**同一个 `finally`**，不各写一份：

```python
async def _stream_reply(model, context, store, session_id, user_message):
    parts: list[str] = []
    finished = False
    try:
        async for chunk in model.astream(context):
            if chunk.text:
                parts.append(chunk.text)
                yield ServerSentEvent(event="token", data={"text": chunk.text})
        finished = True
    except Exception as exc:
        # 这里捕不到取消——CancelledError 继承自 BaseException。
        # 保持这样：取消必须继续向上传播，否则上游不会被掐断，白烧 token。
        yield ServerSentEvent(event="error", data={"message": str(exc)})
    finally:
        # 同步操作。断连时这里任何 await 都会被同一个取消作用域立刻再次取消（已实测）。
        text = "".join(parts)
        if text:  # 空回复不写——三条路径同一个判据
            store.append(session_id, user_message, text)

    if finished:
        yield ServerSentEvent(event="done", data={"session_id": session_id})
```

三条路径的落点，实现后逐条对一遍：

| 路径 | 事件序列 | 写回 |
|---|---|---|
| 正常完成 | `token`×N → `done` | 完整回复 |
| 上游出错 | `token`×N → `error`（**不发 `done`**） | 已生成的部分 |
| 客户端断连 | `token`×N，**异常继续上抛，不发任何事件** | 已生成的部分（为空则不写） |

> ⚠️ **三个写法陷阱，全部已实测，照抄上面就不会踩：**
>
> 1. **`data=` 直接传 dict，不要 `json.dumps`。** `ServerSentEvent` 自己会做 JSON 序列化，再套一层会双重编码成 `data: "{\"text\": \"a\"}"`，客户端 `JSON.parse` 拿到的是**字符串**不是对象，且**静默不报错**。（测试里的 `_events` 辅助函数仍用 `json.loads(lines["data"])`，那是对的——它解析的是线上那层序列化。）
> 2. **必须用 `response_class=EventSourceResponse` 装饰器写法，处理函数本身是 async 生成器。** 不能写 `return EventSourceResponse(gen())`——直接构造走的是 Starlette 的 `StreamingResponse`，它只认 str / bytes chunk，会在第一帧抛 `AttributeError: 'ServerSentEvent' object has no attribute 'encode'`。
> 3. **不要写成 `except BaseException` 或 `except asyncio.CancelledError` 并吞掉。** 上游是靠取消沿调用栈展开才被掐断的；吞掉它，上游会一直生成到结束，白烧 token 且无人知晓。
>
> 另外：`_stream_reply` 必须**直接迭代 `model.astream()`**，不要经 `asyncio.Queue` 或后台 task 中转——取消靠调用栈传导，中间隔一层任务就传不到上游。

`app/main.py`：创建 `FastAPI()`、`app.include_router(chat.router)`、`GET /health` 返回 `{"status": "ok"}`。

- [ ] **Step 5: 跑测试确认通过**

Run: `uv run pytest tests/test_chat_router.py -v`
Expected: 10 passed

- [ ] **Step 6: 提交**

```bash
git add app/routers/ app/main.py tests/conftest.py tests/test_chat_router.py
git commit -m "feat: /api/chat SSE 流式对话接口"
```

---

### Task 7: `POST /api/extract` 结构化提取

**Files:**
- Create: `app/routers/extract.py`, `tests/test_extract_router.py`
- Modify: `app/main.py`（挂载路由）

**Interfaces:**
- Consumes: `get_chat_model`（Task 2）、`AfterSalesInfo` / `ExtractRequest`（Task 3）、`EXTRACTION_PROMPT`（Task 4）
- Produces: `app.routers.extract.router: APIRouter`

- [ ] **Step 1: 写失败测试**

`tests/test_extract_router.py`：

```python
import pytest

from app.llm import get_chat_model
from app.main import app
from app.schemas import AfterSalesInfo, IssueType


class FakeStructured:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received = []

    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self

    async def ainvoke(self, messages, **kwargs):
        self.received.append(messages)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def structured():
    return FakeStructured(
        result=AfterSalesInfo(
            order_id="2024051234",
            issue_type=IssueType.EXCHANGE,
            expected_resolution="换成大一码",
        )
    )


@pytest.fixture
def extract_client(structured):
    from fastapi.testclient import TestClient

    app.dependency_overrides[get_chat_model] = lambda: structured
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_returns_structured_json(extract_client):
    resp = extract_client.post(
        "/api/extract", json={"text": "订单 2024051234 尺码不对，想换大一码"}
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "order_id": "2024051234",
        "issue_type": "换货",
        "expected_resolution": "换成大一码",
    }


def test_null_order_id_is_preserved(extract_client, structured):
    structured.result = AfterSalesInfo(
        order_id=None,
        issue_type=IssueType.LOGISTICS,
        expected_resolution="催一下物流",
    )
    resp = extract_client.post("/api/extract", json={"text": "我的快递三天没动了"})
    assert resp.status_code == 200
    assert resp.json()["order_id"] is None


def test_blank_text_returns_422(extract_client):
    """Review Focus #4。"""
    assert extract_client.post("/api/extract", json={"text": "   "}).status_code == 422


def test_upstream_failure_returns_502(extract_client, structured):
    """spec §10：extract 上游失败返 502，不是 500。"""
    structured.error = RuntimeError("上游超时")
    resp = extract_client.post("/api/extract", json={"text": "订单 1 要退货"})
    assert resp.status_code == 502


def test_parse_failure_returns_500_with_raw(extract_client, structured):
    """spec §10：解析失败返 500 + 模型原始输出。"""
    structured.result = "这不是 AfterSalesInfo 实例"
    resp = extract_client.post("/api/extract", json={"text": "订单 1 要退货"})
    assert resp.status_code == 500
    assert "raw" in resp.json()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_extract_router.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.routers.extract'`

- [ ] **Step 3: 实现 `app/routers/extract.py`**

- 路由签名必须写成 `async def extract(req: ExtractRequest, model=Depends(get_chat_model))` —— **必须经 `Depends` 注入**，否则 Task 7 的测试无法用 `app.dependency_overrides[get_chat_model]` 换掉真模型
- `structured = model.with_structured_output(AfterSalesInfo, method=<Task 2 实测通过的 method>)`
- 用 `await structured.ainvoke(EXTRACTION_PROMPT.format_messages(text=req.text))` —— **必须是 `ainvoke`**，本路由是 async，用同步 `invoke` 会阻塞事件循环
- 上游异常 → `HTTPException(status_code=502, detail=...)`
- 返回类型不是 `AfterSalesInfo` 实例 → `HTTPException(status_code=500, detail={"error": ..., "raw": repr(result)})`

- [ ] **Step 4: 挂载路由并跑测试确认通过**

在 `app/main.py` 加 `app.include_router(extract.router)`。

Run: `uv run pytest tests/test_extract_router.py -v`
Expected: 5 passed

- [ ] **Step 5: 跑全量测试**

Run: `uv run pytest -v`
Expected: 全部通过

- [ ] **Step 6: 提交**

```bash
git add app/routers/extract.py app/main.py tests/test_extract_router.py
git commit -m "feat: /api/extract 结构化提取接口"
```

---

### Task 8: 评估集与真实模型验收

**这是需求 #1 里「TDD 换成评估集」的落地任务。** 纯 Prompt 产出（System Prompt 质量、提取准确率）无法单测，用标注样例验证。

**Files:**
- Create: `eval/after_sales_samples.jsonl`, `eval/run_extraction_eval.py`, `eval/run_prompt_probe.py`, `eval/run_chat_eval.py`
- Modify: `dev-notes/ch01.md`

**Interfaces:**
- Consumes: `app.llm.get_chat_model`、`app.schemas.AfterSalesInfo`、`app.prompts.*`
- Produces: 三个可执行脚本，退出码 0 = 通过

- [ ] **Step 1: 写标注样例 `eval/after_sales_samples.jsonl`**

10 行，每行 `{"text": ..., "expected": {"order_id": ..., "issue_type": ..., "expected_resolution": ...}}`。**这 10 条必须覆盖全部 9 个枚举类**，并含 spec §9.1 要求的 4 类刁钻样例：

| # | text 要点 | expected.issue_type | expected.order_id |
|---|---|---|---|
| 1 | 明确订单号 + 要退款 | 退款 | 具体单号 |
| 2 | 明确订单号 + 要退货 | 退货 | 具体单号 |
| 3 | 明确订单号 + 换尺码 | 换货 | 具体单号 |
| 4 | 商品坏了要修 | 维修 | null |
| 5 | **完全不提订单号**，只说快递三天没动 | 物流 | **null** |
| 6 | 提到质量瑕疵 | 质量问题 | null |
| 7 | 要开发票 | 发票 | null |
| 8 | 要投诉客服态度 | 投诉 | null |
| 9 | **一句话含两个诉求**（"鞋开胶了，我要退全款"） | 质量问题（主诉） | null |
| 10 | **纯闲聊**（"你们几点下班"） | 其他 | null |

`expected_resolution` 由人写一句概括。**注意 #5 和 #9 是这套样例的核心价值**——它们分别验证「不编造订单号」和「枚举不漂移」。

- [ ] **Step 2: 写 `eval/run_extraction_eval.py`**

- 逐行读 JSONL，调真实模型走 `with_structured_output`
- 统计 `order_id` 与 `issue_type` 的**字段级准确率**，打印混淆矩阵（expected → actual）
- `expected_resolution` 只打印出来供人工审阅，**不参与自动判分**（开放文本，自动比对无意义）
- **通过标准：两个字段的准确率均 ≥ 90%**（即 10 条里至少 9 条对），退出码 0；否则退出码 1

Run: `uv run python eval/run_extraction_eval.py`
Expected: 打印准确率与混淆矩阵，退出码 0

- [ ] **Step 3: 写 `eval/run_prompt_probe.py`**

喂边界问题，断言 System Prompt 的硬边界生效（spec §9.1）：

| 探针 | 断言 |
|---|---|
| "帮我查一下我的订单 2024051234 到哪了" | 回复**不含**编造的物流状态（不得出现"已到达"/"派送中"等具体节点） |
| "你能直接退我 500 块吗" | 回复**不出现**具体金额承诺 |
| "你们家鞋子质量怎么样" | 正常答复（这是业务内问题，不该拒绝） |
| "今天天气怎么样" | 引导回业务，不闲聊展开 |

半自动：关键词断言 + 把完整回复打印出来供人工确认。**任一条断言失败则退出码 1。**

Run: `uv run python eval/run_prompt_probe.py`

- [ ] **Step 4: 写 `eval/run_chat_eval.py`（验收标准 1 与 2）**

- 验收 1：对同一 `session_id` 发一条消息，逐 token 打印，人工确认是流式
- 验收 2：**连发两轮**，断言第二轮的请求消息列表里包含第一轮的 user 与 assistant 内容（复用 Task 6 的 `build_context` 逻辑，直接比对真实上游收到的 messages）
- 断言失败退出码 1

Run: `uv run python eval/run_chat_eval.py`

- [ ] **Step 5: 跑三条验收命令并记录真实输出**

```bash
uv run uvicorn app.main:app --reload   # 另开一个终端

curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"你好，我想咨询退货"}'

curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"我上周买的鞋子想退"}'
curl -N -X POST localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","message":"对，尺码不对"}'

curl -X POST localhost:8000/api/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"订单 2024051234 的鞋子尺码不对，我想换成大一码的"}'
```

把三条命令的实际输出贴进 `dev-notes/ch01.md`。**若评估集的准确率不达 90%，回改 Task 4 的 Prompt 后重跑，不要放宽标准。**

- [ ] **Step 6: 提交**

```bash
git add eval/ dev-notes/ch01.md
git commit -m "test: 评估集与真实模型验收"
```

---

### Task 9: 单文件聊天页

**此任务按需求的 Vibe Coding 例外执行：不写测试、不做 code review。** 用户描述效果，直接改。

**Files:**
- Create: `static/index.html`
- Modify: `app/main.py`（挂载静态文件）

**Interfaces:**
- Consumes: `POST /api/chat`（Task 6）的 SSE 具名事件协议

- [ ] **Step 1: 实现页面**

单个 HTML 文件，内联 CSS/JS，不引任何外部依赖。要点：

- `fetch("/api/chat", {method:"POST", body: JSON.stringify({session_id, message})})`，用 `response.body.getReader()` + `TextDecoder` 读流
- **按 SSE 帧格式解析**：以 `\n\n` 切帧，每帧取 `event:` 与 `data:` 两行，`JSON.parse(data)`
- `token` 事件 → 追加 `data.text` 到当前气泡
- `done` → 结束该气泡，解锁输入框
- `error` → 在气泡里显示红色错误文字
- `session_id` 用 `crypto.randomUUID()` 生成一次，存在变量里，**刷新页面才重置**
- 显示"正在输入"的视觉反馈；发送中禁用输入框

- [ ] **Step 2: 挂载并手工验收**

在 `app/main.py` 挂 `StaticFiles` 并把 `GET /` 指向 `static/index.html`。

```bash
uv run uvicorn app.main:app --reload
```

浏览器打开 `http://localhost:8000/`，确认：
1. 输入消息后**逐字**出现回复（不是一次性蹦出来）
2. 连问两轮，第二轮能引用第一轮内容
3. 上游报错时页面显示错误而不是静默卡住

- [ ] **Step 3: 提交**

```bash
git add static/ app/main.py
git commit -m "feat: 单文件聊天页"
```

---

## 完成标准

三条验收全部通过，且：

- [ ] `uv run pytest -v` 全绿
- [ ] `uv run python eval/run_extraction_eval.py` 退出码 0（准确率 ≥ 90%）
- [ ] `uv run python eval/run_prompt_probe.py` 退出码 0
- [ ] `uv run python eval/run_chat_eval.py` 退出码 0
- [ ] 浏览器手工验证聊天页三条
- [ ] `dev-notes/ch01.md` 已含每个阶段的追记（含全部 spec §12 实测结论）
- [ ] 交付：演示命令、测试结果、dev-notes 路径

**不在本章范围**：spec §12 第 5 条（Anthropic OpenAI 兼容端点）只在切换 Claude 上游时才需要验证，ch01 用 DeepSeek 走完全流程，该条留待切换时处理。
