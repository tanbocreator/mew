# ch08 · 即插即用工具系统实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch02 的写死工具清单升级成注册中心 + 统一执行引擎 + 权限/审计 + MCP 接入 + 建工单 interrupt 确认流。

**Architecture:** 内置工具经 `app/tools/plugins/` 自动发现进 `ToolRegistry`；`ToolCatalog` 每轮合并内置与两个 MCP Server 的工具；所有调用走 `ToolEngine`（JSON Schema 校验 → 权限 → 超时/重试 → 格式化 → 审计）。写工具在 ReAct 循环里整步挂起，由独立 `confirm_ticket` 节点 `interrupt()` 出预览卡，`POST /api/chat/resume` 放行后才执行。

**Tech Stack:** Python 3.12、FastAPI、LangChain/LangGraph、SQLAlchemy 2.x async、MCP Python SDK v2、langchain-mcp-adapters、jsonschema。

**Spec:** `docs/superpowers/specs/2026-12-10-ch08-tool-system-design.md`（执行者必须同时读 spec 与本计划）

## Global Constraints

- Python 3.12；FastAPI + LangChain + SQLAlchemy 2.x 异步；单进程直连上游；不用 `create_react_agent` / `create_agent`；不引中间网关。
- 脚本一律 `uv run python -m <module>`，禁止按路径运行（uv 非打包布局，`sys.path[0]` 会错）。
- 所有带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`（Windows GBK）。
- `sql/` 每个脚本开头 `SET NAMES utf8mb4;`；表结构是教程版本。
- `.env` 不进 git；`.env.example` 同步新增配置；DB 口令只在本地 `.env`。
- 单元测试不打真实上游、不打真库、不打真网络；评估脚本才打真实上游/库/HTTP。
- 涉及库/框架/API 用法，先用 Context7 查最新文档；已知结论见 spec §3。
- 不直接改 main；当前分支 `ch08-tool-system`。
- 工单预览卡等前端部分用 Vibe Coding，不套 TDD / code review；其余任务照 TDD。
- 每个任务结束在 `dev-notes/ch08.md` 追记一段（关键原话 / 产出 / 拒绝与纠偏 / 翻车与返工），不许收尾一次性补记。

## Review Focus

1. **MCP Server 未启动 / 中途挂掉 / 工具重名**：用户应看到内置工具照常可用、日志有 warning，而不是整轮 500。
2. **检查点序列化**：`tool_snapshot` / `pending_write` 只能是纯 dict；混入 `BaseTool` 会让 `AsyncSqliteSaver` 在保存时炸。
3. **确认流的重复建单**：resume 重执行 / 断连重连不能把同一张工单建两次（写工具 0 重试；残余风险记录在案）。
4. **中断中用户直接发新消息**：应视为放弃确认并补「权限拒绝」审计，而不是卡死或静默建单。
5. **审计表缺失 / 写审计失败**：工具结果与 HTTP 状态码必须不受影响，只留 warning。

## 文件结构

**新增**

```
mock_data/order.py warranty.py return_flow.py __init__.py
mcp_servers/logistics.py after_sales.py mock.py __init__.py
app/tools/spec.py registry.py builtins.py catalog.py mcp_client.py
app/tools/engine.py format.py audit.py plugins/__init__.py
app/repositories/audit.py
sql/05_schema.sql
eval/run_ch08_eval.py
tests/test_mock_data.py test_tool_registry.py test_tool_catalog.py
tests/test_tool_engine.py test_tool_audit.py test_mcp_servers.py
tests/test_confirm_flow.py test_ticket_resume.py
dev-notes/ch08.md
```

**修改**

```
app/tools/__init__.py runner.py order.py _mock.py ticket.py
app/agent/tools.py deps.py react.py nodes.py graph.py state.py
app/agent/tool_exec.py streaming.py
app/routers/chat.py schemas.py actions.py
app/models.py config.py main.py context/budget.py
static/index.html pyproject.toml .env.example
tests/agent_fakes.py 及其它受影响单测
scripts/bare_agent_loop.py
eval/run_ch05_eval.py run_ch06_eval.py run_ch07_eval.py run_tool_eval.py
CLAUDE.md README.md
```

**删除**

```
app/tools/logistics.py
```

---

### Task 0: 初始化 dev-notes

**Files:**
- Create: `dev-notes/ch08.md`

- [ ] **Step 1: 写 dev-notes/ch08.md 的 brainstorm/spec/plan 三段**

记录：用户 2026-12-09 的原始需求（七条功能 + 六条验收）、两次拍板（预算重新校准、确认即明确要求）、spec 路径与提交 `7390c80`、本计划路径。

- [ ] **Step 2: Commit**

```bash
git add dev-notes/ch08.md
git commit -m "docs(ch08): 初始化开发留痕"
```

---

### Task 1: 抽出 mock_data/order.py（订单/物流共用时间线）

**Files:**
- Create: `mock_data/__init__.py`、`mock_data/order.py`
- Modify: `app/tools/_mock.py`（改为 re-export）、`app/tools/order.py`（`lookup_order` 委托 `mock_order_facts`）
- Test: `tests/test_mock_data.py`

**Interfaces:**
- Produces: `mock_data.order.rng_for(*parts: str) -> random.Random`；`tracking_no(order_id: str) -> str`；`OrderTimeline`（frozen dataclass，字段 `created_at/status/signed_at/traces`）；`mock_order_timeline(order_id: str) -> OrderTimeline`；`mock_order_facts(order_id: str) -> dict`，键为 `order_id/status/amount/created_at/signed_at/category/product/tracking_no`。
- `app.tools._mock` 继续导出上述全部名字；`app.tools.order.lookup_order` 返回 `mock_order_facts(order_id)`。
- Consumes: 无（纯 stdlib）。

- [ ] **Step 1: 写失败测试** `tests/test_mock_data.py`

```python
from mock_data.order import mock_order_facts, mock_order_timeline, tracking_no


def test_same_order_same_facts():
    assert mock_order_facts("1001") == mock_order_facts("1001")


def test_timeline_and_facts_are_consistent():
    facts = mock_order_facts("1001")
    timeline = mock_order_timeline("1001")
    assert facts["tracking_no"] == tracking_no("1001")
    assert facts["created_at"] == timeline.created_at
    assert facts["signed_at"] == timeline.signed_at
    assert facts["status"] == timeline.status


def test_created_at_is_before_first_trace():
    timeline = mock_order_timeline("1001")
    assert timeline.traces
    assert timeline.traces[0]["time"][:10] > timeline.created_at
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_mock_data.py -q`
Expected: FAIL，`ModuleNotFoundError: No module named 'mock_data'`

- [ ] **Step 3: 迁移实现**

把 `app/tools/_mock.py` 的实现原样迁到 `mock_data/order.py`（`_SEP`、`rng_for`、`tracking_no`、`LOGISTICS_STEPS`、`_STATUS_BY_PROGRESS`、`OrderTimeline`、`mock_order_timeline`），再加上 `mock_order_facts`（把 `app/tools/order.py::lookup_order` 的 amount/category/product 派生搬过来）。`app/tools/_mock.py` 改成显式 re-export；`app/tools/order.py` 的 `lookup_order` 直接 `return mock_order_facts(order_id)`，删除本文件里的 `_ORDER_CATEGORIES/_ORDER_PRODUCTS/amount` 逻辑。

- [ ] **Step 4: 跑新测试与既有 mock 测试**

Run: `uv run pytest tests/test_mock_data.py tests/test_tools_mock.py -q`
Expected: 全部 PASS

- [ ] **Step 5: 追记 dev-notes 并提交**

在 `dev-notes/ch08.md` 追加 Task 1 一段。

```bash
git add mock_data app/tools/_mock.py app/tools/order.py tests/test_mock_data.py dev-notes/ch08.md
git commit -m "refactor(ch08): 抽出 mock_data 共用确定性数据源"
```

---

### Task 2: ToolSpec / 注册表 / 插件自动发现 / catalog（内置 only）

**Files:**
- Create: `app/tools/spec.py`、`app/tools/registry.py`、`app/tools/builtins.py`、`app/tools/catalog.py`、`app/tools/plugins/__init__.py`
- Modify: `app/tools/__init__.py`
- Test: `tests/test_tool_registry.py`、`tests/test_tool_catalog.py`

**Interfaces:**
- Produces:
  - `spec.py`：`ToolPermission = Literal["read", "write"]`；`@dataclass(frozen=True) ToolSpec(tool, name, description, parameters, source, permission="read", server_name=None, timeout_seconds=None, max_retries=None)`；`spec_from_tool(tool, *, source, permission="read", server_name=None, timeout_seconds=None, max_retries=None) -> ToolSpec`；`spec_snapshot(spec) -> dict`（纯数据，不含 `tool`）。
  - `registry.py`：`ToolRegistryError`；`register_tool(tool, *, permission="read", timeout_seconds=None, max_retries=None) -> ToolSpec`（重名抛 `ToolRegistryError`）；`registry_specs() -> tuple[ToolSpec, ...]`；`load_plugins(directory: Path | None = None) -> int`（扫 `*.py`，跳过 `_` 开头，用 `importlib.util.spec_from_file_location` 逐个执行）；`reset_registry_for_tests() -> None`（清空）。
  - `builtins.py`：`register_builtins() -> None`，按 `query_order, query_logistics, query_faq, query_product, create_ticket` 顺序登记；`query_faq` 传 `timeout_seconds=settings.rag_tool_timeout_seconds, max_retries=0`；`create_ticket` 传 `permission="write"`。
  - `catalog.py`：`ToolCatalog`；`catalog = ToolCatalog()`；方法 `refresh() -> None`（本任务 no-op）、`specs() -> list[ToolSpec]`、`get(name) -> ToolSpec | None`、`agent_tools() -> list[BaseTool]`、`snapshot() -> list[dict]`、`reset_for_tests() -> None`。
  - `app/tools/__init__.py`：import 时 `register_builtins(); load_plugins()`，再导出 `ALL_TOOLS = catalog.agent_tools()`、`TOOLS_BY_NAME`。
- Consumes: 现有五个工具对象。

- [ ] **Step 1: 写失败测试** `tests/test_tool_registry.py`

```python
import json
import pytest
from langchain_core.tools import tool

from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.registry import (
    ToolRegistryError,
    load_plugins,
    register_tool,
    registry_specs,
    reset_registry_for_tests,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()
    yield
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()


def test_builtins_have_name_description_and_schema():
    specs = registry_specs()
    assert [s.name for s in specs] == [
        "query_order", "query_logistics", "query_faq",
        "query_product", "create_ticket",
    ]
    for spec in specs:
        assert spec.name and spec.description
        assert spec.parameters["type"] == "object"
    by_name = {s.name: s for s in specs}
    assert by_name["create_ticket"].permission == "write"
    assert by_name["query_faq"].max_retries == 0


def test_duplicate_registration_raises():
    @tool
    def query_order(order_id: str) -> str:
        """重复。"""
        return order_id

    with pytest.raises(ToolRegistryError):
        register_tool(query_order)


def test_plugin_directory_auto_discovery(tmp_path):
    plugin = tmp_path / "extra_tool.py"
    plugin.write_text(
        "from langchain_core.tools import tool\n"
        "from app.tools.registry import register_tool\n"
        "@tool\n"
        "def plugin_echo(text: str) -> str:\n"
        "    \"\"\"回显文本。\"\"\"\n"
        "    return text\n"
        "register_tool(plugin_echo)\n",
        encoding="utf-8",
    )
    assert load_plugins(tmp_path) == 1
    catalog.reset_for_tests()          # catalog 是快照；注册后要重建
    assert catalog.get("plugin_echo") is not None


def test_snapshot_is_plain_json():
    json.dumps(catalog.snapshot(), ensure_ascii=False)


def test_compat_exports_match_catalog():
    assert [t.name for t in ALL_TOOLS] == [s.name for s in catalog.specs()]
    assert set(TOOLS_BY_NAME) == {s.name for s in catalog.specs()}
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_registry.py -q`
Expected: FAIL，`ModuleNotFoundError: app.tools.spec`

- [ ] **Step 3: 实现五个模块**

`spec_from_tool`：`tool.args_schema` 是 pydantic 类则 `model_json_schema()`，是 dict 则原样；为空时用 `{"type": "object", "properties": {}}`。`register_tool` 用 `app.tools` 包初始化后注册。`catalog.specs()` 本任务只返回内置快照（按 registry 顺序），`snapshot()` 用 `spec_snapshot`。`app/tools/plugins/__init__.py` 留空 docstring。

- [ ] **Step 4: 跑测试确认通过 + 既有测试**

Run: `uv run pytest tests/test_tool_registry.py tests/test_prompts.py tests/test_tools_mock.py -q`
Expected: 全部 PASS（`ALL_TOOLS` 集合与顺序不变）

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/tools tests/test_tool_registry.py dev-notes/ch08.md
git commit -m "feat(ch08): 工具注册表与插件自动发现"
```

---

### Task 3: 统一执行引擎核心（校验 / 权限 / 重试 / 格式化）

**Files:**
- Create: `app/tools/engine.py`、`app/tools/format.py`
- Modify: `app/tools/runner.py`
- Test: `tests/test_tool_engine.py`

**Interfaces:**
- Produces:
  - `engine.execute(tool_call: dict, *, conversation_id: int | None, allow_write: bool = False, artifacts: TurnArtifacts | None = None, timeout_seconds: float | None = None, max_retries: int | None = None, spec: ToolSpec | None = None) -> ToolOutcome`。
  - 查找顺序：显式 `spec` > `catalog.get(tool_call["name"])` > 未知工具失败。
  - 默认超时/重试：`timeout_seconds or spec.timeout_seconds or (settings.mcp_tool_timeout_seconds if spec.source.startswith("mcp:") else settings.tool_timeout_seconds)`；`max_retries` 优先级：显式参数 > `spec.max_retries` > 写工具 0 / 读工具 `settings.tool_max_retries`。
  - `format.register_formatter(name: str)` 装饰器；`format_result(spec: ToolSpec, message: ToolMessage) -> str`。默认：内置原样；MCP 有 `artifact["structured_content"]` 则 `json.dumps(..., ensure_ascii=False)`，否则 `_as_text(content)`。
  - `runner.ToolOutcome` 新增 `retries: int = 0`、`timed_out: bool = False`、`denied: bool = False`。
  - `runner.run_tool(tool, tool_call, *, timeout_seconds=None, max_retries=None) -> ToolOutcome`：构造 `spec_from_tool(tool, source="builtin")`，若 catalog 有同名 spec 则复用其 permission/timeout/retries，调用 `execute(..., allow_write=True, spec=spec)`（兼容壳，保持旧行为）。
- Consumes: Task 2 的 `ToolSpec` / `catalog`；`jsonschema` 依赖（本任务 `uv add jsonschema`）。

- [ ] **Step 1: 写失败测试** `tests/test_tool_engine.py`

```python
import asyncio
from typing import Annotated

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from app.tools.engine import execute
from app.tools.format import format_result
from app.tools.runner import ToolNotFound, ToolRefusal
from app.tools.spec import spec_from_tool


def _call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@tool
def ok_tool(text: str) -> str:
    """正常返回。"""
    return text


@tool
def fail_tool(text: str) -> str:
    """总是抛错。"""
    raise ValueError("boom")


@tool
def not_found_tool(text: str) -> str:
    """查不到。"""
    raise ToolNotFound("没有")


@tool
async def slow_tool(seconds: float) -> str:
    """慢工具。"""
    await asyncio.sleep(seconds)
    return "done"


@pytest.mark.asyncio
async def test_validation_rejects_missing_required():
    spec = spec_from_tool(ok_tool, source="builtin")
    outcome = await execute(_call("ok_tool", {}), conversation_id=1, spec=spec)
    assert outcome.ok is False
    assert "参数不合法" in outcome.content
    assert outcome.retries == 0


@pytest.mark.asyncio
async def test_validation_rejects_wrong_type():
    @tool
    def typed_tool(count: Annotated[int, Field(ge=1, le=5)]) -> str:
        """计数。"""
        return str(count)

    spec = spec_from_tool(typed_tool, source="builtin")
    outcome = await execute(_call("typed_tool", {"count": 9}), conversation_id=1, spec=spec)
    assert outcome.ok is False
    assert "参数不合法" in outcome.content


@pytest.mark.asyncio
async def test_write_denied_without_allow_write():
    spec = spec_from_tool(ok_tool, source="builtin", permission="write")
    outcome = await execute(_call("ok_tool", {"text": "x"}), conversation_id=1, spec=spec)
    assert outcome.ok is False and outcome.denied is True


@pytest.mark.asyncio
async def test_write_executes_with_allow_write():
    spec = spec_from_tool(ok_tool, source="builtin", permission="write")
    outcome = await execute(
        _call("ok_tool", {"text": "x"}), conversation_id=1, allow_write=True, spec=spec
    )
    assert outcome.ok is True and outcome.content == "x"


@pytest.mark.asyncio
async def test_read_timeout_retries_once():
    spec = spec_from_tool(slow_tool, source="builtin")
    outcome = await execute(
        _call("slow_tool", {"seconds": 0.2}),
        conversation_id=1, timeout_seconds=0.05, max_retries=1, spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is True
    assert outcome.retries == 1 and outcome.elapsed_ms >= 100


@pytest.mark.asyncio
async def test_write_timeout_never_retries():
    spec = spec_from_tool(slow_tool, source="builtin", permission="write")
    outcome = await execute(
        _call("slow_tool", {"seconds": 0.2}),
        conversation_id=1, timeout_seconds=0.05, allow_write=True, spec=spec,
    )
    assert outcome.ok is False and outcome.timed_out is True
    assert outcome.retries == 0


@pytest.mark.asyncio
async def test_generic_exception_not_retried():
    spec = spec_from_tool(fail_tool, source="builtin")
    outcome = await execute(_call("fail_tool", {"text": "x"}), conversation_id=1, spec=spec)
    assert outcome.ok is False and outcome.retries == 0
    assert "执行出错" in outcome.content


@pytest.mark.asyncio
async def test_not_found_is_not_failure():
    spec = spec_from_tool(not_found_tool, source="builtin")
    outcome = await execute(_call("not_found_tool", {"text": "x"}), conversation_id=1, spec=spec)
    assert outcome.ok is True and outcome.not_found is True


def test_default_format_keeps_chinese():
    spec = spec_from_tool(ok_tool, source="mcp:test")
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={"structured_content": {"名称": "猫粮"}},
    )
    text = format_result(spec, message)
    assert "猫粮" in text
    assert "\\u732b" not in text
```

补充：`ToolRefusal` 用例与 `not_found` 同构；`test_unknown_tool` 断言 `"没有名为"`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_engine.py -q`
Expected: FAIL，`ModuleNotFoundError: app.tools.engine`

- [ ] **Step 3: 实现 engine / format / runner 扩展**

引擎按 spec §6.2 的顺序实现；重试集合 `_is_transient(exc)` 为 `isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError))` 或 `exc.__class__.__module__.startswith(("httpx", "httpcore"))`。校验渲染复用 `_render_validation_error` 的思路（字段路径 + 中文说明）。`_cap_outcome` 保持在 `app/agent/tool_exec.py`，引擎不做截断（截断是 Agent 上下文策略，不是工具契约）。

- [ ] **Step 4: 跑测试确认通过 + 回归**

Run: `uv run pytest tests/test_tool_engine.py tests/test_tools_mock.py tests/test_tools_db.py -q`
Expected: 全部 PASS

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/tools/engine.py app/tools/format.py app/tools/runner.py pyproject.toml uv.lock tests/test_tool_engine.py dev-notes/ch08.md
git commit -m "feat(ch08): 统一工具执行引擎"
```

---

### Task 4: 审计表 / 仓储 / best-effort 写入 / 引擎接线

**Files:**
- Create: `sql/05_schema.sql`、`app/repositories/audit.py`、`app/tools/audit.py`
- Modify: `app/models.py`、`app/config.py`、`.env.example`、`app/tools/engine.py`
- Test: `tests/test_tool_audit.py`

**Interfaces:**
- Produces:
  - `models.ToolAuditLog`（表 `tool_audit_logs`，字段见 spec §8.1）。
  - `repositories.audit.insert_audit(session, *, conversation_id, tool_call_id, tool_name, source, arguments, result_summary, status, error, retries, elapsed_ms) -> None`（自带 commit）。
  - `tools.audit`：`STATUS_SUCCESS="成功"`、`STATUS_FAILURE="失败"`、`STATUS_TIMEOUT="超时"`、`STATUS_VALIDATION="校验拦下"`、`STATUS_PERMISSION="权限拒绝"`；`summary_text(text, limit) -> str | None`；`record_tool_audit(**kwargs) -> None`（独立 `async_session_factory`、`asyncio.wait_for(..., 2)`、`except Exception` 只 warning）。
  - `config.tool_audit_summary_chars: int = 500`。
- Consumes: `ToolOutcome`、`ToolSpec`。

- [ ] **Step 1: 写失败测试** `tests/test_tool_audit.py`

```python
import pytest
from sqlalchemy import select

from app.models import ToolAuditLog
from app.repositories.audit import insert_audit
from app.tools import audit


@pytest.mark.asyncio
async def test_insert_audit_roundtrip(sqlite_session):
    await insert_audit(
        sqlite_session,
        conversation_id=1,
        tool_call_id="c1",
        tool_name="query_order",
        source="builtin",
        arguments={"order_id": "1001"},
        result_summary="订单 1001",
        status=audit.STATUS_SUCCESS,
        error=None,
        retries=1,
        elapsed_ms=12,
    )
    row = (await sqlite_session.scalars(select(ToolAuditLog))).one()
    assert row.status == "成功" and row.retries == 1
    assert row.arguments == {"order_id": "1001"}


@pytest.mark.asyncio
async def test_record_audit_swallows_write_failure(monkeypatch):
    class Boom:
        def __call__(self):
            raise RuntimeError("db down")

    monkeypatch.setattr(audit, "async_session_factory", Boom())
    await audit.record_tool_audit(
        conversation_id=1, tool_call_id="c1", tool_name="x",
        source="builtin", arguments=None, result_summary=None,
        status=audit.STATUS_FAILURE, error="e", retries=0, elapsed_ms=0,
    )  # 不抛


def test_summary_text_truncates():
    text = audit.summary_text("中" * 600, 500)
    assert len(text) == 501 and text.endswith("…")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_audit.py -q`
Expected: FAIL，`ImportError: ToolAuditLog`

- [ ] **Step 3: 实现表 / DDL / 仓储 / writer / 引擎调用**

`sql/05_schema.sql` 用 spec §8.1 的 DDL。`models.py` 加 `ToolAuditLog`（通用 `JSON`、`Enum`、`BIGINT_ID`，不挂外键）。`.env.example` 加 `TOOL_AUDIT_SUMMARY_CHARS=500`。引擎在四个位置调用 `audit.record_tool_audit`：未知工具（失败）、校验失败（校验拦下）、权限拒绝（权限拒绝）、执行结束（成功/失败/超时；`not_found/refused` 记成功并在摘要注明）。引擎用 `from app.tools import audit` 模块引用，测试才能 monkeypatch。

同时给 `tests/test_tool_engine.py` 加 autouse fixture，把 `app.tools.audit.record_tool_audit` 换成 no-op——引擎测试绝不能连真库；要断言审计的用例自己 monkeypatch 成 recorder。

- [ ] **Step 4: 跑测试 + 全量单测**

Run: `uv run pytest tests/test_tool_audit.py tests/test_tool_engine.py -q`
Expected: PASS

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/models.py app/repositories/audit.py app/tools/audit.py app/tools/engine.py app/config.py sql/05_schema.sql tests/test_tool_audit.py dev-notes/ch08.md
git commit -m "feat(ch08): tool_audit_logs 审计落库"
```

---

### Task 5: MCP 客户端 / catalog 刷新 / 工具快照

**Files:**
- Create: `app/tools/mcp_client.py`
- Modify: `app/tools/catalog.py`、`app/config.py`、`.env.example`、`pyproject.toml`、`uv.lock`
- Test: `tests/test_tool_catalog.py`

**Interfaces:**
- Produces:
  - `mcp_client.server_connections() -> dict[str, dict]`（`logistics` / `after_sales`，`transport="streamable_http"`，URL 取 settings）；`build_mcp_client() -> MultiServerMCPClient(..., handle_tool_errors=False, tool_name_prefix=False)`；`get_mcp_client()` 懒建缓存；`set_mcp_client_for_tests(client)`。
  - `catalog.MCP_WRITE_TOOLS: frozenset[tuple[str, str]] = frozenset()`（本任务为空）。
  - `ToolCatalog.refresh()`：0.5s 合流；`asyncio.Lock`；每 Server `wait_for(get_tools(server_name=...), mcp_discovery_timeout_seconds)`；成功替换缓存，失败保旧 + warning；按名字去重，内置优先。
  - settings：`mcp_logistics_url`（默认 `http://127.0.0.1:9101/mcp`）、`mcp_after_sales_url`（`http://127.0.0.1:9102/mcp`）、`mcp_discovery_timeout_seconds=3`、`mcp_tool_timeout_seconds=10`。
- Consumes: Task 2 的 `ToolSpec` / `spec_from_tool` / catalog。

- [ ] **Step 1: 写失败测试** `tests/test_tool_catalog.py`

```python
import json
import pytest
from langchain_core.tools import tool

from app.tools import catalog as catalog_mod
from app.tools.catalog import catalog
from app.tools.mcp_client import set_mcp_client_for_tests


@tool
def query_logistics(order_id: str) -> dict:
    """查物流。"""
    return {"order_id": order_id}


@tool
def query_warranty(order_id: str) -> dict:
    """查在保。"""
    return {"order_id": order_id}


class FakeClient:
    def __init__(self, by_server):
        self.by_server = by_server
        self.calls = 0

    async def get_tools(self, *, server_name=None):
        self.calls += 1
        result = self.by_server[server_name]
        if isinstance(result, Exception):
            raise result
        return list(result)


@pytest.fixture(autouse=True)
def _reset():
    catalog.reset_for_tests()
    yield
    catalog.reset_for_tests()
    set_mcp_client_for_tests(None)


@pytest.mark.asyncio
async def test_refresh_adds_mcp_tools_with_source_and_permission():
    set_mcp_client_for_tests(FakeClient({
        "logistics": [query_logistics],
        "after_sales": [query_warranty],
    }))
    await catalog.refresh()
    logistic = catalog.get("query_logistics")
    assert logistic is not None
    assert logistic.source == "mcp:logistics"
    assert logistic.permission == "read"
    assert catalog.get("query_warranty").source == "mcp:after_sales"


@pytest.mark.asyncio
async def test_failure_keeps_last_known_good():
    set_mcp_client_for_tests(FakeClient({
        "logistics": [query_logistics],
        "after_sales": RuntimeError("down"),
    }))
    await catalog.refresh()
    assert catalog.get("query_logistics") is not None
    set_mcp_client_for_tests(FakeClient({
        "logistics": RuntimeError("down"),
        "after_sales": [query_warranty],
    }))
    await catalog.refresh()
    assert catalog.get("query_logistics") is not None
    assert catalog.get("query_warranty") is not None


@pytest.mark.asyncio
async def test_duplicate_name_is_skipped():
    @tool
    def query_order(order_id: str) -> dict:
        """与内置重名。"""
        return {}

    set_mcp_client_for_tests(FakeClient({
        "logistics": [query_order],
        "after_sales": [],
    }))
    await catalog.refresh()
    assert catalog.get("query_order").source == "builtin"


@pytest.mark.asyncio
async def test_snapshot_is_json_serializable():
    set_mcp_client_for_tests(FakeClient({
        "logistics": [query_logistics], "after_sales": [],
    }))
    await catalog.refresh()
    json.dumps(catalog.snapshot(), ensure_ascii=False)
```

再补：0.5s 合流的测试（两次 refresh，`client.calls` 只增加一轮）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_catalog.py -q`
Expected: FAIL，`ImportError: app.tools.mcp_client`

- [ ] **Step 3: 实现 mcp_client / catalog.refresh / settings / .env.example**

先 `uv add mcp langchain-mcp-adapters`（PyPI 最新稳定 `mcp==1.30.0`，服务端类为 `mcp.server.fastmcp.FastMCP`；v2 的 `mcp.server.mcpserver.MCPServer` 在 1.30 里不存在）。`refresh` 用 `asyncio.gather(..., return_exceptions=True)` 并行，但按 Server 顺序写回缓存。日志：`mcp_refresh server=... tools=N` / `mcp_refresh_failed server=... error=...` / 重名 `mcp_tool_duplicate name=...`。`set_mcp_client_for_tests(None)` 清缓存。`.env.example` 加四个配置。

- [ ] **Step 4: 跑测试 + 回归**

Run: `uv run pytest tests/test_tool_catalog.py tests/test_tool_registry.py -q`
Expected: PASS

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/tools/mcp_client.py app/tools/catalog.py app/config.py .env.example tests/test_tool_catalog.py dev-notes/ch08.md
git commit -m "feat(ch08): MCP 多 Server 发现与每轮刷新"
```

---

### Task 6: 两个业务 MCP Server + 在保/退货 mock

**Files:**
- Create: `mock_data/warranty.py`、`mock_data/return_flow.py`、`mcp_servers/__init__.py`、`mcp_servers/logistics.py`、`mcp_servers/after_sales.py`、`mcp_servers/mock.py`
- Test: `tests/test_mcp_servers.py`

**Interfaces:**
- Produces:
  - `mock_data.warranty.mock_warranty(order_id) -> dict`：`order_id/category/warranty_code/warranty_until`；`warranty_code ∈ {"IN_WARRANTY","EXPIRED"}`；12 个月保修，从 `signed_at`（未签收用 `created_at`）起算。
  - `mock_data.return_flow.mock_return_progress(order_id) -> dict`：`order_id/return_no/stage_code/submitted_at/updated_at`；`stage_code ∈ {"APPLIED","REVIEWING","RECEIVED","REFUNDING","COMPLETED"}`。
  - `mcp_servers.logistics.query_logistics(order_id) -> dict`：`order_id/tracking_no/traces`，`traces[i] = {"time": str, "status_code": str}`。
  - `mcp_servers.after_sales.query_warranty(order_id)`、`query_return_progress(order_id)`。
  - 两个模块的 `main()`：argparse `--host` / `--port`，默认读 `MCP_LOGISTICS_PORT` / `MCP_AFTER_SALES_PORT`（9101/9102），`mcp.run(transport="streamable-http", host=..., port=...)`。
- Consumes: Task 1 的 `mock_order_facts` / `mock_order_timeline`。

- [ ] **Step 1: 写失败测试** `tests/test_mcp_servers.py`

```python
from mock_data.order import mock_order_facts
from mock_data.return_flow import mock_return_progress
from mock_data.warranty import mock_warranty
from mcp_servers.after_sales import query_return_progress, query_warranty
from mcp_servers.logistics import query_logistics

STAGES = {"APPLIED", "REVIEWING", "RECEIVED", "REFUNDING", "COMPLETED"}


def test_logistics_matches_order_timeline():
    data = query_logistics("1001")
    facts = mock_order_facts("1001")
    assert data["tracking_no"] == facts["tracking_no"]
    assert data["traces"][-1]["status_code"] in {"PICKED_UP", "SORTING", "IN_TRANSIT", "DELIVERING", "SIGNED"}
    assert query_logistics("1001") == query_logistics("1001")


def test_warranty_is_deterministic_and_coded():
    a = query_warranty("1001")
    assert a == query_warranty("1001")
    assert a["warranty_code"] in {"IN_WARRANTY", "EXPIRED"}
    assert a["category"] == mock_order_facts("1001")["category"]


def test_return_progress_is_deterministic_and_coded():
    a = query_return_progress("1001")
    assert a == query_return_progress("1001")
    assert a["stage_code"] in STAGES
    assert a["return_no"].startswith("R")
```

补一条：`mock_warranty("1001")` 与 `query_warranty("1001")` 一致。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_mcp_servers.py -q`
Expected: FAIL，`ModuleNotFoundError: mcp_servers`

- [ ] **Step 3: 实现 mock 与两个 Server**

`mock` 数据照 ch02 口径：`hashlib` 播种、同入参同结果、日期取今天。物流轨迹复用 `mock_order_timeline`，把中文步骤映射成 `status_code`。Server 用 `from mcp.server.fastmcp import FastMCP`（`mcp==1.30.0`），`FastMCP("物流查询", host=..., port=..., streamable_http_path="/mcp")`，`@mcp.tool()` 登记，`mcp.run(transport="streamable-http")`；工具 docstring 写清用途（它会成为 MCP 的 description）。`mcp_servers/mock.py` 只做 `mock_warranty` / `mock_return_progress` 的 re-export。`mcp_servers/__init__.py` 留空，保证 import 不拉 `app`。`.env.example` 加 `MCP_LOGISTICS_PORT=9101` / `MCP_AFTER_SALES_PORT=9102`。

- [ ] **Step 4: 跑测试 + 无 app 依赖检查**

Run:
```bash
uv run pytest tests/test_mcp_servers.py -q
uv run python -c "import sys, mcp_servers.logistics, mcp_servers.after_sales; assert 'app' not in sys.modules; print('ok')"
```
Expected: PASS + `ok`

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add mock_data mcp_servers tests/test_mcp_servers.py dev-notes/ch08.md
git commit -m "feat(ch08): 物流与售后 MCP Server"
```

---

### Task 7: 下线内置物流 / Agent 绑定动态清单 / 三个 MCP formatter

**Files:**
- Delete: `app/tools/logistics.py`
- Modify: `app/tools/builtins.py`、`app/tools/format.py`、`app/agent/tools.py`、`app/agent/deps.py`、`app/agent/react.py`、`app/agent/tool_exec.py`、`scripts/bare_agent_loop.py`
- Test: `tests/test_tool_format.py`、`tests/test_agent_react.py`、`tests/test_bare_agent_loop.py`、`tests/test_tools_mock.py`、`tests/test_tools_db.py`

**Interfaces:**
- Produces:
  - `format` 注册三个 formatter：`query_logistics`（tracking_no + traces，状态码翻中文）、`query_warranty`（品类 + 在保/过保 + 截止日）、`query_return_progress`（退货单 + 阶段中文 + 日期）。
  - `app.agent.tools.agent_tools_for(snapshot: Sequence[dict] | None = None) -> list[BaseTool]`：`None` 用 `catalog.agent_tools()`；否则按 snapshot 名字回 catalog 解析；末尾追加 `suggest_actions`。
  - `AgentDeps.agent_tools_for: Callable[[Sequence[dict] | None], list[BaseTool]] = agent_tools_for`（`app/agent/deps.py`）。
  - `run_react_loop` 用 `deps.agent_tools_for(state.get("tool_snapshot"))` 绑定工具。
  - `tool_exec.execute_tool` 用 `catalog.get(name)` 查工具；未知工具文案列出 `catalog.specs()` 的名字。
- Consumes: Task 5 的 catalog MCP 缓存、Task 6 的返回结构。

- [ ] **Step 1: 写失败测试** `tests/test_tool_format.py`

```python
from langchain_core.messages import ToolMessage
from app.tools.format import format_result
from app.tools.spec import spec_from_tool


def _spec(source="mcp:logistics"):
    from langchain_core.tools import tool

    @tool
    def query_logistics(order_id: str) -> dict:
        """查物流。"""
        return {}

    return spec_from_tool(query_logistics, source=source)


def test_logistics_formatter_translates_codes():
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={"structured_content": {
            "order_id": "1001", "tracking_no": "SF123",
            "traces": [{"time": "2026-12-01 08:00", "status_code": "PICKED_UP"}],
        }},
    )
    text = format_result(_spec(), message)
    assert "SF123" in text and "已揽收" in text
    assert "PICKED_UP" not in text
```

再补 warranty / return progress / 默认 formatter（中文不转义）三条。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tool_format.py -q`
Expected: FAIL，`formatter` 未注册 / 输出含内部码

- [ ] **Step 3: 实现 formatter / 动态清单 / 删除内置物流**

`builtins.py` 删掉 `query_logistics` 注册与 import；删除 `app/tools/logistics.py`。三个 formatter 用 `@register_formatter("...")`。`agent_tools_for` 放入 `app/agent/tools.py`；`AGENT_TOOLS` 仍保留为 `agent_tools_for()` 的导入期结果（兼容脚本/旧测试）。`deps.py` 增加字段默认值。`react.py` 绑定动态清单。`tool_exec.py` 改 catalog 查找。`scripts/bare_agent_loop.py` 的 fake 剧本从 `query_logistics` 换成 `query_product`（它已有 `query_order` 一步）。

- [ ] **Step 4: 跑测试 + 全量单测，修掉旧名字引用**

Run: `uv run pytest -q`
Expected: 全绿。把 `tests/test_agent_react.py` / `test_tools_mock.py` / `test_tools_db.py` / `test_bare_agent_loop.py` 里仅作名字用的 `query_logistics` 换成 `query_order` / `query_product`；物流 mock 的断言已迁到 Task 6。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add -A
git commit -m "feat(ch08): Agent 绑定动态工具清单并下线内置物流"
```

---

### Task 8: 写拦截 / confirm_ticket / 续跑（图内闭环）

**Files:**
- Modify: `app/agent/state.py`、`app/agent/react.py`、`app/agent/nodes.py`、`app/agent/graph.py`、`app/agent/tool_exec.py`
- Test: `tests/test_confirm_flow.py`

**Interfaces:**
- Produces:
  - `ChatState` 新字段：`pending_write: dict | None`、`agent_continuation: bool`、`resume_decision: str | None`、`tool_snapshot: list[dict]`。
  - `run_react_loop`：发现写工具调用时整步挂起，返回 `pending_write = {"calls": [...], "ai_message_id": str, "preamble": str, "stage": "awaiting_confirmation"}`；续跑时模型视图 = `build_agent_context(...)` + state 里最后一条 HumanMessage 之后的所有消息。
  - `Nodes.confirm_ticket(state) -> dict`：`interrupt({...ticket_preview...})`；resume 后确认则执行整步（写工具 `allow_write=True`），取消则读工具照跑、写工具产出 `ok=False, denied=True` 的 outcome 并写「权限拒绝」审计；追加 ToolMessage、emit tool_trace、清 pending、返回 `agent_continuation=True`。
  - `after_agent_key`：`pending_write` 非空 → `"confirm"`。
  - 图新增 `confirm_ticket` 节点与 `agent → confirm_ticket → agent` 边。
  - `tool_exec.execute_tool(..., *, allow_write: bool = False)` 改为调 `engine.execute`。
- Consumes: Task 3/4 的 engine/audit；Task 7 的 catalog 清单。

- [ ] **Step 1: 写失败测试** `tests/test_confirm_flow.py`

```python
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agent.graph import build_graph
from app.agent.tools import agent_tools_for
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.registry import register_tool, reset_registry_for_tests
from tests.agent_fakes import ScriptedChatModel, call_chunks, make_deps, text_chunks

CALLS: list[str] = []


@pytest.fixture(autouse=True)
def _fake_write_tool():
    from langchain_core.tools import tool

    @tool
    def fake_create_ticket(description: str) -> str:
        """创建工单。"""
        CALLS.append(description)
        return "工单已创建：编号 T20261210001"

    reset_registry_for_tests()
    register_builtins()
    register_tool(fake_create_ticket, permission="write")
    catalog.reset_for_tests()
    CALLS.clear()
    yield
    reset_registry_for_tests()
    register_builtins()
    catalog.reset_for_tests()


def _input(text="帮我建个工单"):
    return {
        "messages": [HumanMessage(text, id="h1")],
        "user_message": text,
        "turn_id": "t1",
        "conversation_id": 1,
        "session_id": "s1",
        "user_id": "u1",
        "tool_snapshot": catalog.snapshot(),
    }


@pytest.mark.asyncio
async def test_confirm_executes_ticket_once():
    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("工单已创建，编号 T20261210001"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}

    first = await graph.ainvoke(_input(), config)
    assert "__interrupt__" in first
    assert first["__interrupt__"][0].value["type"] == "ticket_preview"
    assert CALLS == []

    second = await graph.ainvoke(
        Command(resume={"decision": "confirm"}), config
    )
    assert CALLS == ["屏幕坏了"]
    assert "T20261210001" in second["reply"]
    tool_messages = [m for m in second["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages and "T20261210001" in tool_messages[0].content


@pytest.mark.asyncio
async def test_cancel_does_not_execute_and_marks_denied(monkeypatch):
    recorded = []
    from app.tools import audit as audit_mod

    async def fake_record(**kwargs):
        recorded.append(kwargs)

    monkeypatch.setattr(audit_mod, "record_tool_audit", fake_record)

    model = ScriptedChatModel([
        call_chunks(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1")),
        text_chunks("好的，已取消建单。"),
    ])
    graph = build_graph(make_deps(model=model), InMemorySaver())
    config = {"configurable": {"thread_id": "1"}}
    await graph.ainvoke(_input(), config)
    second = await graph.ainvoke(
        Command(resume={"decision": "cancel"}), config
    )
    assert CALLS == []
    tool_messages = [m for m in second["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages and "没有创建" in tool_messages[0].content
    assert any(row["status"] == "权限拒绝" for row in recorded)
```

再补：续跑模型视图断言（`model.received[-1]` 里 AIMessage(tool_calls) + ToolMessage 都在、当前 user 只出现一次）；`test_new_message_after_interrupt`（先中断，再用新 HumanMessage `ainvoke`，断言不炸、pending 清理；若 LangGraph 拒绝新输入，记录 409 分支并在 spec §9.7 里落定）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_confirm_flow.py -q`
Expected: FAIL，`KeyError: 'pending_write'` 或图没有 `confirm_ticket`

- [ ] **Step 3: 实现 state / tool_exec**

`ChatState` 加 `pending_write / agent_continuation / resume_decision / tool_snapshot`；`resolve_coreference` 正常轮清掉前三者。`tool_exec.execute_tool(tool_call, conversation_id, artifacts, *, allow_write=False)` 改为 `engine.execute(..., spec=catalog.get(name))`。

- [ ] **Step 4: 实现 react 写拦截与续跑**

`run_react_loop` 用 `deps.agent_tools_for(state.get("tool_snapshot"))`；`valid_calls` 里只要有 `permission == "write"` 就整步挂起并返回 `pending_write = {"calls", "ai_message_id", "preamble", "stage"}`；`current_user` 改为从末尾找最后一条 `HumanMessage`；work 尾部追加 state 里该 HumanMessage 之后的全部消息；`_fallback_work` 同样按最后一条 HumanMessage 切。

- [ ] **Step 5: 实现 confirm_ticket 与图边**

`Nodes.confirm_ticket`：先 `interrupt({...})`；确认则整步 `execute_tool(..., allow_write=True)`，取消则写工具用 denied outcome + `audit.record_tool_audit`；重建 AIMessage 给 `build_trace_rows`；返回 ToolMessages / `pending_write=None` / `agent_continuation=True`。**整步里若有 `suggest_actions`，按元工具处理（`_merge_actions` + emit actions），不进 engine**——它不在 catalog 里，也不是写工具。`after_agent_key` 先判 `pending_write`；图加节点与两条边。`confirm_ticket` 里用 `from app.tools import audit` 模块引用。

- [ ] **Step 6: 跑测试确认通过 + 回归**

Run: `uv run pytest tests/test_confirm_flow.py tests/test_agent_react.py -q`
Expected: PASS

- [ ] **Step 7: 追记 dev-notes 并提交**

```bash
git add app/agent tests/test_confirm_flow.py dev-notes/ch08.md
git commit -m "feat(ch08): 写工具挂起与 interrupt 确认节点"
```

---

### Task 9: 中断流式 / resume 端点 / 放弃确认审计 / 启动发现

**Files:**
- Modify: `app/agent/streaming.py`、`app/routers/chat.py`、`app/schemas.py`、`app/main.py`、`tests/conftest.py`
- Test: `tests/test_ticket_resume.py`

**Interfaces:**
- Produces:
  - `TurnInput.tool_snapshot: list[dict]`；`_graph_input` 带上。
  - `streaming.stream_resume(graph, conversation_id, session_id, decision, queue) -> AsyncIterator[ServerSentEvent]`；`stream_turn` 与它共用 `_stream_graph`。
  - `updates` 里 `__interrupt__` → SSE `ticket_preview`（payload 去掉 `type`）；`done` 带 `interrupted`；中断流 `finally` 不投写队列。
  - `schemas.ResumeRequest(session_id, user_id, conversation_id=None, decision: Literal["confirm","cancel"])`。
  - `POST /api/chat/resume`：定会话 → `get_for_user` 404 → 写队列屏障 503 → `aget_state` 无中断 400 → `Command(resume={"decision": ...})` 流式转发。
  - `_turn_dep`：`catalog.refresh()`（失败 warning 继续）+ `tool_snapshot=catalog.snapshot()`；`snapshot.interrupts` 非空且本次是普通 chat → 给 `pending_write` 里的写调用补「权限拒绝」审计（reason：未确认即发起新消息）。
  - `app/main.py` lifespan 启动时 `await catalog.refresh()`（best-effort，超时 warning）。
- Consumes: Task 8 的确认流；Task 5 的 catalog。

- [ ] **Step 1: 写失败测试** `tests/test_ticket_resume.py`

用 `tests/conftest.py` 的 `_wired_client(FakeToolModel(...))`。测试文件里加：

```python
import pytest
from tests.conftest import FakeToolModel, sse_events


@pytest.fixture(autouse=True)
def _no_mcp_refresh(monkeypatch):
    from app.tools.catalog import catalog

    async def noop():
        return None

    monkeypatch.setattr(catalog, "refresh", noop)


@pytest.fixture(autouse=True)
def _no_real_audit(monkeypatch):
    """单测不连真库；要断言审计的用例在自己的测试里再 monkeypatch 成 recorder。"""
    from app.tools import audit

    async def noop(**kwargs):
        return None

    monkeypatch.setattr(audit, "record_tool_audit", noop)
```

注册假写工具（同 Task 8 fixture）。核心用例：

```python
@pytest.mark.asyncio
async def test_resume_confirm_emits_preview_and_final_reply(_wired_client, fake_write_tool):
    model = FakeToolModel(
        tool_calls=(("fake_create_ticket", '{"description": "屏幕坏了"}', "c1"),),
        answer=("工单已创建，编号 T20261210001",),
    )
    async with _wired_client(model) as client:
        resp = await client.post("/api/chat", json={
            "session_id": "s1", "user_id": "u1", "message": "帮我建个工单，屏幕坏了",
        })
        events = sse_events(resp.text)
        names = [name for name, _ in events]
        assert "ticket_preview" in names
        assert any(name == "done" and data.get("interrupted") for name, data in events)
        conversation_id = [d for n, d in events if n == "done"][0]["conversation_id"]

        resume = await client.post("/api/chat/resume", json={
            "session_id": "s1", "user_id": "u1",
            "conversation_id": conversation_id, "decision": "confirm",
        })
        text = "".join(d["text"] for n, d in sse_events(resume.text) if n == "token")
        assert "T20261210001" in text
```

再补：cancel 流、无中断 400、decision 非枚举 400、待确认时发新消息的审计（monkeypatch `app.tools.audit.record_tool_audit`）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_ticket_resume.py -q`
Expected: FAIL，404 `/api/chat/resume`

- [ ] **Step 3: 实现 streaming**

`_stream_graph` 用 `interrupted` 标志；`finally` 只在 `text and not interrupted` 时 `queue.enqueue`。`updates` 里 `__interrupt__` 的取值兼容 tuple / Interrupt 对象（`value = item.value`），推 `ticket_preview`；`done` 带 `interrupted`。`stream_turn` 与 `stream_resume` 共用它。

- [ ] **Step 4: 实现路由 / schema / startup**

`TurnInput.tool_snapshot` + `_graph_input`；`_turn_dep` 调 `catalog.refresh()`、取 `catalog.snapshot()`、发现有中断的普通 chat 就补「权限拒绝」审计；`ResumeRequest` + `_resume_dep`（404/503/400）+ `POST /api/chat/resume`；`main.py` 启动 `await catalog.refresh()`（best-effort）。启动刷新放 `agent_runtime` 建好之后、`warmup_rag()` 之前。

同时在 `tests/conftest.py` 加 autouse fixture，把 `app.main` 里的启动刷新（`catalog.refresh` 或其包装函数）换成 no-op——`TestClient` 会真跑 lifespan，不拦就会去连本机 MCP 端口，单测因此变慢且依赖机器状态。

- [ ] **Step 5: 跑测试 + 回归**

Run: `uv run pytest tests/test_ticket_resume.py tests/test_chat_sse.py tests/test_chat_tools.py -q`
Expected: PASS

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/agent/streaming.py app/routers/chat.py app/schemas.py app/main.py tests/test_ticket_resume.py dev-notes/ch08.md
git commit -m "feat(ch08): 工单预览中断流与 resume 端点"
```

---

### Task 10: 前端工单预览卡（Vibe Coding，不套 TDD）

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 按效果实现，不写单测**

要的行为：

1. `handle` 收到 `ticket_preview` → `renderTicketPreview(turn, payload)`；卡片渲染在气泡外（与 `.orders` / `.refund` 同级），`done` 重绘不擦掉。
2. 卡片内容：标题「工单预览」、工单类型、问题描述；两个按钮「确认提交」「取消」。
3. 点击：两个按钮禁用 → `POST /api/chat/resume`（`session_id` / `user_id` / `conversation_id` / `decision`）→ 用 `feed` 解析同一套 SSE → token 进新的回复气泡；卡片标「已提交 / 已取消」；`done` 后照常重绘。
4. 请求失败：显示系统提示，恢复按钮（中断仍在检查点，可重试）。
5. `done.interrupted` 为 true 时不影响输入恢复；`activeConversationId` 照常回填。

- [ ] **Step 2: 起服务人工验证**

```bash
uv run uvicorn app.main:app --reload
# 另两个终端起 MCP Server（或先用幂等假数据走订单出口）
```

Chrome 里走一遍：发「帮我建个工单，屏幕坏了」→ 预览卡 → 确认 → 回复带工单号；再走一遍取消。用无头 Chrome 截图（dev-notes ch01 阶段 12 的做法）留证。

- [ ] **Step 3: 追记 dev-notes 并提交**

```bash
git add static/index.html dev-notes/ch08.md
git commit -m "feat(ch08): 工单预览卡与确认/取消交互"
```

---

### Task 11: Prompt 调整 + 预算重新校准

**Files:**
- Modify: `app/prompts/customer_service.py`、`app/prompts/workflow.py`、`app/tools/ticket.py`、`app/context/budget.py`、`app/config.py`、`tests/test_context_budget.py`、`tests/test_config.py`、`tests/test_context_observability.py`、`eval/run_ch07_eval.py`
- Test: 上述测试 + `eval.run_ch07_eval --case budget`

**Interfaces:**
- `estimate_static_prompt_tokens(max_steps)` 改为遍历 `app.agent.tools.agent_tools_for(None)`（含 suggest_actions；MCP 已刷新时也含）。
- `context_system_reserve_tokens = ceil(M/10)*10 + 10`，M 由下面命令实测。

- [ ] **Step 1: 改 Prompt 与 create_ticket 描述（纯文本任务，不写单测）**

`customer_service.py` 的建单段改为：明确要求建工单才调 `create_ticket`；先核对问题描述，缺了就一次问一个；不要自己编描述；**在工具返回之前不要声称工单已创建**。`AGENT_ADDENDUM` 的 `suggest_actions` 段改为「用户只是抱怨/还没明确要建单时，用 suggest_actions 建议；用户明确要求建单时，先补齐信息再调 create_ticket」。`app/tools/ticket.py` 的 docstring / 参数说明同步：`description` 必须来自用户原话或其概括，不许编造；`ticket_type` 三选一。这三处都会进模型的静态 Prompt / JSON Schema，**必须在测 M 之前改完**。

- [ ] **Step 2: 起两个 MCP Server，测 M**

```bash
# 终端 1/2
uv run python -m mcp_servers.logistics
uv run python -m mcp_servers.after_sales

# 终端 3
uv run python - <<'PY'
import asyncio, math
from app.tools.catalog import catalog
from app.context.budget import estimate_static_prompt_tokens
async def main():
    await catalog.refresh()
    m = estimate_static_prompt_tokens(3)
    print(f"measured={m} reserve={math.ceil(m / 10) * 10 + 10}")
asyncio.run(main())
PY
```

- [ ] **Step 3: 写/改失败断言**

把 `tests/test_context_budget.py::test_demo_config_matches_acceptance` 的 5650/3954/1695 改成新值，`test_demo_components` 的 `system_reserve` 改成新常量；`tests/test_config.py` 的 3094 改掉；`tests/test_context_observability.py` 的示例值同步；`eval/run_ch07_eval.py` 的 budget 断言与打印同步。先跑一遍确认它们红。

- [ ] **Step 4: 更新常量与注释**

`app/config.py`、`app/context/budget.py` 的注释同步为新数字；`estimate_static_prompt_tokens` 改用 `agent_tools_for(None)`。

- [ ] **Step 5: 跑测试 + ch07 budget 用例**

```bash
uv run pytest tests/test_context_budget.py tests/test_config.py tests/test_context_observability.py -q
uv run python -m eval.run_ch07_eval --case budget
```
Expected: PASS；budget 用例打印的新数字与断言一致。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/prompts/customer_service.py app/prompts/workflow.py app/tools/ticket.py app/context/budget.py app/config.py tests/test_context_budget.py tests/test_config.py tests/test_context_observability.py eval/run_ch07_eval.py dev-notes/ch08.md
git commit -m "chore(ch08): 建单 Prompt 与按新工具体重新校准预算"
```

---

### Task 12: ch08 评估（注册 / MCP / 刷新）

**Files:**
- Create: `eval/run_ch08_eval.py`、`eval/_mcp_extra_server.py`
- Test: `eval.run_prompt_probe`、`eval.run_ch08_eval --case register|mcp-logistics|mcp-after-sales|mcp-refresh`

**Interfaces:**
- `eval/run_ch08_eval.py`：`parse_sse` / `check` / `chat(client, session, message)` / `--case` / 独立 checkpoint 文件；Windows UTF-8 reconfigure。

- [ ] **Step 1: 写 eval 骨架 + 前四个 case**

`register`：定义 `query_order_tag(order_id)` 并 `register_tool`，用脚本模型（eval 内自建的小 `ScriptedModel`）驱动 `run_react_loop`，断言工具被调用、结果进回复。

`mcp-logistics` / `mcp-after-sales`：真 HTTP + 真模型；断言 `tool_start` 名字、回答包含 mock 数据（轨迹状态 / 在保结论 / 退货阶段）。前置：两个 Server 在跑。

`mcp-refresh`：起 `eval._mcp_extra_server`（端口 9199）→ 用 `MultiServerMCPClient` 建临时 client（把 logistics 的 URL 指向 9199，或直接用临时 server 顶替 logistics 的 URL）→ `catalog.set_mcp_client_for_tests` → refresh → 断言无额外工具；kill → 以 `EXTRA_TOOL=1` 重启同一端口 → refresh → 断言 `query_delivery_eta` 出现。主进程不重启。`_mcp_extra_server.py` 用 `FastMCP` 暴露 `query_delivery_eta`，读环境变量决定是否额外注册 `query_delivery_eta_v2`。

- [ ] **Step 2: 跑评估**

```bash
uv run python -m eval.run_ch08_eval --case register
uv run python -m eval.run_ch08_eval --case mcp-logistics
uv run python -m eval.run_ch08_eval --case mcp-after-sales
uv run python -m eval.run_ch08_eval --case mcp-refresh
uv run python -m eval.run_prompt_probe
```
Expected: 全部退出码 0；prompt probe 关键词断言通过（需人复核输出）。

- [ ] **Step 3: 追记 dev-notes 并提交**

```bash
git add eval/run_ch08_eval.py eval/_mcp_extra_server.py dev-notes/ch08.md
git commit -m "test(ch08): 注册、MCP 与刷新验收"
```

---

### Task 13: ch08 评估（工单确认 / 取消 / 超时）+ 既有评估适配

**Files:**
- Modify: `eval/run_ch08_eval.py`、`eval/run_tool_eval.py`、`eval/run_ch05_eval.py`、`eval/run_ch06_eval.py`、`eval/run_ch07_eval.py`
- Test: `eval.run_ch08_eval --case ticket-confirm|ticket-cancel|timeout-read|timeout-write` + 受影响的 ch05–ch07 用例

- [ ] **Step 1: 写四个 case**

`ticket-confirm`：
1. 先发「帮我建个工单」（无描述）→ 断言本轮**没有** `ticket_preview`，回复是追问；
2. 再发「屏幕坏了，昨天买的猫粮洒了」→ 断言 `ticket_preview`；
3. POST `/api/chat/resume` `confirm` → 断言回复含 `T\d{11}`、`tickets` 行数 +1、最新审计 `create_ticket` 状态「成功」。

`ticket-cancel`：完整描述 → 预览 → cancel → `tickets` 不变、最新审计「权限拒绝」。

`timeout-read` / `timeout-write`：注册假慢工具（`await asyncio.sleep(0.2)`），`execute` 传 `timeout_seconds=0.05`、读传 `max_retries=1`；查询 `tool_audit_logs` 最新行，断言 `status="超时"`、`retries`、`elapsed_ms > 0`；写工具断言 `retries=0`。

- [ ] **Step 2: 既有评估加 MCP 前置检查**

四个脚本在入口 `await catalog.refresh()`；物流/售后相关用例前检查 `catalog.get("query_logistics")` / `query_warranty`，缺了就打印「请先启动 mcp_servers.logistics / after_sales」并返回非 0。`run_tool_eval` 的 `TOOLS_BY_NAME` 用法改为只查内置，物流事件按名字断言。

- [ ] **Step 3: 跑评估**

```bash
uv run python -m eval.run_ch08_eval --case ticket-confirm
uv run python -m eval.run_ch08_eval --case ticket-cancel
uv run python -m eval.run_ch08_eval --case timeout-read
uv run python -m eval.run_ch08_eval --case timeout-write
uv run python -m eval.run_tool_eval
uv run python -m eval.run_ch05_eval --case logistics   # 若脚本有该 case，按实际名字
uv run python -m eval.run_ch06_eval --case multi-turn
```
Expected: ch08 四个 case 全 0；受影响的旧用例在前置满足时通过。

- [ ] **Step 4: 追记 dev-notes 并提交**

```bash
git add eval dev-notes/ch08.md
git commit -m "test(ch08): 工单确认、取消与超时验收"
```

---

### Task 14: 全量验证、文档与交付

**Files:**
- Modify: `CLAUDE.md`、`README.md`、`dev-notes/ch08.md`

- [ ] **Step 1: 跑全量单测**

```bash
uv run pytest -q
```
Expected: 全绿（原 587 + 本章新增）。

- [ ] **Step 2: 起三个进程跑完整验收**

```bash
uv run python -m mcp_servers.logistics
uv run python -m mcp_servers.after_sales
uv run uvicorn app.main:app --reload
```

按验收 1–6 走一遍（聊天页 + `eval.run_ch08_eval`），记录每条的结果。

- [ ] **Step 3: 更新 CLAUDE.md / README.md**

章节表加 ch08；常用命令加两个 MCP Server 与 `sql/05_schema.sql`；评估命令加 `run_ch08_eval`；硬约束/坑补本章新增（MCP SDK v2 的 `run(transport=...)`、`handle_tool_errors=False`、检查点只存纯 dict、写工具 0 重试、interrupt resume 重执行）。预算数字按 Task 11 的新值更新。

- [ ] **Step 4: dev-notes 收尾一段**

记录验收结果、测试数量、遗留风险（重复建单窗口、断连未审计、刷新丢卡）。

- [ ] **Step 5: 提交**

```bash
git add CLAUDE.md README.md dev-notes/ch08.md
git commit -m "docs(ch08): 更新章节文档与交付说明"
```

- [ ] **Step 6: 整分支 code review**

用 `superpowers:requesting-code-review` 对 `main...ch08-tool-system` 做整分支评审；按 review 结论修复后，再用 `superpowers:finishing-a-development-branch` 合入 main。
