"""ch08 真实验收（真上游 + 真库 + 真 HTTP，部分 case 会花钱）。

运行：

    uv run python -m eval.run_ch08_eval --case register
    uv run python -m eval.run_ch08_eval --case mcp-logistics
    uv run python -m eval.run_ch08_eval --case mcp-after-sales
    uv run python -m eval.run_ch08_eval --case mcp-refresh
    uv run python -m eval.run_ch08_eval --case ticket-confirm
    uv run python -m eval.run_ch08_eval --case ticket-cancel
    uv run python -m eval.run_ch08_eval --case timeout-read
    uv run python -m eval.run_ch08_eval --case timeout-write
    uv run python -m eval.run_ch08_eval                    # 全部

`mcp-after-sales` 含两段：③a 真实售后 MCP Server 发现 + 脚本模型 Agent 循环
（不依赖 LLM/RAG）；③b 真 HTTP + 真模型查在保 / 退货进度（需要 RAG）。

前置：
- 两个业务 MCP Server 在跑（`uv run python -m mcp_servers.logistics` /
  `uv run python -m mcp_servers.after_sales`）；
- MySQL 可达且已跑 `sql/05_schema.sql`；
- 真上游 LLM 已配置（`.env`）；
- HTTP 用例（mcp-logistics / mcp-after-sales / ticket-confirm / ticket-cancel）
  需要 Ollama（bge-m3）与 Milvus（售后/退款问题会走退款子流程的 RAG 检索）；
  `register` / `mcp-refresh` / `timeout-*` 不需要上游。

检查点用独立的 `data/checkpoints-ch08-eval.sqlite`，每次跑前删掉。
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import httpx
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from sqlalchemy import func, select

from app.agent.deps import AgentDeps
from app.agent.react import run_react_loop
from app.config import settings
from app.db import async_session_factory
from app.main import app
from app.models import Ticket, ToolAuditLog
from app.tools import audit as audit_mod
from app.tools.builtins import register_builtins
from app.tools.catalog import catalog
from app.tools.engine import execute
from app.tools.mcp_client import set_mcp_client_for_tests
from app.tools.registry import register_tool, reset_registry_for_tests

FAILURES: list[str] = []
EXTRA_PORT = 9199


def check(label: str, cond: bool) -> None:
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        FAILURES.append(label)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    name = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[len("data: ") :])))
    return events


async def chat(client, session_id: str, message: str):
    resp = await client.post(
        "/api/chat",
        json={
            "session_id": session_id,
            "user_id": "ch08-eval",
            "message": message,
        },
    )
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        FAILURES.append(f"HTTP {resp.status_code}: {message}")
        return None
    events = parse_sse(resp.text)
    answer = "".join(
        data["text"] for name, data in events if name == "token"
    )
    tools = [
        data.get("name") for name, data in events if name == "tool_start"
    ]
    intents = [
        data.get("intent")
        for name, data in events
        if name == "stage" and data.get("node") == "classify_intent"
    ]
    print(f"  意图：{intents[-1] if intents else '?'}")
    print(f"  工具：{tools}")
    print(f"  客服：{answer or '（空）'}")
    return events, answer, tools


async def _ticket_count() -> int:
    async with async_session_factory() as session:
        return await session.scalar(select(func.count()).select_from(Ticket))


async def _latest_audit(
    tool_name: str,
    *,
    tool_call_id: str | None = None,
    conversation_id: int | None = None,
) -> ToolAuditLog | None:
    async with async_session_factory() as session:
        query = select(ToolAuditLog).where(ToolAuditLog.tool_name == tool_name)
        if tool_call_id is not None:
            query = query.where(ToolAuditLog.tool_call_id == tool_call_id)
        if conversation_id is not None:
            query = query.where(
                ToolAuditLog.conversation_id == conversation_id
            )
        query = query.order_by(ToolAuditLog.id.desc()).limit(1)
        return await session.scalar(query)


# ── ① 注册即用（零上游）────────────────────────────────────────────────


class ScriptedModel:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.bindings: list[list] = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append(list(tools))
        return self

    async def astream(self, messages, **kwargs):
        for chunk in self.scripts.pop(0):
            yield chunk


def _call_chunks(name: str, args_json: str, call_id: str):
    pieces = [args_json[i : i + 4] for i in range(0, len(args_json), 4)]
    chunks = [
        AIMessageChunk(
            content="",
            tool_call_chunks=[
                {
                    "name": name,
                    "args": pieces[0],
                    "id": call_id,
                    "index": 0,
                    "type": "tool_call_chunk",
                }
            ],
        )
    ]
    for piece in pieces[1:]:
        chunks.append(
            AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {
                        "name": None,
                        "args": piece,
                        "id": None,
                        "index": 0,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
    return chunks


def _text_chunks(text: str):
    return [AIMessageChunk(content=text)]


def _deps_for(model) -> AgentDeps:
    async def unused(*args, **kwargs):
        raise AssertionError("register case 不应调用图依赖")

    return AgentDeps(
        model=model,
        understand_query=unused,
        classify_intent=unused,
        expand_queries=unused,
        retrieve=unused,
        retrieve_multi=unused,
        assess=unused,
        record_low_confidence=unused,
    )


async def case_register() -> None:
    print("\n" + "=" * 60)
    print("① 注册：新写一个工具，只做注册动作，Agent 就能用上")
    print("=" * 60)

    @tool
    def query_order_tag(order_id: str) -> str:
        """查询订单的用户标签（如「加急」「会员」）。"""
        return f"订单 {order_id} 的标签：加急"

    reset_registry_for_tests()
    register_builtins()
    register_tool(query_order_tag)
    catalog.reset_for_tests()

    original_audit = audit_mod.record_tool_audit

    async def noop_audit(**kwargs):
        return None

    audit_mod.record_tool_audit = noop_audit
    try:
        check("新工具已登记进 catalog", catalog.get("query_order_tag") is not None)
        model = ScriptedModel(
            [
                _call_chunks(
                    "query_order_tag", '{"order_id": "1001"}', "c1"
                ),
                _text_chunks("订单 1001 的标签是加急。"),
            ]
        )
        events: list[dict] = []
        state = {
            "messages": [HumanMessage("查一下订单 1001 的标签")],
            "user_message": "查一下订单 1001 的标签",
            "turn_id": "ch08-register",
            "conversation_id": 0,
            "tool_snapshot": catalog.snapshot(),
        }
        result = await run_react_loop(
            _deps_for(model), state, events.append
        )
        starts = [
            event.get("name")
            for event in events
            if event.get("type") == "tool_start"
        ]
        check("Agent 调用了新工具", starts == ["query_order_tag"])
        check("回复包含工具结果", "加急" in result["reply"])
        tool_messages = [
            m for m in result["messages"] if isinstance(m, ToolMessage)
        ]
        check(
            "工具结果已回灌",
            any("加急" in m.content for m in tool_messages),
        )
    finally:
        audit_mod.record_tool_audit = original_audit
        reset_registry_for_tests()
        register_builtins()
        catalog.reset_for_tests()


# ── ② 两个 MCP Server（真 HTTP + 真模型）────────────────────────────────


async def case_mcp_logistics(client) -> None:
    print("\n" + "=" * 60)
    print("② 物流 MCP：问物流轨迹，Agent 通过 MCP 查到数据")
    print("=" * 60)

    result = await chat(client, "ch08-logistics", "订单 1001 的物流到哪了")
    if result is None:
        return
    _, answer, tools = result
    check("调用了 MCP query_logistics", "query_logistics" in tools)
    check(
        "回答包含轨迹状态",
        any(
            word in answer
            for word in ("已揽收", "到达分拣中心", "运输中", "派送中", "已签收")
        ),
    )
    check("回答未说查不到", "查不到" not in answer)


async def case_mcp_after_sales_tools() -> None:
    print("\n" + "=" * 60)
    print("③a 售后 MCP：真实 Server 发现 + Agent 循环调用在保/退货进度（脚本模型）")
    print("=" * 60)

    # 不依赖 LLM/RAG 的确定性检查：真实 MCP Server 发现 + Agent 循环 + formatter。
    await catalog.refresh()
    warranty_spec = catalog.get("query_warranty")
    return_spec = catalog.get("query_return_progress")
    check(
        "catalog 发现 query_warranty（mcp:after_sales）",
        warranty_spec is not None
        and warranty_spec.source == "mcp:after_sales",
    )
    check(
        "catalog 发现 query_return_progress（mcp:after_sales）",
        return_spec is not None
        and return_spec.source == "mcp:after_sales",
    )
    if warranty_spec is None or return_spec is None:
        print("  请先启动 mcp_servers.after_sales")
        return

    original_audit = audit_mod.record_tool_audit

    async def noop_audit(**kwargs):
        return None

    audit_mod.record_tool_audit = noop_audit
    try:
        model = ScriptedModel(
            [
                _call_chunks(
                    "query_warranty", '{"order_id": "1001"}', "c1"
                ),
                _call_chunks(
                    "query_return_progress", '{"order_id": "1001"}', "c2"
                ),
                _text_chunks("在保状态和退货进度都查到了。"),
            ]
        )
        events: list[dict] = []
        state = {
            "messages": [HumanMessage("查订单 1001 的在保和退货进度")],
            "user_message": "查订单 1001 的在保和退货进度",
            "turn_id": "ch08-after-sales",
            "conversation_id": 0,
            "tool_snapshot": catalog.snapshot(),
        }
        result = await run_react_loop(
            _deps_for(model), state, events.append
        )
        starts = [
            event.get("name")
            for event in events
            if event.get("type") == "tool_start"
        ]
        check(
            "Agent 调用了两个售后 MCP 工具",
            starts == ["query_warranty", "query_return_progress"],
        )
        tool_texts = [
            m.content
            for m in result["messages"]
            if isinstance(m, ToolMessage)
        ]
        check(
            "保修结果含中文结论",
            any(
                "在保状态" in text and ("在保" in text or "过保" in text)
                for text in tool_texts
            ),
        )
        check(
            "退货结果含中文阶段",
            any(
                "退货单" in text
                and any(
                    word in text
                    for word in ("已申请", "审核中", "已收货", "退款中", "已完成")
                )
                for text in tool_texts
            ),
        )
    finally:
        audit_mod.record_tool_audit = original_audit
        catalog.reset_for_tests()


async def case_mcp_after_sales_http(client) -> None:
    print("\n" + "=" * 60)
    print("③b 售后 MCP：真 HTTP + 真模型查在保 / 退货进度（需要 RAG）")
    print("=" * 60)

    warranty = await chat(
        client, "ch08-warranty", "订单 1001 的保修状态帮我查一下"
    )
    if warranty is not None:
        _, answer, tools = warranty
        check("调用了 MCP query_warranty", "query_warranty" in tools)
        check("回答含在保结论", "在保" in answer or "过保" in answer)

    progress = await chat(
        client, "ch08-return", "订单 1001 的退货进度到哪了"
    )
    if progress is not None:
        _, answer, tools = progress
        check(
            "调用了 MCP query_return_progress",
            "query_return_progress" in tools,
        )
        check(
            "回答含退货阶段",
            any(
                word in answer
                for word in ("已申请", "审核中", "已收货", "退款中", "已完成")
            ),
        )


# ── ⑤ 工单确认流（真 HTTP + 真模型 + 真审计）─────────────────────────────


async def _done_conversation_id(events) -> int | None:
    for name, data in events:
        if name == "done" and data.get("conversation_id") is not None:
            return data["conversation_id"]
    return None


async def case_ticket_confirm(client) -> None:
    print("\n" + "=" * 60)
    print("⑤ 建工单确认：缺描述先追问 → 预览卡 → 确认提交 → 落库带单号")
    print("=" * 60)

    session = f"ch08-ticket-confirm-{int(time.time())}"
    first = await chat(client, session, "帮我建个工单")
    if first is None:
        return
    events1, answer1, _ = first
    previews1 = [data for name, data in events1 if name == "ticket_preview"]
    check("缺描述时不出工单预览", not previews1)
    check(
        "Agent 先追问问题描述",
        bool(answer1)
        and any(
            word in answer1
            for word in ("？", "?", "什么", "问题", "描述", "具体")
        ),
    )

    before = await _ticket_count()
    second = await chat(
        client, session, "屏幕坏了，昨天刚买的"
    )
    if second is None:
        return
    events2, _, _ = second
    previews = [data for name, data in events2 if name == "ticket_preview"]
    check("信息补齐后出工单预览", bool(previews))
    if not previews:
        return
    payload = previews[0]
    print(f"  预览：{payload}")
    check(
        "预览含工单类型与问题描述",
        bool(payload.get("ticket_type"))
        and "屏幕坏了" in str(payload.get("description", "")),
    )
    conversation_id = await _done_conversation_id(events2)
    check("拿到 conversation_id", conversation_id is not None)
    if conversation_id is None:
        return

    resume = await client.post(
        "/api/chat/resume",
        json={
            "session_id": session,
            "user_id": "ch08-eval",
            "conversation_id": conversation_id,
            "decision": "confirm",
        },
    )
    check("resume 确认返回 200", resume.status_code == 200)
    if resume.status_code != 200:
        print(f"  resume 被拒绝：{resume.text[:300]}")
        return
    text = "".join(
        data["text"]
        for name, data in parse_sse(resume.text)
        if name == "token"
    )
    print(f"  确认后回复：{text}")
    check("回复带工单号", bool(re.search(r"T\d{11}", text)))
    check("tickets 表 +1", await _ticket_count() == before + 1)
    row = await _latest_audit(
        "create_ticket", conversation_id=conversation_id
    )
    check(
        "审计 create_ticket 状态=成功",
        row is not None and row.status == "成功",
    )


async def case_ticket_cancel(client) -> None:
    print("\n" + "=" * 60)
    print("⑥ 建工单取消：预览 → 取消 → 不建单 + 审计权限拒绝")
    print("=" * 60)

    session = f"ch08-ticket-cancel-{int(time.time())}"
    before = await _ticket_count()
    result = await chat(
        client,
        session,
        "帮我建个工单，屏幕坏了，昨天刚买的",
    )
    if result is None:
        return
    events, _, tools = result
    previews = [data for name, data in events if name == "ticket_preview"]
    check("出工单预览", bool(previews))
    if not previews:
        return
    conversation_id = await _done_conversation_id(events)
    if conversation_id is None:
        check("拿到 conversation_id", False)
        return
    resume = await client.post(
        "/api/chat/resume",
        json={
            "session_id": session,
            "user_id": "ch08-eval",
            "conversation_id": conversation_id,
            "decision": "cancel",
        },
    )
    check("resume 取消返回 200", resume.status_code == 200)
    if resume.status_code != 200:
        print(f"  resume 被拒绝：{resume.text[:300]}")
        return
    text = "".join(
        data["text"]
        for name, data in parse_sse(resume.text)
        if name == "token"
    )
    print(f"  取消后回复：{text}")
    check("tickets 表不变", await _ticket_count() == before)
    row = await _latest_audit(
        "create_ticket", conversation_id=conversation_id
    )
    check(
        "审计 create_ticket 状态=权限拒绝",
        row is not None and row.status == "权限拒绝",
    )


# ── ⑦ 超时与重试（零上游，假慢工具 + 真审计）──────────────────────────


@tool
async def slow_read_tool(order_id: str) -> str:
    """评估用慢只读工具。"""
    await asyncio.sleep(0.3)
    return "done"


@tool
async def slow_write_tool(order_id: str) -> str:
    """评估用慢写工具。"""
    await asyncio.sleep(0.3)
    return "done"


async def case_timeout_read() -> None:
    print("\n" + "=" * 60)
    print("⑦ 只读工具超时：重试 1 次、审计超时/重试/耗时齐全")
    print("=" * 60)

    reset_registry_for_tests()
    register_builtins()
    register_tool(slow_read_tool, permission="read")
    catalog.reset_for_tests()
    try:
        spec = catalog.get("slow_read_tool")
        call_id = f"ch08-timeout-read-{uuid.uuid4().hex[:8]}"
        outcome = await execute(
            {
                "name": "slow_read_tool",
                "args": {"order_id": "1001"},
                "id": call_id,
                "type": "tool_call",
            },
            conversation_id=0,
            timeout_seconds=0.05,
            max_retries=1,
            spec=spec,
        )
        check("只读工具超时失败", not outcome.ok and outcome.timed_out)
        check("读工具重试 1 次", outcome.retries == 1)
        check("耗时 > 0", outcome.elapsed_ms > 0)
        row = await _latest_audit("slow_read_tool", tool_call_id=call_id)
        check("审计行存在", row is not None)
        if row is not None:
            print(
                f"  审计：status={row.status} retries={row.retries} "
                f"elapsed_ms={row.elapsed_ms}"
            )
            check("审计状态=超时", row.status == "超时")
            check("审计 retries=1", row.retries == 1)
            check("审计 elapsed_ms > 0", row.elapsed_ms > 0)
    finally:
        reset_registry_for_tests()
        register_builtins()
        catalog.reset_for_tests()


async def case_timeout_write() -> None:
    print("\n" + "=" * 60)
    print("⑧ 写工具超时：不自动重试（审计 retries=0）")
    print("=" * 60)

    reset_registry_for_tests()
    register_builtins()
    register_tool(slow_write_tool, permission="write")
    catalog.reset_for_tests()
    try:
        spec = catalog.get("slow_write_tool")
        call_id = f"ch08-timeout-write-{uuid.uuid4().hex[:8]}"
        outcome = await execute(
            {
                "name": "slow_write_tool",
                "args": {"order_id": "1001"},
                "id": call_id,
                "type": "tool_call",
            },
            conversation_id=0,
            allow_write=True,
            timeout_seconds=0.05,
            spec=spec,
        )
        check("写工具超时失败", not outcome.ok and outcome.timed_out)
        check("写工具不自动重试", outcome.retries == 0)
        row = await _latest_audit("slow_write_tool", tool_call_id=call_id)
        check("审计行存在", row is not None)
        if row is not None:
            print(
                f"  审计：status={row.status} retries={row.retries} "
                f"elapsed_ms={row.elapsed_ms}"
            )
            check("审计状态=超时", row.status == "超时")
            check("审计 retries=0", row.retries == 0)
    finally:
        reset_registry_for_tests()
        register_builtins()
        catalog.reset_for_tests()


# ── ④ Server 重启加工具，客服不重启 ────────────────────────────────────


async def _start_extra_server(port: int, *, extra: bool):
    env = os.environ.copy()
    if extra:
        env["EXTRA_TOOL"] = "1"
    else:
        env.pop("EXTRA_TOOL", None)
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "eval._mcp_extra_server",
        "--port",
        str(port),
        env=env,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )


async def _wait_for_tool(name: str, timeout: float = 20.0) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        catalog._last_refresh = 0.0  # 绕过 0.5s 合流，立刻再发现
        await catalog.refresh()
        if catalog.get(name) is not None:
            return True
        await asyncio.sleep(0.6)
    return False


async def case_mcp_refresh() -> None:
    print("\n" + "=" * 60)
    print("④ Server 侧新加工具、只重启该 Server，客服不重启也发现")
    print("=" * 60)

    url = f"http://127.0.0.1:{EXTRA_PORT}/mcp"
    client = MultiServerMCPClient(
        {
            "logistics": {"transport": "streamable_http", "url": url},
            "after_sales": {"transport": "streamable_http", "url": url},
        },
        handle_tool_errors=False,
        tool_name_prefix=False,
    )
    set_mcp_client_for_tests(client)
    catalog.reset_for_tests()
    proc = None
    try:
        proc = await _start_extra_server(EXTRA_PORT, extra=False)
        first_ok = await _wait_for_tool("query_delivery_eta")
        check("第一次刷新发现 query_delivery_eta", first_ok)
        check("此时没有 v2 工具", catalog.get("query_delivery_eta_v2") is None)
        pid1 = proc.pid
        proc.terminate()
        await proc.wait()
        proc = None
        await asyncio.sleep(0.5)

        proc = await _start_extra_server(EXTRA_PORT, extra=True)
        second_ok = await _wait_for_tool("query_delivery_eta_v2")
        check(
            "重启 Server 后刷新发现新工具 query_delivery_eta_v2",
            second_ok,
        )
        check("Server 确实换了进程（客服进程没重启）", proc.pid != pid1)
        check("内置工具仍在清单里", catalog.get("query_order") is not None)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                await proc.wait()
            except Exception:
                pass
        set_mcp_client_for_tests(None)
        catalog.reset_for_tests()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=[
            "register",
            "mcp-logistics",
            "mcp-after-sales",
            "mcp-refresh",
            "ticket-confirm",
            "ticket-cancel",
            "timeout-read",
            "timeout-write",
            "full",
        ],
        default="full",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    settings.checkpoint_db_path = "data/checkpoints-ch08-eval.sqlite"
    Path(settings.checkpoint_db_path).unlink(missing_ok=True)
    Path(settings.checkpoint_db_path).parent.mkdir(
        parents=True, exist_ok=True
    )

    if args.case in ("register", "full"):
        await case_register()
    if args.case in ("mcp-refresh", "full"):
        await case_mcp_refresh()
    if args.case in ("mcp-after-sales", "full"):
        await case_mcp_after_sales_tools()
    if args.case in ("timeout-read", "full"):
        await case_timeout_read()
    if args.case in ("timeout-write", "full"):
        await case_timeout_write()

    http_cases = {
        "mcp-logistics",
        "mcp-after-sales",
        "ticket-confirm",
        "ticket-cancel",
        "full",
    }
    if args.case in http_cases:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch08-eval",
                timeout=180,
            ) as client:
                required = ["query_logistics"]
                if args.case in ("mcp-after-sales", "full"):
                    required += ["query_warranty", "query_return_progress"]
                missing = [
                    name for name in required if catalog.get(name) is None
                ]
                if missing:
                    print(
                        "  缺少 MCP 工具：请先启动 mcp_servers.logistics 与 "
                        "mcp_servers.after_sales"
                    )
                    FAILURES.append(f"MCP servers not running: {missing}")
                else:
                    if args.case in ("mcp-logistics", "full"):
                        await case_mcp_logistics(client)
                    if args.case in ("mcp-after-sales", "full"):
                        await case_mcp_after_sales_http(client)
                    if args.case in ("ticket-confirm", "full"):
                        await case_ticket_confirm(client)
                    if args.case in ("ticket-cancel", "full"):
                        await case_ticket_cancel(client)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"结论：不通过（{len(FAILURES)} 条）")
        for line in FAILURES:
            print(f"  ✗ {line}")
        return 1
    print(f"结论：ch08 验收通过（case={args.case}）")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
