"""ch05 五条真实验收（真上游 + 真库 + 真 HTTP，会花钱）。

运行：

    uv run python -m eval.run_ch05_eval

五条：

1. 政策类 → 日志/SSE 能看到 `retrieve_knowledge`；
2. 订单物流 → Agent 自己调工具；
3. 投诉 → 两个独立 actions、未自动建单；点建单端点后 tickets +1；
4. 闲聊 → 固定话术、无工具事件；
5. 先订单后物流 → 连续两个不同 tool_start，Agent 步数 ≥2。

检查点用独立的 `data/checkpoints-eval.sqlite`，每次跑前删掉：复用旧文件会让
同一 session_id 的历史串到上一轮。
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.config import settings
from app.db import async_session_factory
from app.main import app
from app.models import Ticket
from app.prompts.workflow import CHITCHAT_REPLY
from app.tools.catalog import catalog

_LOGISTICS_STATUS = {
    "PICKED_UP": "已揽收",
    "SORTING": "到达分拣中心",
    "IN_TRANSIT": "运输中",
    "DELIVERING": "派送中",
    "SIGNED": "已签收",
}

FAILURES: list[str] = []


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


async def _ticket_count() -> int:
    async with async_session_factory() as session:
        return await session.scalar(select(func.count()).select_from(Ticket))


async def _ground_truth(tool_name: str, order_id: str = "1001") -> dict:
    spec = catalog.get(tool_name)
    if spec is None:
        return {}
    message = await spec.tool.ainvoke(
        {
            "name": tool_name,
            "args": {"order_id": order_id},
            "id": "ground-truth",
            "type": "tool_call",
        }
    )
    if isinstance(message.content, str):
        return json.loads(message.content)
    data = json.loads(message.content[0]["text"])
    if "traces" in data:
        data["traces"] = [
            {
                "status": _LOGISTICS_STATUS.get(
                    trace.get("status_code"), trace.get("status_code")
                )
            }
            for trace in data["traces"]
        ]
    return data


def _answer_fields(payload: dict) -> list[str]:
    fields = [
        value
        for key, value in payload.items()
        if key in ("status", "tracking_no") and isinstance(value, str)
    ]
    fields.extend(
        trace["status"]
        for trace in payload.get("traces", [])
        if isinstance(trace, dict) and isinstance(trace.get("status"), str)
    )
    return fields


async def _chat(client, session_id: str, message: str):
    resp = await client.post(
        "/api/chat",
        json={"session_id": session_id, "user_id": "ch05-eval", "message": message},
    )
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        FAILURES.append(f"HTTP {resp.status_code}: {message}")
        return None
    events = parse_sse(resp.text)
    seq = [name for name, _ in events]
    answer = "".join(data["text"] for name, data in events if name == "token")
    print(f"  事件序列：{seq}")
    print(f"  客服：{answer or '（空）'}")
    return events, answer, seq


def _stage_nodes(events) -> list[str]:
    return [data.get("node") for name, data in events if name == "stage"]


async def case_1_policy(client) -> None:
    print("\n" + "=" * 60)
    print("① 退货政策是什么：强制检索节点可见")
    print("=" * 60)
    result = await _chat(client, f"ch05-eval-1-{int(time.time())}", "退货政策是什么")
    if result is None:
        return
    events, answer, seq = result
    stages = _stage_nodes(events)

    check("stage 走 retrieve_policy", "retrieve_policy" in stages)
    check("stage 走 confidence_gate", "confidence_gate" in stages)
    check(
        "泛政策不弹订单选择器",
        not any(name == "order_select" for name, _ in events),
    )
    check("回答含退货政策关键内容", "退货" in answer and ("7" in answer or "七" in answer))
    check("正常结束", "done" in seq and "error" not in seq)


async def case_2_logistics(client) -> None:
    print("\n" + "=" * 60)
    print("② 订单 1001 的物流到哪了：Agent 自己调工具")
    print("=" * 60)
    result = await _chat(
        client, f"ch05-eval-2-{int(time.time())}", "订单 1001 的物流到哪了"
    )
    if result is None:
        return
    events, answer, seq = result
    starts = [data for name, data in events if name == "tool_start"]

    check("有 tool_start", bool(starts))
    if not starts:
        return
    names = [start["name"] for start in starts]
    check(
        "调用了订单/物流工具",
        set(names) <= {"query_order", "query_logistics"},
    )
    truth = await _ground_truth(starts[0]["name"], "1001")
    print(f"  工具真实返回：{json.dumps(truth, ensure_ascii=False)[:180]}")
    check(
        "回答基于工具返回的数据",
        any(field in answer for field in _answer_fields(truth)),
    )
    check("正常结束", "done" in seq and "error" not in seq)


async def case_3_complaint(client) -> None:
    print("\n" + "=" * 60)
    print("③ 我要投诉：两个独立按钮、点建单才写 tickets")
    print("=" * 60)
    before = await _ticket_count()
    session_id = f"ch05-eval-3-{int(time.time())}"
    result = await _chat(client, session_id, "我要投诉")
    if result is None:
        return
    events, answer, seq = result
    actions = [data for name, data in events if name == "actions"]
    starts = [data for name, data in events if name == "tool_start"]

    check("投诉轮没有自动调工具", not starts)
    check("产出 actions 事件", bool(actions))
    if actions:
        ids = [item["id"] for item in actions[0]["items"]]
        check("两个独立动作", ids == ["transfer_human", "create_ticket"])
    check("投诉轮未自动建单", await _ticket_count() == before)
    check("正常结束", "done" in seq and "error" not in seq)

    resp = await client.post(
        "/api/actions/ticket",
        json={
            "session_id": session_id,
            "user_id": "ch05-eval",
            "description": "我要投诉：商品破损",
            "ticket_type": "投诉",
        },
    )
    check("建单端点返回 200", resp.status_code == 200)
    check("点建单后 tickets +1", await _ticket_count() == before + 1)


async def case_4_chitchat(client) -> None:
    print("\n" + "=" * 60)
    print("④ 今天天气怎么样：固定话术、零工具")
    print("=" * 60)
    result = await _chat(client, f"ch05-eval-4-{int(time.time())}", "今天天气怎么样")
    if result is None:
        return
    events, answer, seq = result
    starts = [data for name, data in events if name == "tool_start"]

    check("回答逐字等于固定话术", answer == CHITCHAT_REPLY)
    check("没有工具事件", not starts)
    check("正常结束", "done" in seq and "error" not in seq)


async def case_5_multi_step(client) -> None:
    print("\n" + "=" * 60)
    print("⑤ 先确认订单再查物流：ReAct 走不止一步")
    print("=" * 60)
    message = "我订单 1001 的物流到哪了？先帮我确认订单信息，再查物流"
    result = await _chat(
        client, f"ch05-eval-5-{int(time.time())}", message
    )
    if result is None:
        return
    events, answer, seq = result
    starts = [data for name, data in events if name == "tool_start"]
    names = [start["name"] for start in starts]
    final_stage = [
        data
        for name, data in events
        if name == "stage" and data.get("node") == "finalize_log"
    ]
    steps = final_stage[-1].get("steps", 0) if final_stage else 0

    check("至少两个 tool_start", len(starts) >= 2)
    check("两个不同的工具", len(set(names)) >= 2)
    check("Agent 步数 >= 2", steps >= 2)
    print(f"  工具顺序：{names}，agent_steps={steps}")
    check("正常结束", "done" in seq and "error" not in seq)


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings.checkpoint_db_path = "data/checkpoints-eval.sqlite"
    Path(settings.checkpoint_db_path).unlink(missing_ok=True)
    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)

    async with app.router.lifespan_context(app):
        if catalog.get("query_logistics") is None:
            print(
                "缺少 MCP 工具 query_logistics：请先启动 "
                "mcp_servers.logistics 与 mcp_servers.after_sales"
            )
            return 1
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://ch05-eval", timeout=180
        ) as client:
            await case_1_policy(client)
            await case_2_logistics(client)
            await case_3_complaint(client)
            await case_4_chitchat(client)
            await case_5_multi_step(client)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"结论：不通过（{len(FAILURES)} 条）")
        for line in FAILURES:
            print(f"  ✗ {line}")
        return 1
    print("结论：ch05 五条验收全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
