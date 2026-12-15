"""ch06 真实验收（真上游 + 真库 + 真 HTTP，会花钱）。

运行：

    uv run python -m eval.run_ch06_eval                 # 全部
    uv run python -m eval.run_ch06_eval --case intent   # 只跑标注集
    uv run python -m eval.run_ch06_eval --case multi-turn
    uv run python -m eval.run_ch06_eval --case refund-coref
    uv run python -m eval.run_ch06_eval --case picker
    uv run python -m eval.run_ch06_eval --case refund-form

覆盖：
1. 意图标注集：解析率、准确率、其他类、unseen 子集；
2. 多轮 物流 → 退款 → 物流：每轮意图与 resolved；
3. 「这个能退吗」：指代补全 + 退款子流程；
4. 无订单退款：order_select + 续跑；
5. 退款表单：refund_form + 提交端点写 tickets。

检查点用独立的 `data/checkpoints-ch06-eval.sqlite`，每次跑前删掉。
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from sqlalchemy import func, select

from app.agent.deps import default_deps
from app.config import settings
from app.db import async_session_factory
from app.llm import get_chat_model
from app.main import app
from app.models import Ticket
from app.prompts.intent import Intent
from app.tools.catalog import catalog

FAILURES: list[str] = []
SAMPLES = Path(__file__).resolve().parent / "ch06_intent_samples.jsonl"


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


def _stage_data(events, node: str) -> list[dict]:
    return [
        data
        for name, data in events
        if name == "stage" and data.get("node") == node
    ]


def _stage_nodes(events) -> list[str]:
    return [data.get("node") for name, data in events if name == "stage"]


async def _ticket_count() -> int:
    async with async_session_factory() as session:
        return await session.scalar(select(func.count()).select_from(Ticket))


async def _chat(
    client,
    session_id: str,
    message: str,
    selected_order_id: str | None = None,
):
    body = {
        "session_id": session_id,
        "user_id": "ch06-eval",
        "message": message,
    }
    if selected_order_id is not None:
        body["selected_order_id"] = selected_order_id
    resp = await client.post("/api/chat", json=body)
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        FAILURES.append(f"HTTP {resp.status_code}: {message}")
        return None
    events = parse_sse(resp.text)
    seq = [name for name, _ in events]
    answer = "".join(data["text"] for name, data in events if name == "token")
    details = [
        {
            key: data.get(key)
            for key in (
                "node",
                "intent",
                "resolved",
                "order_id",
                "waiting",
                "gate",
                "reason",
                "candidates",
                "queries",
                "resume",
            )
            if key in data
        }
        for name, data in events
        if name == "stage"
    ]
    print(f"  事件序列：{seq}")
    print(f"  stage详情：{details}")
    print(f"  客服：{answer or '（空）'}")
    return events, answer, seq


def _load_samples() -> list[dict]:
    return [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def case_intent() -> None:
    print("\n" + "=" * 60)
    print("① 意图标注集：解析率 / 准确率 / 其他类 / unseen")
    print("=" * 60)
    rows = _load_samples()
    classifier = default_deps(get_chat_model()).classify_intent

    parse_failures: list[tuple[str, str]] = []
    wrong: list[tuple[str, str, str]] = []
    confusion: Counter = Counter()

    for row in rows:
        try:
            result = await classifier(row["text"])
            predicted = result.intent.value
        except Exception as exc:  # noqa: BLE001 - 解析失败要计数
            parse_failures.append((row["text"], repr(exc)))
            continue
        confusion[(row["intent"], predicted)] += 1
        if predicted != row["intent"]:
            wrong.append((row["text"], row["intent"], predicted))

    total = len(rows)
    correct = total - len(wrong) - len(parse_failures)
    accuracy = correct / total if total else 0.0
    print(f"  样本 {total}，解析失败 {len(parse_failures)}，错判 {len(wrong)}")
    print(f"  混淆（标注→预测）：{dict(confusion)}")
    for text, expected, predicted in wrong:
        print(f"  ✗ {text!r}: 期望 {expected}，预测 {predicted}")
    for text, error in parse_failures:
        print(f"  ✗ 解析失败 {text!r}: {error}")

    check("样本 ≥ 40", total >= 40)
    check("JSON 解析率 100%", not parse_failures)
    check(f"意图准确率 {accuracy:.1%} ≥ 90%", accuracy >= 0.9)

    other_rows = [row for row in rows if row["intent"] == Intent.OTHER.value]
    bad_other = {
        row["text"]
        for row in other_rows
        if any(item[0] == row["text"] for item in wrong)
        or any(item[0] == row["text"] for item in parse_failures)
    }
    check("其他类全部判对", not bad_other)

    unseen = [row for row in rows if "few-shot" not in row["note"]]
    unseen_wrong = {
        item[0] for item in wrong
    } | {item[0] for item in parse_failures}
    unseen_correct = sum(
        1 for row in unseen if row["text"] not in unseen_wrong
    )
    unseen_acc = unseen_correct / len(unseen) if unseen else 0.0
    print(
        f"  unseen（去掉 few-shot 原句）{len(unseen)} 条，"
        f"准确率 {unseen_acc:.1%}"
    )


async def case_multi_turn(client) -> None:
    print("\n" + "=" * 60)
    print("② 多轮：物流 → 退款 → 物流")
    print("=" * 60)
    session_id = f"ch06-eval-multi-{int(time.time())}"

    first = await _chat(client, session_id, "订单 1001 的物流到哪了")
    if first is None:
        return
    events, _, _ = first
    intents = _stage_data(events, "classify_intent")
    resolved = [
        data.get("resolved") or ""
        for data in _stage_data(events, "resolve_coreference")
    ]
    check("第一轮意图=物流", bool(intents) and intents[-1].get("intent") == "物流")
    check("第一轮 resolved 含 1001", any("1001" in text for text in resolved))

    second = await _chat(client, session_id, "我要退款")
    if second is None:
        return
    events2, answer2, _ = second
    intents2 = _stage_data(events2, "classify_intent")
    resolved2 = [
        data.get("resolved") or ""
        for data in _stage_data(events2, "resolve_coreference")
    ]
    stages2 = _stage_nodes(events2)
    check(
        "第二轮意图=退款退货",
        bool(intents2) and intents2[-1].get("intent") == "退款退货",
    )
    check("第二轮 resolved 含 1001", any("1001" in text for text in resolved2))
    check(
        "退款子流程节点齐全",
        all(
            node in stages2
            for node in (
                "acquire_order",
                "retrieve_policy",
                "confidence_gate",
                "agent",
            )
        ),
    )
    check(
        "历史有订单时不弹选择器",
        not any(name == "order_select" for name, _ in events2),
    )

    third = await _chat(client, session_id, "那物流呢")
    if third is None:
        return
    events3, _, _ = third
    intents3 = _stage_data(events3, "classify_intent")
    resolved3 = [
        data.get("resolved") or ""
        for data in _stage_data(events3, "resolve_coreference")
    ]
    check("第三轮意图=物流", bool(intents3) and intents3[-1].get("intent") == "物流")
    check("第三轮 resolved 含 1001", any("1001" in text for text in resolved3))
    check("第三轮正常结束", any(name == "done" for name, _ in events3))


async def case_refund_coref(client) -> None:
    print("\n" + "=" * 60)
    print("③ 这个能退吗：指代补全 + 退款子流程")
    print("=" * 60)
    session_id = f"ch06-eval-coref-{int(time.time())}"

    first = await _chat(client, session_id, "订单 1001 是什么状态")
    if first is None:
        return

    second = await _chat(client, session_id, "这个能退吗")
    if second is None:
        return
    events, answer, seq = second
    intents = _stage_data(events, "classify_intent")
    resolved = [
        data.get("resolved") or ""
        for data in _stage_data(events, "resolve_coreference")
    ]
    stages = _stage_nodes(events)

    check("resolved 含 1001", any("1001" in text for text in resolved))
    check("意图=退款退货", bool(intents) and intents[-1].get("intent") == "退款退货")
    check(
        "退款子流程节点齐全",
        all(
            node in stages
            for node in (
                "acquire_order",
                "retrieve_policy",
                "confidence_gate",
                "agent",
            )
        ),
    )
    check("回答提到退/退货", "退" in answer)
    check("正常结束", "done" in seq and "error" not in seq)


async def case_picker(client) -> None:
    print("\n" + "=" * 60)
    print("④ 无订单退款：选择器 + 续跑")
    print("=" * 60)
    session_id = f"ch06-eval-picker-{int(time.time())}"

    first = await _chat(client, session_id, "我要退款")
    if first is None:
        return
    events, _, _ = first
    selects = [data for name, data in events if name == "order_select"]
    check("出现订单选择器", bool(selects))
    if not selects:
        return
    items = selects[0].get("items") or []
    check("选择器 3 项", len(items) == 3)
    check("本轮未进 Agent", "agent" not in _stage_nodes(events))
    if not items:
        return

    order_id = items[0]["order_id"]
    second = await _chat(
        client,
        session_id,
        f"我选择订单 {order_id}，继续申请退款",
        selected_order_id=order_id,
    )
    if second is None:
        return
    events2, _, _ = second
    stages2 = _stage_nodes(events2)
    resolved2 = _stage_data(events2, "resolve_coreference")
    check(
        "续跑标记 resume=True",
        bool(resolved2) and resolved2[-1].get("resume") is True,
    )
    check("续跑跳过意图分类", "classify_intent" not in stages2)
    check(
        "续跑后子流程走完",
        all(
            node in stages2
            for node in (
                "acquire_order",
                "retrieve_policy",
                "confidence_gate",
                "agent",
            )
        ),
    )


async def case_refund_form(client) -> None:
    print("\n" + "=" * 60)
    print("⑤ 退款表单：refund_form + 提交端点")
    print("=" * 60)
    session_id = f"ch06-eval-form-{int(time.time())}"

    result = await _chat(client, session_id, "订单 1001 能退吗")
    if result is None:
        return
    events, _, _ = result
    forms = [data for name, data in events if name == "refund_form"]
    check("出现退款表单", bool(forms))
    if not forms:
        return
    reasons = forms[0].get("reasons") or []
    check("退款原因类目非空", bool(reasons))
    if not reasons:
        return

    # 相对「提交前」计数：Agent 这一轮若自行建了工单，不该把差额算到提交上。
    before_submit = await _ticket_count()
    resp = await client.post(
        "/api/actions/refund",
        json={
            "session_id": session_id,
            "user_id": "ch06-eval",
            "order_id": forms[0]["order_id"],
            "reason": reasons[0],
        },
    )
    check("退款端点返回 200", resp.status_code == 200)
    check("提交后 tickets +1", await _ticket_count() == before_submit + 1)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=[
            "intent",
            "multi-turn",
            "refund-coref",
            "picker",
            "refund-form",
            "full",
        ],
        default="full",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    settings.checkpoint_db_path = "data/checkpoints-ch06-eval.sqlite"
    Path(settings.checkpoint_db_path).unlink(missing_ok=True)
    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)

    if args.case in ("intent", "full"):
        await case_intent()

    if args.case != "intent":
        async with app.router.lifespan_context(app):
            if (
                args.case in ("multi-turn", "full")
                and catalog.get("query_logistics") is None
            ):
                print(
                    "缺少 MCP 工具 query_logistics：请先启动 "
                    "mcp_servers.logistics 与 mcp_servers.after_sales"
                )
                return 1
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://ch06-eval",
                timeout=180,
            ) as client:
                if args.case in ("multi-turn", "full"):
                    await case_multi_turn(client)
                if args.case in ("refund-coref", "full"):
                    await case_refund_coref(client)
                if args.case in ("picker", "full"):
                    await case_picker(client)
                if args.case in ("refund-form", "full"):
                    await case_refund_form(client)

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"结论：不通过（{len(FAILURES)} 条）")
        for line in FAILURES:
            print(f"  ✗ {line}")
        return 1
    print(f"结论：ch06 验收全部通过（case={args.case}）")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
