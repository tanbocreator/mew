"""ch09 真实评估/验收（真上游 + 真库 + 真 HTTP/真 Langfuse，部分 case 花钱）。

运行：

    uv run python -m eval.run_ch09_eval --case flywheel
    uv run python -m eval.run_ch09_eval --case trace
    uv run python -m eval.run_ch09_eval --case cost-by-intent

前置：
- `trace` / `cost-by-intent` 需要客服服务在 http://localhost:8000 运行
  （`uv run uvicorn app.main:app --port 8000`），`.env` 配好 `LANGFUSE_*`，
  Langfuse 自部署与 MySQL/Ollama/Milvus（按问题需要的部分）就绪；
- `flywheel` 只需真上游 LLM。
"""

import argparse
import asyncio
import json
import random
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select

from app.config import settings
from app.db import async_session_factory, engine
from app.models import LowConfidenceQuestion
from app.prompts.customer_service import REFUSAL_REPLY
from app.llm import get_chat_model
from app.prompts.flywheel import (
    NORMALIZE_SYSTEM_PROMPT,
    GapNormalization,
    render_normalize_input,
)
from app.flywheel import find_duplicate

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://localhost:8000"
SAMPLES_PATH = ROOT / "eval" / "ch09_flywheel_samples.jsonl"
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


async def _chat(
    client: httpx.AsyncClient, session_id: str, message: str
) -> tuple[str, list[tuple[str, dict]], dict | None]:
    resp = await client.post(
        "/api/chat",
        json={"session_id": session_id, "user_id": "ch09-eval", "message": message},
    )
    if resp.status_code != 200:
        print(f"  请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        return "", [], None
    events = parse_sse(resp.text)
    reply = "".join(data.get("text", "") for name, data in events if name == "token")
    done = next((data for name, data in events if name == "done"), None)
    return reply, events, done


def _langfuse_ready() -> bool:
    return bool(
        settings.langfuse_base_url
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    )


async def _precheck(client: httpx.AsyncClient) -> bool:
    if not _langfuse_ready():
        check("LANGFUSE_* 已配置", False)
        return False
    try:
        resp = await client.get("/health")
    except Exception as exc:  # noqa: BLE001
        print(f"  无法连接 {BASE_URL}/health：{exc}")
        return False
    check("服务 /health 200", resp.status_code == 200)
    return resp.status_code == 200


async def _fetch_observations(session_id: int) -> list[dict]:
    url = (
        settings.langfuse_base_url.rstrip("/")
        + "/api/public/v2/observations"
    )
    params = {
        "fields": "core,basic,usage,metadata,trace_context",
        "limit": 100,
        "sessionId": str(session_id),
    }
    async with httpx.AsyncClient(
        auth=(settings.langfuse_public_key, settings.langfuse_secret_key),
        timeout=15.0,
    ) as lf:
        resp = await lf.get(url, params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"Langfuse observations {resp.status_code}: {resp.text[:200]}")
        return resp.json().get("data") or []


async def _wait_trace(session_id: int, timeout: float = 30.0) -> list[dict]:
    deadline = asyncio.get_event_loop().time() + timeout
    while True:
        observations = await _fetch_observations(session_id)
        if any(o.get("name") == "chat_turn" for o in observations):
            return observations
        if asyncio.get_event_loop().time() >= deadline:
            return observations
        await asyncio.sleep(1.0)


async def _pool_row(pool_id: int):
    async with async_session_factory() as session:
        return await session.get(LowConfidenceQuestion, pool_id)


async def _review_items(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get("/api/review/queue")
    if resp.status_code != 200:
        raise RuntimeError(f"review queue {resp.status_code}: {resp.text[:200]}")
    return resp.json().get("items") or []


async def case_flywheel() -> bool:
    model = get_chat_model()
    structured = model.with_structured_output(
        GapNormalization, method="function_calling"
    )
    items = [
        json.loads(line)
        for line in SAMPLES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checked = 0
    for item in items:
        if item["kind"] == "normalize":
            row = SimpleNamespace(
                raw_question=item["raw_question"],
                source="self_check",
                reason=None,
                retrieved_chunks=None,
            )
            result = await asyncio.wait_for(
                structured.ainvoke(
                    [
                        SystemMessage(content=NORMALIZE_SYSTEM_PROMPT),
                        HumanMessage(content=render_normalize_input(row)),
                    ]
                ),
                timeout=settings.flywheel_llm_timeout_seconds,
            )
            normalized = (result.normalized_question or "").strip()
            answer = (result.suggested_answer or "").strip()
            missing = [kw for kw in item["must_contain"] if kw not in normalized]
            check(
                f"{item['id']} 标准化含关键词 {item['must_contain']} → {normalized!r}",
                not missing and bool(answer),
            )
            checked += 1
        elif item["kind"] == "dedupe_pair":
            dup = await find_duplicate(
                item["question_b"],
                [(1, item["question_a"])],
                model,
                timeout=settings.flywheel_llm_timeout_seconds,
            )
            actual = dup == 1
            check(
                f"{item['id']} 判重 {item['question_a']!r} vs {item['question_b']!r} 期望 {item['expected_duplicate']}",
                actual == bool(item["expected_duplicate"]),
            )
            checked += 1
    print(f"flywheel 标注验证：{checked - len(FAILURES)}/{checked} 通过")
    return not FAILURES


async def case_trace() -> bool:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120.0) as client:
        if not await _precheck(client):
            return False
        session_id = f"ch09-trace-{uuid.uuid4().hex}"
        reply, _events, done = await _chat(client, session_id, "邮费怎么算？")
        check("chat 请求拿到 done", done is not None)
        if done is None:
            return False
        conversation_id = done["conversation_id"]
        turn_id = done["turn_id"]
        print(f"  conversation_id={conversation_id} turn_id={turn_id} reply={reply[:40]!r}")

        observations = await _wait_trace(int(conversation_id))
        check("Langfuse 收到 chat_turn 根 span", any(o.get("name") == "chat_turn" for o in observations))
        if not observations:
            return False
        roots = [o for o in observations if o.get("name") == "chat_turn"]
        root = next((o for o in roots if o.get("isRootObservation")), roots[0])
        metadata = root.get("metadata") or {}
        check("根 span metadata 有 intent", bool(metadata.get("intent")))
        check("根 span metadata.turn_id 与 done.turn_id 一致", metadata.get("turn_id") == turn_id)
        check("根 span isRootObservation=true", root.get("isRootObservation") is True)

        names = {o.get("name") for o in observations}
        nodes = names & {"classify_intent", "retrieve_knowledge", "confidence_gate", "agent", "finalize_log"}
        check("trace 含图节点 span", bool(nodes))
        check("trace 含 retrieve 检索 span", "retrieve" in names)
        generations = [o for o in observations if o.get("type") == "GENERATION"]
        check("trace 含 GENERATION span", bool(generations))
        total_tokens = 0
        for gen in generations:
            usage = gen.get("usageDetails") or {}
            total_tokens += int(usage.get("total") or (int(usage.get("input") or 0) + int(usage.get("output") or 0)))
        check(f"generation 带 token usage（合计 {total_tokens}）", total_tokens > 0)
        if total_tokens <= 0:
            print("  注意：流式 usage 为 0 —— 按 spec §5.6 停下报告用户（stream_usage 上游支持问题）")
        print(f"  trace_id={root.get('traceId')}  UI: {settings.langfuse_base_url}")
        for o in sorted(observations, key=lambda x: x.get("startTime") or ""):
            print(f"    - {o.get('type'):10} {o.get('name')} parent={o.get('parentObservationId')}")
        return not FAILURES


async def case_cost_by_intent() -> bool:
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120.0) as client:
        if not await _precheck(client):
            return False
        turns = [
            ("邮费怎么算？", "商品咨询"),
            ("订单 1001 的物流到哪了", "物流"),
            ("你好", "闲聊"),
        ]
        for message, label in turns:
            session_id = f"ch09-cost-{uuid.uuid4().hex}"
            reply, _events, done = await _chat(client, session_id, message)
            check(f"{label} 轮拿到 done", done is not None)
            if done is None:
                return False

    expected_labels = ("商品咨询", "物流", "闲聊")

    def _intents_with_tokens(text: str) -> set[str]:
        found: set[str] = set()
        for line in text.splitlines():
            for label in expected_labels:
                if line.startswith(label) and any(
                    tok.isdigit() and int(tok) > 0
                    for tok in line.replace("|", " ").split()
                ):
                    found.add(label)
        return found

    output = ""
    ok = False
    for attempt in range(8):
        await asyncio.sleep(3.0)
        proc = subprocess.run(
            [sys.executable, "-m", "scripts.cost_by_intent", "--days", "1"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        output = proc.stdout + proc.stderr
        if proc.returncode == 0 and len(_intents_with_tokens(proc.stdout)) >= 2:
            ok = True
            break
        print(f"  等待 Langfuse ingest/汇总（第 {attempt + 1}/8 次）…")
    check("cost_by_intent 退出码 0 且按意图汇总出 token", ok)
    check("表头含「意图」", "意图" in output and "total tokens" in output)
    hits = [label for label in ("商品咨询", "物流", "闲聊") if label in output]
    check(f"输出含至少两种意图（实际 {hits}）", len(hits) >= 2)
    print(output)
    return not FAILURES


async def case_loop() -> bool:
    """验收 2+3：知识库没有的问题 → 兜底 + 待审队列 + 审核通过 → 再问答对。"""
    ITEMS = [
        "潜水镜", "登山杖", "滑雪板", "钓鱼竿", "天文望远镜",
        "滑板车", "羽毛球拍", "露营帐篷", "登山头盔", "折叠皮划艇",
    ]
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120.0) as client:
        try:
            resp = await client.get("/health")
        except Exception as exc:  # noqa: BLE001
            print(f"  无法连接 {BASE_URL}/health：{exc}")
            return False
        check("服务 /health 200", resp.status_code == 200)
        before = await _review_items(client)
        start_max = max((item["id"] for item in before), default=0)
        seen_text = " ".join(
            (item.get("normalized_question") or "") for item in before
        )
        choices = [word for word in ITEMS if word not in seen_text] or ITEMS
        item = random.choice(choices)
        question = f"你们有卖{item}吗？"
        approved_answer = f"有售，本店 {item} 支持在线下单购买。"
        marker = item

        reply, events, done = await _chat(
            client, f"ch09-loop-{uuid.uuid4().hex}", question
        )
        check("兜底轮拿到 done", done is not None)
        if done is None:
            return False
        print(f"  第一轮回复：{reply!r}")
        check("拿到兜底话术", reply.strip() == REFUSAL_REPLY.strip())

        gap = None
        for attempt in range(30):
            await asyncio.sleep(2.0)
            items = await _review_items(client)
            candidates = [
                item
                for item in items
                if item["id"] > start_max
                and marker in (item.get("normalized_question") or "")
            ]
            if candidates:
                gap = max(candidates, key=lambda x: x["id"])
                break
        check("待审队列出现新标准化问题", gap is not None)
        if gap is None:
            return False
        print(
            f"  gap #{gap['id']} normalized={gap['normalized_question']!r} "
            f"occurrence={gap['occurrence_count']}"
        )

        detail_resp = await client.get(f"/api/review/queue/{gap['id']}")
        detail = detail_resp.json()
        raw_rows = detail.get("raw_questions") or []
        raw = next(
            (r for r in raw_rows if marker in (r.get("raw_question") or "")),
            None,
        )
        check("详情归并了用户原话", raw is not None)
        if raw is not None:
            check(
                "原话来源为 retrieval_low_conf",
                raw.get("source") == "retrieval_low_conf",
            )
            chunks = raw.get("retrieved_chunks")
            check("原话记录为召回片段快照 list", isinstance(chunks, list))
            print(f"  原话={raw.get('raw_question')!r} 快照条数={len(chunks) if isinstance(chunks, list) else chunks}")

        approve_resp = await client.post(
            f"/api/review/queue/{gap['id']}/approve",
            json={
                "normalized_question": question,
                "approved_answer": approved_answer,
            },
        )
        check("审核通过 200", approve_resp.status_code == 200)
        if approve_resp.status_code != 200:
            print(f"  approve 失败：{approve_resp.text[:300]}")
            return False
        approved = approve_resp.json()
        check("审核状态变通过且返回 chunk_id", approved.get("review_status") == "通过" and bool(approved.get("chunk_id")))
        print(f"  approved chunk_id={approved.get('chunk_id')}")

        reply2, events2, done2 = await _chat(
            client, f"ch09-loop-{uuid.uuid4().hex}", question
        )
        check("再问拿到 done", done2 is not None)
        print(f"  再问回复：{reply2!r}")
        check("再问不再兜底", reply2.strip() != REFUSAL_REPLY.strip())
        check(f"再问回答含核准答案要点（{marker}）", marker in reply2)
        citations = [data for name, data in events2 if name == "citations"]
        check("再问带 citations 事件", bool(citations))
        return not FAILURES


async def case_feedback() -> bool:
    """验收 4：👎 → 落池（带/不带召回快照）→ 流水线进待审队列。"""
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120.0) as client:
        try:
            resp = await client.get("/health")
        except Exception as exc:  # noqa: BLE001
            print(f"  无法连接 {BASE_URL}/health：{exc}")
            return False
        check("服务 /health 200", resp.status_code == 200)

        reply, _events, done = await _chat(
            client, f"ch09-fb-{uuid.uuid4().hex}", "邮费怎么算？"
        )
        check("知识类轮拿到 done", done is not None)
        if done is None:
            return False
        cid, turn_id = done["conversation_id"], done["turn_id"]
        resp = await client.post(
            "/api/feedback",
            json={
                "conversation_id": cid,
                "user_id": "ch09-eval",
                "turn_id": turn_id,
                "rating": "down",
                "question": "邮费怎么算？",
            },
        )
        check("👎 接口 200", resp.status_code == 200)
        if resp.status_code != 200:
            print(f"  feedback 失败：{resp.text[:300]}")
            return False
        body = resp.json()
        check("👎 recorded=True", body.get("recorded") is True and bool(body.get("pool_id")))
        pool_id = body["pool_id"]
        row = await _pool_row(pool_id)
        check("池行 source=user_feedback", row is not None and row.source == "user_feedback")
        if row is not None:
            check("知识类轮 question 非空", bool((row.raw_question or "").strip()))
            check(
                "知识类轮回捞到召回快照 list",
                isinstance(row.retrieved_chunks, list) and len(row.retrieved_chunks) > 0,
            )
            print(f"  池行 #{pool_id}: result={row.raw_question!r} 快照条数={len(row.retrieved_chunks or [])}")

        reply2, _ev2, done2 = await _chat(
            client, f"ch09-fb-{uuid.uuid4().hex}", "你好"
        )
        check("闲聊轮拿到 done", done2 is not None)
        if done2 is None:
            return False
        resp2 = await client.post(
            "/api/feedback",
            json={
                "conversation_id": done2["conversation_id"],
                "user_id": "ch09-eval",
                "turn_id": done2["turn_id"],
                "rating": "down",
                "question": "你好",
            },
        )
        check("闲聊轮 👎 接口 200", resp2.status_code == 200)
        pool2 = resp2.json().get("pool_id")
        row2 = await _pool_row(pool2) if pool2 else None
        check(
            "无检索轮次 retrieved_chunks 为 NULL",
            row2 is not None and row2.retrieved_chunks is None,
        )

        matched_id = None
        for _ in range(30):
            await asyncio.sleep(2.0)
            row = await _pool_row(pool_id)
            if row is not None and row.matched_review_id is not None:
                matched_id = row.matched_review_id
                break
        check("飞轮流水线已归并（matched_review_id 非空）", matched_id is not None)
        if matched_id is not None:
            detail_resp = await client.get(f"/api/review/queue/{matched_id}")
            detail = detail_resp.json()
            raws = detail.get("raw_questions") or []
            check(
                "待审详情包含该 👎 原话",
                any(r.get("id") == pool_id for r in raws),
            )
            print(
                f"  归并到 gap #{matched_id} ({detail.get('normalized_question')!r})，"
                f"归并原话 {len(raws)} 条"
            )
        await engine.dispose()
        return not FAILURES


async def case_eval_trend() -> bool:
    """验收 6：真跑两轮评估 → eval_runs 趋势对比。"""
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=120.0) as client:
        try:
            resp = await client.get("/health")
        except Exception as exc:  # noqa: BLE001
            print(f"  无法连接 {BASE_URL}/health：{exc}")
            return False
        check("服务 /health 200", resp.status_code == 200)
        before = (await client.get("/api/eval/runs?limit=100")).json()["runs"]
        start_count = len(before)

        for index in (1, 2):
            print(f"  第 {index}/2 轮：运行 eval.run_eval_pipeline --manual（真上游，较慢）…")
            proc = subprocess.run(
                [sys.executable, "-m", "eval.run_eval_pipeline", "--manual"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            print(proc.stdout.strip())
            if proc.returncode != 0:
                print(proc.stderr.strip())
            check(f"第 {index} 轮评估退出码 0", proc.returncode == 0)
            if proc.returncode != 0:
                return False

        after = (await client.get("/api/eval/runs?limit=100")).json()["runs"]
        check(f"eval_runs 至少新增两轮（{start_count} → {len(after)}）", len(after) >= start_count + 2)
        last_two = after[-2:]
        expected_keys = {
            "recall_at_1", "recall_at_3", "recall_at_5",
            "recall_at_10", "mrr_at_10", "faithfulness",
        }
        for run in last_two:
            check(
                f"run #{run['id']} 含六项指标且 triggered_by=手动",
                set(run.get("metrics") or {}) == expected_keys
                and run.get("triggered_by") == "手动",
            )
        if len(last_two) == 2:
            prev, cur = last_two[0]["metrics"], last_two[1]["metrics"]
            print("  趋势对比（上一轮 → 最新轮）：")
            for key in sorted(expected_keys):
                diff = cur[key] - prev[key]
                arrow = "▼" if diff < 0 else ("▲" if diff > 0 else "—")
                print(
                    f"    {key:14} {prev[key]:.4f} → {cur[key]:.4f}  "
                    f"{arrow} {diff:+.4f}"
                )
        return not FAILURES


CASES = {
    "flywheel": case_flywheel,
    "trace": case_trace,
    "cost-by-intent": case_cost_by_intent,
    "loop": case_loop,
    "feedback": case_feedback,
    "eval-trend": case_eval_trend,
}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="ch09 真实评估/验收")
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    args = parser.parse_args(argv)
    ok = asyncio.run(CASES[args.case]())
    if FAILURES:
        print(f"失败项（{len(FAILURES)}）：")
        for item in FAILURES:
            print(f"  - {item}")
    print(f"结果：{'通过' if ok and not FAILURES else '失败'}")
    return 0 if ok and not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
