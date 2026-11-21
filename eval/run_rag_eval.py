"""ch03/ch04 的真实验收：端到端、中断续做。

运行方式（**e2e 打真 Ollama + Milvus + MySQL + 聊天上游**）：

    uv run python -m eval.run_rag_eval --case e2e
    uv run python -m eval.run_rag_eval --case resume
    uv run python -m eval.run_rag_eval              # 全跑

两条各自验什么：

| case | 验什么 | 依赖 |
|---|---|---|
| e2e | 真 HTTP：「邮费是多少」→ query_faq → 回答含 99/10 | Ollama + Milvus + MySQL + 聊天上游 |
| resume | 向量化中断后重跑补齐；临时集合，不碰正式 knowledge | MySQL + Milvus（假嵌入） |

ch03 的 `calibrate` 已随灰色区间判定一起退役：ch04 用混合检索 + 重排
替代它，标定在 `eval.run_rag_bench` 的 calibrate-rerank 段里做。

`eval/` 与 `tests/` 不共用代码路径是刻意的：评估打真服务，单测不打。
"""

import argparse
import asyncio
import hashlib
import json
import math
import sys
import time
import uuid

import httpx
from sqlalchemy import select

from app.config import settings
from app.db import async_session_factory
from app.main import app
from app.models import KnowledgeChunk
from app.rag.build import vectorize_pending
from app.rag.chunker import ChunkDraft, vector_text
from app.rag.lifecycle import close_rag_clients
from app.rag.vector_store import MilvusVectorStore
from app.repositories.knowledge import (
    count_pending,
    delete_chunks_by_ids,
    get_chunks_by_ids,
    insert_single_chunks,
)

failures: list[str] = []


def check(label: str, cond: bool) -> None:
    print(("  ok   " if cond else "  FAIL ") + label)
    if not cond:
        failures.append(label)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """与 `eval/run_tool_eval.py` 同一份实现（刻意不共用，见模块 docstring）。"""
    events: list[tuple[str, dict]] = []
    name = None
    for line in text.splitlines():
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[len("data: ") :])))
    return events


async def e2e() -> bool:
    print("\n" + "=" * 60)
    print("e2e：「邮费是多少」走真 HTTP")
    print("=" * 60)

    before = len(failures)
    session_id = f"rag-eval-{int(time.time())}"

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://rag-eval", timeout=120
        ) as client:
            resp = await client.post(
                "/api/chat",
                json={
                    "session_id": session_id,
                    "user_id": "rag-eval",
                    "message": "邮费是多少",
                },
            )

    if resp.status_code != 200:
        print(f"请求被拒绝（{resp.status_code}）：{resp.text[:300]}")
        failures.append(f"e2e HTTP {resp.status_code}")
        return False

    events = parse_sse(resp.text)
    seq = [name for name, _ in events]
    answer = "".join(data["text"] for name, data in events if name == "token")
    starts = [data for name, data in events if name == "tool_start"]
    ends = [data for name, data in events if name == "tool_end"]
    stages = [data.get("node") for name, data in events if name == "stage"]

    print(f"事件序列：{seq}")
    print(f"客服：{answer or '（空）'}")

    # ch05 起知识类先强制预检索；query_faq 工具徽章不再是必要条件。
    if "retrieve_knowledge" not in stages and not starts:
        print(
            "  既没有强制检索节点，也没有 query_faq 工具徽章。"
            "按 spec §6.4 检查意图分流与检索依赖后重跑；本脚本不自动改 Prompt。"
        )
        failures.append("e2e 没有走到检索")
        return False

    if starts:
        check("tool_start 调用的是 query_faq", starts[0]["name"] == "query_faq")
        check(
            "tool_end 成功且不是 not_found",
            bool(ends) and ends[0]["ok"] is True and ends[0]["not_found"] is False,
        )
    else:
        check("强制检索节点被走到", "retrieve_knowledge" in stages)
    check("回答同时含 99 与 10", "99" in answer and "10" in answer)
    check("正常结束（有 done、没有 error）", "done" in seq and "error" not in seq)

    return len(failures) == before


class DeterministicEmbedder:
    """1024 维、同文本同向量、不依赖 Ollama；只为 resume 验收服务。"""

    async def embed_documents(self, texts):
        return [self._vec(text) for text in texts]

    async def embed_query(self, text):
        return self._vec(text)

    async def warmup(self):
        pass

    async def close(self):
        pass

    def _vec(self, text: str) -> list[float]:
        raw: list[float] = []
        i = 0
        while len(raw) < settings.embed_dim:
            digest = hashlib.sha256(f"{text}:{i}".encode()).digest()
            raw.extend(byte / 255 + 0.001 for byte in digest)
            i += 1
        raw = raw[: settings.embed_dim]
        norm = math.sqrt(sum(value * value for value in raw))
        return [value / norm for value in raw]


class FailingStore:
    """第二次 upsert 抛错，模拟「落库前中断」；其余操作转给临时集合。"""

    def __init__(self, inner: MilvusVectorStore) -> None:
        self.inner = inner
        self.upsert_calls = 0

    async def ensure_collection(self):
        await self.inner.ensure_collection()

    async def upsert(self, items):
        self.upsert_calls += 1
        if self.upsert_calls == 2:
            raise RuntimeError("模拟构建中断")
        await self.inner.upsert(items)

    async def search(self, vector, *, limit, expr=None):
        return await self.inner.search(vector, limit=limit, expr=expr)

    async def bm25_search(self, query_text, *, limit, expr=None):
        return await self.inner.bm25_search(query_text, limit=limit, expr=expr)

    async def hybrid_search(self, vector, query_text, *, limit, rrf_k, expr=None):
        return await self.inner.hybrid_search(
            vector, query_text, limit=limit, rrf_k=rrf_k, expr=expr
        )

    async def delete(self, ids):
        await self.inner.delete(ids)

    async def drop(self):
        await self.inner.drop()

    async def close(self):
        await self.inner.close()


async def _statuses(ids: list[int]) -> dict[int, str]:
    async with async_session_factory() as session:
        rows = list(
            await session.scalars(
                select(KnowledgeChunk)
                .where(KnowledgeChunk.id.in_(ids))
                .order_by(KnowledgeChunk.id)
            )
        )
    return {row.id: row.vectorize_status for row in rows}


async def resume() -> bool:
    print("\n" + "=" * 60)
    print("resume：向量化中断后续做（临时集合，不碰正式 knowledge）")
    print("=" * 60)

    before = len(failures)
    stamp = uuid.uuid4().hex[:8]
    collection = f"knowledge_resume_{stamp}"
    temp_store = MilvusVectorStore(
        uri=settings.milvus_uri,
        token=settings.milvus_token,
        collection=collection,
        dim=settings.embed_dim,
        consistency_level=settings.milvus_consistency_level,
    )
    embedder = DeterministicEmbedder()
    inserted: list[int] = []

    try:
        await temp_store.ensure_collection()
        print(f"临时集合：{collection}")

        drafts = [
            ChunkDraft(
                category=f"resume-eval-{stamp}",
                questions=f"续做问题 {index}",
                answer=f"续做答案 {index}",
                section_path=None,
                content_type="qa",
                is_key_clause=False,
            )
            for index in range(3)
        ]
        async with async_session_factory() as session:
            inserted = await insert_single_chunks(session, drafts)
        print(f"已插入 pending 行：{inserted}")

        async with async_session_factory() as session:
            pending = await count_pending(session)
        if pending != 3:
            print(
                f"真实库 pending = {pending}，不止本次插入的 3 条。"
                "先处理遗留 pending，避免把它们卷进临时集合。"
            )
            failures.append(f"resume 前置：pending={pending}")
            return False

        failing = FailingStore(temp_store)
        try:
            await vectorize_pending(
                embedder=embedder,
                store=failing,
                session_factory=async_session_factory,
                batch_size=1,
            )
            print("  FAIL 预期中的中断没有发生")
            failures.append("resume：第二次 upsert 没有抛错")
        except RuntimeError as exc:
            print(f"  已模拟中断：{exc}")

        statuses = await _statuses(inserted)
        print(f"中断后状态：{statuses}")
        done = [cid for cid, status in statuses.items() if status == "done"]
        pending_ids = [cid for cid, status in statuses.items() if status == "pending"]
        check("中断后 1 条 done、2 条 pending", len(done) == 1 and len(pending_ids) == 2)

        resumed = await vectorize_pending(
            embedder=embedder,
            store=temp_store,
            session_factory=async_session_factory,
            batch_size=1,
        )
        print(f"重跑向量化补齐：{resumed} 条")
        statuses = await _statuses(inserted)
        print(f"补齐后状态：{statuses}")
        async with async_session_factory() as session:
            remaining = await count_pending(session)
        check("重跑后 3 条全部 done、无 pending", all(s == "done" for s in statuses.values()) and remaining == 0)

        async with async_session_factory() as session:
            rows = await get_chunks_by_ids(session, inserted)
        if rows:
            row = rows[0]
            vector = embedder._vec(vector_text(row.category, row.questions, row.answer))
            hits = await temp_store.search(vector, limit=3)
            print(f"临时集合检索命中：{[hit.id for hit in hits]}")
            check("临时集合能搜到全部 3 条", {hit.id for hit in hits} == set(inserted))
        else:
            check("临时集合能搜到全部 3 条", False)
    finally:
        # 只清理本次插入的行和临时集合；正式 knowledge 集合一行不碰。
        try:
            if inserted:
                async with async_session_factory() as session:
                    await delete_chunks_by_ids(session, inserted)
        except Exception as exc:
            print(f"  （清理 MySQL 行失败：{exc}）")
        try:
            await temp_store.drop()
        except Exception as exc:
            print(f"  （删除临时集合失败：{exc}）")
        try:
            await temp_store.close()
        except Exception as exc:
            print(f"  （关闭临时集合客户端失败：{exc}）")

    return len(failures) == before


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="ch03/ch04 RAG 真实验收")
    parser.add_argument(
        "--case",
        choices=["e2e", "resume", "all"],
        default="all",
        help="跑哪条验收（默认全跑）",
    )
    args = parser.parse_args()

    results: dict[str, bool] = {}
    try:
        if args.case in ("e2e", "all"):
            results["e2e"] = await e2e()
        if args.case in ("resume", "all"):
            results["resume"] = await resume()
    finally:
        await close_rag_clients()

    print("\n" + "=" * 60)
    for name, passed in results.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    failed = [name for name, passed in results.items() if not passed]
    if failures:
        print(f"\n失败项（{len(failures)}）：")
        for line in failures:
            print(f"  ✗ {line}")
    if failures or failed:
        return 1
    print("结论：全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
