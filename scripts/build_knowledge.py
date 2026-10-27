"""构建知识库：文档 + FAQ + 挖掘保留项 → MySQL → Milvus。

用法：
    uv run python -m scripts.build_knowledge --dry-run
    uv run python -m scripts.build_knowledge
    uv run python -m scripts.build_knowledge --vectorize-only
    uv run python -m scripts.build_knowledge --reset    # 会删集合，人工确认后再跑

退出码：0 成功；1 仍有 pending（本次没做完，可重跑）；2 参数错误。
"""

import argparse
import asyncio
import sys

from app.config import settings
from app.db import async_session_factory, engine
from app.rag.build import build_knowledge, load_document_drafts
from app.rag.embedding import close_embedder
from app.rag.vector_store import close_vector_store
from app.repositories.knowledge import count_chunks


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="构建 RAG 知识库")
    parser.add_argument(
        "--dry-run", action="store_true", help="只切块并打印统计，不写库、不建向量"
    )
    parser.add_argument(
        "--vectorize-only", action="store_true", help="只处理已有 pending 行"
    )
    parser.add_argument(
        "--reset", action="store_true", help="先删向量集合再清空 MySQL（破坏性）"
    )
    args = parser.parse_args()

    if args.dry_run and (args.reset or args.vectorize_only):
        print("[参数错误] --dry-run 不能与 --reset / --vectorize-only 同时使用")
        return 2
    if args.reset and args.vectorize_only:
        print("[参数错误] --reset 与 --vectorize-only 不能同时使用")
        return 2

    if args.dry_run:
        drafts_by_file = load_document_drafts(
            settings.knowledge_dir,
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )
        total = 0
        for path, drafts in drafts_by_file:
            total += len(drafts)
            print(f"[文件] {path.name}：{len(drafts)} 块")
            for draft in drafts[:3]:
                print(f"   问：{draft.questions}")
        print(f"[统计] {len(drafts_by_file)} 个文件，共 {total} 块")
        return 0

    if args.reset:
        async with async_session_factory() as session:
            existing = await count_chunks(session)
        print(
            f"[reset] 集合 {settings.milvus_collection} 将被删除；"
            f"knowledge_chunks 清空前 {existing} 条"
        )

    try:
        report = await build_knowledge(
            reset=args.reset,
            vectorize_only=args.vectorize_only,
        )
    except ValueError as exc:
        print(f"[参数错误] {exc}")
        return 2
    finally:
        await close_embedder()
        await close_vector_store()
        # 不 dispose 的话，aiomysql 连接会在事件循环关闭后析构，
        # 退出时甩一段 "Event loop is closed" 的吓人 traceback。
        await engine.dispose()

    print(
        f"[完成] 文档 {report.documents} 个，新增块 {report.chunks_created}，"
        f"跳过重复 {report.chunks_skipped}，本轮向量化 {report.chunks_vectorized}，"
        f"仍待向量化 {report.chunks_pending}"
    )
    return 1 if report.chunks_pending else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
