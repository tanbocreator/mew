"""知识库构建编排：文档 + FAQ + 挖掘保留项 → MySQL（权威）→ Milvus（向量）。

双写的顺序固定为「先落 MySQL pending，再 upsert 到 Milvus，回填 vector_id
并置 done」。任何一步中断都只留下 pending 行，重跑由向量化队列接着做；
`--reset` 反过来先删 Milvus 再清 MySQL，避免「向量还在、正文没了」的孤儿。
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import async_session_factory
from app.rag.chunker import ChunkDraft, chunk_markdown, vector_text
from app.rag.embedding import EmbeddingClient, get_embedder
from app.rag.vector_store import VectorDocument, VectorStore, get_vector_store
from app.repositories import faq as faq_repo
from app.repositories.knowledge import (
    ChunkRow,
    clear_chunks,
    count_pending,
    delete_chunks_by_ids,
    existing_chunk_keys,
    find_chunk_by_key,
    insert_document_chunks,
    insert_single_chunks,
    kept_staging_rows,
    mark_vectorized,
    pending_chunks,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildReport:
    documents: int
    chunks_created: int
    chunks_skipped: int
    chunks_vectorized: int
    chunks_pending: int


def load_document_drafts(
    knowledge_dir: str | Path,
    *,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[Path, list[ChunkDraft]]]:
    """读目录下全部 `.md` 并切块，按路径排序保证构建顺序可复现。

    只读文件，不碰数据库——dry-run 与正常构建共用这一份逻辑。
    """
    root = Path(knowledge_dir)
    return [
        (
            path,
            chunk_markdown(
                path.read_text(encoding="utf-8"),
                fallback_title=path.stem,
                default_content_type="policy",
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            ),
        )
        for path in sorted(root.glob("*.md"))
    ]


async def build_knowledge(
    *,
    knowledge_dir: str | Path | None = None,
    reset: bool = False,
    vectorize_only: bool = False,
    dry_run: bool = False,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    batch_size: int | None = None,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> BuildReport:
    """一次完整构建；可反复跑，靠 `(category, questions, answer)` 精确去重。

    `dry_run` 不打开数据库、不建客户端；`reset` 先删向量集合再清表；
    `vectorize_only` 只处理已有的 pending 行。
    """
    if dry_run and (reset or vectorize_only):
        raise ValueError("dry_run 不能与 reset / vectorize_only 同时使用")
    if reset and vectorize_only:
        raise ValueError(
            "reset 与 vectorize_only 不能同时使用："
            "reset 会清空待向量化的行，再只做向量化只会留下空集合"
        )

    knowledge_path = (
        Path(knowledge_dir) if knowledge_dir is not None else Path(settings.knowledge_dir)
    )
    batch = batch_size or settings.embed_batch_size
    max_chunk = max_chars or settings.chunk_max_chars
    overlap = overlap_chars or settings.chunk_overlap_chars

    if dry_run:
        drafts_by_file = load_document_drafts(
            knowledge_path, max_chars=max_chunk, overlap_chars=overlap
        )
        return BuildReport(
            documents=len(drafts_by_file),
            chunks_created=sum(len(drafts) for _, drafts in drafts_by_file),
            chunks_skipped=0,
            chunks_vectorized=0,
            chunks_pending=0,
        )

    embedder = embedder or get_embedder()
    store = store or get_vector_store()
    factory = session_factory or async_session_factory

    if reset:
        # 顺序不能反：先删向量，再清 MySQL。反过来的话删 MySQL 后
        # Milvus 里会留一批指向不存在 chunk 的向量。
        # 已知缺口：drop 成功、clear 之前进程死掉，MySQL 会留下 done 行但
        # 集合已空；下一次非 reset 构建不会自愈（spec §7.5 接受这个缺口）。
        await store.drop()
        async with factory() as session:
            removed = await clear_chunks(session)
        logger.info("reset：已清空 %d 条 knowledge_chunks", removed)

    if vectorize_only:
        vectorized = await vectorize_pending(
            embedder=embedder,
            store=store,
            session_factory=factory,
            batch_size=batch,
        )
        async with factory() as session:
            pending = await count_pending(session)
        return BuildReport(
            documents=0,
            chunks_created=0,
            chunks_skipped=0,
            chunks_vectorized=vectorized,
            chunks_pending=pending,
        )

    await store.ensure_collection()

    async with factory() as session:
        existing = await existing_chunk_keys(session)

    documents = 0
    created = 0
    skipped = 0

    # ── 文档：每个文档一个事务 ──
    for path, drafts in load_document_drafts(
        knowledge_path, max_chars=max_chunk, overlap_chars=overlap
    ):
        documents += 1
        fresh: list[ChunkDraft] = []
        for draft in drafts:
            key = (draft.category, draft.questions, draft.answer)
            if key in existing:
                skipped += 1
                continue
            fresh.append(draft)

        if fresh:
            async with factory() as session:
                inserted = await insert_document_chunks(session, fresh)
            created += len(inserted)
            existing.update(
                (draft.category, draft.questions, draft.answer) for draft in fresh
            )
        logger.info("%s：%d 块，跳过重复 %d", path.name, len(fresh), len(drafts) - len(fresh))

    # ── FAQ 表：全量转成知识块 ──
    async with factory() as session:
        faq_rows = await faq_repo.list_all(session)
    faq_drafts: list[ChunkDraft] = []
    for row in faq_rows:
        draft = ChunkDraft(
            category=row.category,
            questions=row.question,
            answer=row.answer,
            section_path=None,
            content_type="faq",
            is_key_clause=False,
        )
        key = (draft.category, draft.questions, draft.answer)
        if key in existing:
            skipped += 1
            continue
        faq_drafts.append(draft)
        existing.add(key)
    if faq_drafts:
        async with factory() as session:
            created += len(await insert_single_chunks(session, faq_drafts))

    # ── 挖掘保留项：staging → knowledge ──
    async with factory() as session:
        staging_rows = await kept_staging_rows(session)
    staging_drafts: list[ChunkDraft] = []
    for row in staging_rows:
        draft = ChunkDraft(
            category="历史对话",
            questions=row.question,
            answer=row.answer,
            section_path=None,
            content_type="qa",
            is_key_clause=False,
        )
        key = (draft.category, draft.questions, draft.answer)
        if key in existing:
            skipped += 1
            continue
        staging_drafts.append(draft)
        existing.add(key)
    if staging_drafts:
        async with factory() as session:
            created += len(await insert_single_chunks(session, staging_drafts))

    vectorized = await vectorize_pending(
        embedder=embedder,
        store=store,
        session_factory=factory,
        batch_size=batch,
    )
    async with factory() as session:
        pending = await count_pending(session)

    return BuildReport(
        documents=documents,
        chunks_created=created,
        chunks_skipped=skipped,
        chunks_vectorized=vectorized,
        chunks_pending=pending,
    )


async def vectorize_pending(
    *,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    batch_size: int | None = None,
) -> int:
    """把 pending 行逐批嵌入并 upsert，返回本轮向量化的条数。

    顺序固定为 upsert 成功后再 mark；两步之间中断只会留下 pending，
    重跑时同一主键 upsert 天然幂等。
    """
    embedder = embedder or get_embedder()
    store = store or get_vector_store()
    factory = session_factory or async_session_factory
    batch = batch_size or settings.embed_batch_size

    await store.ensure_collection()

    total = 0
    while True:
        async with factory() as session:
            rows: list[ChunkRow] = await pending_chunks(session, batch)
        if not rows:
            break

        texts = [
            vector_text(row.category, row.questions, row.answer) for row in rows
        ]
        vectors = await embedder.embed_documents(texts)
        # 同一份 text 既进 BGE-M3 也写 Milvus：dense 与 BM25 必须看同一段文字，
        # 否则两路召回的口径对不上。
        await store.upsert(
            [
                VectorDocument(
                    id=row.id,
                    vector=vector,
                    text=text,
                    category=row.category,
                    content_type=row.content_type,
                )
                for row, vector, text in zip(rows, vectors, texts)
            ]
        )

        async with factory() as session:
            await mark_vectorized(session, [(row.id, str(row.id)) for row in rows])
        total += len(rows)

    return total


REVIEW_CATEGORY = "人工审核"


async def add_reviewed_chunk(
    *,
    question: str,
    answer: str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbeddingClient | None = None,
    store: VectorStore | None = None,
) -> tuple[int, str]:
    """审核通过的 FAQ 走 ch03 落库流程：MySQL pending → 嵌入 → Milvus → done。

    按 `(category, questions, answer)` 精确去重：已 done 直接返回（幂等）；
    已有 pending 复用它继续向量化；否则新插 pending。embedder/store 在插入
    pending 之前获取（初始化失败不留垃圾行）。upsert 之前失败：本次新建的
    pending 行删掉后重抛；upsert 成功之后（mark_vectorized 失败）：保留 pending
    行不删（否则 Milvus 留下指向不存在 chunk 的孤儿向量），重试/`--vectorize-only`
    幂等补齐。返回 `(chunk_id, vector_id)`。
    """
    factory = session_factory or async_session_factory
    category = REVIEW_CATEGORY
    created_new = False

    async with factory() as session:
        existing = await find_chunk_by_key(
            session, category=category, questions=question, answer=answer
        )
    if existing is not None and existing[2] == "done":
        return existing[0], existing[1] or str(existing[0])

    embedder = embedder or get_embedder()
    store = store or get_vector_store()

    if existing is not None:
        row_id = existing[0]
    else:
        draft = ChunkDraft(
            category=category,
            questions=question,
            answer=answer,
            section_path=None,
            content_type="faq",
            is_key_clause=False,
        )
        async with factory() as session:
            ids = await insert_single_chunks(session, [draft])
        row_id = ids[0]
        created_new = True

    text = vector_text(category, question, answer)
    upserted = False
    try:
        await store.ensure_collection()
        vectors = await embedder.embed_documents([text])
        await store.upsert(
            [
                VectorDocument(
                    id=row_id,
                    vector=vectors[0],
                    text=text,
                    category=category,
                    content_type="faq",
                )
            ]
        )
        upserted = True
        async with factory() as session:
            await mark_vectorized(session, [(row_id, str(row_id))])
    except Exception:
        if created_new and not upserted:
            async with factory() as session:
                await delete_chunks_by_ids(session, [row_id])
        raise
    return row_id, str(row_id)
