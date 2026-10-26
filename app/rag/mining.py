"""历史对话挖掘：分批抽取 → 暂存 → 两阶段去重（spec §8）。

为什么是「先暂存再去重」而不是边抽边判：抽取失败的批次、进程被中断、
模型这轮抽得好那轮抽得差，都是常态。暂存表让每一次抽取都有落脚点，
去重可以重跑，`extracted` 状态就是「还没判过」的事实记录。

去重分两层，顺序不能反：
1. **归一化精确命中**——去掉空白和标点后与现有问题（知识块 + 已保留
   暂存）完全一样。先做它是因为它便宜且零误差；纯语义比对会把
   「退货政策是什么」和「退货政策是什么？」判成两条不同的问题。
2. **语义相似**——与现有/本轮已保留问题的最大余弦 ≥ 阈值。
   只和「保留的」比，不和「丢弃的」比：丢弃项之间互相相似没有意义。
"""

import logging
import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import async_session_factory
from app.llm import get_chat_model
from app.prompts.qa_mining import render_qa_mining_messages
from app.rag.embedding import EmbeddingClient, cosine, get_embedder
from app.rag.schemas import QaExtraction
from app.repositories.knowledge import (
    StagingDraft,
    existing_chunk_questions,
    extracted_staging_rows,
    insert_staging_rows,
    kept_staging_rows,
    mined_source_refs,
    set_staging_status,
)
from app.repositories.transcripts import (
    Transcript,
    load_recent_conversations,
)

logger = logging.getLogger(__name__)

_SOURCE_PREFIX = "conversation:"
_ROLE_LABELS = {"user": "用户", "assistant": "客服"}
_QUESTION_NOISE_RE = re.compile(
    r"""[\s，。！？、；：,.!?;:"'“”‘’（）()\[\]【】《》<>]"""
)


@dataclass(frozen=True)
class MiningReport:
    conversations: int
    batches: int
    extracted: int
    kept: int
    discarded: int
    failed_batches: int


def normalize_question(text: str) -> str:
    """去空白与标点后小写，用于「换标点 / 多空格」的精确命中。"""
    return _QUESTION_NOISE_RE.sub("", text).lower()


def _format_transcript(transcript: Transcript, max_chars: int) -> str:
    lines = [f"[会话 {transcript.conversation_id}]"]
    for role, content in transcript.messages:
        lines.append(f"{_ROLE_LABELS.get(role, role)}：{content}")
    # 截断放在**每个会话**上，不是整批：否则一个超长会话会把同批其他
    # 会话挤出 Prompt，而模型连它们的存在都不知道。
    return "\n".join(lines)[:max_chars]


async def _select_transcripts(
    *,
    limit: int,
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> list[Transcript]:
    factory = session_factory or async_session_factory
    async with factory() as session:
        transcripts = await load_recent_conversations(session, limit=limit)
        mined = await mined_source_refs(session)

    return [
        transcript
        for transcript in transcripts
        if len(transcript.messages) >= 2
        and f"{_SOURCE_PREFIX}{transcript.conversation_id}" not in mined
    ]


async def preview_transcripts(
    *,
    limit: int | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> list[Transcript]:
    """dry-run 用：只读并套用与真正挖掘相同的筛选口径。"""
    return await _select_transcripts(
        limit=limit or settings.qa_mining_conversation_limit,
        session_factory=session_factory,
    )


async def mine_qa(
    *,
    limit: int | None = None,
    batch_size: int | None = None,
    dry_run: bool = False,
    model=None,
    embedder: EmbeddingClient | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> MiningReport:
    """挖掘最近会话，写 staging 并去重；单批失败不拖垮整轮。"""
    limit = limit or settings.qa_mining_conversation_limit
    batch_size = batch_size or settings.qa_mining_batch_size
    factory = session_factory or async_session_factory

    transcripts = await _select_transcripts(limit=limit, session_factory=factory)
    if dry_run:
        return MiningReport(
            conversations=len(transcripts),
            batches=0,
            extracted=0,
            kept=0,
            discarded=0,
            failed_batches=0,
        )

    batch_no = "qa_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    model = model or get_chat_model()
    chain = model.with_structured_output(QaExtraction, method="function_calling")

    batches = 0
    extracted = 0
    failed_batches = 0

    for start in range(0, len(transcripts), batch_size):
        batch = transcripts[start : start + batch_size]
        batch_ids = {transcript.conversation_id for transcript in batch}
        payload = "\n\n".join(
            _format_transcript(transcript, settings.qa_transcript_max_chars)
            for transcript in batch
        )

        try:
            result = await chain.ainvoke(render_qa_mining_messages(payload))
            if isinstance(result, dict):
                result = QaExtraction.model_validate(result)
            if not isinstance(result, QaExtraction):
                raise TypeError(f"结构化输出类型不对：{type(result)!r}")
        except Exception:
            # 一批失败就继续下一批：挖掘是后台任务，不能因为一次上游抖动
            # 把整晚的活都丢掉。失败批次的会话不会被记 source_ref，
            # 下一轮自然会重挖。
            logger.exception("挖掘批次失败，跳过会话 %s", sorted(batch_ids))
            failed_batches += 1
            continue

        drafts: list[StagingDraft] = []
        for pair in result.pairs:
            question = pair.question.strip()
            answer = pair.answer.strip()
            if not question or not answer:
                logger.warning("丢弃空问题或空答案的抽取结果：%r", pair)
                continue

            conversation_id = pair.source_conversation_id
            if conversation_id is not None and conversation_id not in batch_ids:
                # 模型编造本批之外的 id：不信任它，但这一对本身可能是好的。
                logger.warning(
                    "来源会话 %s 不在本批 %s 内，source_ref 置空",
                    conversation_id,
                    sorted(batch_ids),
                )
                conversation_id = None

            drafts.append(
                StagingDraft(
                    source_ref=(
                        f"{_SOURCE_PREFIX}{conversation_id}"
                        if conversation_id is not None
                        else None
                    ),
                    question=question,
                    answer=answer,
                )
            )

        if drafts:
            async with factory() as session:
                extracted += await insert_staging_rows(
                    session, batch_no=batch_no, rows=drafts
                )
        batches += 1

    kept, discarded = await _deduplicate(embedder=embedder, factory=factory)

    return MiningReport(
        conversations=len(transcripts),
        batches=batches,
        extracted=extracted,
        kept=kept,
        discarded=discarded,
        failed_batches=failed_batches,
    )


async def _deduplicate(
    *,
    embedder: EmbeddingClient | None,
    factory: async_sessionmaker[AsyncSession],
) -> tuple[int, int]:
    """把所有 `extracted` 行判成 kept / discarded，返回 (kept, discarded)。

    包括以前遗留的行——上次去重中途失败时，剩下的仍是 `extracted`，
    这一轮要接着判完，而不是只处理刚抽出来的。
    """
    async with factory() as session:
        candidates = await extracted_staging_rows(session)
    if not candidates:
        return 0, 0

    async with factory() as session:
        existing = await existing_chunk_questions(session)
        kept_rows = await kept_staging_rows(session)

    existing_questions = list(existing) + [row.question for row in kept_rows]
    embedder = embedder or get_embedder()

    existing_vectors = await embedder.embed_documents(existing_questions)
    candidate_vectors = await embedder.embed_documents(
        [row.question for row in candidates]
    )

    # 归一化集合**初始就包含现有问题**，否则精确去重对已有知识库失效——
    # 那正是最该挡住的一类重复。
    seen_norm = {normalize_question(question) for question in existing_questions}
    kept_vectors: list[list[float]] = []

    updates: list[tuple[int, str]] = []
    kept = 0
    discarded = 0

    for row, vector in zip(candidates, candidate_vectors):
        norm = normalize_question(row.question)
        if norm in seen_norm:
            discarded += 1
            updates.append((row.id, "discarded"))
            continue

        if any(
            cosine(vector, other) >= settings.qa_dedup_threshold
            for other in (*existing_vectors, *kept_vectors)
        ):
            discarded += 1
            updates.append((row.id, "discarded"))
            continue

        kept += 1
        updates.append((row.id, "kept"))
        seen_norm.add(norm)
        kept_vectors.append(vector)

    # 分批 commit：中途失败时已判定的保留，剩余仍是 extracted，
    # 下一轮从断点接着判——与双写构建同一套「可恢复」原则。
    step = settings.embed_batch_size
    for start in range(0, len(updates), step):
        async with factory() as session:
            await set_staging_status(session, updates[start : start + step])

    return kept, discarded
