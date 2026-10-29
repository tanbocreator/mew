"""对话挖掘：跳已挖、分批抽取、source_ref 归属、两阶段去重。

假模型吐的是真的 `QaExtraction` 对象，假嵌入按文本查表返回向量——
去重逻辑本身（归一化精确命中、余弦阈值）走的是生产代码，
只有上游和向量被替掉。
"""

import re

import pytest
from sqlalchemy import select

from app.models import Conversation, KnowledgeChunk, Message, QaExtractionStaging
from app.rag.mining import mine_qa, preview_transcripts
from app.rag.schemas import QaExtraction, QaPair
from app.repositories.knowledge import (
    StagingDraft,
    insert_staging_rows,
    kept_staging_rows,
    set_staging_status,
)


class FakeStructuredModel:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, method=None):
        self.schema = schema
        self.method = method
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeEmbedder:
    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.calls = []

    async def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [self.vectors.get(t, [0.0, 1.0]) for t in texts]

    async def embed_query(self, text):
        return self.vectors.get(text, [0.0, 1.0])

    async def warmup(self):
        pass

    async def close(self):
        pass


async def _seed_conversation(
    factory, *, user_text="退货运费谁承担", assistant_text="退货运费由我们承担。"
) -> int:
    async with factory() as session:
        conversation = Conversation(user_id="u")
        session.add(conversation)
        await session.commit()
        session.add_all(
            [
                Message(
                    conversation_id=conversation.id, role="user", content=user_text
                ),
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=assistant_text,
                ),
            ]
        )
        await session.commit()
        return conversation.id


async def _staging_statuses(factory) -> list[tuple[str, str]]:
    async with factory() as session:
        rows = (
            await session.scalars(
                select(QaExtractionStaging).order_by(QaExtractionStaging.id)
            )
        ).all()
    return [(row.question, row.status) for row in rows]


@pytest.mark.asyncio
async def test_skips_already_mined_conversations(sqlite_session_factory):
    conversation_id = await _seed_conversation(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        await insert_staging_rows(
            session,
            batch_no="qa_old",
            rows=[
                StagingDraft(
                    source_ref=f"conversation:{conversation_id}",
                    question="旧问题",
                    answer="旧答案",
                )
            ],
        )

    model = FakeStructuredModel([])
    report = await mine_qa(
        limit=10,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )
    assert model.calls == []
    assert report.conversations == 0


@pytest.mark.asyncio
async def test_skips_conversations_with_fewer_than_two_messages(
    sqlite_session_factory,
):
    async with sqlite_session_factory() as session:
        conversation = Conversation(user_id="u")
        session.add(conversation)
        await session.commit()
        session.add(Message(conversation_id=conversation.id, role="user", content="你好"))
        await session.commit()

    model = FakeStructuredModel([])
    report = await mine_qa(
        limit=10,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )
    assert model.calls == []
    assert report.conversations == 0


@pytest.mark.asyncio
async def test_batches_and_writes_extracted(sqlite_session_factory):
    first = await _seed_conversation(sqlite_session_factory)
    second = await _seed_conversation(sqlite_session_factory)
    third = await _seed_conversation(sqlite_session_factory)

    model = FakeStructuredModel(
        [
            QaExtraction(
                pairs=[QaPair(question="问题二", answer="答案二", source_conversation_id=second)]
            ),
            QaExtraction(
                pairs=[QaPair(question="问题一", answer="答案一", source_conversation_id=first)]
            ),
        ]
    )
    report = await mine_qa(
        limit=10,
        batch_size=2,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )

    assert len(model.calls) == 2
    assert report.conversations == 3
    assert report.batches == 2
    assert report.extracted == 2

    async with sqlite_session_factory() as session:
        rows = list(
            await session.scalars(
                select(QaExtractionStaging).order_by(QaExtractionStaging.id)
            )
        )
    assert [row.source_ref for row in rows] == [
        f"conversation:{second}",
        f"conversation:{first}",
    ]
    assert all(re.fullmatch(r"qa_\d{8}_\d{6}", row.batch_no) for row in rows)
    assert third  # 第一个批次里还有第三段会话，只是模型没从它抽出东西


@pytest.mark.asyncio
async def test_invalid_source_id_becomes_null(caplog, sqlite_session_factory):
    await _seed_conversation(sqlite_session_factory)
    model = FakeStructuredModel(
        [QaExtraction(pairs=[QaPair(question="问题", answer="答案", source_conversation_id=999)])]
    )

    await mine_qa(
        limit=10,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )

    async with sqlite_session_factory() as session:
        rows = await kept_staging_rows(session)
    assert [row.source_ref for row in rows] == [None]
    assert "999" in caplog.text


@pytest.mark.asyncio
async def test_failed_batch_continues(sqlite_session_factory):
    first = await _seed_conversation(sqlite_session_factory)
    await _seed_conversation(sqlite_session_factory)

    model = FakeStructuredModel(
        [
            RuntimeError("上游挂了"),
            QaExtraction(
                pairs=[QaPair(question="问题", answer="答案", source_conversation_id=first)]
            ),
        ]
    )
    report = await mine_qa(
        limit=10,
        batch_size=1,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )

    assert report.failed_batches == 1
    assert report.extracted == 1
    async with sqlite_session_factory() as session:
        rows = await kept_staging_rows(session)
    assert [row.question for row in rows] == ["问题"]


@pytest.mark.asyncio
async def test_exact_dedup_against_chunks_and_kept_staging(
    sqlite_session_factory,
):
    await _seed_conversation(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        session.add(
            KnowledgeChunk(
                category="售后",
                questions="退货政策是什么",
                answer="七天无理由。",
                content_type="faq",
                vectorize_status="done",
                vector_id="1",
            )
        )
        await session.commit()
        await insert_staging_rows(
            session,
            batch_no="qa_old",
            rows=[StagingDraft(source_ref=None, question="发票怎么开", answer="已开。")],
        )
        seeded = (await session.scalars(select(QaExtractionStaging))).one()
        await set_staging_status(session, [(seeded.id, "kept")])

    embedder = FakeEmbedder(
        {
            "退货政策是什么": [1.0, 0.0],
            "发票怎么开": [0.0, 1.0],
            " 退货政策是什么。": [0.6, 0.8],
            "发票 怎么开？": [0.6, 0.8],
        }
    )
    model = FakeStructuredModel(
        [
            QaExtraction(
                pairs=[
                    QaPair(question=" 退货政策是什么。", answer="七天无理由。"),
                    QaPair(question="发票 怎么开？", answer="已开。"),
                ]
            )
        ]
    )

    report = await mine_qa(
        limit=10,
        model=model,
        embedder=embedder,
        session_factory=sqlite_session_factory,
    )

    assert report.discarded == 2
    assert report.kept == 0
    statuses = dict(await _staging_statuses(sqlite_session_factory))
    # 入 staging 前 tool 会 strip 首尾空白，句中标点保留——归一化才去掉它们
    assert statuses["退货政策是什么。"] == "discarded"
    assert statuses["发票 怎么开？"] == "discarded"


@pytest.mark.asyncio
async def test_semantic_dedup_and_kept(sqlite_session_factory):
    await _seed_conversation(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        session.add(
            KnowledgeChunk(
                category="售后",
                questions="退货运费谁承担",
                answer="我们承担。",
                content_type="faq",
                vectorize_status="done",
                vector_id="1",
            )
        )
        await session.commit()

    embedder = FakeEmbedder(
        {
            "退货运费谁承担": [1.0, 0.0],
            "退货的运费谁出": [1.0, 0.0],
            "发票怎么开": [0.0, 1.0],
        }
    )
    model = FakeStructuredModel(
        [
            QaExtraction(
                pairs=[
                    QaPair(question="退货的运费谁出", answer="我们承担。"),
                    QaPair(question="发票怎么开", answer="确认收货后可开。"),
                ]
            )
        ]
    )

    report = await mine_qa(
        limit=10,
        model=model,
        embedder=embedder,
        session_factory=sqlite_session_factory,
    )

    assert report.kept == 1
    assert report.discarded == 1
    assert await _staging_statuses(sqlite_session_factory) == [
        ("退货的运费谁出", "discarded"),
        ("发票怎么开", "kept"),
    ]


@pytest.mark.asyncio
async def test_existing_questions_embedded_once(sqlite_session_factory):
    await _seed_conversation(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        session.add_all(
            [
                KnowledgeChunk(
                    category="售后",
                    questions="退货政策是什么",
                    answer="七天无理由。",
                    content_type="faq",
                    vectorize_status="done",
                    vector_id="1",
                ),
                KnowledgeChunk(
                    category="配送",
                    questions="运费多少",
                    answer="满 99 免运费。",
                    content_type="faq",
                    vectorize_status="done",
                    vector_id="2",
                ),
            ]
        )
        await session.commit()

    embedder = FakeEmbedder()
    model = FakeStructuredModel(
        [QaExtraction(pairs=[QaPair(question="新问题", answer="新答案")])]
    )

    await mine_qa(
        limit=10,
        model=model,
        embedder=embedder,
        session_factory=sqlite_session_factory,
    )

    assert set(embedder.calls[0]) == {"退货政策是什么", "运费多少"}
    assert embedder.calls[1] == ["新问题"]


@pytest.mark.asyncio
async def test_dry_run_writes_nothing_and_does_not_call_model(
    sqlite_session_factory,
):
    await _seed_conversation(sqlite_session_factory)
    await _seed_conversation(sqlite_session_factory)
    model = FakeStructuredModel([])
    embedder = FakeEmbedder()

    report = await mine_qa(
        dry_run=True,
        limit=10,
        model=model,
        embedder=embedder,
        session_factory=sqlite_session_factory,
    )

    assert model.calls == []
    assert embedder.calls == []
    assert report.conversations == 2
    assert await _staging_statuses(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_empty_pairs_writes_nothing(sqlite_session_factory):
    await _seed_conversation(sqlite_session_factory)
    model = FakeStructuredModel([QaExtraction()])

    report = await mine_qa(
        limit=10,
        model=model,
        embedder=FakeEmbedder(),
        session_factory=sqlite_session_factory,
    )

    assert report.extracted == 0
    assert await _staging_statuses(sqlite_session_factory) == []


@pytest.mark.asyncio
async def test_preview_transcripts_applies_same_filters(sqlite_session_factory):
    conversation_id = await _seed_conversation(sqlite_session_factory)
    async with sqlite_session_factory() as session:
        await insert_staging_rows(
            session,
            batch_no="qa_old",
            rows=[
                StagingDraft(
                    source_ref=f"conversation:{conversation_id}",
                    question="旧问题",
                    answer="旧答案",
                )
            ],
        )

    transcripts = await preview_transcripts(
        limit=10, session_factory=sqlite_session_factory
    )
    assert transcripts == []
