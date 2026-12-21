"""ch10 批处理：捞未归类低置信度问题 → 调推理服务 → 校验标签 → upsert 写表。

TopicWorker 与手动 CLI 共用 `classify_pending`，行为一致。
"""

from app.repositories.topic_classifications import (
    count_unclassified,
    list_unclassified,
    upsert_classifications,
)
from app.topics.client import TopicServiceError
from app.topics.taxonomy import validate_labels


async def classify_pending(session_factory, client, *, limit: int) -> tuple[int, int]:
    """归类至多 limit 条未归类问题；返回 `(written, remaining)`。"""
    async with session_factory() as session:
        rows = await list_unclassified(session, limit=limit)
    if not rows:
        async with session_factory() as session:
            return 0, await count_unclassified(session)

    texts = [row.raw_question for row in rows]
    label_lists = await client.classify(texts)
    if len(label_lists) != len(rows):
        raise TopicServiceError(
            f"推理服务返回条数 {len(label_lists)} 与输入 {len(rows)} 不一致"
        )
    validated = [
        (row.id, validate_labels(labels))
        for row, labels in zip(rows, label_lists)
    ]

    async with session_factory() as session:
        written = await upsert_classifications(session, validated)
        remaining = await count_unclassified(session)
    return written, remaining


async def classify_all_pending(
    session_factory,
    client,
    *,
    batch_size: int = 64,
    on_batch=None,
) -> tuple[int, int]:
    """循环归类所有未归类问题（忽略门槛）；返回 `(total_written, remaining)`。"""
    total = 0
    remaining = 0
    while True:
        written, remaining = await classify_pending(
            session_factory, client, limit=batch_size
        )
        if written == 0:
            break
        total += written
        if on_batch is not None:
            on_batch(written, remaining)
    return total, remaining
