"""ch10 批处理：捞未归类低置信度问题 → 调推理服务 → 校验标签 → upsert 写表。

TopicWorker 与手动 CLI 共用 `classify_pending`，行为一致。

发送前统一做防御：清洗并按 `MAX_TEXT_CHARS` 截断、单批不超过 `MAX_BATCH_SIZE`。
清洗后为空的行（纯空白/零宽字符）不送服务，直接确定性归为「其他」——否则一条
中毒行会让服务返 400、整批永远重试。
"""

from app.repositories.topic_classifications import (
    count_unclassified,
    list_unclassified,
    upsert_classifications,
)
from app.topics.client import TopicServiceError
from app.topics.taxonomy import OTHER, validate_labels
from app.topics.text_clean import MAX_BATCH_SIZE, MAX_TEXT_CHARS, clean_rules


async def classify_pending(session_factory, client, *, limit: int) -> tuple[int, int]:
    """归类至多 limit 条未归类问题；返回 `(written, remaining)`。"""
    effective_limit = max(1, min(int(limit), MAX_BATCH_SIZE))
    async with session_factory() as session:
        rows = await list_unclassified(session, limit=effective_limit)
    if not rows:
        async with session_factory() as session:
            return 0, await count_unclassified(session)

    prepared: list[tuple[int, str]] = []
    for row in rows:
        cleaned = clean_rules(str(row.raw_question or ""))[:MAX_TEXT_CHARS].strip()
        prepared.append((row.id, cleaned))

    service_items = [(row_id, text) for row_id, text in prepared if text]
    label_by_id: dict[int, list[str]] = {
        row_id: [OTHER] for row_id, text in prepared if not text
    }
    if service_items:
        label_lists = await client.classify(
            [text for _, text in service_items]
        )
        if len(label_lists) != len(service_items):
            raise TopicServiceError(
                f"推理服务返回条数 {len(label_lists)} 与输入 {len(service_items)} 不一致"
            )
        for (row_id, _), labels in zip(service_items, label_lists):
            label_by_id[row_id] = validate_labels(labels)

    # 按池内 id 顺序校验整理（validate_labels 已在上方全部跑过）
    validated = [(row_id, label_by_id[row_id]) for row_id, _ in prepared]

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
