"""FAQ 仓储：关键词检索与 LIKE 通配符转义。

直连 SQLite 内存库跑同一套 ORM 模型（与 conversations / messages
仓储同一规矩）。% 与 _ 是 LIKE 的通配符，用户输入里的这两个字符
必须当字面量处理——不转义的话「满减 20%」会把全表都命中。
"""

from pathlib import Path

import pytest

from app.models import Faq
from app.repositories.faq import list_all, search_by_keyword


async def _insert_faq(session, *, question, answer, category) -> None:
    session.add(Faq(question=question, answer=answer, category=category))
    await session.commit()


@pytest.mark.asyncio
async def test_search_escapes_like_wildcards(sqlite_session):
    """用户输入里的 % 必须当字面量，否则「减 20% 怎么算」会命中全表。"""
    await _insert_faq(sqlite_session, question="满减怎么算", answer="满 100 减 20", category="支付")
    await _insert_faq(sqlite_session, question="退货政策", answer="七天无理由", category="售后")
    hits = await search_by_keyword(sqlite_session, "满减 20%", limit=5)
    assert hits == []


@pytest.mark.asyncio
async def test_search_matches_question_and_answer(sqlite_session):
    """question 与 answer 任一列包含关键词都算命中（spec §6 工具契约）。"""
    await _insert_faq(
        sqlite_session,
        question="退货政策是什么",
        answer="签收后七天内可无理由退货",
        category="售后",
    )
    await _insert_faq(
        sqlite_session,
        question="优惠券怎么领",
        answer="领券中心每天 10 点发放",
        category="支付",
    )
    await _insert_faq(
        sqlite_session, question="怎么退款", answer="订单详情页申请售后", category="售后"
    )
    # answer 列命中
    hits = await search_by_keyword(sqlite_session, "七天")
    assert [h.question for h in hits] == ["退货政策是什么"]
    # question 列命中
    hits = await search_by_keyword(sqlite_session, "优惠券")
    assert [h.question for h in hits] == ["优惠券怎么领"]
    # _ 同样是通配符，必须按字面量处理：「怎么_款」不该命中「怎么退款」
    hits = await search_by_keyword(sqlite_session, "怎么_款")
    assert hits == []
    # % 同上：「怎么%款」不转义的话 % 会吞掉中间的「退」直接命中
    hits = await search_by_keyword(sqlite_session, "怎么%款")
    assert hits == []


@pytest.mark.asyncio
async def test_search_is_limited(sqlite_session):
    """默认只回 3 条，limit 参数按传的来；命中条目是 FaqHit 三元组。"""
    for i in range(5):
        await _insert_faq(
            sqlite_session, question=f"发货时间问题{i}", answer="48 小时内发出", category="物流"
        )
    hits = await search_by_keyword(sqlite_session, "发货时间")
    assert len(hits) == 3
    assert all(h.answer == "48 小时内发出" for h in hits)
    hits = await search_by_keyword(sqlite_session, "发货时间", limit=1)
    assert len(hits) == 1


@pytest.mark.asyncio
async def test_search_empty_keyword_returns_nothing(sqlite_session):
    """空关键词拼出来是 %%，会命中全表——宁可空手而归，不能随便塞答案。"""
    await _insert_faq(
        sqlite_session, question="满减怎么算", answer="满 100 减 20", category="支付"
    )
    assert await search_by_keyword(sqlite_session, "") == []


@pytest.mark.asyncio
async def test_list_all_returns_rows_in_id_order(sqlite_session):
    """构建知识库要按 id 顺序把 FAQ 全量读出来，顺序必须稳定。"""
    await _insert_faq(sqlite_session, question="问1", answer="答1", category="售后")
    await _insert_faq(sqlite_session, question="问2", answer="答2", category="支付")
    hits = await list_all(sqlite_session)
    assert [h.question for h in hits] == ["问1", "问2"]


def test_seed_contains_return_policy_and_lacks_shipping_fee():
    """验收 2/3 依赖这份数据的两个性质，写成断言免得被未来的编辑手滑改掉。"""
    text = Path("sql/02_seed.sql").read_text(encoding="utf-8")
    assert "退货政策" in text
    assert "邮费" not in text and "运费" not in text
