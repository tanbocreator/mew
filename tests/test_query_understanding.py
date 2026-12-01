"""查询理解：改写成功路径、关键词清洗、fail-open 与超时。

不调真模型：FakeModel 只实现 `with_structured_output(...).ainvoke(...)`，
返回真实的 `QueryPlanDraft` 或抛异常。生产代码走的仍是 LangChain 的
结构化输出调用路径。
"""

import asyncio

import pytest

from app.rag.query_understanding import (
    QueryExpansionDraft,
    QueryPlan,
    QueryPlanDraft,
    build_expanded_queries,
    build_query_plan,
)


class FakeRunner:
    def __init__(self, owner):
        self.owner = owner

    async def ainvoke(self, messages):
        self.owner.messages = messages
        if self.owner.delay:
            await asyncio.sleep(self.owner.delay)
        if self.owner.exc is not None:
            raise self.owner.exc
        return self.owner.draft


class FakeModel:
    def __init__(self, draft=None, *, exc=None, delay=0.0):
        self.draft = draft
        self.exc = exc
        self.delay = delay
        self.messages = None
        self.schema = None
        self.method = None
        self.calls = 0

    def with_structured_output(self, schema, method=None):
        self.schema = schema
        self.method = method
        self.calls += 1
        return FakeRunner(self)


@pytest.mark.asyncio
async def test_empty_question_short_circuits():
    model = FakeModel()

    plan = await build_query_plan("   ", model=model)

    assert plan == QueryPlan("", [])
    assert model.calls == 0


@pytest.mark.asyncio
async def test_draft_is_converted_and_keywords_cleaned():
    model = FakeModel(
        QueryPlanDraft(
            canonical="退货运费谁承担",
            keywords=[
                "退货运费",
                "运费",
                "  ",
                "退货运费",
                "快递费",
                "寄回费用",
                "邮费",
                "物流费",
                "退费",
                "运费险",
                "快递",
            ],
        )
    )

    plan = await build_query_plan("退货的钱谁出", model=model)

    assert plan.canonical == "退货运费谁承担"
    # 去空、去重（保序）、截断到 8 个。
    assert plan.keywords == [
        "退货运费",
        "运费",
        "快递费",
        "寄回费用",
        "邮费",
        "物流费",
        "退费",
        "运费险",
    ]


@pytest.mark.asyncio
async def test_uses_function_calling_structured_output():
    model = FakeModel(QueryPlanDraft(canonical="邮费怎么算", keywords=["运费"]))

    await build_query_plan("邮费怎么算", model=model)

    assert model.schema is QueryPlanDraft
    assert model.method == "function_calling"


@pytest.mark.asyncio
async def test_model_failure_falls_back_to_original(caplog):
    model = FakeModel(exc=RuntimeError("上游 500"))

    with caplog.at_level("WARNING"):
        plan = await build_query_plan("邮费怎么算", model=model)

    assert plan == QueryPlan("邮费怎么算", [])
    assert "查询改写失败" in caplog.text


@pytest.mark.asyncio
async def test_empty_canonical_falls_back(caplog):
    model = FakeModel(QueryPlanDraft(canonical="  ", keywords=["运费"]))

    with caplog.at_level("WARNING"):
        plan = await build_query_plan("邮费怎么算", model=model)

    assert plan == QueryPlan("邮费怎么算", [])
    assert "空 canonical" in caplog.text


@pytest.mark.asyncio
async def test_timeout_falls_back():
    model = FakeModel(
        QueryPlanDraft(canonical="邮费怎么算", keywords=[]), delay=1.0
    )

    plan = await build_query_plan("邮费怎么算", model=model, timeout=0.01)

    assert plan == QueryPlan("邮费怎么算", [])


@pytest.mark.asyncio
async def test_expansion_keeps_original_first_and_dedupes():
    model = FakeModel(
        QueryExpansionDraft(
            queries=["退货运费谁出", "退货 运费", "退货运费谁出", "  "]
        )
    )

    queries = await build_expanded_queries("退货运费谁出", model=model)

    assert queries == ["退货运费谁出", "退货 运费"]


@pytest.mark.asyncio
async def test_expansion_caps_max_queries():
    model = FakeModel(QueryExpansionDraft(queries=["a", "b", "c", "d", "e"]))

    queries = await build_expanded_queries("原问题", model=model, max_queries=3)

    assert queries == ["原问题", "a", "b"]


@pytest.mark.asyncio
async def test_expansion_failure_falls_back(caplog):
    model = FakeModel(exc=RuntimeError("上游 500"))

    with caplog.at_level("WARNING"):
        queries = await build_expanded_queries("退货运费谁出", model=model)

    assert queries == ["退货运费谁出"]
    assert "扩写" in caplog.text


@pytest.mark.asyncio
async def test_expansion_timeout_falls_back():
    model = FakeModel(QueryExpansionDraft(queries=["a"]), delay=1.0)

    queries = await build_expanded_queries(
        "退货运费谁出", model=model, timeout=0.01
    )

    assert queries == ["退货运费谁出"]


@pytest.mark.asyncio
async def test_expansion_passes_order_summary_without_user_id():
    model = FakeModel(QueryExpansionDraft(queries=["a"]))
    order = {
        "order_id": "SO123456",
        "status": "已签收",
        "category": "宠物食品",
        "product": "全价冻干猫粮",
        "signed_at": "2026-11-20",
        "amount": 99.0,
        "user_id": "visitor-secret",
    }

    await build_expanded_queries("这单能退吗", order, model=model)

    text = model.messages[-1].content
    assert "SO123456" in text and "宠物食品" in text
    assert "visitor-secret" not in text


def test_expansion_schema_has_only_queries():
    assert set(QueryExpansionDraft.model_fields) == {"queries"}
