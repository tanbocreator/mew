"""指代消解与 Query 改写：透传、历史补全、订单号 grounding 与 fail-open。

不调真模型：FakeModel 只实现 `with_structured_output(...).ainvoke(...)`，
返回真实的 `QueryUnderstandingDraft` 或抛异常；生产代码走的仍是 LangChain
的结构化输出调用路径。
"""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.understanding import (
    QueryUnderstandingDraft,
    resolve_query,
)
from app.config import settings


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
async def test_passthrough_when_model_returns_same():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="退货政策是什么"))

    result = await resolve_query("退货政策是什么", [], model=model)

    assert result.resolved_query == "退货政策是什么"
    assert result.order_id is None and result.needs_order is False


@pytest.mark.asyncio
async def test_history_is_rendered_and_sent():
    model = FakeModel(
        QueryUnderstandingDraft(
            resolved_query="订单 1001 能退吗",
            order_id="1001",
            needs_order=True,
        )
    )
    history = [HumanMessage("订单 1001 的物流到哪了"), AIMessage("运输中")]

    result = await resolve_query("这个能退吗", history, model=model)

    text = model.messages[-1].content
    assert "订单 1001 的物流到哪了" in text and "客服" in text
    assert result.order_id == "1001" and result.needs_order is True


@pytest.mark.asyncio
async def test_history_text_and_summary_are_rendered():
    model = FakeModel(
        QueryUnderstandingDraft(
            resolved_query="订单 1001 能退吗",
            order_id="1001",
            needs_order=True,
        )
    )

    result = await resolve_query(
        "这个能退吗",
        history_text="用户：订单 1001 到哪了",
        summary="第1段：用户报过订单 1001，要求退款",
        model=model,
    )

    text = model.messages[-1].content
    assert "第1段：用户报过订单 1001，要求退款" in text
    assert "用户：订单 1001 到哪了" in text
    assert result.order_id == "1001" and result.needs_order is True


@pytest.mark.asyncio
async def test_history_filters_tool_messages_and_tool_calls():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="能退吗"))
    history = [
        HumanMessage("旧问题"),
        AIMessage("", tool_calls=[{"name": "query_order", "args": {}, "id": "c1"}]),
        ToolMessage("工具返回的秘密内容", tool_call_id="c1"),
        AIMessage("旧回答"),
    ]

    await resolve_query("这个能退吗", history, model=model)

    text = model.messages[-1].content
    assert "旧问题" in text and "旧回答" in text
    assert "工具返回的秘密内容" not in text
    assert "query_order" not in text


@pytest.mark.asyncio
async def test_history_is_capped(monkeypatch):
    monkeypatch.setattr(settings, "coreference_history_messages", 2)
    model = FakeModel(QueryUnderstandingDraft(resolved_query="能退吗"))
    history = [
        HumanMessage("第一轮"),
        AIMessage("第一答"),
        HumanMessage("第二轮"),
        AIMessage("第二答"),
    ]

    await resolve_query("这个能退吗", history, model=model)

    text = model.messages[-1].content
    assert "第一轮" not in text and "第一答" not in text
    assert "第二轮" in text and "第二答" in text


@pytest.mark.asyncio
async def test_ungrounded_order_id_is_discarded(caplog):
    model = FakeModel(
        QueryUnderstandingDraft(
            resolved_query="订单 9999 能退吗",
            order_id="9999",
            needs_order=True,
        )
    )

    with caplog.at_level("WARNING"):
        result = await resolve_query("这个能退吗", [], model=model)

    # 只丢弃幻觉订单号；问题本身仍然需要一张具体订单（「这个能退吗」），
    # needs_order 保留模型判断，后续才会弹订单选择器。
    assert result.order_id is None and result.needs_order is True
    assert "订单号" in caplog.text


@pytest.mark.asyncio
async def test_grounded_order_id_is_kept():
    model = FakeModel(
        QueryUnderstandingDraft(
            resolved_query="订单 1001 能退吗",
            order_id="1001",
            needs_order=True,
        )
    )

    result = await resolve_query("订单 1001 能退吗", [], model=model)

    assert result.order_id == "1001" and result.needs_order is True


@pytest.mark.asyncio
async def test_selected_order_hint_is_forced():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="能退吗"))

    result = await resolve_query(
        "这个能退吗", [], model=model, selected_order_id="SO123456"
    )

    assert result.order_id == "SO123456" and result.needs_order is True
    assert "SO123456" in result.resolved_query


@pytest.mark.asyncio
async def test_selected_hint_fail_open_keeps_order():
    model = FakeModel(exc=RuntimeError("上游挂了"))

    result = await resolve_query(
        "这个能退吗", [], model=model, selected_order_id="SO123456"
    )

    assert result.order_id == "SO123456" and result.needs_order is True
    assert "SO123456" in result.resolved_query


@pytest.mark.asyncio
async def test_empty_resolved_falls_back_to_question():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="  "))

    result = await resolve_query("退货政策是什么", [], model=model)

    assert result.resolved_query == "退货政策是什么"


@pytest.mark.asyncio
async def test_timeout_falls_back():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="x"), delay=1.0)

    result = await resolve_query(
        "退货政策是什么", [], model=model, timeout=0.01
    )

    assert result.resolved_query == "退货政策是什么"


@pytest.mark.asyncio
async def test_keywords_are_cleaned():
    model = FakeModel(
        QueryUnderstandingDraft(
            resolved_query="退货运费谁出",
            keywords=["退货运费", "  ", "退货运费", "运费"]
            + [f"词{i}" for i in range(10)],
        )
    )

    result = await resolve_query("退货的钱谁出", [], model=model)

    assert result.keywords[:3] == ["退货运费", "运费", "词0"]
    assert len(result.keywords) == 8


@pytest.mark.asyncio
async def test_uses_function_calling_structured_output():
    model = FakeModel(QueryUnderstandingDraft(resolved_query="能退吗"))

    await resolve_query("这个能退吗", [], model=model)

    assert model.schema is QueryUnderstandingDraft
    assert model.method == "function_calling"
