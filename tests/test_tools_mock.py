"""三个 mock 工具：签名干净、数据确定、描述可读。

这个文件里最要紧的不是"函数算得对不对"（它是 mock，没有对不对），
而是**它交给模型的那份 JSON Schema 长什么样**——那份 schema 就是 Prompt，
多一个字段模型就多一个编值的机会。
"""

import json

import pytest

from app.tools import ALL_TOOLS, TOOLS_BY_NAME
from app.tools.order import list_orders_for_user, lookup_order
from app.tools.runner import run_tool

# 每个 mock 工具**允许**出现在 JSON Schema 里的形参，一个不多一个不少。
EXPECTED_PARAMS = {
    "query_order": {"order_id"},
    "query_product": {"product_id"},
    "query_logistics": {"order_id"},
}


def _call(name: str, args: dict) -> dict:
    """按 OpenAI 线格式造一个 tool_call，和模型真给的长得一样。"""
    return {"name": name, "args": args, "id": f"call_{name}", "type": "tool_call"}


async def _content(name: str, args: dict) -> dict:
    """跑一遍工具并把回灌给模型的内容解析出来。"""
    outcome = await run_tool(TOOLS_BY_NAME[name], _call(name, args))
    assert outcome.ok is True, outcome.content
    return json.loads(outcome.content)


@pytest.mark.parametrize("name", sorted(EXPECTED_PARAMS))
def test_tool_schemas_expose_only_business_params(name: str) -> None:
    """spec §5.3：形参就是送给模型的 JSON Schema，一个依赖都不许混进去。

    断言写成集合**相等**而不是"包含 order_id"：将来谁往签名里塞一个
    `session`，包含式断言照样绿，而模型已经开始给这个参数编值了。
    """
    properties = TOOLS_BY_NAME[name].args_schema.model_json_schema()["properties"]
    assert set(properties) == EXPECTED_PARAMS[name]


@pytest.mark.parametrize("tool", ALL_TOOLS, ids=lambda t: t.name)
def test_every_tool_has_a_description(tool) -> None:
    """docstring 会变成 JSON Schema 的 description。

    漏了它就是"这个工具对模型不可见"——模型不会调一个自己不知道干什么的
    工具，而失败长得像"模型偶尔不聪明"，极难查。
    """
    assert (tool.description or "").strip()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,args",
    [
        ("query_order", {"order_id": "A20261016001"}),
        ("query_product", {"product_id": "P10086"}),
        ("query_logistics", {"order_id": "A20261016001"}),
    ],
)
async def test_mock_tools_are_stable_for_same_input(name: str, args: dict) -> None:
    """同一个入参两次调用，结果必须一模一样。

    模型在一轮里可能同时调 query_order 和 query_logistics，也可能用户只是
    把同一句话问了两遍。答案对不上，用户当场就能看出这是编的——mock 是假的，
    但不能是**随机**的。
    """
    first = await run_tool(TOOLS_BY_NAME[name], _call(name, args))
    second = await run_tool(TOOLS_BY_NAME[name], _call(name, args))
    assert first.content == second.content


@pytest.mark.asyncio
async def test_mock_tools_vary_by_input() -> None:
    """反过来：换了入参就得换答案。

    少了这条，一个"永远返回同一份数据"的退化 mock 也能让上面那条稳定测试绿，
    而演示时用户换了订单号还是看到同一份物流，比不稳定更难看。
    """
    a = await _content("query_order", {"order_id": "A20261016001"})
    b = await _content("query_order", {"order_id": "B20261016002"})
    assert a != b


@pytest.mark.asyncio
async def test_tracking_no_is_not_a_degenerate_sequence() -> None:
    """单号里的数字不能全一样。

    这条是真被咬过的：随机流建在生成式里面，每轮都用同一个种子重新播种，
    摇出来是 `SF444444444444`。而上面那条"同入参同结果"照样绿——它确实稳定，
    稳定地错。**稳定性测试抓不出退化的常量。**
    """
    no = (await _content("query_order", {"order_id": "A20261016001"}))["tracking_no"]
    assert no.startswith("SF")
    assert len(set(no[2:])) >= 4  # 12 位里至少 4 个不同的数字


@pytest.mark.asyncio
async def test_order_and_logistics_agree_on_tracking_no() -> None:
    """两个工具对同一个订单号必须给出同一个快递单号。

    它们各自独立播种会得到两个不同的单号，而模型有可能在同一轮里把两个都调了
    ——用户拿着两份对不上的数据来问，这锅得我们背。
    """
    order = await _content("query_order", {"order_id": "A20261016001"})
    logistics = await _content("query_logistics", {"order_id": "A20261016001"})
    assert order["tracking_no"] == logistics["tracking_no"]


@pytest.mark.asyncio
async def test_logistics_traces_are_ordered_in_time() -> None:
    """轨迹按时间递增，且都是过去的时间。

    时间倒流的轨迹会让模型在回答里露馅（"已在 10:00 签收，将于 12:00 派送"）。
    """
    traces = (await _content("query_logistics", {"order_id": "A20261016001"}))["traces"]
    assert len(traces) >= 2
    times = [t["time"] for t in traces]
    assert times == sorted(times)


@pytest.mark.asyncio
async def test_order_and_logistics_dates_are_consistent() -> None:
    """订单与物流必须共用同一条时间线。

    之前的 mock 各自播种：订单可能 11-26 下单，物流却 11-23 已签收，模型会
    在回答里主动指出矛盾（ch05 验收实测）。现在 created_at 必须早于第一条
    轨迹；状态=已签收时 signed_at 必须等于最后一条「已签收」的日期。
    """
    for order_id in (
        "A20261016001",
        "B20261016002",
        "C20261016003",
        "X0",
        "X1",
        "X2",
    ):
        order = lookup_order(order_id)
        logistics = await _content("query_logistics", {"order_id": order_id})
        traces = logistics["traces"]

        assert traces, order_id
        assert order["created_at"] <= traces[0]["time"][:10], order_id
        if order["status"] == "已签收":
            assert traces[-1]["status"] == "已签收", order_id
            assert order["signed_at"] == traces[-1]["time"][:10], order_id
        else:
            assert order["signed_at"] is None, order_id


@pytest.mark.asyncio
async def test_lookup_order_agrees_with_query_order():
    order = lookup_order("A20261016001")
    tool = await _content("query_order", {"order_id": "A20261016001"})
    for key in (
        "order_id",
        "status",
        "amount",
        "created_at",
        "signed_at",
        "category",
        "product",
        "tracking_no",
    ):
        assert order[key] == tool[key]


def test_lookup_order_signed_at_only_when_signed():
    statuses = set()
    for index in range(40):
        order = lookup_order(f"X{index}")
        statuses.add(order["status"])
        assert (order["signed_at"] is not None) == (order["status"] == "已签收")
    assert "已签收" in statuses, "样本里必须出现已签收，否则只测了 None 分支"


def test_list_orders_for_user_is_deterministic_unique_and_consistent():
    first = list_orders_for_user("visitor-1")
    second = list_orders_for_user("visitor-1")
    other = list_orders_for_user("visitor-2")

    assert first == second
    assert first != other
    assert len(first) == 3
    assert len({item["order_id"] for item in first}) == 3
    for item in first:
        assert item == lookup_order(item["order_id"])


def test_order_helpers_are_not_model_tools():
    assert "lookup_order" not in TOOLS_BY_NAME
    assert "list_orders_for_user" not in TOOLS_BY_NAME
