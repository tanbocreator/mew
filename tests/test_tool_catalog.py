import json

import pytest
from langchain_core.tools import tool

from app.tools import catalog as catalog_mod
from app.tools.catalog import catalog
from app.tools.mcp_client import set_mcp_client_for_tests

pytestmark = pytest.mark.real_catalog_refresh


@tool
def query_tracking(order_id: str) -> dict:
    """查物流轨迹（临时假工具，避免与内置 query_logistics 撞名）。"""
    return {"order_id": order_id}


@tool
def query_logistics(order_id: str) -> dict:
    """查物流（ch08 起由 MCP 接管这个名字）。"""
    return {"order_id": order_id}


@tool
def query_warranty(order_id: str) -> dict:
    """查在保。"""
    return {"order_id": order_id}


class FakeClient:
    def __init__(self, by_server):
        self.by_server = by_server
        self.calls = 0

    async def get_tools(self, *, server_name=None):
        self.calls += 1
        result = self.by_server[server_name]
        if isinstance(result, Exception):
            raise result
        return list(result)


@pytest.fixture(autouse=True)
def _reset():
    catalog.reset_for_tests()
    yield
    catalog.reset_for_tests()
    set_mcp_client_for_tests(None)


@pytest.mark.asyncio
async def test_refresh_adds_mcp_tools_with_source_and_permission():
    set_mcp_client_for_tests(
        FakeClient(
            {
                "logistics": [query_tracking],
                "after_sales": [query_warranty],
            }
        )
    )
    await catalog.refresh()
    logistic = catalog.get("query_tracking")
    assert logistic is not None
    assert logistic.source == "mcp:logistics"
    assert logistic.permission == "read"
    assert catalog.get("query_warranty").source == "mcp:after_sales"


@pytest.mark.asyncio
async def test_mcp_takes_over_query_logistics_name():
    set_mcp_client_for_tests(
        FakeClient({"logistics": [query_logistics], "after_sales": []})
    )
    await catalog.refresh()
    spec = catalog.get("query_logistics")
    assert spec is not None
    assert spec.source == "mcp:logistics"


@pytest.mark.asyncio
async def test_failure_keeps_last_known_good():
    set_mcp_client_for_tests(
        FakeClient(
            {
                "logistics": [query_tracking],
                "after_sales": RuntimeError("down"),
            }
        )
    )
    await catalog.refresh()
    assert catalog.get("query_tracking") is not None
    catalog._last_refresh = 0.0  # 模拟过了 0.5s 合流窗口
    set_mcp_client_for_tests(
        FakeClient(
            {
                "logistics": RuntimeError("down"),
                "after_sales": [query_warranty],
            }
        )
    )
    await catalog.refresh()
    assert catalog.get("query_tracking") is not None
    assert catalog.get("query_warranty") is not None


@pytest.mark.asyncio
async def test_duplicate_name_is_skipped():
    @tool
    def query_order(order_id: str) -> dict:
        """与内置重名。"""
        return {}

    set_mcp_client_for_tests(
        FakeClient({"logistics": [query_order], "after_sales": []})
    )
    await catalog.refresh()
    assert catalog.get("query_order").source == "builtin"


@pytest.mark.asyncio
async def test_snapshot_is_json_serializable():
    set_mcp_client_for_tests(
        FakeClient({"logistics": [query_tracking], "after_sales": []})
    )
    await catalog.refresh()
    json.dumps(catalog.snapshot(), ensure_ascii=False)


@pytest.mark.asyncio
async def test_refresh_coalesces_within_half_second():
    client = FakeClient({"logistics": [query_tracking], "after_sales": []})
    set_mcp_client_for_tests(client)
    await catalog.refresh()
    first_calls = client.calls
    await catalog.refresh()
    assert client.calls == first_calls
