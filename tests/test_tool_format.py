from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from app.tools.format import format_result
from app.tools.spec import spec_from_tool


@tool
def query_logistics(order_id: str) -> dict:
    """查物流。"""
    return {}


@tool
def query_warranty(order_id: str) -> dict:
    """查在保。"""
    return {}


@tool
def query_return_progress(order_id: str) -> dict:
    """查退货进度。"""
    return {}


def _spec(tool_obj, source: str):
    return spec_from_tool(tool_obj, source=source)


def test_logistics_formatter_translates_codes():
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={
            "structured_content": {
                "order_id": "1001",
                "tracking_no": "SF123",
                "traces": [
                    {"time": "2026-12-01 08:00", "status_code": "PICKED_UP"}
                ],
            }
        },
    )
    text = format_result(_spec(query_logistics, "mcp:logistics"), message)
    assert "SF123" in text and "已揽收" in text
    assert "PICKED_UP" not in text


def test_logistics_formatter_parses_fastmcp_text_blocks():
    message = ToolMessage(
        content=[
            {
                "type": "text",
                "text": (
                    '{"order_id": "1001", "tracking_no": "SF123", '
                    '"traces": [{"time": "2026-12-01 08:00", '
                    '"status_code": "SIGNED"}]}'
                ),
            }
        ],
        tool_call_id="c1",
    )
    text = format_result(_spec(query_logistics, "mcp:logistics"), message)
    assert "SF123" in text and "已签收" in text
    assert "SIGNED" not in text


def test_warranty_formatter_translates_codes():
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={
            "structured_content": {
                "order_id": "1001",
                "category": "宠物食品",
                "warranty_code": "IN_WARRANTY",
                "warranty_until": "2027-03-01",
            }
        },
    )
    text = format_result(_spec(query_warranty, "mcp:after_sales"), message)
    assert "宠物食品" in text and "在保" in text and "2027-03-01" in text
    assert "IN_WARRANTY" not in text


def test_return_progress_formatter_translates_codes():
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={
            "structured_content": {
                "order_id": "1001",
                "return_no": "R1001",
                "stage_code": "REVIEWING",
                "submitted_at": "2026-12-02",
                "updated_at": "2026-12-04",
            }
        },
    )
    text = format_result(
        _spec(query_return_progress, "mcp:after_sales"), message
    )
    assert "R1001" in text and "审核中" in text
    assert "REVIEWING" not in text


def test_default_formatter_keeps_chinese():
    message = ToolMessage(
        content="",
        tool_call_id="c1",
        artifact={"structured_content": {"名称": "猫粮"}},
    )
    text = format_result(_spec(query_logistics, "mcp:new_server"), message)
    # query_logistics 有专用 formatter；这里换一个未注册的名字测默认路径
    @tool
    def unknown_tool(x: str) -> dict:
        """未注册 formatter 的新工具。"""
        return {}

    text = format_result(_spec(unknown_tool, "mcp:new_server"), message)
    assert "猫粮" in text
    assert "\\u732b" not in text
