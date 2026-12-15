from mock_data.order import mock_order_facts
from mock_data.return_flow import mock_return_progress
from mock_data.warranty import mock_warranty
from mcp_servers.after_sales import query_return_progress, query_warranty
from mcp_servers.logistics import query_logistics

STAGES = {"APPLIED", "REVIEWING", "RECEIVED", "REFUNDING", "COMPLETED"}
TRACE_CODES = {
    "PICKED_UP",
    "SORTING",
    "IN_TRANSIT",
    "DELIVERING",
    "SIGNED",
}


def test_logistics_matches_order_timeline():
    data = query_logistics("1001")
    facts = mock_order_facts("1001")
    assert data["tracking_no"] == facts["tracking_no"]
    assert data["traces"][-1]["status_code"] in TRACE_CODES
    assert query_logistics("1001") == query_logistics("1001")


def test_warranty_is_deterministic_and_coded():
    a = query_warranty("1001")
    assert a == query_warranty("1001")
    assert a["warranty_code"] in {"IN_WARRANTY", "EXPIRED"}
    assert a["category"] == mock_order_facts("1001")["category"]


def test_warranty_matches_mock_source():
    assert mock_warranty("1001") == query_warranty("1001")


def test_return_progress_is_deterministic_and_coded():
    a = query_return_progress("1001")
    assert a == query_return_progress("1001")
    assert a["stage_code"] in STAGES
    assert a["return_no"].startswith("R")
    assert a == mock_return_progress("1001")
