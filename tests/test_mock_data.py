from mock_data.order import mock_order_facts, mock_order_timeline, tracking_no


def test_same_order_same_facts():
    assert mock_order_facts("1001") == mock_order_facts("1001")


def test_timeline_and_facts_are_consistent():
    facts = mock_order_facts("1001")
    timeline = mock_order_timeline("1001")
    assert facts["tracking_no"] == tracking_no("1001")
    assert facts["created_at"] == timeline.created_at
    assert facts["signed_at"] == timeline.signed_at
    assert facts["status"] == timeline.status


def test_created_at_is_before_first_trace():
    timeline = mock_order_timeline("1001")
    assert timeline.traces
    assert timeline.traces[0]["time"][:10] > timeline.created_at
