"""按意图汇总 token 花销：根 span metadata.intent + GENERATION usage 归并。"""

from scripts.cost_by_intent import aggregate_by_intent, format_table


def test_aggregate_joins_root_intent_with_generation_usage():
    obs = [
        {
            "traceId": "t1",
            "type": "SPAN",
            "isRootObservation": True,
            "parentObservationId": None,
            "metadata": {"intent": "物流"},
        },
        {
            "traceId": "t1",
            "type": "GENERATION",
            "isRootObservation": False,
            "parentObservationId": "s1",
            "usageDetails": {"input": 10, "output": 5, "total": 15},
            "totalCost": 0.02,
        },
        {
            "traceId": "t1",
            "type": "GENERATION",
            "isRootObservation": False,
            "parentObservationId": "s2",
            "usageDetails": {"input": 20, "output": 10},
            "totalCost": None,
        },
        {
            "traceId": "t2",
            "type": "SPAN",
            "isRootObservation": True,
            "parentObservationId": None,
            "metadata": {},
        },
        {
            "traceId": "t2",
            "type": "GENERATION",
            "isRootObservation": False,
            "parentObservationId": "s3",
            "usageDetails": {"input": 7, "output": 3},
        },
    ]
    rows = aggregate_by_intent(obs)
    by = {r["intent"]: r for r in rows}
    assert by["物流"]["traces"] == 1
    assert by["物流"]["input_tokens"] == 30
    assert by["物流"]["output_tokens"] == 15
    assert by["物流"]["total_tokens"] == 45
    assert by["物流"]["cost"] == 0.02
    assert by["物流"]["avg_total_tokens"] == 45.0
    assert by["未知"]["total_tokens"] == 10
    assert rows[0]["intent"] == "物流"
    assert "物流" in format_table(rows)


def test_aggregate_counts_traces_per_intent_and_sorts():
    obs = [
        {
            "traceId": "t1",
            "type": "SPAN",
            "isRootObservation": True,
            "metadata": {"intent": "闲聊"},
        },
        {
            "traceId": "t1",
            "type": "GENERATION",
            "parentObservationId": "s1",
            "usageDetails": {"input": 1, "output": 1},
        },
        {
            "traceId": "t2",
            "type": "SPAN",
            "isRootObservation": True,
            "metadata": {"intent": "闲聊"},
        },
        {
            "traceId": "t2",
            "type": "GENERATION",
            "parentObservationId": "s2",
            "usageDetails": {"input": 3, "output": 1},
        },
        {
            "traceId": "t3",
            "type": "SPAN",
            "isRootObservation": True,
            "metadata": {"intent": "商品咨询"},
        },
        {
            "traceId": "t3",
            "type": "GENERATION",
            "parentObservationId": "s3",
            "usageDetails": {"input": 50, "output": 50},
        },
    ]
    rows = aggregate_by_intent(obs)
    assert rows[0]["intent"] == "商品咨询"
    chat = {r["intent"]: r for r in rows}["闲聊"]
    assert chat["traces"] == 2
    assert chat["total_tokens"] == 6
    assert chat["avg_total_tokens"] == 3.0
