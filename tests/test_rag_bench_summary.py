"""评估聚合的哨兵：重排降级的记录不能冒充 hybrid_rerank 的数字。"""

from eval.run_rag_bench import RetrievalRecord, _summary

METRICS = {"r1": 1.0, "r3": 1.0, "r5": 1.0, "r10": 1.0, "mrr": 1.0}


def test_degraded_hybrid_rerank_excluded_from_metrics():
    items = [{"id": "A01", "bucket": "A_policy", "answerable": True}]
    records = {
        ("A01", "dense"): RetrievalRecord([], 100, dict(METRICS)),
        # 重排降级：hits 是 hybrid 顺序，指标必须留空，延迟照算。
        ("A01", "hybrid_rerank"): RetrievalRecord(
            [], 120, dict(METRICS), degraded=True
        ),
    }

    summary = _summary(records, items)

    assert summary["dense"]["n"] == 1
    assert summary["dense"]["mrr"] == 1.0
    assert summary["hybrid_rerank"]["n"] == 0
    assert summary["hybrid_rerank"]["mrr"] is None
    assert summary["hybrid_rerank"]["latency"] == 120
