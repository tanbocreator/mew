"""退货进度的确定性 mock（ch08 spec §10.2）。

按订单号播种出 5 档之一，日期落在签收/下单之后；只返回内部码，翻人话
由客服系统的执行引擎 formatter 负责。
"""

from datetime import date, timedelta

from mock_data.order import mock_order_facts, rng_for

STAGES = ("APPLIED", "REVIEWING", "RECEIVED", "REFUNDING", "COMPLETED")


def mock_return_progress(order_id: str) -> dict:
    facts = mock_order_facts(order_id)
    rng = rng_for("return_flow", order_id)
    stage = STAGES[rng.randint(0, len(STAGES) - 1)]
    base_text = facts["signed_at"] or facts["created_at"]
    base = date.fromisoformat(base_text)
    submitted = base + timedelta(days=rng.randint(1, 5))
    updated = submitted + timedelta(days=rng.randint(0, 7))
    return {
        "order_id": order_id,
        "return_no": f"R{order_id}",
        "stage_code": stage,
        "submitted_at": submitted.isoformat(),
        "updated_at": updated.isoformat(),
    }
