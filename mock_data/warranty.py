"""在保状态的确定性 mock（ch08 spec §10.2）。

口径：按品类给 12 个月保修，从签收日（未签收则下单日）起算；今天在保修
期内 → `IN_WARRANTY`，否则 `EXPIRED`。只返回内部码，翻人话由客服系统的
执行引擎 formatter 负责。
"""

from datetime import date, timedelta

from mock_data.order import mock_order_facts

_WARRANTY_DAYS = 365


def mock_warranty(order_id: str) -> dict:
    facts = mock_order_facts(order_id)
    start_text = facts["signed_at"] or facts["created_at"]
    start = date.fromisoformat(start_text)
    until = start + timedelta(days=_WARRANTY_DAYS)
    code = "IN_WARRANTY" if date.today() <= until else "EXPIRED"
    return {
        "order_id": order_id,
        "category": facts["category"],
        "warranty_code": code,
        "warranty_until": until.isoformat(),
    }
