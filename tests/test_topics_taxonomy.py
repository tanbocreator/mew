"""ch10 17 类权威类目表：顺序、边界说明、标签校验与预测后处理。"""

import pytest

from app.topics.taxonomy import (
    LABELS,
    TAXONOMY,
    predict_labels,
    render_taxonomy,
    to_multihot,
    validate_labels,
)

EXPECTED = [
    "退换货", "物流", "尺码", "发票", "质量问题", "运费", "优惠活动", "价保",
    "支付", "订单修改", "库存补货", "商品信息", "保修维修", "账号", "会员积分",
    "评价", "其他",
]


def test_taxonomy_order_and_boundaries():
    assert list(LABELS) == EXPECTED
    assert all(c.boundary.strip() for c in TAXONOMY)


def test_near_neighbour_boundaries():
    b = {c.name: c.boundary for c in TAXONOMY}
    assert "修" in b["保修维修"] and "退" in b["退换货"]
    assert "钱" in b["运费"] and "货" in b["物流"]
    assert "补差价" in b["价保"]
    assert "券" in b["优惠活动"] and "满减" in b["优惠活动"]


def test_validate_labels_normalizes_and_rejects():
    assert validate_labels(["尺码", "退换货", "尺码"]) == ["退换货", "尺码"]
    assert validate_labels(["其他"]) == ["其他"]
    for bad in ([], ["不存在"], ["退换货", "其他"]):
        with pytest.raises(ValueError):
            validate_labels(bad)


def test_predict_labels_rules():
    probs = {name: 0.1 for name in LABELS}
    probs["退换货"] = 0.9
    probs["尺码"] = 0.8
    assert predict_labels(probs) == ["退换货", "尺码"]

    low = {name: 0.1 for name in LABELS}
    low["物流"] = 0.4
    low["评价"] = 0.35
    assert predict_labels(low) == ["物流"]

    both = {name: 0.1 for name in LABELS}
    both["其他"] = 0.9
    both["运费"] = 0.8
    assert predict_labels(both) == ["运费"]

    only_other = {name: 0.1 for name in LABELS}
    only_other["其他"] = 0.9
    assert predict_labels(only_other) == ["其他"]

    with pytest.raises(ValueError):
        predict_labels({})


def test_to_multihot_and_render():
    assert to_multihot(["退换货", "其他"]) == [1.0] + [0.0] * 15 + [1.0]
    text = render_taxonomy()
    assert all(name in text for name in EXPECTED)
