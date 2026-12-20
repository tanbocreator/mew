"""ch10 确定性清洗规则：脱敏与格式规范化。"""

from app.topics.text_clean import clean_rules


def test_masks_pii():
    assert clean_rules("联系我 13800138000") == "联系我 [手机号]"
    out = clean_rules(
        "邮箱 a.b@example.com，身份证 11010519491231002X，卡号 6222020200112233445"
    )
    assert "[邮箱]" in out and "[身份证号]" in out and "[银行卡号]" in out
    assert clean_rules("订单 1001 能退吗") == "订单 [订单号] 能退吗"
    assert clean_rules("单号 12345678 帮我查下") == "单号 [订单号] 帮我查下"


def test_normalizes_format():
    assert clean_rules("ＡＢＣ１２３") == "ABC123"
    assert clean_rules("a\u200bb  c\n d") == "ab c d"
    assert clean_rules("  买大了想退  ") == "买大了想退"


def test_idempotent_and_no_false_positive():
    samples = ["买大了想退", "订单 1001 能退吗", "联系 13800138000", "发票抬头怎么填？"]
    for s in samples:
        once = clean_rules(s)
        assert clean_rules(once) == once
    assert clean_rules("买大了想退") == "买大了想退"
