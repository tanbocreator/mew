"""示例知识文档的哨兵。

这些不是「文档写得对不对」的测试——那是内容评审。这里钉的是构建与验收
依赖的**事实**：四份文档存在、运费数字还在、关键条款标记还在，以及两个
刻意的缺席：

- 「邮费」不许出现在文档里。验收 1 要证明的是「邮费是多少」能靠语义
  召回运费说明；文档自己写了「邮费」就退化成词面命中，验收失去意义。
- 「货到付款」不许出现，它是负样本，答成支持就是编造。
"""

from pathlib import Path

DOCS = Path("knowledge")


def _read(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def test_four_docs_exist():
    assert {p.name for p in DOCS.glob("*.md")} == {
        "退货政策.md",
        "配送与运费.md",
        "商品FAQ.md",
        "售后手册.md",
    }


def test_return_policy_contains_seven_day_and_refund_timing():
    text = _read("退货政策.md")
    assert ("7" in text or "七" in text) and "无理由" in text
    assert "退款" in text and "到账" in text


def test_shipping_doc_contains_fee_facts_and_avoids_postage_word():
    text = _read("配送与运费.md")
    assert "99" in text and "10" in text
    assert "运费" in text or "配送费" in text
    assert "邮费" not in text  # 让「邮费是多少」只能靠语义召回


def test_no_doc_mentions_cash_on_delivery():
    for path in DOCS.glob("*.md"):
        assert "货到付款" not in path.read_text(encoding="utf-8"), path.name


def test_manual_has_key_clause_marker_and_front_matter():
    text = _read("售后手册.md")
    assert "type: manual" in text
    assert "【关键条款】" in text
