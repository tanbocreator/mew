"""示例知识文档的哨兵。

这些不是「文档写得对不对」的测试——那是内容评审。这里钉的是构建与验收
依赖的**事实**：九份文档存在、型号参数还在、运费数字还在、关键条款标记
还在，以及两个刻意的缺席：

- 「邮费」不许出现在 `配送与运费.md`。验收 1 要证明的是「邮费是多少」
  能靠语义召回运费说明；这份文档自己写了「邮费」就退化成词面命中。
  2026-11-11 用户补充的 `product-faq.md` 里有「邮费即运费」一句，词面
  命中因此并非全库缺席，但 A01 的主证据仍来自 `配送与运费.md`。
- 负例题的题面词不许出现，其中以「货到付款」为代表。它们答成支持就是
  编造——「库里没有」不能被我们自己写没。
"""

from pathlib import Path

DOCS = Path("knowledge")


def _read(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def test_all_docs_exist():
    """五份原始文档 + 2026-11-11 用户补充的四份，一个都不能少。"""
    required = {
        "退货政策.md",
        "配送与运费.md",
        "商品FAQ.md",
        "售后手册.md",
        "型号与参数.md",
        "after-sales-manual.md",
        "product-faq.md",
        "product-specs.md",
        "returns-policy.md",
    }
    assert required <= {p.name for p in DOCS.glob("*.md")}
    models = _read("型号与参数.md")
    assert "F30" in models and "K20" in models and "M10" in models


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


def test_negative_bench_terms_are_absent_from_all_docs():
    """负例题面词一个都不许出现（spec §13.1）。

    写进去之后检索会真的命中，「知识库没有」这个前提就没了——拒答验收
    会变成测我们自己写的答案。
    """
    # 「优惠券」在 2026-11-11 扩充的 product-faq 里已被真实覆盖，
    # 原负例 D04 因此换成「以旧换新」；词表要跟着数据集走。
    words = ["货到付款", "老板", "天气", "以旧换新", "花呗", "代码"]
    for path in DOCS.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        leaked = [word for word in words if word in text]
        assert not leaked, f"{path.name} 出现负例词 {leaked}"


def test_manual_has_key_clause_marker_and_front_matter():
    text = _read("售后手册.md")
    assert "type: manual" in text
    assert "【关键条款】" in text
