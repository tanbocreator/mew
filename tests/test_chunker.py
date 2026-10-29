"""Markdown 结构切块：标题栈、front matter、代码围栏、vector_text。

只测结构；按句子边界分块与重叠在 Task 4 的测试里。
"""

import textwrap

from app.rag.chunker import chunk_markdown, vector_text


def _chunks(md: str, **kwargs):
    return chunk_markdown(textwrap.dedent(md), fallback_title="文档", **kwargs)


def test_heading_stack_sets_category_and_section_path():
    chunks = _chunks(
        """
        # 售后政策
        ## 退货
        ### 七天无理由
        自签收之日起七天内可申请。
        """
    )
    assert [(c.category, c.questions, c.section_path) for c in chunks] == [
        ("售后政策 > 退货", "七天无理由", "售后政策 > 退货 > 七天无理由")
    ]


def test_heading_level_jump_skips_empty_slots():
    chunks = _chunks(
        """
        # 一级
        ### 三级
        正文。
        """
    )
    assert chunks[0].category == "一级"
    assert chunks[0].questions == "三级"
    assert chunks[0].section_path == "一级 > 三级"


def test_top_level_heading_uses_doc_title_as_category():
    # 文档标题与一级标题刻意不同，确认 category 走的是“文档标题”兜底
    chunks = _chunks(
        """
        ---
        title: 售后总览
        ---
        # 退货政策
        七天无理由。
        """
    )
    assert chunks[0].category == "售后总览"
    assert chunks[0].questions == "退货政策"
    assert chunks[0].section_path == "退货政策"


def test_front_matter_sets_content_type_and_global_key_clause():
    chunks = _chunks(
        """
        ---
        type: manual
        key_clause: true
        title: 售后手册
        ---
        # 售后政策
        ## 换货
        收到货 7 天内可换货。
        """
    )
    assert chunks[0].content_type == "manual"
    assert chunks[0].is_key_clause is True


def test_key_clause_heading_marker_does_not_leak_to_sibling():
    chunks = _chunks(
        """
        # 【关键条款】价格说明
        价格以页面为准。
        # 普通说明
        这里不是关键条款。
        """
    )
    assert [c.is_key_clause for c in chunks] == [True, False]


def test_heading_inside_code_fence_is_not_a_heading():
    chunks = _chunks(
        """
        # 真标题
        ```
        # 假标题
        code
        ```
        正文。
        """
    )
    assert len(chunks) == 1
    assert chunks[0].questions == "真标题"
    assert "# 假标题" in chunks[0].answer


def test_empty_parent_section_is_dropped():
    chunks = _chunks(
        """
        # 父标题
        ## 子标题
        正文。
        """
    )
    assert [c.questions for c in chunks] == ["子标题"]


def test_whitespace_only_answer_is_dropped():
    chunks = _chunks(
        """
        # 空节



        # 有内容
        正文。
        """
    )
    assert [c.questions for c in chunks] == ["有内容"]


def test_empty_document_returns_no_chunks():
    assert chunk_markdown("", fallback_title="文档") == []
    assert chunk_markdown("---\ntitle: 空\n---\n", fallback_title="文档") == []


def test_text_before_first_heading_uses_doc_title():
    chunks = _chunks(
        """
        开场白。
        # 标题
        正文。
        """
    )
    assert [(c.questions, c.section_path, c.answer) for c in chunks] == [
        ("文档", None, "开场白。"),
        ("标题", "标题", "正文。"),
    ]


def test_crlf_and_bom_are_normalized():
    chunks = chunk_markdown(
        "﻿# 标题\r\n第一行。\r\n第二行。",
        fallback_title="文档",
    )
    assert "\r" not in chunks[0].answer
    assert chunks[0].answer == "第一行。\n第二行。"


def test_unclosed_front_matter_is_body():
    chunks = _chunks(
        """
        ---
        type: manual
        没有闭合
        """
    )
    assert chunks[0].content_type == "policy"  # 默认值，未被 front matter 改掉
    assert chunks[0].answer.startswith("---")


def test_vector_text_joins_three_fields_exactly():
    assert vector_text(" 分类 ", " 问法 ", " 答案 ") == "分类\n问法\n答案"


def test_category_and_section_path_are_truncated():
    long = "标" * 300
    # 用两级长标题把 category（上限 255）和 section_path（上限 512）都撑爆
    chunks = _chunks(f"# {long}\n## {long}\n### 子\n正文。")
    assert len(chunks[0].category) == 255
    assert len(chunks[0].section_path) == 512
    assert chunks[0].questions == "子"  # questions 是 TEXT，不截


def _long_text() -> str:
    return "".join(f"第{i}句内容稍微长一点。" for i in range(1, 21))


def test_long_paragraph_splits_at_sentence_boundaries():
    chunks = _chunks(f"# 标题\n{_long_text()}", max_chars=100, overlap_chars=20)
    assert len(chunks) > 1
    assert all(len(c.answer) <= 100 for c in chunks)
    assert all(c.answer.endswith(("。", "！", "？", "!", "?")) for c in chunks)


def test_overlap_uses_complete_sentences():
    chunks = _chunks(f"# 标题\n{_long_text()}", max_chars=100, overlap_chars=20)
    first_sentence_of_second = chunks[1].answer.split("。")[0] + "。"
    assert first_sentence_of_second in chunks[0].answer
    assert len(first_sentence_of_second) <= 20


def test_no_overlap_when_last_sentence_exceeds_limit():
    chunks = _chunks(f"# 标题\n{_long_text()}", max_chars=50, overlap_chars=5)
    assert not chunks[1].answer.startswith(chunks[0].answer[-5:])


def test_table_split_repeats_header_and_never_splits_a_row():
    table = """\
| 场景 | 运费 |
| --- | --- |
| 满 99 | 免运费 |
| 不满 99 | 10 元 |
| 偏远地区 | 20 元 |
| 退货 | 免费 |
| 换货 | 免费 |
"""
    chunks = _chunks(f"# 运费表\n{table}", max_chars=40, overlap_chars=10)
    assert len(chunks) > 1
    header = "| 场景 | 运费 |\n| --- | --- |"
    assert all(c.answer.startswith(header) for c in chunks)
    for row in ("| 满 99 | 免运费 |", "| 不满 99 | 10 元 |", "| 偏远地区 | 20 元 |", "| 退货 | 免费 |", "| 换货 | 免费 |"):
        assert sum(row in c.answer for c in chunks) == 1


def test_oversized_table_row_is_kept_whole():
    row = "| " + "长" * 80 + " |"
    table = f"| 场景 | 运费 |\n| --- | --- |\n{row}\n"
    chunks = _chunks(f"# 运费表\n{table}", max_chars=40, overlap_chars=10)
    assert any(row in c.answer for c in chunks)
    assert max(len(c.answer) for c in chunks) > 40


def test_code_fence_is_atomic():
    code = "```\n" + ("x = 1\n" * 40) + "```"
    chunks = _chunks(f"# 代码\n{code}", max_chars=50, overlap_chars=10)
    assert len(chunks) == 1
    assert chunks[0].answer == code


def test_single_long_sentence_hard_splits_as_last_resort():
    text = "无标点" * 50
    chunks = _chunks(f"# 标题\n{text}", max_chars=100, overlap_chars=20)
    assert "".join(c.answer for c in chunks) == text
    assert all(len(c.answer) <= 100 for c in chunks)


def test_semicolon_is_not_a_sentence_boundary():
    # 若把「；」当句界，第二块会正好以「；」结尾；正确的实现按整句硬切
    text = "；".join(["甲" * 15] * 4)
    chunks = _chunks(f"# 标题\n{text}", max_chars=40, overlap_chars=5)
    assert not any(c.answer.endswith("；") for c in chunks)


def test_overlap_does_not_cross_sections_or_tables():
    md = """\
# 第一节
第一段很长。第二段也很长。第三段还是长。
# 第二节
第二节开头。
"""
    chunks = _chunks(md, max_chars=20, overlap_chars=10)
    second = [c for c in chunks if c.questions == "第二节"][0]
    assert second.answer.startswith("第二节开头。")
