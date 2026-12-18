"""ch09 数据飞轮 Prompt：问题标准化 + 查重。

`Field(description=...)` 会进入送给模型的 JSON schema，属于 Prompt 的一部分；
纯 Prompt 的验证走 `eval/run_ch09_eval --case flywheel` 的标注样例集。
"""

from typing import Sequence

from pydantic import BaseModel, Field


class GapNormalization(BaseModel):
    """口语原话 → 标准 FAQ 式问题 + 示例答案草稿。"""

    normalized_question: str = Field(
        description="把用户原话改写成一句标准 FAQ 式问句；保留商品/型号等关键实体词，不改变原意、不扩大问题"
    )
    suggested_answer: str = Field(
        description="一条示例答案草稿，仅供人工审核备查；有参考片段时以片段为据、不超出片段，无片段时不编造具体数字/时效/政策条款"
    )


class GapDedupe(BaseModel):
    """新标准问题 vs 待审队列已有问题：是否同一个意思。"""

    is_duplicate: bool = Field(
        description="新问题是否与候选中某一条是同一个意思/同一知识缺口；只是相关或同主题不算重复"
    )
    matched_id: int | None = Field(
        default=None,
        description="is_duplicate 为 true 时必填候选列表里的整数 id；不重复填 null",
    )


NORMALIZE_SYSTEM_PROMPT = """你是电商客服知识库的编辑，负责把用户反馈的「答不上来的原话」整理成标准 FAQ 问题。

要求：
1. 把口语、情绪化、啰嗦的表达改写成一句简洁的标准 FAQ 式问句（去掉「请问」「啊」「呀」等客套与语气词）。
2. 保留商品/型号/品类等关键实体词，不改变原意、不扩大或缩小问题范围。
3. 订单号、手机号等个人数据不必保留（这是知识缺口，不是工单）。
4. 配一条示例答案草稿（suggested_answer）供人工审核参考：
   - 若给了参考片段，以片段内容为据，不要超出片段；
   - 若没有参考片段，给通用草稿，不要编造具体数字、时效、政策条款；
   - 不确定时在答案里写「待人工补充依据」。
5. 只输出 JSON 结构，不要额外解释。"""


DEDUPE_SYSTEM_PROMPT = """你是电商客服知识库的去重员，负责判断一个新问题和「待审队列」里已有的标准问题是不是同一个意思（同一个知识缺口）。

规则：
1. 同义改写、口语 vs 书面、加不加客套词，都算重复；
2. 只是相关、同主题但问的不是同一件事，不算重复；
3. 只能从给出的候选 id 列表里选 matched_id；没有重复就返回 is_duplicate=false, matched_id=null；
4. 不确定时按不重复处理，不要乱合并。
5. 只输出 JSON 结构，不要额外解释。"""


def render_normalize_input(row) -> str:
    """把一条低置信度池原话渲染给标准化模型。

    `row` 只需有 `raw_question / source / reason / retrieved_chunks` 属性。
    """
    lines = [f"用户原话：{getattr(row, 'raw_question', '')}"]
    source = getattr(row, "source", None)
    if source:
        lines.append(f"入池来源：{source}")
    reason = getattr(row, "reason", None)
    if reason:
        lines.append(f"入池原因：{reason}")

    chunks = getattr(row, "retrieved_chunks", None) or []
    if chunks:
        lines.append("当时检索到的参考片段（最多前 3 条；只可作依据、不可超出）：")
        for index, chunk in enumerate(chunks[:3], start=1):
            question = str(chunk.get("question") or "")[:300]
            answer = str(chunk.get("answer") or "")[:300]
            lines.append(
                f"[{index}] 问：{question}\n答：{answer}\n"
                f"得分：rerank={chunk.get('rerank_score')} score={chunk.get('score')}"
            )
    else:
        lines.append("当时没有检索到参考片段。")
    return "\n".join(lines)


def render_dedupe_input(
    question: str, candidates: Sequence[tuple[int, str]]
) -> str:
    """新标准问题 + 待审队列候选清单（id: 问题）。"""
    lines = [
        f"新问题：{question}",
        "",
        "待审队列中已有的标准问题（matched_id 只能从以下 id 中选）：",
    ]
    for gap_id, text in candidates:
        lines.append(f"{gap_id}: {text}")
    return "\n".join(lines)
