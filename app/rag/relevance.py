"""灰色区间相关性判定：dense 召回后的「是不是真回答了」检查。

dense-only 对「知识库里根本没有的主题」没有缺席概念：用户问货到付款，
它会把最近的配送段落端上来。绝对阈值分不开这类负例（实测正例最低
0.6646 < 负例最高 0.6798），所以只在灰色区间花一次 LLM 调用，批量判断
每条命中是「直接回答」还是「只是主题相近」。

判定是增强，不是检索可用性的前提：调用失败、输出无法解析、条数对不上，
一律 fail-open 退回 dense 命中并 warning。召回路径仍然只有 BGE-M3 一路，
这里不引入关键词表、不做多路融合。
"""

import asyncio
import logging
import re
from typing import Protocol, Sequence, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.llm import get_chat_model

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """你是电商售后知识库的相关性判定器。
用户问了一个问题，下面是从知识库召回的若干条内容。
逐条判断：这条内容是否**直接回答了用户问题**。
只是主题相近、但没有回答用户问的事情，判为「不相关」。
不要解释，不要补充，只按下面的格式输出，每条一行：
[1] 相关
[2] 不相关
"""

_VERDICT_RE = re.compile(r"^\s*\[(\d+)\]\s*(相关|不相关)\s*$", re.MULTILINE)


class JudgeableHit(Protocol):
    """判定与分档需要的字段；`KnowledgeHit` 与评估脚本的行对象都满足。"""

    score: float
    category: str
    questions: str
    answer: str


T = TypeVar("T", bound=JudgeableHit)


async def filter_relevant(
    question: str,
    hits: Sequence[T],
    *,
    model=None,
) -> list[T]:
    """按 top-1 分数决定是否判定，返回判定为相关的命中。

    - `>= RAG_JUDGE_ACCEPT_SCORE`：直接采信，不调模型；
    - `< RAG_JUDGE_REJECT_SCORE`：直接判无，不调模型；
    - 中间：一次请求判定全部命中，全部不相关则返回空。
    """
    if not hits:
        return []

    top = max(hit.score for hit in hits)
    if top >= settings.rag_judge_accept_score:
        return list(hits)
    if top < settings.rag_judge_reject_score:
        return []

    model = model or get_chat_model()
    try:
        # 判定必须自己设 deadline：工具整体只有 TOOL_TIMEOUT_SECONDS，
        # 慢上游会把「检索成功 + 判定慢」拖成工具超时，fail-open 就失效了。
        output = await asyncio.wait_for(
            model.ainvoke(
                [
                    SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                    HumanMessage(content=_render_judge_input(question, hits)),
                ]
            ),
            timeout=settings.rag_judge_timeout_seconds,
        )
    except Exception as exc:  # noqa: BLE001 - 判定失败/超时都必须 fail-open
        logger.warning("相关性判定失败（%s），退回 dense 命中", exc)
        return list(hits)

    verdicts = _parse_verdicts(str(getattr(output, "content", output)), len(hits))
    if verdicts is None:
        logger.warning(
            "相关性判定输出无法解析，退回 dense 命中：%r",
            getattr(output, "content", output),
        )
        return list(hits)

    return [
        hit
        for index, hit in enumerate(hits, start=1)
        if verdicts[index]
    ]


def _render_judge_input(question: str, hits: Sequence[JudgeableHit]) -> str:
    blocks = [
        f"[{index}]\n分类：{hit.category}\n标题：{hit.questions}\n正文：{hit.answer}"
        for index, hit in enumerate(hits, start=1)
    ]
    return f"用户问题：{question}\n\n" + "\n\n".join(blocks)


def _parse_verdicts(text: str, expected: int) -> dict[int, bool] | None:
    """解析 `[n] 相关/不相关`；编号缺失、重复或越界都算解析失败。"""
    verdicts: dict[int, bool] = {}
    for match in _VERDICT_RE.finditer(text):
        index = int(match.group(1))
        if index < 1 or index > expected or index in verdicts:
            return None
        verdicts[index] = match.group(2) == "相关"

    if set(verdicts) != set(range(1, expected + 1)):
        return None
    return verdicts
