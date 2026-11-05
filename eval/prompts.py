"""忠实度裁判的 Prompt 与结构化输出模型（spec §13.4）。

裁判与生成共用同一个 `LLM_MODEL`，存在自我偏好；因此报告里的
Faithfulness 只作**相对指标**，必须附人工抽查，不作为绝对真值。

判定的关键在于「直接支持」：需要推理、常识补全、或多条证据拼接才能得出
的断言一律判 `false`。判松了会把编造洗成忠实，比判严更糟。
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

FAITH_JUDGE_SYSTEM_PROMPT = """你是严格的售后回答事实核查员。你的任务是把客服回答拆成事实性断言，并逐条判断编号证据是否**直接**支持它。

规则：
- 只抽**事实性断言**：政策、数字、流程、时效、金额、型号参数。寒暄、安抚、建议不抽。
- `supported=true` 必须能在编号证据里找到直接依据。需要推理、常识补全，或把多条证据拼在一起才能得出的，判 `false`。
- `evidence_n` 填支持该断言的证据编号；没有就填 `null`。
- `reason` 用一句话指出依据在哪，或编在哪一句；不要复述整段回答。
- 回答里没有事实性断言时，返回空 `claims`。
- 不要因为回答语气自然、听起来合理就判 `true`；只看证据。"""


class ClaimCheck(BaseModel):
    claim: str = Field(description="答案里的一条事实性断言")
    supported: bool = Field(description="证据是否直接支持它")
    evidence_n: int | None = Field(
        default=None, description="支持它的证据编号，没有就 null"
    )
    reason: str = Field(description="判定理由，指出编在哪一句")


class FaithCheck(BaseModel):
    claims: list[ClaimCheck]


def _field(citation: Any, name: str, default: Any = None) -> Any:
    """同时吃 dict 与 dataclass（`Citation` / 报告里的快照）。"""
    if isinstance(citation, Mapping):
        return citation.get(name, default)
    return getattr(citation, name, default)


def render_faith_prompt(
    question: str, answer: str, citations: Sequence[Any]
) -> str:
    """把问题、回答与带编号的证据拼成裁判输入。

    编号必须与回答里的 `[n]` 使用同一套——裁判靠 `evidence_n` 指回证据，
    换一套编号它就只能靠语义猜，判定的可复核性随之消失。
    """
    lines = [f"用户问题：{question}", f"客服回答：{answer}", "", "编号证据："]
    if not citations:
        lines.append("（无）")
    for citation in citations:
        number = _field(citation, "n")
        section_path = _field(citation, "section_path")
        header = f"[{number}]"
        if section_path:
            header += f" 章节：{section_path}"
        lines.append(header)
        evidence_question = _field(citation, "question")
        if evidence_question:
            lines.append(f"问：{evidence_question}")
        lines.append(f"答：{_field(citation, 'answer')}")
    return "\n".join(lines)
