"""评估指标：纯函数，不碰库、不碰网络、不调模型（spec §13.2）。

公式写错不会报错——报告照样生成，只是数字不再代表我们以为的东西。
所以这里的每个函数都只做一件事，单测直接钉公式本身：

- **匹配**：`(category, questions)` 必须与标注的 key 完全相等，且
  `contains` 里每个子串都出现在 chunk 的 `answer` 或 `questions` 里。
- **Recall@K**：题内「命中的 expected 数 / expected 总数」，再对正例平均。
- **MRR@K**：每条 expected 取第一次命中的排名（1-based，未命中为 0），
  题内先平均，再对正例平均。
- **引用有效率**：答案里所有 `[n]` / `【n】` 中，编号落在证据条数范围内的
  比例；没有引用返回 `(0, 0)`，由报告层按 0 处理。
- **Faithfulness**：`supported / total`；无事实性断言记 1.0。
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# 两种括号各自成对：`[1】` 这种混搭不算引用，否则会把模型的手滑算成有效。
_CITATION_RE = re.compile(r"\[(\d+)\]|【(\d+)】")


@dataclass(frozen=True)
class ExpectedEvidence:
    """一条标注证据：`key` 拆成 category/questions，外加必须出现的子串。"""

    key: str
    category: str
    questions: str
    contains: tuple[str, ...]


def parse_key(key: str) -> tuple[str, str]:
    """按**第一个** `|` 切分。

    category 里可以出现 `>`（章节路径），但不会出现 `|`；用 `split("|", 1)`
    而不是 `split("|")`，避免 questions 里将来出现竖线时把 key 切碎。
    """
    category, questions = key.split("|", 1)
    return category, questions


def parse_expected(item: dict) -> list[ExpectedEvidence]:
    """把 JSONL 里的一道题转成结构化标注；负例返回空列表。"""
    parsed = []
    for evidence in item.get("expected_evidence") or []:
        category, questions = parse_key(evidence["key"])
        parsed.append(
            ExpectedEvidence(
                key=evidence["key"],
                category=category,
                questions=questions,
                contains=tuple(evidence.get("contains") or ()),
            )
        )
    return parsed


def match_hit(chunk: Any, expected: ExpectedEvidence) -> bool:
    """一条召回是否命中一条标注。

    用属性访问而不是 dict 下标：调用方可能是 `RetrievedChunk`（线上检索）
    或别的只读视图，只要它有这四个字段就能参与评估。
    """
    if (
        chunk.category != expected.category
        or chunk.questions != expected.questions
    ):
        return False
    return all(
        token in chunk.answer or token in chunk.questions
        for token in expected.contains
    )


def recall_at_k(
    ranked: Sequence[Any], expected: Sequence[ExpectedEvidence], k: int
) -> float:
    """题内命中比例；没有标注（负例）返回 0.0，调用方不该把它算进平均。"""
    if not expected:
        return 0.0
    top = list(ranked[:k])
    hit = sum(
        1 for evidence in expected if any(match_hit(chunk, evidence) for chunk in top)
    )
    return hit / len(expected)


def mrr_at_k(
    ranked: Sequence[Any], expected: Sequence[ExpectedEvidence], k: int = 10
) -> float:
    """题内每条 expected 的 reciprocal rank 平均；未命中记 0。"""
    if not expected:
        return 0.0
    top = list(ranked[:k])
    reciprocal_ranks = []
    for evidence in expected:
        rank = next(
            (
                index
                for index, chunk in enumerate(top, start=1)
                if match_hit(chunk, evidence)
            ),
            None,
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def citation_validity(answer: str, n_citations: int) -> tuple[int, int]:
    """返回 `(有效引用数, 引用总数)`；没有引用就是 `(0, 0)`。

    有效性只看编号范围：`1 <= n <= n_citations`。至于那条证据是否真的
    支持这句话，是 Faithfulness 裁判的职责，不在这里重复判。
    """
    total = 0
    valid = 0
    for match in _CITATION_RE.finditer(answer):
        number = int(match.group(1) or match.group(2))
        total += 1
        if 1 <= number <= n_citations:
            valid += 1
    return valid, total


def claim_faithfulness(supported: Sequence[bool]) -> float:
    """`supported / total`；模型没有给出任何事实性断言时记 1.0。"""
    if not supported:
        return 1.0
    return sum(1 for flag in supported if flag) / len(supported)
