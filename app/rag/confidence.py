"""ch09 证据置信度：由检索/精排信号算一个 0–1 的确定性分数。

三个信号（权重先验固定，不拟合；只校准阈值）：

- top1：精排 Top1 分（重排 sigmoid 后已经在 0–1）；
- effective_count：精排分 ≥ top1 × 0.5 的候选条数，归一成
  `min(count, 3) / 3` —— 有几条能用的证据；
- margin：相对分差 `(top1 - top2) / top1`（无第二候选按 top2=0 →
  margin=1；截断到 [0,1]）—— 第一名是否一家独大。

无候选、无精排分（降级）或 top1 <= 0 一律返回全 0，阈值字段照填。
纯函数，不碰数据库 / 上游，单测直接覆盖。
"""

from dataclasses import dataclass
from typing import Sequence

from app.config import settings
from app.rag.retrieval import RetrievedChunk

EVIDENCE_COUNT_RATIO = 0.5
EVIDENCE_COUNT_CAP = 3
W_TOP1 = 0.5
W_COUNT = 0.25
W_MARGIN = 0.25


@dataclass(frozen=True)
class EvidenceConfidence:
    score: float
    top1: float
    top2: float
    effective_count: int
    count_score: float
    margin: float
    threshold: float


def _zero(threshold: float) -> EvidenceConfidence:
    return EvidenceConfidence(
        score=0.0,
        top1=0.0,
        top2=0.0,
        effective_count=0,
        count_score=0.0,
        margin=0.0,
        threshold=threshold,
    )


def compute_evidence_confidence(
    hits: Sequence[RetrievedChunk],
    *,
    threshold: float | None = None,
) -> EvidenceConfidence:
    """按 ch09 spec §7.1 计算证据置信度。"""
    cut = settings.evidence_confidence_threshold if threshold is None else threshold
    scores = [h.rerank_score for h in hits if h.rerank_score is not None]
    if not scores:
        return _zero(cut)

    top1 = float(scores[0])
    if top1 <= 1e-9:
        return _zero(cut)
    top2 = float(scores[1]) if len(scores) >= 2 else 0.0

    effective_count = sum(
        1 for s in scores if s >= top1 * EVIDENCE_COUNT_RATIO
    )
    count_score = min(effective_count, EVIDENCE_COUNT_CAP) / EVIDENCE_COUNT_CAP
    margin = min(max((top1 - top2) / top1, 0.0), 1.0)
    score = min(
        max(W_TOP1 * top1 + W_COUNT * count_score + W_MARGIN * margin, 0.0),
        1.0,
    )
    return EvidenceConfidence(
        score=score,
        top1=top1,
        top2=top2,
        effective_count=effective_count,
        count_score=count_score,
        margin=margin,
        threshold=cut,
    )


def describe_confidence(conf: EvidenceConfidence) -> str:
    """gate_reason 用的可读文案：分数过没过阈值 + 三个信号明细。"""
    verdict = ">=" if conf.score >= conf.threshold else "<"
    return (
        f"evidence_confidence={conf.score:.3f} {verdict} "
        f"阈值 {conf.threshold:.3f}"
        f"（top1={conf.top1:.3f}, 有效证据={conf.effective_count}, "
        f"分差={conf.margin:.3f}）"
    )
