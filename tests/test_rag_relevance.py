"""灰色区间相关性判定：高分区不调模型、低分区直接拒、中间批量判一次。

判定是 dense 召回后的增强，不是第二条召回路径；因此这里只测「怎么判、
怎么失败」，不重复测检索。假模型吐真实的 `AIMessage`，生产代码路径不变。
"""

import asyncio
import logging
from dataclasses import dataclass

import pytest
from langchain_core.messages import AIMessage

from app.config import settings
from app.rag.relevance import filter_relevant


@dataclass(frozen=True)
class FakeHit:
    score: float
    category: str = "配送与运费"
    questions: str = "运费标准"
    answer: str = "满 99 元免运费。"


class FakeModel:
    def __init__(self, content: str = "", exc: Exception | None = None) -> None:
        self.content = content
        self.exc = exc
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return AIMessage(content=self.content)


def _hits(*scores: float) -> list[FakeHit]:
    return [FakeHit(score=score) for score in scores]


@pytest.mark.asyncio
async def test_high_score_skips_judge() -> None:
    model = FakeModel(exc=AssertionError("不该调用判定"))
    hits = _hits(0.85, 0.81)

    kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == hits
    assert model.calls == []


@pytest.mark.asyncio
async def test_low_score_skips_judge_and_rejects() -> None:
    model = FakeModel(exc=AssertionError("不该调用判定"))
    hits = _hits(0.45, 0.40)

    kept = await filter_relevant("支持货到付款吗", hits, model=model)

    assert kept == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_grey_zone_judges_all_hits_in_one_call() -> None:
    model = FakeModel("[1] 相关\n[2] 不相关")
    hits = [
        FakeHit(score=0.67, questions="运费标准", answer="满 99 元免运费。"),
        FakeHit(score=0.60, questions="配送时效", answer="48 小时内发出。"),
    ]

    kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == [hits[0]]
    assert len(model.calls) == 1
    prompt = "\n".join(str(message.content) for message in model.calls[0])
    assert "邮费是多少" in prompt
    assert "运费标准" in prompt
    assert "配送时效" in prompt


@pytest.mark.asyncio
async def test_grey_zone_all_irrelevant_returns_empty() -> None:
    model = FakeModel("[1] 不相关\n[2] 不相关")
    hits = _hits(0.68, 0.63)

    kept = await filter_relevant("支持货到付款吗", hits, model=model)

    assert kept == []
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_judge_failure_fails_open(caplog) -> None:
    model = FakeModel(exc=RuntimeError("upstream 502"))
    hits = _hits(0.67, 0.62)

    with caplog.at_level(logging.WARNING):
        kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == hits
    assert "判定失败" in caplog.text
    assert "退回" in caplog.text


@pytest.mark.asyncio
async def test_judge_timeout_fails_open(caplog, monkeypatch) -> None:
    """判定慢不能拖垮整个工具：自己的 deadline 到了就退回 dense 命中。

    `run_tool` 外层只有 5 秒，判定若不设上限，慢上游会把「检索成功」
    变成 `ok=False` 的超时故障。
    """

    class SlowModel:
        async def ainvoke(self, messages):
            await asyncio.sleep(1)
            return AIMessage(content="[1] 相关")

    monkeypatch.setattr(settings, "rag_judge_timeout_seconds", 0.01)
    hits = _hits(0.67, 0.62)

    with caplog.at_level(logging.WARNING):
        kept = await filter_relevant("邮费是多少", hits, model=SlowModel())

    assert kept == hits
    assert "判定失败" in caplog.text
    assert "退回" in caplog.text


@pytest.mark.asyncio
async def test_unparseable_output_fails_open(caplog) -> None:
    model = FakeModel("我觉得都挺相关的")
    hits = _hits(0.67, 0.62)

    with caplog.at_level(logging.WARNING):
        kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == hits
    assert "判定输出" in caplog.text


@pytest.mark.asyncio
async def test_partial_output_fails_open(caplog) -> None:
    model = FakeModel("[1] 相关")
    hits = _hits(0.67, 0.62)

    with caplog.at_level(logging.WARNING):
        kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == hits
    assert "判定输出" in caplog.text


@pytest.mark.asyncio
async def test_extra_text_around_verdicts_is_tolerated() -> None:
    model = FakeModel("判定如下：\n[1] 相关\n[2] 不相关\n以上。")
    hits = _hits(0.67, 0.62)

    kept = await filter_relevant("邮费是多少", hits, model=model)

    assert kept == [hits[0]]


@pytest.mark.asyncio
async def test_empty_hits_never_calls_model() -> None:
    model = FakeModel(exc=AssertionError("不该调用判定"))

    kept = await filter_relevant("邮费是多少", [], model=model)

    assert kept == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_boundary_scores_follow_documented_inequalities() -> None:
    # >= accept 直接采信；< reject 直接拒；reject 本身落在灰色区间。
    high = _hits(0.8)
    low = _hits(0.5)
    model = FakeModel("[1] 不相关")

    assert await filter_relevant("q", high, model=FakeModel(exc=AssertionError)) == high
    assert await filter_relevant("q", low, model=model) == []
