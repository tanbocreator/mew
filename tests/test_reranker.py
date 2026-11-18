"""本地 CrossEncoder 重排封装：加载、打分顺序、单例生命周期。

测试**不 import torch / sentence_transformers**：模型用注入的 FakeModel，
加载用 monkeypatch 的 `_load_model`。真实加载与 CUDA 由 Task 6 的
smoke 脚本验证。
"""

import pytest

from app.config import settings
from app.rag import reranker as reranker_module
from app.rag.reranker import (
    CrossEncoderReranker,
    close_reranker,
    get_reranker,
)
from app.rag.vector_store import RagConfigError


class FakeModel:
    def __init__(self, scores=(0.9, 0.1)):
        self.scores = list(scores)
        self.calls = []

    def predict(self, pairs, batch_size):
        self.calls.append((list(pairs), batch_size))
        return self.scores


@pytest.fixture(autouse=True)
def _reset_singleton():
    close_reranker()
    yield
    close_reranker()


def test_missing_or_empty_model_path_raises_config_error(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "rerank_model_path", "")
    with pytest.raises(RagConfigError) as excinfo:
        get_reranker()
    assert "RERANK_MODEL_PATH" in str(excinfo.value)

    missing = tmp_path / "not-a-model"
    monkeypatch.setattr(settings, "rerank_model_path", str(missing))
    with pytest.raises(RagConfigError) as excinfo:
        get_reranker()
    assert "RERANK_MODEL_PATH" in str(excinfo.value)


@pytest.mark.asyncio
async def test_score_pairs_query_with_passages():
    model = FakeModel(scores=[0.9, 0.1])
    reranker = CrossEncoderReranker(
        "unused",
        device="cpu",
        max_length=512,
        batch_size=16,
        model=model,
    )

    scores = await reranker.score("退款", ["证据一", "证据二"])

    assert scores == [0.9, 0.1]
    assert model.calls == [(
        [("退款", "证据一"), ("退款", "证据二")],
        16,
    )]


@pytest.mark.asyncio
async def test_score_empty_passages_skips_model():
    model = FakeModel()
    reranker = CrossEncoderReranker(
        "unused",
        device="cpu",
        max_length=512,
        batch_size=8,
        model=model,
    )

    assert await reranker.score("退款", []) == []
    assert model.calls == []


def test_close_is_idempotent_and_resets_singleton(monkeypatch, tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.setattr(settings, "rerank_model_path", str(model_dir))

    loads = []

    def fake_load(path, *, device, max_length):
        loads.append((path, device, max_length))
        return FakeModel()

    monkeypatch.setattr(reranker_module, "_load_model", fake_load)

    first = get_reranker()
    assert get_reranker() is first
    assert len(loads) == 1

    close_reranker()
    close_reranker()  # 未加载时再关一次也不能抛

    second = get_reranker()
    assert second is not first
    assert len(loads) == 2
