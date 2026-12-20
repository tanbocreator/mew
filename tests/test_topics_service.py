"""ch10 ONNX 主题分类推理服务：健康检查、分类契约、输入校验与模型加载错误。"""

import json

import httpx
import pytest

from app.config import settings
from app.topics.classifier import (
    ClassifierOutput,
    TopicModelError,
    load_labels_metadata,
)
from app.topics.service import create_app
from app.topics.taxonomy import LABELS


class FakeClassifier:
    labels = LABELS
    threshold = 0.5
    max_length = 128

    def __init__(self, outputs=None):
        self.calls: list[list[str]] = []
        self.outputs = outputs

    def predict(self, texts):
        self.calls.append(list(texts))
        if self.outputs is not None:
            return self.outputs
        return [
            ClassifierOutput(
                labels=["退换货", "尺码"],
                probabilities={name: 0.25 for name in LABELS},
            )
            for _ in texts
        ]


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


@pytest.mark.asyncio
async def test_health():
    app = create_app(FakeClassifier())
    async with _client(app) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["labels"] == 17
    assert body["threshold"] == 0.5


@pytest.mark.asyncio
async def test_classify_contract():
    probs = {name: 0.25 for name in LABELS}
    probs["退换货"] = 0.12346
    fake = FakeClassifier(
        outputs=[
            ClassifierOutput(labels=["退换货", "尺码"], probabilities=probs)
        ]
    )
    app = create_app(fake)
    async with _client(app) as client:
        resp = await client.post("/classify", json={"texts": ["买大了想退"]})
    assert resp.status_code == 200
    result = resp.json()["results"][0]
    assert result["labels"] == ["退换货", "尺码"]
    assert len(result["probabilities"]) == 17
    assert set(result["probabilities"]) == set(LABELS)
    assert result["probabilities"]["退换货"] == 0.1235
    assert fake.calls == [["买大了想退"]]


@pytest.mark.asyncio
async def test_service_cleans_before_model():
    fake = FakeClassifier()
    app = create_app(fake)
    async with _client(app) as client:
        resp = await client.post(
            "/classify",
            json={"texts": ["订单 100123 联系 13800138000 \uff21\uff22"]},
        )
    assert resp.status_code == 200
    assert fake.calls == [["订单 [订单号] 联系 [手机号] AB"]]


@pytest.mark.asyncio
async def test_validation_400():
    fake = FakeClassifier()
    app = create_app(fake)
    bad_payloads = [
        {"texts": []},
        {"texts": ["x"] * 65},
        {"texts": ["x" * 513]},
        {"texts": ["   "]},
        {"texts": ["\u200b"]},
    ]
    async with _client(app) as client:
        for payload in bad_payloads:
            resp = await client.post("/classify", json=payload)
            assert resp.status_code == 400, payload
            assert resp.json()["detail"]
    assert fake.calls == []


def test_load_labels_metadata(tmp_path):
    with pytest.raises(TopicModelError):
        load_labels_metadata(tmp_path)

    wrong = tmp_path / "labels.json"
    wrong.write_text(
        json.dumps(
            {
                "labels": list(reversed(LABELS)),
                "threshold": 0.5,
                "max_length": 128,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TopicModelError):
        load_labels_metadata(tmp_path)

    wrong.write_text(
        json.dumps(
            {
                "labels": list(LABELS)[:-1],
                "threshold": 0.5,
                "max_length": 128,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TopicModelError):
        load_labels_metadata(tmp_path)

    wrong.write_text(
        json.dumps(
            {
                "labels": list(LABELS),
                "threshold": 0.5,
                "max_length": 128,
            }
        ),
        encoding="utf-8",
    )
    labels, threshold, max_length = load_labels_metadata(tmp_path)
    assert labels == LABELS
    assert threshold == 0.5
    assert max_length == 128


@pytest.mark.asyncio
async def test_startup_fails_without_model(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "topic_model_dir", str(tmp_path))
    service_app = create_app()
    with pytest.raises(TopicModelError):
        async with service_app.router.lifespan_context(service_app):
            pass
