import pytest

from app.llm import get_chat_model
from app.main import app
from app.schemas import AfterSalesInfo, IssueType


class FakeStructured:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received = []

    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self

    async def ainvoke(self, messages, **kwargs):
        self.received.append(messages)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def structured():
    return FakeStructured(
        result=AfterSalesInfo(
            order_id="2024051234",
            issue_type=IssueType.EXCHANGE,
            expected_resolution="换成大一码",
        )
    )


@pytest.fixture
def extract_client(structured):
    from fastapi.testclient import TestClient

    app.dependency_overrides[get_chat_model] = lambda: structured
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_returns_structured_json(extract_client):
    resp = extract_client.post(
        "/api/extract", json={"text": "订单 2024051234 尺码不对，想换大一码"}
    )
    assert resp.status_code == 200
    assert resp.json() == {
        "order_id": "2024051234",
        "issue_type": "换货",
        "expected_resolution": "换成大一码",
    }


def test_null_order_id_is_preserved(extract_client, structured):
    structured.result = AfterSalesInfo(
        order_id=None,
        issue_type=IssueType.LOGISTICS,
        expected_resolution="催一下物流",
    )
    resp = extract_client.post("/api/extract", json={"text": "我的快递三天没动了"})
    assert resp.status_code == 200
    assert resp.json()["order_id"] is None


def test_blank_text_returns_400(extract_client):
    """Review Focus #4。状态码按 spec §10 统一成 400，理由同 /api/chat。"""
    assert extract_client.post("/api/extract", json={"text": "   "}).status_code == 400


def test_upstream_failure_returns_502(extract_client, structured):
    """spec §10：extract 上游失败返 502，不是 500。"""
    structured.error = RuntimeError("上游超时")
    resp = extract_client.post("/api/extract", json={"text": "订单 1 要退货"})
    assert resp.status_code == 502


def test_parse_failure_returns_500_with_raw(extract_client, structured):
    """spec §10：解析失败返 500 + 模型原始输出。"""
    structured.result = "这不是 AfterSalesInfo 实例"
    resp = extract_client.post("/api/extract", json={"text": "订单 1 要退货"})
    assert resp.status_code == 500
    assert "raw" in resp.json()
