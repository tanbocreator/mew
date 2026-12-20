"""ch10 推理服务 HTTP 客户端：成功/空批/各种失败映射为 TopicServiceError。"""

import json

import httpx
import pytest

from app.topics.client import TopicClient, TopicServiceError


def _client(handler):
    return TopicClient(
        base_url="http://svc",
        timeout=2.0,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_classify_success_and_request_body():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"labels": ["退换货", "尺码"], "probabilities": {"退换货": 0.9}}
                ]
            },
        )

    client = _client(handler)
    assert await client.classify(["买大了想退"]) == [["退换货", "尺码"]]
    assert requests[0].url.path == "/classify"
    assert json.loads(requests[0].content) == {"texts": ["买大了想退"]}


@pytest.mark.asyncio
async def test_classify_empty_texts_makes_no_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("空列表不应发请求")

    client = _client(handler)
    assert await client.classify([]) == []


@pytest.mark.asyncio
async def test_non_200_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(TopicServiceError):
        await _client(handler).classify(["问题"])


@pytest.mark.asyncio
async def test_connect_error_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TopicServiceError):
        await _client(handler).classify(["问题"])


@pytest.mark.asyncio
async def test_result_count_mismatch_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    with pytest.raises(TopicServiceError):
        await _client(handler).classify(["问题"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"results": [{"probabilities": {}}]},
        {"results": [{"labels": "退换货", "probabilities": {}}]},
        {"results": ["退换货"]},
        {"nope": []},
    ],
)
async def test_bad_results_shape_raises(payload):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with pytest.raises(TopicServiceError):
        await _client(handler).classify(["问题"])
