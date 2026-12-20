"""ch10 推理服务 HTTP 客户端（主应用旁路批处理 / CLI 共用）。"""

import httpx

from app.config import settings


class TopicServiceError(RuntimeError):
    """调用推理服务失败（网络、超时、非 200、响应结构非法）。"""


class TopicClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = (base_url or settings.topics_service_url).rstrip("/")
        self._timeout = (
            settings.topics_service_timeout_seconds if timeout is None else timeout
        )
        self._transport = transport

    async def classify(self, texts: list[str]) -> list[list[str]]:
        """批量归类；空列表直接返回 [] 不发请求。"""
        if not texts:
            return []
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout, transport=self._transport
            ) as client:
                resp = await client.post(
                    f"{self._base_url}/classify", json={"texts": list(texts)}
                )
        except httpx.HTTPError as exc:
            raise TopicServiceError(f"调用推理服务失败：{exc}") from exc

        if resp.status_code != 200:
            raise TopicServiceError(
                f"推理服务返回 {resp.status_code}: {resp.text[:200]}"
            )
        try:
            body = resp.json()
        except ValueError as exc:
            raise TopicServiceError("推理服务返回非 JSON") from exc
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list):
            raise TopicServiceError("推理服务响应缺少 results 列表")
        if len(results) != len(texts):
            raise TopicServiceError(
                f"推理服务返回条数 {len(results)} 与输入 {len(texts)} 不一致"
            )
        labels_out: list[list[str]] = []
        for item in results:
            if not isinstance(item, dict):
                raise TopicServiceError("推理服务返回的 results 项不是对象")
            labels = item.get("labels")
            if not isinstance(labels, list) or not all(
                isinstance(label, str) for label in labels
            ):
                raise TopicServiceError("推理服务返回的 labels 必须是字符串列表")
            labels_out.append(list(labels))
        return labels_out
