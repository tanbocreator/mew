"""ch10 /admin/topics 主题分布页：路由可达与 /admin 入口链接。"""

import httpx
import pytest

from app.main import app


@pytest.mark.asyncio
async def test_admin_topics_route_serves_page():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/admin/topics")
    assert resp.status_code == 200
    assert "主题分布" in resp.text
    assert "/api/topics/distribution" in resp.text


@pytest.mark.asyncio
async def test_admin_page_links_to_topics():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/admin")
    assert resp.status_code == 200
    assert "/admin/topics" in resp.text
