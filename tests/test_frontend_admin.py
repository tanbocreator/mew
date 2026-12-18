"""审核管理页：Node DOM 桩 + /admin 路由可达。"""

import shutil
import subprocess
from pathlib import Path

import pytest
import httpx

from app.main import app

ROOT = Path(__file__).resolve().parents[1]


def test_admin_dom_check():
    node = shutil.which("node")
    if node is None:
        pytest.skip("未找到 node；请手工验证审核管理页交互")

    result = subprocess.run(
        [node, str(ROOT / "tests" / "dom" / "admin_check.mjs")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, (
        "DOM 桩失败：\n" + result.stdout + "\n" + result.stderr
    )


@pytest.mark.asyncio
async def test_admin_route_serves_page():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        resp = await client.get("/admin")
    assert resp.status_code == 200
    assert "审核后台" in resp.text
    assert "/api/review/queue" in resp.text
