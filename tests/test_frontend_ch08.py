"""跑 Node DOM 桩；Node 不在 PATH 时跳过并提示手工验证。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_ticket_confirm_dom_check():
    node = shutil.which("node")
    if node is None:
        pytest.skip("未找到 node；请手工验证工单预览卡与确认/取消交互")

    result = subprocess.run(
        [node, str(ROOT / "tests" / "dom" / "ticket_confirm_check.mjs")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, (
        "DOM 桩失败：\n" + result.stdout + "\n" + result.stderr
    )
