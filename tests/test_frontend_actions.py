"""跑 Node DOM 桩；Node 不在 PATH 时跳过并提示手工验证。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_actions_dom_check():
    node = shutil.which("node")
    if node is None:
        pytest.skip("未找到 node；请手工验证 actions 按钮交互")

    result = subprocess.run(
        [node, str(ROOT / "tests" / "dom" / "actions_check.mjs")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, (
        "DOM 桩失败：\n" + result.stdout + "\n" + result.stderr
    )
