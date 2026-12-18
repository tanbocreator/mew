"""聊天页 👎 接线：Node DOM 桩。"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_feedback_dom_check():
    node = shutil.which("node")
    if node is None:
        pytest.skip("未找到 node；请手工验证聊天页 👎 接线")

    result = subprocess.run(
        [node, str(ROOT / "tests" / "dom" / "feedback_check.mjs")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, (
        "DOM 桩失败：\n" + result.stdout + "\n" + result.stderr
    )
