"""提取准确率评估——需求「纯 Prompt 产出用评估集验证」的落地。

**为什么这个不能写成 pytest**：它打真实上游、依赖网络与模型版本，同一条
Prompt 今天 100 分明天可能 90 分。它衡量的是质量而不是正确性，所以做成
"跑一遍看分数"的脚本，退出码给 CI 或人看，不进单元测试套件。

通过标准：`order_id` 与 `issue_type` 的字段级准确率**均 ≥ 90%**。

`expected_resolution` 是开放文本，自动比对没有意义，只打印出来供人工审阅。

运行方式（不能写 `python eval/run_extraction_eval.py`——那样 `sys.path[0]`
是 `eval/`，`import app` 会失败）：

    uv run python -m eval.run_extraction_eval
"""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.llm import get_chat_model
from app.prompts.extraction import EXTRACTION_PROMPT
from app.schemas import AfterSalesInfo

SAMPLES = Path(__file__).with_name("after_sales_samples.jsonl")

PASS_THRESHOLD = 0.9

# 与 app/routers/extract.py 保持同一个方法。这里分开写是有意的：评估脚本
# 要能独立于路由改动，但两处不一致时必须有人注意到——所以常量名相同、
# 注释互相指认。
METHOD = "function_calling"


def _load_samples() -> list[dict]:
    lines = SAMPLES.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


async def _extract(model, text: str) -> AfterSalesInfo | None:
    try:
        result = await model.ainvoke(EXTRACTION_PROMPT.format_messages(text=text))
    except Exception as exc:  # noqa: BLE001 — 评估脚本要跑完所有样例，不能被一条打断
        print(f"    !! 调用失败：{type(exc).__name__}: {exc}")
        return None
    if not isinstance(result, AfterSalesInfo):
        print(f"    !! 返回类型不对：{type(result).__name__}")
        return None
    return result


async def main() -> int:
    samples = _load_samples()
    model = get_chat_model().with_structured_output(AfterSalesInfo, method=METHOD)

    order_hits = 0
    type_hits = 0
    confusion: dict[str, Counter] = defaultdict(Counter)
    reviews: list[tuple[str, dict, AfterSalesInfo | None]] = []

    for i, row in enumerate(samples, 1):
        expected = row["expected"]
        print(f"[{i}/{len(samples)}] {row['text']}")
        got = await _extract(model, row["text"])

        if got is None:
            reviews.append((row["text"], expected, None))
            continue

        order_ok = got.order_id == expected["order_id"]
        type_ok = got.issue_type.value == expected["issue_type"]
        order_hits += order_ok
        type_hits += type_ok
        confusion[expected["issue_type"]][got.issue_type.value] += 1
        reviews.append((row["text"], expected, got))

        marks = f"order_id {'✓' if order_ok else '✗'}   issue_type {'✓' if type_ok else '✗'}"
        print(f"    {marks}")
        if not order_ok:
            print(f"      期望单号 {expected['order_id']!r}，得到 {got.order_id!r}")
        if not type_ok:
            print(f"      期望类型 {expected['issue_type']!r}，得到 {got.issue_type.value!r}")

    total = len(samples)
    order_acc = order_hits / total
    type_acc = type_hits / total

    print("\n" + "=" * 52)
    print("issue_type 混淆矩阵（expected → actual）")
    print("=" * 52)
    for expected_type in sorted(confusion):
        hits = ", ".join(f"{actual}×{n}" for actual, n in confusion[expected_type].items())
        print(f"  {expected_type:<6} → {hits}")

    print("\n" + "=" * 52)
    print("expected_resolution 人工审阅（不参与判分）")
    print("=" * 52)
    for text, expected, got in reviews:
        actual = "（调用失败）" if got is None else got.expected_resolution
        print(f"  原文：{text}")
        print(f"    期望：{expected['expected_resolution']}")
        print(f"    实际：{actual}")

    print("\n" + "=" * 52)
    print(f"order_id    准确率 {order_hits}/{total} = {order_acc:.0%}")
    print(f"issue_type  准确率 {type_hits}/{total} = {type_acc:.0%}")
    print(f"通过线 {PASS_THRESHOLD:.0%}")
    print("=" * 52)

    passed = order_acc >= PASS_THRESHOLD and type_acc >= PASS_THRESHOLD
    print("结论：通过" if passed else "结论：不通过——回改 Prompt 后重跑，不要放宽标准")
    return 0 if passed else 1


if __name__ == "__main__":
    # Windows 控制台默认 GBK，不重配就打印不了 ✓/✗ 这类符号。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
