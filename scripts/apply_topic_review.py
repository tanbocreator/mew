"""ch10 合并人工复核：抽审纠偏（默认）或错例复核（--errors）。

- 默认：spotcheck_corrections.json → labeled.jsonl + spotcheck_report.json；
- `--errors`：error_review_corrections.json → error_review_report.json
  （随后重跑 scripts.evaluate_topic_classifier 刷新报告里的错例复核结论）。
校验失败打印原因、退出码 1、不写任何文件。
"""

import argparse
import sys
from pathlib import Path

from topic_ml.io import read_json, read_jsonl, write_json, write_jsonl
from topic_ml.paths import (
    ERROR_REVIEW_CORRECTIONS,
    ERROR_REVIEW_JSON,
    ERROR_REVIEW_REPORT,
    LABELED,
    SPOTCHECK_CORRECTIONS,
    SPOTCHECK_REPORT,
    SPOTCHECK_SAMPLE,
)
from topic_ml.review import (
    apply_error_review_corrections,
    apply_spotcheck_corrections,
)


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def _apply_errors() -> None:
    for path in (
        Path(ERROR_REVIEW_JSON),
        Path(ERROR_REVIEW_CORRECTIONS),
    ):
        if not path.exists():
            print(f"缺少文件：{path}")
            raise SystemExit(1)
    try:
        payload = read_json(ERROR_REVIEW_JSON)
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ValueError("error_review.json 缺少 rows 列表")
        corrections = read_json(ERROR_REVIEW_CORRECTIONS)
        report = apply_error_review_corrections(corrections, rows)
    except ValueError as exc:
        print(f"错例复核校验失败：{exc}")
        raise SystemExit(1)
    write_json(ERROR_REVIEW_REPORT, report)
    print(
        f"错例复核合并：已复核 {report['reviewed']}/{report['total_errors']} 条，"
        f"model_wrong {report['model_wrong']}，label_wrong {report['label_wrong']} "
        f"→ {ERROR_REVIEW_REPORT}（重跑 evaluate_topic_classifier 刷新报告）"
    )


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="合并 ch10 人工复核")
    parser.add_argument(
        "--errors", action="store_true", help="合并错例复核（默认合并抽审纠偏）"
    )
    args = parser.parse_args(argv)
    if args.errors:
        _apply_errors()
        return

    for path in (
        Path(SPOTCHECK_SAMPLE),
        Path(SPOTCHECK_CORRECTIONS),
        Path(LABELED),
    ):
        if not path.exists():
            print(f"缺少文件：{path}")
            raise SystemExit(1)
    try:
        sample = read_json(SPOTCHECK_SAMPLE)
        corrections = read_json(SPOTCHECK_CORRECTIONS)
        labeled = read_jsonl(LABELED)
        if not isinstance(sample, dict) or "sampled_ids" not in sample:
            raise ValueError("spotcheck_sample.json 缺少 sampled_ids")
        updated, report = apply_spotcheck_corrections(
            labeled, corrections, set(sample["sampled_ids"])
        )
    except ValueError as exc:
        print(f"纠偏校验失败：{exc}")
        raise SystemExit(1)
    write_jsonl(LABELED, updated)
    write_json(SPOTCHECK_REPORT, report)
    print(
        f"抽审合并：抽样 {report['sampled']} 条，纠偏 {report['corrected']} 条，"
        f"一致率 {report['agreement_rate']:.2%} → {SPOTCHECK_REPORT}"
    )


if __name__ == "__main__":
    main()
