"""ch10 合并人工抽审纠偏：spotcheck_corrections.json → labeled.jsonl + 一致率报告。

默认模式（人工抽审）；`--errors` 错例复核模式由 Task 11 补上。
校验失败打印原因、退出码 1、不写任何文件。
"""

import argparse
import sys
from pathlib import Path

from topic_ml.io import read_json, read_jsonl, write_json, write_jsonl
from topic_ml.paths import (
    LABELED,
    SPOTCHECK_CORRECTIONS,
    SPOTCHECK_REPORT,
    SPOTCHECK_SAMPLE,
)
from topic_ml.review import apply_spotcheck_corrections


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="合并 ch10 抽审纠偏")
    parser.parse_args(argv)
    for path in (Path(SPOTCHECK_SAMPLE), Path(SPOTCHECK_CORRECTIONS), Path(LABELED)):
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
