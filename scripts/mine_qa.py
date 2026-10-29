"""从历史客服会话里挖掘通用 QA：抽取 → 暂存 → 去重。

用法：
    uv run python -m scripts.mine_qa --dry-run        # 只看会挖哪些会话
    uv run python -m scripts.mine_qa                  # 真跑，打上游
    uv run python -m scripts.mine_qa --limit 50 --batch-size 4

退出码：0 成功；1 有批次失败（可重跑）；2 参数错误。

系统计划任务示例（**只作参考，不会自动安装**）：

Windows（每天 03:00，路径按实际仓库位置改）：
    schtasks /Create /SC DAILY /ST 03:00 /TN "mew-mine-qa" \
        /TR "cmd /c cd /d D:\\Agent\\Mew help && uv run python -m scripts.mine_qa"

Linux / macOS（crontab -e）：
    0 3 * * * cd /path/to/Mew-help && uv run python -m scripts.mine_qa >> logs/mine_qa.log 2>&1

挖掘是**增量**的：已经出现在 `qa_extraction_staging.source_ref` 里的会话
不会再挖；失败批次的会话没有 source_ref，下一轮自然重试。因此定时任务
无需传游标，重跑也安全。
"""

import argparse
import asyncio
import sys

from app.db import engine
from app.rag.embedding import close_embedder
from app.rag.mining import mine_qa, preview_transcripts


async def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="从历史会话挖掘通用 QA")
    parser.add_argument("--limit", type=int, default=None, help="最多看多少段最近会话")
    parser.add_argument("--batch-size", type=int, default=None, help="每批多少段会话")
    parser.add_argument(
        "--dry-run", action="store_true", help="只打印会挖的会话，不调模型、不写库"
    )
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        print("[参数错误] --limit 必须为正整数")
        return 2
    if args.batch_size is not None and args.batch_size <= 0:
        print("[参数错误] --batch-size 必须为正整数")
        return 2

    try:
        if args.dry_run:
            transcripts = await preview_transcripts(limit=args.limit)
            print(f"[预览] 可挖掘会话 {len(transcripts)} 段")
            for transcript in transcripts[:5]:
                print(f"  [会话 {transcript.conversation_id}]")
                for role, content in transcript.messages[:3]:
                    snippet = content.replace("\n", " ")[:80]
                    print(f"    {role}: {snippet}")
            return 0

        report = await mine_qa(limit=args.limit, batch_size=args.batch_size)
        print(
            f"[完成] 会话 {report.conversations} 段，成功批次 {report.batches}，"
            f"新抽取 {report.extracted} 条，保留 {report.kept}，"
            f"丢弃 {report.discarded}，失败批次 {report.failed_batches}"
        )
        return 1 if report.failed_batches else 0
    finally:
        # 按依赖相反的顺序收尾：先客户端，再连接池。计划任务里不关会留下
        # aiomysql 的「Event loop is closed」噪音（__del__ 时才关连接）。
        await close_embedder()
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
