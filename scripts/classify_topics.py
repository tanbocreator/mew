"""ch10 手动批量归类 CLI（验收 / 补跑；推理服务需先在 :9103 运行）。

    uv run python -m scripts.classify_topics --all          # 归类全部未归类问题
    uv run python -m scripts.classify_topics --limit 20     # 只跑一批
"""

import argparse
import asyncio
import sys

from app.config import settings
from app.db import async_session_factory, engine
from app.topics.batch import classify_all_pending, classify_pending
from app.topics.client import TopicClient, TopicServiceError


def _reconfigure_stdout() -> None:
    sys.stdout.reconfigure(encoding="utf-8")


async def _run(args) -> int:
    client = TopicClient(base_url=args.service_url)
    try:
        if args.all:
            def _progress(written: int, remaining: int) -> None:
                print(f"  本批归类 {written} 条，剩余未归类 {remaining} 条")

            total, remaining = await classify_all_pending(
                async_session_factory,
                client,
                batch_size=settings.topics_batch_size,
                on_batch=_progress,
            )
            print(f"classified={total} remaining={remaining}")
            return 0
        limit = (
            args.limit if args.limit is not None else settings.topics_batch_size
        )
        if limit <= 0:
            print("limit 必须大于 0")
            return 1
        written, remaining = await classify_pending(
            async_session_factory, client, limit=limit
        )
        print(f"本批归类 {written} 条")
        print(f"classified={written} remaining={remaining}")
        return 0
    except (TopicServiceError, ValueError) as exc:
        print(f"归类失败：{exc}")
        return 1
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="ch10 手动批量主题归类")
    parser.add_argument(
        "--all", action="store_true", help="把所有未归类问题分批跑完"
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑一批的条数上限")
    parser.add_argument("--service-url", default=None, help="覆盖 TOPICS_SERVICE_URL")
    args = parser.parse_args(argv)
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
