"""按意图汇总 token 花销（ch09 Cost Control）。

数据源是 Langfuse 自部署的 Observations API v2（实时读路径）：
- 根 observation（`isRootObservation=true` 或 `parentObservationId` 为空）的
  `metadata.intent` 是意图（`classify_intent` 写回的 trace 元数据）；
- 同一 trace 内 `type=GENERATION` 的 `usageDetails` / `totalCost` 累加；
- 按 trace 归并后按意图汇总，降序打印，一眼看出哪类问题最烧钱。

Langfuse v4 的 Metrics API v2 不支持按 metadata 分组（且子 observation
不继承根 span 后置 metadata），所以走 Observations API + 本地归并。

跑法：
    uv run python -m scripts.cost_by_intent --days 7
    uv run python -m scripts.cost_by_intent --from 2026-12-16T00:00:00 --to 2026-12-18T00:00:00
"""

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import httpx

from app.config import settings

UNKNOWN_INTENT = "未知"


def _is_root(obs: dict) -> bool:
    if obs.get("isRootObservation") is True:
        return True
    return obs.get("parentObservationId") in (None, "")


def _usage_total(usage: dict) -> tuple[int, int, int]:
    input_tokens = int(usage.get("input") or 0)
    output_tokens = int(usage.get("output") or 0)
    total_raw = usage.get("total")
    total_tokens = int(total_raw) if total_raw is not None else input_tokens + output_tokens
    return input_tokens, output_tokens, total_tokens


def aggregate_by_intent(observations: Iterable[dict]) -> list[dict]:
    """按 trace 归并根意图与各 generation usage，再按意图汇总。"""
    rows: list[dict[str, Any]] = []
    obs_list = list(observations)

    root_intent: dict[str, str] = {}
    for obs in obs_list:
        tid = obs.get("traceId")
        if not tid or not _is_root(obs):
            continue
        metadata = obs.get("metadata") or {}
        intent = str(metadata.get("intent") or "").strip() or UNKNOWN_INTENT
        root_intent[tid] = intent

    buckets: dict[str, dict[str, Any]] = {}
    for obs in obs_list:
        tid = obs.get("traceId")
        if not tid:
            continue
        intent = root_intent.get(tid, UNKNOWN_INTENT)
        bucket = buckets.setdefault(
            intent,
            {
                "intent": intent,
                "traces": set(),
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost": 0.0,
            },
        )
        if _is_root(obs):
            bucket["traces"].add(tid)
        if obs.get("type") != "GENERATION":
            continue
        bucket["traces"].add(tid)
        input_tokens, output_tokens, total_tokens = _usage_total(
            obs.get("usageDetails") or {}
        )
        bucket["input_tokens"] += input_tokens
        bucket["output_tokens"] += output_tokens
        bucket["total_tokens"] += total_tokens
        cost = obs.get("totalCost")
        if cost is not None:
            bucket["cost"] += float(cost)

    for bucket in buckets.values():
        traces = len(bucket["traces"])
        rows.append(
            {
                "intent": bucket["intent"],
                "traces": traces,
                "input_tokens": bucket["input_tokens"],
                "output_tokens": bucket["output_tokens"],
                "total_tokens": bucket["total_tokens"],
                "cost": round(bucket["cost"], 6),
                "avg_total_tokens": round(bucket["total_tokens"] / traces, 2)
                if traces
                else 0.0,
            }
        )
    rows.sort(key=lambda row: (-row["total_tokens"], row["intent"]))
    return rows


def format_table(rows: list[dict]) -> str:
    headers = [
        "意图",
        "请求数",
        "input tokens",
        "output tokens",
        "total tokens",
        "占比",
        "cost(USD)",
        "平均 tokens/请求",
    ]
    grand_total = sum(row["total_tokens"] for row in rows) or 1
    lines = [
        " | ".join(headers),
        " | ".join("---" for _ in headers),
    ]
    for row in rows:
        share = row["total_tokens"] / grand_total * 100
        lines.append(
            " | ".join(
                [
                    str(row["intent"]),
                    str(row["traces"]),
                    str(row["input_tokens"]),
                    str(row["output_tokens"]),
                    str(row["total_tokens"]),
                    f"{share:.1f}%",
                    f"{row['cost']:.4f}",
                    f"{row['avg_total_tokens']:.1f}",
                ]
            )
        )
    return "\n".join(lines)


async def fetch_observations(
    base_url: str,
    public_key: str,
    secret_key: str,
    *,
    from_time: str,
    to_time: str,
) -> list[dict]:
    """按 cursor 翻页拉取时间窗内全部 observations（Observations API v2）。"""
    url = base_url.rstrip("/") + "/api/public/v2/observations"
    observations: list[dict] = []
    cursor: str | None = None
    async with httpx.AsyncClient(
        auth=(public_key, secret_key), timeout=30.0
    ) as client:
        while True:
            params: dict[str, Any] = {
                "fields": "core,basic,usage,metadata,trace_context",
                "limit": 1000,
                "fromStartTime": from_time,
                "toStartTime": to_time,
            }
            if cursor:
                params["cursor"] = cursor
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Observations API 返回 {resp.status_code}：{resp.text[:300]}"
                )
            body = resp.json()
            observations.extend(body.get("data") or [])
            cursor = (body.get("meta") or {}).get("cursor")
            if not cursor:
                break
    return observations


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按意图汇总 Langfuse trace 的 token 花销"
    )
    parser.add_argument("--days", type=int, default=7, help="统计最近 N 天（默认 7）")
    parser.add_argument("--from", dest="from_time", default=None, help="起始时间 ISO")
    parser.add_argument("--to", dest="to_time", default=None, help="结束时间 ISO")
    args = parser.parse_args(argv)
    if (args.from_time is None) != (args.to_time is None):
        parser.error("--from 与 --to 必须同时提供")
    return args


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = _parse_args(argv)
    if not (
        settings.langfuse_base_url
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    ):
        print(
            "未配置 Langfuse：请在 .env 填写 LANGFUSE_BASE_URL / "
            "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY。",
            file=sys.stderr,
        )
        return 1

    if args.from_time and args.to_time:
        from_time = datetime.fromisoformat(args.from_time)
        to_time = datetime.fromisoformat(args.to_time)
    else:
        to_time = datetime.now(timezone.utc)
        from_time = to_time - timedelta(days=args.days)
        if from_time.tzinfo is None:
            from_time = from_time.replace(tzinfo=timezone.utc)

    try:
        observations = asyncio.run(
            fetch_observations(
                settings.langfuse_base_url,
                settings.langfuse_public_key,
                settings.langfuse_secret_key,
                from_time=from_time.isoformat(),
                to_time=to_time.isoformat(),
            )
        )
    except Exception as exc:  # noqa: BLE001 - 命令行脚本给清晰报错
        print(f"拉取 Langfuse observations 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    rows = aggregate_by_intent(observations)
    if not rows:
        print("时间窗内没有 observations。")
        return 0
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
