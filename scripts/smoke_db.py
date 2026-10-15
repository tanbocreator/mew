"""数据库连通性冒烟：真连一次 MySQL，验证 aiomysql 驱动与中文 ENUM 往返。

这是一个**人跑的脚本**，不是单元测试——它要网络、连真库。
它回答的是 spec §12 的第 3、6 条待实测项：
1. aiomysql 在 Python 3.12 / Windows 上装得上、连得上（?charset=utf8mb4）
2. 中文 ENUM（进行中）经 aiomysql 写入读回不乱码

走的是生产路径（settings 拼 URL → app.db 的引擎），连 LLM 冒烟
用 get_chat_model 同一个思路：通了等于整条配置链都验过。

结论会写进 dev-notes，后续任务照结论实现。
"""

import asyncio
import sys

from sqlalchemy import text

from app.config import settings
from app.db import engine

# 冒烟用的访客标识。验完回滚，正常情况下不落脏数据；
# 万一脚本在事务中途被杀死，下一轮开跑前会先清掉残留（见 main）。
PROBE_USER_ID = "smoke-db-probe"

EXPECTED_VERSION = "8.0.46"


async def main() -> None:
    try:
        await _run_checks()
    finally:
        # 退出前把池里的连接收掉：不 dispose 的话，解释器退出时 aiomysql
        # 连接在事件循环关闭之后才被 GC，__del__ 里补刀 close 会炸
        # "Event loop is closed"（实测踩到过，输出很脏）。
        await engine.dispose()


async def _run_checks() -> None:
    print(
        f"[config]    host={settings.db_host}:{settings.db_port} "
        f"user={settings.db_user} db={settings.db_name}"
    )

    # ── 版本号 ──
    async with engine.connect() as conn:
        version = await conn.scalar(text("SELECT VERSION()"))
    print(f"[version]   {version}")
    if version != EXPECTED_VERSION:
        raise SystemExit(f"版本不是预期的 {EXPECTED_VERSION}，读到 {version!r}")

    # ── 清残留 ──
    # 上一轮若在事务中途被杀死，会留一条 smoke-db-probe 的行，
    # 不清掉的话下面的回滚校验会被它污染。正常路径这里删 0 行。
    async with engine.begin() as conn:
        await conn.execute(
            text("DELETE FROM conversations WHERE user_id = :uid"),
            {"uid": PROBE_USER_ID},
        )

    # ── 中文 ENUM 往返 ──
    # 事务内插一条 status='进行中' 的会话读回来，finally 里回滚。
    async with engine.connect() as conn:
        trans = await conn.begin()
        try:
            result = await conn.execute(
                text(
                    "INSERT INTO conversations (user_id, status) "
                    "VALUES (:uid, '进行中')"
                ),
                {"uid": PROBE_USER_ID},
            )
            cid = result.lastrowid
            status = await conn.scalar(
                text("SELECT status FROM conversations WHERE id = :cid"),
                {"cid": cid},
            )
        finally:
            await trans.rollback()

    print(f"[enum]      status 写 '进行中' 读回 = {status!r}")
    if status != "进行中":
        raise SystemExit(f"中文 ENUM 往返乱码：写 '进行中' 读到 {status!r}")

    # ── 回滚生效 ──
    async with engine.connect() as conn:
        count = await conn.scalar(
            text("SELECT COUNT(*) FROM conversations WHERE user_id = :uid"),
            {"uid": PROBE_USER_ID},
        )
    print(f"[rollback]  回滚后行数 = {count}")
    if count != 0:
        raise SystemExit(f"回滚没生效：库里还留着 {count} 行")

    print("\n>>> 结论：aiomysql 连通 + 中文 ENUM 无乱码，Task 2 起可以放心用")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
