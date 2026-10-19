"""异步数据库层：全仓库唯一的建引擎处，其余模块从这里拿引擎与会话。

依赖方向 config → db → models：本模块只 import config，models 反过来
import 这里的 Base，方向不许反（spec §4.1）。引擎是惰性连接的——
模块级 create_async_engine 不会在 import 时打真库，所以单测可以
放心 import 本模块。
"""

from collections.abc import AsyncIterator

from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    """四张表 ORM 映射的公共基类（spec §4.2 把 Base 归在 db.py）。"""


def build_engine(url: str) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """按 URL 建引擎 + session 工厂。

    pool_pre_ping：从池里拿连接前先探活，否则长时间闲置后拿到的是
    一条被 MySQL wait_timeout 掐掉的死连接，第一次用就炸。
    expire_on_commit=False：commit 后已加载的属性不失效，异步场景下
    再碰已提交对象不会触发一次意外的懒加载 IO。
    """
    engine = create_async_engine(url, pool_pre_ping=True)
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def build_database_url(
    *, user: str, password: str, host: str, port: int, name: str
) -> URL:
    """拼连接串。**用 `URL.create` 而不是 f-string**：口令里的 `@ : / ? #`
    会被 URL 解析器当成结构字符，症状是"连不上主机"，而真正的问题是
    口令没转义。`URL.create` 负责编码，`str(url)` 再交回给引擎。

    `charset=utf8mb4` 必须带上：MySQL 客户端默认字符集是 latin1，不带的话
    中文 ENUM（进行中/售后）写进去就是乱码——spec §12 第 6 条实测过。
    """
    return URL.create(
        "mysql+aiomysql",
        username=user,
        password=password,
        host=host,
        port=port,
        database=name,
        query={"charset": "utf8mb4"},
    )


# **不能直接 `str(url)`**：SQLAlchemy 的 `URL.__str__` 默认把口令渲染成
# `***`（防日志泄露），拿它去连库就是拿着星号当口令。要的是显式关闭隐藏
# 的那份渲染结果。
DATABASE_URL = build_database_url(
    user=settings.db_user,
    password=settings.db_password,
    host=settings.db_host,
    port=settings.db_port,
    name=settings.db_name,
).render_as_string(hide_password=False)

engine, async_session_factory = build_engine(DATABASE_URL)


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖：每次请求借一个 session，异常时回滚后照常抛出。

    正常路径由调用方 commit；这里只把异常路径兜住，不让半截事务
    影响下一个请求。回滚后必须 re-raise——DB 失败在路由层是 503
    （spec §10），不能在这里吞掉。
    """
    async with async_session_factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
