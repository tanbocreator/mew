"""app.db 的引擎与会话工厂。

断言建出来的工厂**能真的开出一个 session**，而不是去查
`factory.kw` 这类内部属性——测行为不测实现。
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import build_engine


def test_build_engine_returns_engine_and_usable_session_factory():
    engine, factory = build_engine("sqlite+aiosqlite:///:memory:")
    assert engine.url.get_backend_name() == "sqlite"
    assert isinstance(factory(), AsyncSession)
