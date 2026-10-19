"""app.db 的引擎与会话工厂。

断言建出来的工厂**能真的开出一个 session**，而不是去查
`factory.kw` 这类内部属性——测行为不测实现。
"""

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import build_database_url, build_engine


def test_build_engine_returns_engine_and_usable_session_factory():
    engine, factory = build_engine("sqlite+aiosqlite:///:memory:")
    assert engine.url.get_backend_name() == "sqlite"
    assert isinstance(factory(), AsyncSession)


def test_database_url_keeps_special_characters_in_the_password():
    """口令里的 `@ : / ? #` 不能被当成 URL 结构。

    f-string 直接拼连接串时，`p@ss` 会让 `@` 变成 host 分隔符——报错指向
    "连不上 192.168..."，而真正的问题是口令没编码。`URL.create` 负责转义，
    这里断言 decode 回来与原文一致。
    """
    password = "p@ss:word/1?#"
    url = build_database_url(
        user="root", password=password, host="192.168.1.2", port=3306, name="mew"
    )
    # 不能用 str(url)：它默认把口令渲染成 `***`（防日志泄露），而连接时
    # 要的正是没隐藏的那份。
    parsed = make_url(url.render_as_string(hide_password=False))
    assert parsed.password == password
    assert parsed.host == "192.168.1.2"
    assert parsed.database == "mew"
    assert parsed.query["charset"] == "utf8mb4"
