"""四张表的 ORM 映射（spec §4.2）。

`Base` 从 `app.db` import——全仓库只此一个 `DeclarativeBase`，本模块
绝不另建：两个基类意味着两张 metadata 树，`create_all` 只会建出其中
一半的表，而报错要等到查表那一刻才炸出来。

列类型刻意用通用 `JSON` / `Enum`（不是 `mysql.JSON` 等方言类型）：
单测跑 SQLite 内存库、生产跑 MySQL，同一套模型必须两边都能落。

跨方言最大的坑是 BIGINT 主键：MySQL 里四张表的主键都是
`BIGINT UNSIGNED AUTO_INCREMENT`，而 SQLite 只有 `INTEGER PRIMARY KEY`
才是 rowid 别名（才自增、才回填 id），声明成 BIGINT 的整数主键插
进去直接炸。`with_variant` 给两个方言各配各的类型，两边都正确。
"""

from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base

# MySQL 侧的 BIGINT 对应 DDL 的 BIGINT UNSIGNED；SQLite 侧换成 Integer，
# 只有 INTEGER PRIMARY KEY 才会自增（见模块 docstring）。
BIGINT_ID = BigInteger().with_variant(Integer, "sqlite")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True)
    # 默认值给在 Python 侧，不能只靠 DDL 的 DEFAULT '进行中'：测试库里
    # 这张表是 create_all 建的，只写 server_default 的话 SQLite 侧取回的
    # 可能不是断言的那个字符串；Python 侧 default 会让 INSERT 显式带上值。
    status: Mapped[str] = mapped_column(
        Enum("进行中", "已转人工", "已结束", name="conversation_status"),
        default="进行中",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    # ON UPDATE CURRENT_TIMESTAMP 的 ORM 对应物：每次 UPDATE 自动刷新。
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), index=True
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", "tool", name="message_role")
    )
    # assistant 纯工具调用时可空；tool_calls 与 content 互斥出现的场景
    # 由编排层保证，模型层不做约束。
    content: Mapped[str | None] = mapped_column(Text)
    # 通用 JSON：SQLite 与 MySQL 都能落。存原样 OpenAI 线格式的 list
    # （function.arguments 是 JSON 字符串，不是对象），见 spec §7.4。
    tool_calls: Mapped[list[dict] | None] = mapped_column(JSON)
    tool_call_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Faq(Base):
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(BIGINT_ID, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(512))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class Ticket(Base):
    __tablename__ = "tickets"

    # 工单号是业务主键（DDL 如此），不是自增列——生成逻辑在 Task 3 的仓储里。
    ticket_no: Mapped[str] = mapped_column(String(32), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        BIGINT_ID, ForeignKey("conversations.id"), index=True
    )
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(
        Enum("售后", "投诉", "咨询", name="ticket_type")
    )
    # 与 conversations.status 同理：默认值给在 Python 侧，不依赖 DDL。
    status: Mapped[str] = mapped_column(
        Enum("待处理", "已处理", name="ticket_status"), default="待处理"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
