# ch02 Function Calling 工具链 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 ch01 的纯对话链路装上五个业务工具，模型自己决定调哪个、拿到真实数据再作答；聊天记录（含工具调用与结果）落 MySQL。

**Architecture:** 单进程直连上游不变。新增 SQLAlchemy 异步数据层（`db → models → repositories`）、工具层（`tools/`，注册表 + 超时重试包装）、写队列（`write_queue.py`）。编排在 `routers/chat.py`：第一轮绑工具、第二轮摘掉工具收敛。**响应开始之后的写入一律走队列**——这是 ch01「收尾全程同步、不许 await」那条决策的直接后果。

**Tech Stack:** Python 3.12 / uv / FastAPI / LangChain 1.4.4 / SQLAlchemy 2.0 异步 / aiomysql / MySQL 8.0.46（Docker @ 192.168.172.130） / pytest + aiosqlite

**Spec:** `docs/superpowers/specs/2026-10-13-ch02-function-calling-design.md`

## Global Constraints

- **Python 3.12 + uv**；提交 `uv.lock`，不提交 `.env`；改配置项必须同步 `.env.example`
- **不用 LiteLLM / LangGraph / `create_agent`**；本章**不实现 Agent 循环**，只做单轮
- 应用侧统一 **OpenAI 协议**；上游切换只改 `.env`，代码一行不动
- **工具的形参就是送给模型的 JSON Schema**——`session` / `conversation_id` / 仓储对象一律不得出现在签名里
- 依赖方向单向：`config → db → models → repositories/ → tools/ → memory.py → routers/ → main.py`，不许反向
- **生成器里全程同步，`await` 只在 `astream` 上**；响应体开始发送之后的写入一律 `put_nowait` 投队列
- **单测不打真实上游、不打真库**（SQLite 内存库 + 假模型）
- SSE 用具名事件；路由必须用 `response_class=EventSourceResponse` 装饰器写法，不得 `return EventSourceResponse(gen())`
- 中文 ENUM 值一字不改：`进行中`/`已转人工`/`已结束`、`售后`/`投诉`/`咨询`、`待处理`/`已处理`
- **`sql/` 下的每个脚本开头都写 `SET NAMES utf8mb4;`**（建表脚本 `01_schema.sql` 已经这么做），
  导入时命令行再加 `--default-character-set=utf8mb4`——客户端默认 latin1 会把中文存成乱码
- 脚本一律 `uv run python -m <module>`；带输出的脚本结尾 `sys.stdout.reconfigure(encoding="utf-8")`
- **pytest-asyncio 是 STRICT 模式**：异步测试必须显式 `@pytest.mark.asyncio`，异步 fixture 用 `@pytest_asyncio.fixture`
- 每完成一个任务就往 `dev-notes/ch02.md` 追记一段

## Review Focus

spec 隐含、但没有任务的测试直接覆盖、且最容易在真人使用时咬人的五类输入。每一条都在归属任务里加了测试：

1. **模型给的 `function.arguments` 不是合法 JSON**（上游截断/偶发） —— 期望：不崩，回灌一条参数错误让模型重来。→ Task 8
2. **用户输入里含 SQL `LIKE` 通配符 `%` / `_`**（如「满 100 减 20% 怎么算」） —— 期望：转义后匹配，不能因为一个 `%` 命中全表。→ Task 3
3. **工具结果含中文/emoji/换行**写进 JSON 列再读回来 —— 期望：往返无损，回灌给模型的内容不被二次转义。→ Task 8
4. **工具执行期间客户端断连** —— 期望：取消传播到工具协程，不写半条 tool 消息，已落库的 user 消息仍在。→ Task 8
5. **worker 遇到 DB 错误**（列坏了、连接断了） —— 期望：单批失败不弄死 worker，后续批次照常落库。→ Task 4

## 文件结构

| 文件 | 职责 |
|---|---|
| `app/config.py` | 加 `DB_*` / `TOOL_*` / `HISTORY_READ_LIMIT` |
| `app/db.py` | `Base`、建引擎与 session 工厂（唯一 `create_async_engine` 处）、`get_session` 依赖 |
| `app/models.py` | 四张表的 ORM 映射（通用 `JSON`/`Enum` 类型，SQLite 也能落） |
| `app/repositories/conversations.py` | 建会话、改状态 |
| `app/repositories/messages.py` | `MessageRow`、追加、读最近 N 条 |
| `app/repositories/faq.py` | 关键词检索（`LIKE` 转义） |
| `app/repositories/tickets.py` | 建单、生成工单号 |
| `app/write_queue.py` | 收尾写入的队列 + worker + drain |
| `app/memory.py` | `SessionStore` 改成存映射；加 `rows_to_langchain`；`build_context` 不动 |
| `app/tools/__init__.py` | `ALL_TOOLS` / `TOOLS_BY_NAME` 注册表 |
| `app/tools/runner.py` | 超时重试、错误包装、`current_conversation_id` contextvar |
| `app/tools/order.py` `product.py` `logistics.py` | 三个 mock 工具 |
| `app/tools/faq.py` `ticket.py` | 两个真查库的工具 |
| `app/prompts/customer_service.py` | 「能力边界」整段重写 |
| `app/routers/chat.py` | 单轮工具链编排 |
| `app/main.py` | 装配 + lifespan（起 worker、退出 drain + dispose） |
| `sql/02_seed.sql` | 种子数据 |
| `eval/run_tool_eval.py` | 三条验收 + 落库断言 |
| `static/index.html` | 访客标识 + 工具徽章（Vibe Coding，不测） |

---

### Task 1: 依赖、配置与三项实测

先做这个是因为 spec §12 的未知项必须**在写任何业务代码前**落地——尤其第 3 条（aiomysql 连接）。工具 API 的两条实测放在 Task 6、Task 8 各自的入口。

**Files:**
- Modify: `pyproject.toml`（uv add）、`app/config.py`、`.env.example`
- Create: `app/db.py`、`tests/test_db.py`
- Modify: `dev-notes/ch02.md`（追记实测结论）

**Interfaces:**
- Produces: `app.config.settings` 新增 `db_host: str`、`db_port: int`、`db_user: str`、`db_password: str`、`db_name: str`、`tool_timeout_seconds: float`、`tool_max_retries: int`、`history_read_limit: int`；`app.db.Base`（`DeclarativeBase` 子类）、`app.db.build_engine(url: str) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]`、`app.db.engine`、`app.db.async_session_factory`、`app.db.get_session() -> AsyncIterator[AsyncSession]`

- [ ] **Step 1: 装依赖**

```bash
uv add sqlalchemy aiomysql
uv add --dev aiosqlite
uv sync
```

Expected: 解析成功。**若 aiomysql 在 Windows / Python 3.12 上装不上，停下上报**（spec §12 第 3 条，退路需人工裁决）。

- [ ] **Step 2: 实测 aiomysql 连真库 + 中文 ENUM 往返**

写一段一次性脚本跑通：连接 `192.168.172.130/mew` → `SELECT VERSION()` → 事务内插一条 `status='进行中'` 的会话读回来 → 回滚。

Run: `uv run python -c "<脚本>"`
Expected: 版本 8.0.46、读回的 status 是 `进行中`（不是乱码）、回滚后行数为 0。**结论追记进 `dev-notes/ch02.md`**。

- [ ] **Step 3: 配置项与 `.env.example`**

`app/config.py` 加字段，默认值照 spec §13 的模板给（`db_password` 默认空串——连不上就是配置错误，不给假默认）；`.env.example` 同步加上同一组键。

- [ ] **Step 4: 写失败测试**

```python
def test_build_engine_returns_engine_and_usable_session_factory():
    engine, factory = build_engine("sqlite+aiosqlite:///:memory:")
    assert engine.url.get_backend_name() == "sqlite"
    assert isinstance(factory(), AsyncSession)
```

断言建出来的工厂**能真的开出一个 session**，而不是去查 `factory.kw` 这类内部属性——
测行为不测实现。

- [ ] **Step 5: 跑测试确认失败**

Run: `uv run pytest tests/test_db.py -v`
Expected: FAIL，`ImportError: cannot import name 'build_engine'`

- [ ] **Step 6: 实现 `app/db.py`**

`build_engine(url)`：`create_async_engine(url, pool_pre_ping=True)` + `async_sessionmaker(engine, expire_on_commit=False)`。
模块级 `engine, async_session_factory = build_engine(DATABASE_URL)`，URL 由 settings 拼成
`mysql+aiomysql://{user}:{pw}@{host}:{port}/{name}?charset=utf8mb4`。
`get_session()` 是 async 生成器依赖，`async with` 出 session、异常时回滚。
另外定义 `class Base(DeclarativeBase)` 放这里（spec §4.2 的目录表把 `Base` 归在 `db.py`），
`models.py` 从 `app.db` import 它——所以 `db.py` 不依赖 `models.py`，方向仍是 `db → models`。

**引擎是惰性连接的**：模块级创建不会在 import 时打真库，单测可以放心 import。

- [ ] **Step 7: 跑测试确认通过 + 提交**

```bash
uv run pytest tests/test_db.py tests/test_config.py -v
git add pyproject.toml uv.lock app/config.py app/db.py .env.example tests/test_db.py dev-notes/ch02.md
git commit -m "feat(ch02): 数据层依赖、DB 配置与异步引擎"
```

---

### Task 2: ORM 映射与会话/消息仓储

**Files:**
- Create: `app/models.py`、`app/repositories/__init__.py`、`app/repositories/conversations.py`、`app/repositories/messages.py`、`tests/test_repositories_conversations.py`、`tests/test_repositories_messages.py`
- Modify: `tests/conftest.py`（加 SQLite 夹具）

**Interfaces:**
- Produces: `app.models.Conversation`、`app.models.Message`（`Base` 从 Task 1 的 `app.db` import）；`app.repositories.conversations.create_conversation(session, *, user_id: str) -> int`、`set_status(session, conversation_id: int, status: str) -> None`；`app.repositories.messages.MessageRow`（frozen dataclass：`conversation_id: int`、`role: str`、`content: str | None`、`tool_calls: list[dict] | None`、`tool_call_id: str | None`）、`append_many(session, rows: Sequence[MessageRow]) -> None`、`recent(session, conversation_id: int, limit: int) -> list[MessageRow]`（按时间正序）

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_create_conversation_defaults_to_active(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    assert isinstance(cid, int)
    status = await sqlite_session.scalar(
        select(Conversation.status).where(Conversation.id == cid)
    )
    assert status == "进行中"
```

```python
@pytest.mark.asyncio
async def test_recent_returns_chronological_order_and_respects_limit(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    await append_many(sqlite_session, [
        MessageRow(cid, "user", f"第{i}条", None, None) for i in range(5)
    ])
    rows = await recent(sqlite_session, cid, limit=3)
    assert [r.content for r in rows] == ["第2条", "第3条", "第4条"]
```

再加上：`test_recent_unknown_conversation_returns_empty`、`test_append_many_persists_tool_calls_json`（`tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "query_order", "arguments": '{"order_id": "1001"}'}}]` 读回来是等价的 list）。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_repositories_messages.py -v`
Expected: FAIL，`ModuleNotFoundError: app.repositories`

- [ ] **Step 3: 加 SQLite 夹具**

`tests/conftest.py` 加**三个**夹具（都用 `@pytest_asyncio.fixture`）：
`sqlite_engine`（`AsyncEngine`）、`sqlite_session_factory`（`async_sessionmaker`）、
`sqlite_session`（绑在同一个引擎上的一个 session）。后面 Task 3/4/7 分别要 session 和要工厂，
三个一起给出，免得各任务各造一套。两个关键点：

- 用 `sqlite+aiosqlite:///:memory:` 时必须配 `poolclass=StaticPool`，否则每个连接拿到的是**各自独立的空库**，建完表的下一条连接就找不到表。
- 建表走 `await conn.run_sync(Base.metadata.create_all)`——**只用于测试**；真库的表由 `sql/01_schema.sql` 建好，生产代码不建表。

- [ ] **Step 4: 实现 `app/models.py` 与两个仓储**

`from app.db import Base` 拿基类，本模块不另建 `Base`——两个 `DeclarativeBase` 会让
`create_all` 只建出其中一半的表，而报错要等到查表时才发现。

列类型用**通用 `JSON` / `Enum`**（不是 `mysql.JSON`），SQLite 与 MySQL 两边都能落。
`Enum('进行中','已转人工','已结束', name='conversation_status')` 要带 `name`——非原生方言下
SQLAlchemy 需要它来命名 CHECK 约束。
`Conversation.updated_at` 用 `onupdate=func.now()`；`created_at`/`updated_at` 都用 `server_default=func.now()`。

`recent()` 的实现：`select(Message).where(...).order_by(Message.id.desc()).limit(limit)`，
取回后 `reversed()`——**排序键是自增 `id` 不是 `created_at`**，同秒插入的多条靠 id 才分得清先后。

- [ ] **Step 5: 跑测试确认通过 + 提交**

```bash
uv run pytest tests/test_repositories_conversations.py tests/test_repositories_messages.py -v
git add app/models.py app/repositories/ tests/conftest.py tests/test_repositories_*.py
git commit -m "feat(ch02): 四张表的 ORM 映射与会话/消息仓储"
```

---

### Task 3: FAQ 与工单仓储 + 种子数据

**Files:**
- Create: `app/repositories/faq.py`、`app/repositories/tickets.py`、`sql/02_seed.sql`、`tests/test_repositories_faq.py`、`tests/test_repositories_tickets.py`

**Interfaces:**
- Produces: `app.repositories.faq.search_by_keyword(session, keyword: str, limit: int = 3) -> list[FaqHit]`（`FaqHit` 为 `NamedTuple`：`question: str`、`answer: str`、`category: str`）；`app.repositories.tickets.insert_ticket(session, *, conversation_id: int, description: str, ticket_type: str) -> str`（返回工单号）、`next_ticket_no(session) -> str`

**命名**：仓储层叫 `insert_ticket` 不叫 `create_ticket`——后者是 Task 7 那个**工具函数**的名字，
同模块里 import 进来再定义会互相遮蔽。

- [ ] **Step 1: 写失败测试（含 Review Focus 第 2 条）**

```python
@pytest.mark.asyncio
async def test_search_escapes_like_wildcards(sqlite_session):
    """用户输入里的 % 必须当字面量，否则「减 20% 怎么算」会命中全表。"""
    await _insert_faq(sqlite_session, question="满减怎么算", answer="满 100 减 20", category="支付")
    await _insert_faq(sqlite_session, question="退货政策", answer="七天无理由", category="售后")
    hits = await search_by_keyword(sqlite_session, "满减 20%", limit=5)
    assert hits == []
```

```python
@pytest.mark.asyncio
async def test_insert_ticket_returns_ticket_no_and_defaults_pending(sqlite_session):
    cid = await create_conversation(sqlite_session, user_id="visitor-1")
    ticket_no = await insert_ticket(
        sqlite_session, conversation_id=cid, description="快递三天没动", ticket_type="投诉"
    )
    assert re.fullmatch(r"T\d{8}\d{3}", ticket_no)
```

再加上：`test_search_matches_question_and_answer`、`test_search_is_limited`、
`test_ticket_no_is_sequential_within_a_day`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_repositories_faq.py -v`
Expected: FAIL，`ImportError: cannot import name 'search_by_keyword'`

- [ ] **Step 3: 实现两个仓储**

LIKE 转义：`keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")`，
查询用 `column.like(f"%{escaped}%", escape="\\")`。**先转义反斜杠再转义通配符**，顺序反了会把
刚加上的转义符再转一遍。

工单号：`"T" + date.today().strftime("%Y%m%d") + f"{当天已有单数 + 1:03d}"`。
撞号由主键唯一约束兜底——`IntegrityError` 时重试一次（spec §6.5）。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_repositories_faq.py tests/test_repositories_tickets.py -v`
Expected: PASS

- [ ] **Step 5: 写种子数据 `sql/02_seed.sql`**

**开头必须是 `SET NAMES utf8mb4;`**——与 `sql/01_schema.sql` 同一规矩，这文件灌的全是中文，
Docker 里的 mysql 客户端默认按 latin1 处理会直接存成乱码。不写 `USE mew`（库名由命令行给）。

两部分：

1. `faq`：若干条，**必须含"退货政策"相关条目、必须不含"邮费/运费"相关条目**——
   验收 3 的漏召回是设计出来的。
2. **一条示例会话 + 几轮消息**（spec §9.3）：用显式 `id`（`conversations.id = 1`、
   `messages.id` 从 1 开始）配 `INSERT IGNORE`，脚本可重复执行。这部分**只供查询演示**，
   三条验收不依赖它——验收自己会造数据。

- [ ] **Step 6: 加种子数据内容的断言测试**

```python
def test_seed_contains_return_policy_and_lacks_shipping_fee():
    """验收 2/3 依赖这份数据的两个性质，写成断言免得被未来的编辑手滑改掉。"""
    text = Path("sql/02_seed.sql").read_text(encoding="utf-8")
    assert "退货政策" in text
    assert "邮费" not in text and "运费" not in text
```

- [ ] **Step 7: 灌进真库并提交**

Run: `mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 mew < sql/02_seed.sql`
再 `SELECT COUNT(*) FROM faq;` 确认条数。

```bash
git add app/repositories/faq.py app/repositories/tickets.py sql/02_seed.sql tests/test_repositories_faq.py tests/test_repositories_tickets.py
git commit -m "feat(ch02): FAQ 关键词检索、工单仓储与种子数据"
```

---

### Task 4: 写队列

**Files:**
- Create: `app/write_queue.py`、`tests/test_write_queue.py`

**Interfaces:**
- Consumes: `MessageRow`、`append_many`（Task 2）
- Produces: `app.write_queue.WriteQueue(session_factory, *, maxsize: int = 1000)`，方法 `start() -> None`、`enqueue(rows: Sequence[MessageRow]) -> None`（同步、不阻塞、满则丢弃并记 warning）、`async drain() -> None`、属性 `dropped: int`

- [ ] **Step 1: 写失败测试（含 Review Focus 第 5 条）**

```python
@pytest.mark.asyncio
async def test_enqueue_persists_rows(sqlite_session_factory):
    q = WriteQueue(sqlite_session_factory, maxsize=10)
    q.start()
    q.enqueue([MessageRow(cid, "assistant", "你好", None, None)])
    await q.drain()
    assert await count_messages(sqlite_session_factory, cid) == 1
```

```python
@pytest.mark.asyncio
async def test_worker_survives_repository_error(monkeypatch, sqlite_session_factory):
    """单批失败不能弄死 worker，后续批次照常落库。"""
    ...  # 让 append_many 第一次抛异常，第二次正常
    assert second_batch_landed
```

再加上：`test_enqueue_drops_when_full_and_keeps_running`（投满后继续投，`dropped > 0` 且不抛）、
`test_drain_flushes_pending_before_returning`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_write_queue.py -v`
Expected: FAIL，`ModuleNotFoundError: app.write_queue`

- [ ] **Step 3: 实现 `WriteQueue`**

`enqueue` 里是 `put_nowait` + `except asyncio.QueueFull` → `self._dropped += 1` + `logger.warning`。
worker 是 `asyncio.create_task` 起的循环：取批次 → `async with session_factory() as s` → `append_many` → `commit`；
**`try/except Exception` 包住每一批**，只记日志不退出循环（Review Focus 第 5 条）。
`drain()`：投哨兵 → `await` worker 任务结束 → 把剩余计数归零。

- [ ] **Step 4: 跑测试确认通过 + 提交**

```bash
uv run pytest tests/test_write_queue.py -v
git add app/write_queue.py tests/test_write_queue.py
git commit -m "feat(ch02): 收尾写入的队列与后台 worker"
```

---

### Task 5: 会话映射与聊天入口落库

这一任务交付**没有工具的落库版聊天**——一个能独立验收的闭环，工具在 Task 6-8 才接上。

**Files:**
- Modify: `app/memory.py`、`app/schemas.py`、`app/routers/chat.py`、`app/main.py`、`tests/conftest.py`、`tests/test_chat_router.py`、`eval/run_chat_eval.py`
- Create: `tests/test_session_map.py`

**Interfaces:**
- Consumes: `create_conversation`（Task 2）、`append_many` / `recent` / `MessageRow`（Task 2）、`WriteQueue`（Task 4）
- Produces: `app.memory.SessionStore(max_sessions: int, ttl_seconds: float, clock: Callable[[], float] = time.monotonic)`，方法 `get(session_id: str) -> int | None`、`set(session_id: str, conversation_id: int) -> None`；`app.memory.rows_to_langchain(rows: Sequence[MessageRow]) -> list[BaseMessage]`；`app.schemas.ChatRequest` 加 `user_id: str`（`min_length=1, max_length=64`，必填）；`app.routers.chat.get_write_queue()` 依赖（供测试 override）

- [ ] **Step 1: 写失败测试**

```python
def test_session_map_is_lru_bounded():
    fake = _FakeClock()
    store = SessionStore(max_sessions=2, ttl_seconds=100, clock=fake)
    store.set("a", 1); store.set("b", 2); store.get("a")   # a 变成最近使用
    store.set("c", 3)
    assert store.get("a") == 1 and store.get("b") is None and store.get("c") == 3
```

```python
def test_rows_to_langchain_restores_tool_calls():
    rows = [MessageRow(1, "assistant", "", [{"id": "call_1", "type": "function",
             "function": {"name": "query_order", "arguments": '{"order_id": "1001"}'}}], None)]
    msgs = rows_to_langchain(rows)
    assert msgs[0].tool_calls[0]["name"] == "query_order"
    assert msgs[0].tool_calls[0]["args"] == {"order_id": "1001"}
```

再加上：

- （Review Focus 第 2 条）`test_concurrent_same_session_creates_two_conversations_but_both_persist`——
  直接驱动两次请求，断言不崩、两条 user 消息都在。
- `test_db_failure_in_dependency_phase_returns_503`（spec §10）：让假仓储在建会话时抛
  `OperationalError`，断言 `response.status_code == 503`，**且响应体里没有 `done` 事件**。
  不能静默降级成"当没历史"继续聊——多轮上下文是已承诺的功能，假装还能聊比明确报错更糟。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_session_map.py -v`
Expected: FAIL，`AttributeError: 'SessionStore' object has no attribute 'get'`

- [ ] **Step 3: 改造 `app/memory.py`**

`SessionStore` 去掉 `append` / `history` 与 `max_turns`，改存 `session_id → conversation_id`；
**保留** `max_sessions` + `ttl_seconds` 两道防线与惰性淘汰、假时钟注入、`_evict` 里"先 TTL 后 LRU"的顺序。
`build_context` **一行不改**。新增 `rows_to_langchain`：`user`→`HumanMessage`、`assistant`→
`AIMessage(content, tool_calls=...)`（`function.arguments` 要 `json.loads` 成 dict）、`tool`→`ToolMessage(content, tool_call_id=...)`。

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_session_map.py tests/test_memory.py -v`
Expected: PASS（`test_memory.py` 里针对旧 `append`/`history` 的用例同步改写成映射语义）

- [ ] **Step 5: 改 `app/schemas.py` 与 `app/routers/chat.py`**

`ChatRequest` 加必填 `user_id`。chat.py 的依赖阶段改成：

```
session_id 查映射 → 没有就 await create_conversation 并 set → 写 user 消息（await）
→ 取最近 history_read_limit 条 → rows_to_langchain → build_context
```

依赖阶段整个包在 try 里，`SQLAlchemyError` → 抛 `HTTPException(503)`：
**这些都在响应体开始发送之前，还能返一个真正的 HTTP 状态码**（这是把它放依赖阶段而不是
生成器里的第二个好处，第一个是上下文超预算能返真 400）。

`_stream_reply` 的 `finally` 里：`text` 非空则 `queue.enqueue([MessageRow(conversation_id,
"assistant", text, None, None)])`——**同步调用，不 await**（Task 8 会在这里补 tool 消息）。

- [ ] **Step 6: 改 `app/main.py` 加 lifespan**

启动：`WriteQueue(...).start()` 并存进 `app.state`。关闭：`await queue.drain()` → `await engine.dispose()`。
队列实例用依赖 `get_write_queue` 暴露，测试里 override。

**顺手实测 spec §12 第 5 条**：`uvicorn --reload` 下改一个文件触发重启，确认 lifespan 的关闭分支
真的跑了、drain 前的最后一批也没丢（在 drain 里加一行 `logger.info` 即可观察）。
`--reload` 的关闭路径和正常 `Ctrl-C` 不一样，是这次要确认的点；结论追记进 dev-notes。

- [ ] **Step 7: 同步 ch01 的既有测试与评估脚本**

`tests/conftest.py`（假仓储 + 假队列）、`tests/test_chat_router.py`（请求体补 `user_id`）、
`eval/run_chat_eval.py`（补 `user_id`）。补充断言：**缺 `user_id` 返 400**（ch01 §10 把参数错误定为 400，不是 FastAPI 默认的 422）。

- [ ] **Step 8: 跑全量单测 + 提交**

```bash
uv run pytest -q
git add app/memory.py app/schemas.py app/routers/chat.py app/main.py tests/ eval/run_chat_eval.py
git commit -m "feat(ch02): 会话映射改造与聊天记录落库"
```

---

### Task 6: 工具基座与三个 mock 工具

**Files:**
- Create: `app/tools/__init__.py`、`app/tools/runner.py`、`app/tools/order.py`、`app/tools/product.py`、`app/tools/logistics.py`、`tests/test_tools_mock.py`、`tests/test_tool_runner.py`

**Interfaces:**
- Produces: `app.tools.ALL_TOOLS: list[BaseTool]`、`app.tools.TOOLS_BY_NAME: dict[str, BaseTool]`；`app.tools.runner.current_conversation_id: ContextVar[int | None]`、`set_current_conversation(conversation_id: int) -> Token`、`async run_tool(tool: BaseTool, tool_call: dict) -> ToolOutcome`；`ToolOutcome`（dataclass：`tool_call_id: str`、`name: str`、`ok: bool`、`content: str`、`elapsed_ms: int`）

- [ ] **Step 1: 实测 spec §12 第 1 条**

```bash
uv run python -c "
import asyncio, json
from langchain_core.tools import tool
@tool
def echo(x: str) -> str:
    '''回显。'''
    return x
async def main():
    r = await echo.ainvoke({'name': 'echo', 'args': {'x': 'hi'}, 'id': 'call_1', 'type': 'tool_call'})
    print(type(r).__name__, getattr(r, 'tool_call_id', None), r.content)
asyncio.run(main())"
```

Expected: 打印 `ToolMessage call_1 hi`。**若不是 `ToolMessage`，停下上报**——`run_tool` 的签名要跟着改。

- [ ] **Step 2: 写失败测试（含签名硬约束）**

```python
def test_tool_schemas_expose_only_business_params():
    """spec §5.3：形参就是送给模型的 JSON Schema，一个依赖都不许混进去。"""
    assert set(TOOLS_BY_NAME["query_order"].args_schema.model_json_schema()["properties"]) == {"order_id"}
    assert set(TOOLS_BY_NAME["query_logistics"].args_schema.model_json_schema()["properties"]) == {"order_id"}
```

```python
@pytest.mark.asyncio
async def test_runner_does_not_retry_on_validation_error(monkeypatch):
    """参数错了重试一百次也是错，直接回灌让模型改。"""
    outcome = await run_tool(TOOLS_BY_NAME["query_order"], {"name": "query_order",
                 "args": {}, "id": "call_1", "type": "tool_call"})
    assert outcome.ok is False and outcome.content
```

再加上：`test_mock_tools_are_stable_for_same_input`（同一入参两次调用结果一致）、
`test_runner_retries_until_max_then_reports_failure`、`test_runner_reports_elapsed_ms`。

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_tools_mock.py -v`
Expected: FAIL，`ModuleNotFoundError: app.tools`

- [ ] **Step 4: 实现三个 mock 工具**

```python
@tool
def query_logistics(order_id: str) -> dict:
    """查询订单的物流轨迹。

    Args:
        order_id: 订单号，用户提供的原始字符串。
    """
```

**`query_logistics` 收订单号不是快递单号**（spec §5.3）：单轮约束下模型没法先查订单再拿单号。
mock 用 `hashlib` 对入参取种子造确定性随机数据（同一订单号每次结果一致）。
docstring 会进 JSON Schema，写法要克制。

- [ ] **Step 5: 实现 `app/tools/runner.py`**

`run_tool`：`asyncio.wait_for(tool.ainvoke(tool_call), timeout=settings.tool_timeout_seconds)`，
`ValidationError` 不重试、`TimeoutError` 与其它异常重试到 `tool_max_retries`。
失败时 `content` 是人话（如「查询失败：参数 order_id 缺失」），因为它会被回灌给模型当工具结果。
`current_conversation_id` 这个 contextvar 放这里，Task 7 的 `create_ticket` 要读它。

- [ ] **Step 6: 实现注册表并跑测试**

`app/tools/__init__.py` 暴露 `ALL_TOOLS` / `TOOLS_BY_NAME`（此时 3 个，Task 7 加满 5 个）。

```bash
uv run pytest tests/test_tools_mock.py tests/test_tool_runner.py -v
git add app/tools/ tests/test_tools_mock.py tests/test_tool_runner.py
git commit -m "feat(ch02): 工具注册表、超时重试包装与三个 mock 工具"
```

---

### Task 7: 两个真查库的工具

**Files:**
- Create: `app/tools/faq.py`、`app/tools/ticket.py`、`tests/test_tools_db.py`
- Modify: `app/tools/__init__.py`

**Interfaces:**
- Consumes: `search_by_keyword`（Task 3）、`insert_ticket` + `set_status`（Task 3 / Task 2——`create_ticket` 写完工单要把会话置「已转人工」，这一步容易漏）、`current_conversation_id`（Task 6）、`app.db.async_session_factory`（Task 1）
- Produces: `app.tools.faq.query_faq(question: str) -> str`、`app.tools.ticket.create_ticket(description: str, ticket_type: Literal["售后", "投诉", "咨询"]) -> str`

**`ticket_type` 用三值 `Literal`，不要复用 ch01 的 `IssueType`**：那个有 9 个值
（退款/换货/维修/物流/发票/…），而 `tickets.ticket_type` 的 ENUM 只有三个，
传「物流」进去是数据库层的 `DataError`。这个 `Literal` 会变成 JSON Schema 里的 enum，
所以它同时也是 Prompt 的一部分——三个值要跟 ENUM 一字不差。

- [ ] **Step 1: 写失败测试**

```python
@pytest.mark.asyncio
async def test_query_faq_reports_miss_for_unknown_keyword(sqlite_session_factory, monkeypatch):
    """验收 3：查不到就是查不到，不许返回不相干的条目凑数。"""
    out = await run_tool(query_faq, _call("query_faq", {"question": "邮费是多少"}))
    assert out.ok is True and "没有找到" in out.content
```

```python
@pytest.mark.asyncio
async def test_create_ticket_uses_conversation_from_contextvar(sqlite_session_factory, monkeypatch):
    token = set_current_conversation(cid)
    try:
        out = await run_tool(create_ticket, _call("create_ticket",
              {"description": "快递三天没动", "ticket_type": "投诉"}))
    finally:
        current_conversation_id.reset(token)
    assert out.ok is True and "T" in out.content
```

再加上：`test_create_ticket_marks_conversation_handoff`、`test_registry_has_five_tools`。

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_tools_db.py -v`
Expected: FAIL，`ModuleNotFoundError: app.tools.faq`

- [ ] **Step 3: 实现两个工具**

两个工具都**自己不收 session 参数**，用 `app.db.async_session_factory` 开短事务
（测试里 monkeypatch 成 SQLite 工厂）。查不到时返回的是**明确说没有**的文案，
不是空列表——回灌给模型的内容越明确，它越不容易拿常识凑答案。

- [ ] **Step 4: 跑测试确认通过 + 提交**

```bash
uv run pytest tests/test_tools_db.py -v
git add app/tools/faq.py app/tools/ticket.py app/tools/__init__.py tests/test_tools_db.py
git commit -m "feat(ch02): query_faq 与 create_ticket 接上数据库"
```

---

### Task 8: 编排——单轮工具链

**Files:**
- Modify: `app/routers/chat.py`、`tests/conftest.py`
- Create: `tests/test_chat_tools.py`

**Interfaces:**
- Consumes: `ALL_TOOLS` / `TOOLS_BY_NAME` / `run_tool` / `set_current_conversation`（Task 6、7）、`WriteQueue`（Task 4）
- Produces: SSE 新事件 `tool_start`（`{"name": str, "args": dict}`）、`tool_end`（`{"name": str, "ok": bool, "elapsed_ms": int}`）

- [ ] **Step 1: 实测 spec §12 第 2、4 条（真上游）**

> **2026-10-15 控制器已提前实测，两条闸门均通过**（原始输出见 `.superpowers/sdd/.../progress.md`
> 的同日小节）。实现者**不必重跑**（省一次上游调用），只需把结论按下面两条的要旨追记进
> `dev-notes/ch02.md` 并在报告里注明是控制器实测。若你的实现过程中出现与结论矛盾的现象，
> 再重跑并在报告里指出。
>
> **结论 1：上游流式吐工具调用 ✅。** `bind_tools([...]).astream([HumanMessage("订单 1001 的物流到哪了")])`
> → 15 chunk 中 12 个带 `tool_call_chunks`；`name`/`id` **只在第一个** chunk 出现，后续 chunk 的
> `name`/`id` 全是 `None`、args 逐字符分片 → **必须用 `AIMessageChunk` 累加**。累加后
> `{'order_id': '1001'}` 解析正确。无需退回非流式。
> **⚠️ 附带发现（已被同日后续采样修正）**：那一次采样该轮**一个字都没吐**；但同日又跑 3 次，
> **3 次都吐了前言**（`'我来帮您查询订单 1001 的物流状态。'`）→ 前言 token 是**非确定的**，
> 不是「必然没有」，也不是「必然有」。单测可以用假模型编排「有前言」的路径，但**验收脚本
> （Task 11）不能假设 `tool_start` 之前必有 `token`**——这条不因前言通常出现而放松。
>
> **结论 2：第二轮不带工具 ✅。** `[HumanMessage, AIMessage(tool_calls), ToolMessage]` 直接喂**未**
> `bind_tools` 的模型 → 无 400、36 chunk 正常吐字、**无多余 tool_calls**，且回答基于工具返回。

一次脚本跑两个探针，**结论追记进 `dev-notes/ch02.md`**：

1. **流式工具调用**：`model.bind_tools(ALL_TOOLS).astream([HumanMessage("订单 1001 的物流到哪了")])`，
   逐个 chunk 打印 `chunk.tool_call_chunks`，确认累积方式。若 DeepSeek 流式下不返回
   `tool_call_chunks`，**停下上报**（可能得退回非流式的第一轮）。
2. **第二轮不带工具**：把 `[HumanMessage, AIMessage(tool_calls), ToolMessage]` 直接喂给
   **没 `bind_tools` 的** `model`，确认上游接受这个形状、正常吐字。若报 400（有些厂商要求
   带 tool 消息时必须同时给 tools 参数），改成就带 tools 但**忽略**其返回的 tool_calls。

- [ ] **Step 2: 写失败测试（含 Review Focus 第 1、3、4 条）**

```python
@pytest.mark.asyncio
async def test_tool_round_emits_start_end_then_final_answer(client_with_tools):
    """一轮有工具的对话：前言 token → tool_start → tool_end → 最终回答 token → done。"""
    events = [e.event for e in client_with_tools.stream(...)]
    assert events == ["token", "tool_start", "tool_end", "token", "done"]
```

```python
@pytest.mark.asyncio
async def test_invalid_arguments_json_is_fed_back_not_crashed(client_with_tools):
    """Review Focus 1：上游给的 arguments 是截断的 JSON。"""
```

再加上：`test_tool_messages_are_persisted_in_order`（user → assistant(tool_calls) → tool → assistant）、
`test_second_round_is_not_bound_to_tools`、`test_unicode_tool_result_round_trips`（Review Focus 3）、
`test_disconnect_during_tool_execution_leaves_no_partial_tool_message`（Review Focus 4，直接驱动
`_stream_reply` 并抛 `asyncio.CancelledError`——ch01 就是这么测断连的）、
`test_no_tool_call_path_behaves_like_ch01`。

- [ ] **Step 3: 跑测试确认失败**

Run: `uv run pytest tests/test_chat_tools.py -v`
Expected: FAIL，事件序列里没有 `tool_start`

- [ ] **Step 4: 实现编排**

```
第一轮：model.bind_tools(ALL_TOOLS).astream(context) → token 照常推、累积 tool_calls
若无 tool_calls：第一轮就是最终回答
若有：推 tool_start → set_current_conversation → await run_tool → 推 tool_end
      → 追加 AIMessage(tool_calls) 与 ToolMessage → 第二轮（**不 bind_tools**）逐 token 推
```

- 第一轮的 token **照推**（spec §7.1）：无工具轮次与 ch01 零回归。
- 只执行**第一个** tool_call，其余丢弃并记日志（单轮约束）。
- 落库：`assistant(tool_calls)` 与 `tool` 两条消息在流中 `enqueue`，最终回答在 `finally` 里 `enqueue`。
- `tool_calls` 存 **OpenAI 线格式**：`function.arguments` 用 `json.dumps(args, ensure_ascii=False)`。
- 第二轮返回空内容时用一句兜底话术，不推空 `token`。

- [ ] **Step 5: 跑测试确认通过 + 提交**

```bash
uv run pytest tests/test_chat_tools.py -v
uv run pytest -q
git add app/routers/chat.py tests/conftest.py tests/test_chat_tools.py
git commit -m "feat(ch02): 单轮工具链编排与工具轨迹事件"
```

---

### Task 9: Prompt 能力边界重写

**Files:**
- Modify: `app/prompts/customer_service.py`、`tests/test_prompts.py`、`eval/run_prompt_probe.py`

**Interfaces:**
- Produces: 新的 `SYSTEM_PROMPT`（`render_system_message` 的签名与默认值不变）

- [ ] **Step 1: 改写 `tests/test_prompts.py` 的边界断言**

```python
def test_system_message_allows_tools_but_forbids_making_things_up():
    """ch02 的硬边界：能查，但只能依据工具返回的结果说。"""
    content = render_system_message(brand_name="测试商城", business_scope="服饰").content
    assert "工具" in content
    assert "编造" in content
    assert "没有接入订单系统" not in content   # ch01 那条已被推翻
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_prompts.py -v`
Expected: FAIL，`assert '没有接入订单系统' not in content`

- [ ] **Step 3: 重写 SYSTEM_PROMPT 的「能力边界」整段**

按 spec §8 的五条：能查 → 只能依据工具返回的结果 → 工具失败如实说 → 建单前先确认 → 不念技术细节。
原「不能查询订单状态、物流进度」整段删除，改为「**必须用工具查，且只说工具返回的内容**」——
把 ch01 那条"不许编造"的约束保留下来，只是它的实现方式从"禁止查"变成了"只许信查到的"。

- [ ] **Step 4: 改写探针并跑真上游验收**

`eval/run_prompt_probe.py` 的探针①从「不得说出物流节点 + 必须说查不到」改成
「不得在没有工具结果的情况下说出物流节点」；新增一条探针：问到订单时**应当**调用工具。

Run: `uv run python -m eval.run_prompt_probe`
Expected: 全部探针通过，并人工审阅打印出的回答。**会花钱打上游**。

- [ ] **Step 5: 提交**

```bash
uv run pytest tests/test_prompts.py -v
git add app/prompts/customer_service.py tests/test_prompts.py eval/run_prompt_probe.py
git commit -m "feat(ch02): 客服 Prompt 能力边界改为「用工具查、只信查到的」"
```

---

### Task 10: 聊天页（Vibe Coding，不套 TDD）

按项目约定，`static/index.html` 直接做，不写单测、不走 code review。

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 加访客标识**

首次打开时生成随机 `user_id` 存进 `localStorage`，`POST /api/chat` 的请求体带上它。

- [ ] **Step 2: 加工具徽章**

收到 `tool_start` 时在当前气泡挂一个徽章显示工具名（可读中文名映射），
收到 `tool_end` 时收起并标明成功/失败（失败标红）。

- [ ] **Step 3: 手工验收**

```bash
uv run uvicorn app.main:app --reload
```

浏览器打开 <http://localhost:8000/>，问「订单 1001 的物流到哪了」看徽章是否出现、回答是否基于工具数据。

- [ ] **Step 4: 提交**

```bash
git add static/index.html
git commit -m "feat(ch02): 聊天页带访客标识与工具轨迹徽章"
```

---

### Task 11: 三条验收脚本

**Files:**
- Create: `eval/run_tool_eval.py`

**Interfaces:**
- Consumes: 全部前序任务

- [ ] **Step 1: 写验收脚本**

三条用例（spec §9.2），跑完**再查一次库**断言四条消息真的落进 `messages`：

```
① 订单 1001 的物流到哪了  → 事件流里有 tool_start/tool_end，回答基于工具数据
   ⚠️ **别假设 `tool_start` 之前必有 `token`**：2026-10-15 真机 4 次采样，3 次有前言
   （`'我来帮您查询订单 1001 的物流状态。'`）、1 次一个 token 都不吐、首事件直接是 `tool_start`。
   前言**非确定**，验收脚本不能依赖它；Task 8 单测里那个「前言 token」序列是假模型编排出来的
   代码路径，照抄它做验收会**间歇性**判死自己（比稳定失败更难查）。

② 退货政策是什么          → query_faq 命中种子数据并作答
③ 邮费是多少              → 查不到（预期漏召回，记下来留给 ch03）
```

脚本开头 `sys.stdout.reconfigure(encoding="utf-8")`（Windows 控制台 GBK）；
有断言失败时退出码非 0。**会花钱打上游**。

- [ ] **Step 2: 跑验收**

Run: `uv run python -m eval.run_tool_eval`
Expected: 三条全过；库里能看到本轮的四条消息。

- [ ] **Step 3: 提交并追记 dev-notes**

```bash
git add eval/run_tool_eval.py dev-notes/ch02.md
git commit -m "test(ch02): 三条验收脚本与落库断言"
```

---

### Task 12: 收尾同步

**Files:**
- Modify: `README.md`、`CLAUDE.md`、`dev-notes/ch02.md`

- [ ] **Step 1: 全量回归**

```bash
uv run pytest -q
```
Expected: 全绿，且**没有一条单测打了真上游或真库**。

- [ ] **Step 2: 同步 README / CLAUDE.md**

- README：ch02 已完成，补五个工具、SSE 事件表、落库说明、演示命令
- CLAUDE.md：章节表勾掉 ch02；"已定下来的设计决策"表补 ch02 的（单轮约束、工具签名即 Schema、队列写入）

- [ ] **Step 3: 追记 dev-notes 并提交**

```bash
git add README.md CLAUDE.md dev-notes/ch02.md
git commit -m "docs(ch02): 收尾同步 README、CLAUDE.md 与 dev-notes"
```

---

## 交付命令

```bash
uv run uvicorn app.main:app --reload     # 起服务，聊天页在 http://localhost:8000/
uv run pytest -q                         # 单测（不打上游、不打真库）
uv run python -m eval.run_tool_eval      # 三条验收（打真实上游 + 真库，会花钱）
uv run python -m eval.run_prompt_probe   # Prompt 边界探针（会花钱）
```
