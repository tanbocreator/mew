# ch02 数据层 · mew 库与四张表

> ⚠️ **2026-10-13 更新：本文件的表结构部分已被取代。**
> ch02 正式按教程给定的 DDL 建表，权威版本是
> [`sql/01_schema.sql`](../../../sql/01_schema.sql)，目标库是 **192.168.172.130 的 mew**
> （不是本机）。与本文件 §4 的实质差异：
> `conversations` **没有 `session_id` 列**、状态值改用中文 ENUM；
> `tickets` 改以 `ticket_no` 为业务主键、`ticket_type` 改 `ENUM('售后','投诉','咨询')`、
> 状态只有两态；`faq.question` 放宽到 512、`category` 到 64；`messages.created_at` 是秒级。
>
> **仍然有效**：§5 会话落库方案（读路径、队列写路径）、§2 非目标、§3 的字符集与 `SET NAMES` 约定。
> **已过期**：§4 表结构、§6 工具契约里的取值。ch02 正式 spec 随本章流程另行撰写。

2026-10-12。本文件是 **ch02（工具调用）数据层**的设计，与 ch01 的 spec 并列；
两者冲突时以各自覆盖的范围为准（本文件只管库表与会话落库方案）。

本轮交付三样：**库 + 四张表（已建成）+ 这份设计**。
**不改 ch01 任何代码**——把会话从内存搬进 DB 是下一个能独立验收的闭环。

## 1. 目标

1. 建 `mew` 库与四张表：`conversations` / `messages` / `faq` / `tickets`。
2. 定下 ch02 工具的字段契约（`query_faq` 读什么、`create_ticket` 写什么）。
3. 定下会话从内存落库的方案，但**本轮不实现**。

## 2. 非目标

- **不建** `users` / `orders` / `products` / `logistics` 表。订单、商品、物流在真实
  生产里来自公司的电商系统与物流系统接口；课程项目按入参生成模拟数据，
  不替它们建表。这条要写死，防止后来手滑加表。
- 不做鉴权与用户体系（`conversations.user_id` 暂时没有来源，见 §5）。
- 不做向量检索（`faq` 现在是纯文本表，接 Milvus 那章再演进）。
- 不建 `messages` 的全文索引、不做归档分区——没有数据量支撑这些决定。

## 3. 库与脚本

- 脚本：[sql/01_schema.sql](../../../sql/01_schema.sql)，`CREATE DATABASE IF NOT EXISTS`，
  可重复执行。
- 字符集：库和四张表统一 `utf8mb4` + `utf8mb4_0900_ai_ci`（MySQL 8 默认排序规则）。
- 引擎：InnoDB（要外键和事务）。
- **脚本开头必须 `SET NAMES utf8mb4`**：客户端默认字符集可能是 latin1，那样中文注释和
  中文数据会存成乱码。本地 Windows 客户端不一定踩，Docker 镜像里的 mysql 客户端必踩，
  脚本要两边都能跑。
- 执行方式：`mysql -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql`

## 4. 四张表

### 4.1 `conversations` — 会话

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | `BIGINT UNSIGNED` PK 自增 | 内部身份 |
| `session_id` | `VARCHAR(64)` UNIQUE | **就是 ch01 的 `session_id`**，客户端传来的对外标识 |
| `user_id` | `VARCHAR(64)` NULL | 用户标识，暂时没有来源 |
| `status` | `ENUM('active','handoff','closed')` | active=进行中，handoff=已转人工，closed=已结束 |
| `created_at` / `updated_at` | `DATETIME` | `updated_at` 带 `ON UPDATE CURRENT_TIMESTAMP` |

**为什么 `session_id` 不是主键**：主键只 8 字节，`messages` / `tickets` 的外键也只要
8 字节；而且「对外标识」和「内部身份」分开之后，客户端换会话标识不会动主键。

### 4.2 `messages` — 消息流水

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | `BIGINT UNSIGNED` PK 自增 | 同会话内插入顺序即逻辑顺序 |
| `conversation_id` | `BIGINT UNSIGNED` FK | → `conversations.id`，默认 RESTRICT（会话不删） |
| `role` | `ENUM('user','assistant','tool')` | 对齐 OpenAI 协议 |
| `content` | `TEXT` NULL | 带 `tool_calls` 的 assistant 消息 content 可以为空 |
| `tool_calls` | `JSON` NULL | assistant 开出的申请单，**原样存 OpenAI 线格式** |
| `tool_call_id` | `VARCHAR(64)` NULL | role=tool 时指明回填的是哪张申请单 |
| `created_at` | `DATETIME(3)` | 毫秒精度，见下 |

**一条工具往返是两条记录**：`assistant(tool_calls=[...])` 一条、`tool(tool_call_id=...)`
一条，靠 `tool_call_id` 配对。模型开的单和工具返回的结果都留档，出问题能倒查。

**`tool_calls` 存 OpenAI 线格式**（`[{id, type, function:{name, arguments}}]`）而不是
LangChain 的内部形状：硬约束 1 说应用侧统一说 OpenAI 协议，而 LangChain 的
`AIMessage.tool_calls` 正好是这个形状的投影——读出来能直接还原成 `AIMessage`，
反过来写回去也是原样。

**毫秒精度**：一轮里工具往返会连插好几条，`DATETIME`（秒级）分不出先后。

**`content` 用 `TEXT` 够用**：ch01 把单条消息限在 4000 字符（`schemas.Message`），
utf8mb4 下约 16KB，远小于 `TEXT` 的 64KB 上限。

### 4.3 `faq` — 常见问答

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | `BIGINT UNSIGNED` PK 自增 | |
| `question` | `VARCHAR(255)` | 问题 |
| `answer` | `TEXT` | 答案 |
| `category` | `VARCHAR(32)`，有索引 | 分类，值用中文 |
| `created_at` / `updated_at` | `DATETIME` | |

`category` 用 `VARCHAR` 不用 `ENUM`：它是**内容**不是状态机，业务加分类时不该被
`ALTER TABLE` 卡住。建议取值：订单/物流/退换货/支付/发票/账号/其他。

### 4.4 `tickets` — 人工工单

| 列 | 类型 | 说明 |
|---|---|---|
| `id` | `BIGINT UNSIGNED` PK 自增 | |
| `ticket_no` | `VARCHAR(32)` UNIQUE | 工单号，对外展示 |
| `conversation_id` | `BIGINT UNSIGNED` FK | → `conversations.id` |
| `description` | `TEXT` | 问题描述 |
| `type` | `VARCHAR(32)` | 工单类型，**与 ch01 的 `IssueType` 取值对齐** |
| `status` | `ENUM('pending','processing','resolved','closed')` | 默认 `pending` |
| `created_at` / `updated_at` | `DATETIME` | |

**`ticket_no` 由应用生成**（`TK` + 日期 + 序列），**不靠自增拼接**：自增拼出来的
工单号在分库、迁移、数据重放时会断。DB 只负责唯一约束。

### 4.5 一条贯穿四张表的取值规则

> **要进 Prompt 或来自模型的值用中文；纯代码状态机用英文。**

- 中文值：`faq.category`、`tickets.type`（模型会在工具入参里读写它们，
  与 ch01 `IssueType` 的值同源）
- 英文值：`messages.role`、`conversations.status`、`tickets.status`
  （代码里的分支判断，封闭取值用 `ENUM` 锁死）

中文说明一律写在列 `COMMENT` 里，浏览数据时照样看得懂。

## 5. 会话落库方案（本轮只定方案，不实现）

### 5.1 读路径

`session_id` → `conversations.id` → 取该会话最近 k 条 `messages`（`ORDER BY id DESC LIMIT k`
再反转）→ 还原成 LangChain 消息 → **仍走 ch01 的 `build_context`**。

裁剪逻辑一行不改，只换历史来源。从 DB 侧限制条数是必须的：内存版的历史本来就有上限
（`SESSION_MAX_TURNS`），全量读回来等于把这个上限搬到了 DB 侧。

### 5.2 写路径：收尾写入走队列，不走 `await`

ch01 有一条已定决策（见 CLAUDE.md）：**生成器里全程同步、`await` 只在 `astream` 上**，
因为断连时 `finally` 里的任何 `await` 会被立刻再次取消，写不进东西。这条决定了 DB 写法：

```
finally（同步，微秒级返回）
  └─ queue.put_nowait(本轮消息)
        └─ 后台单线程消费 → 用同步驱动落库
```

三个好处：断连照样写得进去；不阻塞事件循环；单线程写天然保证同一会话内消息不乱序。
代价是多一个后台线程，进程退出时要用 lifespan 把队列排空，否则最后几轮会丢。

**明确不走的两条路**：`await` 异步驱动（撞上面那条决策）；在 async 生成器里直接调
同步驱动（一条 INSERT 阻塞事件循环，会打断其他正在推的流）。

### 5.3 消息什么时候写

user 消息在请求进入时写、assistant 消息在收尾时写——比"一轮结束一起写"更耐进程崩溃，
代价是每轮两次落库。**这是实现轮要拍的板，先在计划里议。**

## 6. ch02 工具字段契约

| 工具 | 读/写 | 落点 |
|---|---|---|
| `query_faq` | 读 | `faq`，按 `question` 模糊匹配 + `category` 过滤，`answer` 作为工具结果 |
| `create_ticket` | 写 | 插 `tickets`（`ticket_no` 应用生成、`type` 取自 `IssueType`、`status` 默认 `pending`），**并把该会话 `conversations.status` 置 `handoff`** |

工具结果回填进 `messages` 时：`role='tool'`、`content` 放返回内容、`tool_call_id`
指向那次申请。工具报错也照写（错误也是"留档"的一部分），但要不要把错误原样喂回模型，
是实现轮的决定。

## 7. 验证

- 建表：`SHOW CREATE TABLE` 四张表结构正确，`information_schema.TABLES` 里
  engine/collation/comment 都对（已跑）。
- 冒烟（已跑，事务内回滚）：插一轮带工具往返的消息（assistant 带 `tool_calls`
  + tool 带 `tool_call_id`）加一张工单，中文无乱码、外键生效、`ENUM` 默认值正确。
- 将来接代码时：单测**不打真库**（沿用 ch01「单测不打真实上游」的口径），
  落库逻辑用假仓储测，真库只在验收脚本里碰。

## 8. 未决

1. `user_id` 没有来源——等鉴权那章。
2. `faq` 的种子数据（灌数据脚本）还没写，ch02 的 `query_faq` 需要它。
3. 接向量检索时 `faq` 要不要加 embedding 列或拆表——那章再说。
4. `conversations.session_id` 的唯一约束意味着客户端重发同一个 `session_id`
   会复用同一个会话——与 ch01「刷新即换新会话」的行为需要对齐一次。
