# ch08 · 即插即用工具系统设计

2026-12-10。本文件是 ch08 的 spec，**冲突时以它为准**。

覆盖范围：把 ch02 的「几个写死的内置工具 + 一个执行外壳」升级成
**工具注册中心 + 统一执行引擎 + 权限/审计 + MCP 接入 + 写操作确认流**。

**本章明确修改 ch02–ch07 的五处行为**：

1. 内置工具不再在 `app/tools/__init__.py` 里手写清单，改为插件目录自动
   发现 + 注册表；`AGENT_TOOLS` 由 catalog 动态生成。
2. `query_logistics` 从内置清单下线，由物流 MCP Server 接管，工具名字不变。
3. 所有工具调用统一走 `app/tools/engine.py`：JSON Schema 前置校验、权限门、
   暂时性故障重试、结果格式化、审计落库一次完成。
4. `create_ticket` 不再由 ReAct 循环直接执行：Agent 挂起整步，由
   `confirm_ticket` 节点 `interrupt()` 出预览卡，用户确认后 resume 才落库。
5. 静态 Prompt + 工具 schema 的 token 预留（`CONTEXT_SYSTEM_RESERVE_TOKENS`）
   与 ch07 的演示预算数字按新工具体重新校准；ch07 的 5650/3954/1695 不再
   是本章的验收数字（用户 2026-12-09 明确拍板）。

修改理由见 §16，不是实现时的临时起意。

## 1. 目标

1. **工具注册中心**：内置与 MCP 工具一律带齐「工具名 / 用途描述 / JSON
   Schema 参数定义」三样登记进同一份工具表；内置在服务启动时登记，MCP 在
   每轮依赖阶段动态发现、现问现拿；新工具进来就能被主力 Agent 用上，不改
   核心代码；MCP 侧加工具只重启该 Server，客服系统不重启、不改代码。
2. **参数校验**：执行前按 JSON Schema 统一校验；类型不对、必填缺失、取值
   越界一律拦下，校验说明包成一条工具结果回灌给模型，让它追问或重调。
3. **权限控制**：工具分只读 / 写两类，写操作由执行引擎把门。本系统唯一的
   写工具是 `create_ticket`：**执行前必须有用户在前端确认**；没确认的调用
   引擎直接拒绝（权限拒绝），模型没有任何绕过路径。MCP Server 自己声明的
   用途 / 注解一律不可信，能不能调只认我们这侧的权限规则。
4. **执行引擎**：所有工具调用走同一处，统一管超时、重试、错误分诊、结果
   格式化。重试只给网络抖动类暂时性故障；业务空结果不重试；写操作默认不
   自动重试（超时未必没执行，重复执行比失败更糟）。错误按「参数不合法 /
   查询落空 / 真故障」分诊，坏消息如实回灌模型。结果只挑回答用得上的字段、
   内部枚举码翻成人话、JSON 中文不转义。
5. **审计留痕**：新建 `tool_audit_logs`，每次工具调用落一条：会话、
   tool_call_id、工具名、来源（内置 / 哪个 MCP Server）、参数、结果摘要、
   状态、错误说明、重试次数、耗时、时间。被权限拒、被校验拦的调用同样落。
   审计表不挂外键；写审计失败不反向影响工具执行。
6. **MCP 接入**：自建两个业务 MCP Server——物流（查物流轨迹）、售后
   （查在保、查退货进度），各自独立进程，Server 内部照 ch02 的做法用
   `hashlib` 播种生成确定性 mock 数据，不接真实系统、不建表。客服系统作为
   MCP Client（`MultiServerMCPClient`，Streamable HTTP）接入，拿回的工具与
   内置清单合成一份，主力 Agent 一视同仁地调。
7. **建工单确认流（含前端）**：用户明确要求建工单才走这条流；Agent 先核对
   信息够不够，缺问题描述就追问；凑齐后调用 `create_ticket`，执行引擎不直接
   执行，用 LangGraph `interrupt()` 把工单预览（类型、问题描述）推给前端；
   前端渲染预览卡，「确认提交」→ resume 放行、落 `tickets`、回复带工单号；
   「取消」→ 不执行，审计状态「权限拒绝」。ch05 投诉流程的按钮建单路径
   行为保持不变（点按钮本身就是用户确认）。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 新写一个简单工具，只做注册动作、不动核心代码，Agent 就能在对话里用上它 | 单测：临时插件目录自动发现 + 注册；`eval.run_ch08_eval --case register` 用脚本模型驱动 Agent 调新工具并断言结果 |
| 2 | 两个 MCP Server 单独起进程，问物流轨迹 / 在保 / 退货进度，Agent 都通过 MCP 查到数据并回答 | `eval.run_ch08_eval --case mcp-logistics` / `--case mcp-after-sales`（真上游 + 真 HTTP） |
| 3 | 在 MCP Server 侧新加一个工具、只重启该 Server，客服系统代码不动、服务不重启，再问对应问题 Agent 就能用上新工具 | `eval.run_ch08_eval --case mcp-refresh`：临时 Server 子进程 → 刷新 → 重启并多注册一个工具 → 再刷新，断言新工具出现且客服进程未重启；附手工演示步骤 |
| 4 | 聊天里明确说「帮我建个工单」但没讲清楚问题，Agent 先追问补齐；然后出现工单预览卡片，点「确认提交」，`tickets` 表落一条新工单，回复带工单号 | `eval.run_ch08_eval --case ticket-confirm`：检查 `ticket_preview` 事件、`tickets` 行数 +1、回复含工单号；前端用 Node DOM 桩 + Chrome 截图验证 |
| 5 | 同样走到预览，点「取消」：工单没建，`tool_audit_logs` 里这条 `create_ticket` 状态是「权限拒绝」 | `eval.run_ch08_eval --case ticket-cancel`：`tickets` 行数不变、审计行状态 = 权限拒绝 |
| 6 | 人为让一个工具超时：看到重试与错误兜底，审计里重试次数、超时状态、耗时齐全；再人为让一个写操作超时：确认它没有被自动重试（审计重试次数为 0） | `eval.run_ch08_eval --case timeout-read` / `--case timeout-write`：假慢工具，断言重试次数与审计状态 |

## 2. 非目标

- **Skill 机制**：只是生态概念，不落代码。
- **更多外部系统接入**：仓储等不接，两个业务 MCP Server 足够撑起本章。
- **MCP 认证 / 远程部署**：两个 Server 只听本机，不做鉴权、不做多租户。
- **审计查询接口 / 报表**：本章只落表，不做读取端点。
- **工具级并发调度**：仍按单步顺序执行，不做并行工具调用。
- **写工具的持久化幂等键**：`create_ticket` 仍非幂等；本章只保证「用户取消
  → 不执行」「引擎对写工具不自动重试」。

## 3. 技术栈与 Context7 核实点

| 组件 | 结论（已用 Context7 核实） |
|---|---|
| MCP Python SDK | 实际安装 **PyPI 最新稳定 1.30.0**：`from mcp.server.fastmcp import FastMCP`，`@mcp.tool()` 登记；`host` / `port` / `streamable_http_path` 传构造函数，`mcp.run(transport="streamable-http")`。Context7 上的 v2 文档已把 FastMCP 改名 `MCPServer`，但 1.30 没有 `mcp.server.mcpserver`，以实际安装版本为准。 |
| langchain-mcp-adapters | `MultiServerMCPClient({"name": {"transport": "streamable_http", "url": ...}}, handle_tool_errors=False, tool_name_prefix=False)`；`await client.get_tools(server_name="logistics")` 可单 Server 取工具，来源可归因；工具调用返回 `(content, artifact)`，`artifact["structured_content"]` 是结构化结果。 |
| LangGraph interrupt | `from langgraph.types import interrupt, Command`；首次调用抛可恢复中断，**resume 时节点从头重执行**；`Command(resume=value)` 放行；流式 `updates` 里以 `{"__interrupt__": (Interrupt(...),)}` 出现。检查点必须启用（本章已有 `AsyncSqliteSaver`）。 |
| JSON Schema 校验 | `jsonschema` 的 `Draft202012Validator`；内置工具取 `args_schema.model_json_schema()`，MCP 工具取适配器给出的 `args_schema`。 |

依赖新增：`mcp`、`langchain-mcp-adapters`、`jsonschema`（`pyproject.toml`）。

## 4. 总体架构

### 4.1 模块布局

```
app/tools/
  spec.py           ToolSpec：name / description / parameters / source /
                    permission(read|write) / server_name / timeout_seconds
  registry.py       内置注册表：register_tool() + 插件目录自动发现
  plugins/          新内置工具放这里，启动时整目录 import；加文件 = 注册
  catalog.py        ToolCatalog：内置 + MCP 合并视图；每轮 refresh()
  mcp_client.py     MultiServerMCPClient 装配与按 Server 发现
  engine.py         统一执行引擎：校验 → 权限 → 超时/重试 → 格式化 → 审计
  format.py         结果格式化注册表（字段挑选 / 枚举翻译 / JSON 不转义）
  audit.py          审计写入（best-effort）
  runner.py         ToolOutcome / ToolNotFound / ToolRefusal 语义；run_tool 兼容壳
  __init__.py       兼容导出：ALL_TOOLS / TOOLS_BY_NAME 由 catalog 生成

app/repositories/audit.py   insert_audit()
mcp_servers/
  __init__.py
  logistics.py      FastMCP「物流查询」：query_logistics
  after_sales.py    FastMCP「售后服务」：query_warranty / query_return_progress
  mock.py           MCP 侧新 mock（在保 / 退货进度）
mock_data/          纯 stdlib 的确定性数据源（新增顶层包）
  __init__.py
  order.py          rng_for / tracking_no / mock_order_timeline / mock_order_facts
  warranty.py       mock_warranty
  return_flow.py    mock_return_progress
```

依赖方向不变：`mock_data/` 与 `mcp_servers/` 在 `app/` 之外，只被 `app/tools/`
和各自的进程入口 import；它们不 import `app`。`app/tools/_mock.py` 保留为
`mock_data` 的 re-export，旧 import 不破。

### 4.2 一轮的数据流

```
POST /api/chat 依赖阶段
  ├ 定会话 → 写队列屏障 → 读历史/预算/分层（ch07）
  ├ catalog.refresh()：按 Server 并行发现 MCP 工具，失败保 last-known-good
  ├ 检查点/种子 → 写 user
  └ TurnInput（新增 tool_snapshot，见 §5.4）

图执行
  resolve_coreference → classify_intent → route_by_intent
    → agent（bind catalog.agent_tools() + suggest_actions）
        ├ 读工具：engine.execute(allow_write=False)
        ├ 写工具：整步挂起 → pending_write → confirm_ticket
        │     interrupt(ticket_preview)
        │       ├ 确认 → engine.execute(allow_write=True) → ToolMessage → agent 续跑
        │       └ 取消 → 写工具权限拒绝 + 读工具照跑 → ToolMessage → agent 续跑
        └ 收敛 → finalize_log
```

### 4.3 三个全局不变量

1. **写操作只有一条执行路径**：`engine.execute(..., allow_write=True)` 只被
   `confirm_ticket`（用户确认后）和 `POST /api/actions/ticket|refund`
   （点按钮 = 确认）调用；ReAct 循环永远传 `allow_write=False`。
2. **工具清单只有一个来源**：Agent 绑定、执行查找、审计来源、静态预算估算
   全部从 `ToolCatalog` 取；没有第二份手写清单。
3. **审计是旁路**：审计写入失败只 warning，不改变工具结果、不改变 HTTP
   状态码、不阻断写队列。

## 5. 工具注册中心与 catalog

### 5.1 `ToolSpec`

```python
@dataclass(frozen=True)
class ToolSpec:
    tool: BaseTool                 # LangChain 可执行对象
    name: str                      # 工具名（模型看到的）
    description: str               # 用途描述（模型看到的）
    parameters: dict[str, Any]     # JSON Schema 参数定义
    source: str                    # "builtin" | "mcp:logistics" | "mcp:after_sales"
    permission: Literal["read", "write"] = "read"
    server_name: str | None = None
    timeout_seconds: float | None = None  # None = 按来源取默认值
    max_retries: int | None = None        # None = 读工具用 tool_max_retries，写工具 0
```

内置工具的 `parameters` 从 `tool.args_schema.model_json_schema()` 取；MCP
工具从适配器转换后的 `args_schema` 取。三样缺一不可，注册时校验，缺了直接
报错（启动失败），不允许静默进清单。

`query_faq` 在注册时写死 `timeout_seconds=rag_tool_timeout_seconds`、
`max_retries=0`（改写 + 嵌入 + 混合检索 + 重排 + 自评，重试没有意义），
把 ch04 的特例从 `execute_tool` 的 if 分支挪进注册表；其余内置工具用
`tool_timeout_seconds` / `tool_max_retries`，MCP 工具用
`mcp_tool_timeout_seconds`。

### 5.2 内置注册与插件自动发现

- `registry.register_tool(tool, *, permission="read")`：登记进进程级内置表；
  重名直接抛 `ToolRegistryError`（内置重名是代码 bug，启动即失败）。
- `registry.load_plugins()`：用 `pkgutil.iter_modules` 扫描
  `app/tools/plugins/`，逐个 import；插件模块在 import 时调用
  `register_tool(...)`。**新增内置工具 = 新增一个 .py 文件**，不修改
  `registry.py`、`catalog.py`、`app/agent/*`。
- 目录里没有插件模块时部署照常（本章不预置业务插件，验收 1 用临时目录 /
  运行时注册演示）。
- `app/tools/__init__.py` 在 **import 时**完成 `load_plugins()`，然后才暴露
  catalog 兼容导出。任何 `app.agent.*` / `app.context.budget` 的 import 都会
  先经过这里，因此插件工具不会因为导入顺序而漏进清单。

### 5.3 `ToolCatalog`

```python
class ToolCatalog:
    async def refresh(self) -> None: ...      # 每轮依赖阶段调
    def agent_tools(self) -> list[BaseTool]: ...
    def specs(self) -> list[ToolSpec]: ...
    def get(self, name: str) -> ToolSpec | None: ...
```

- **合并顺序**：内置（注册顺序）→ MCP（配置里的 Server 顺序，Server 内按
  工具名字典序）。重名时内置优先，后到的 MCP 同名工具跳过并记 error 日志；
  本轮清单里绝不出现两个同名工具。
- **refresh**：`asyncio.Lock` 串行化；0.5s 内的重复请求复用上次结果（合并
  突发请求，同时保证手工验收「改完 Server 立刻问」能拿到新清单）。每个
  Server 独立 `asyncio.wait_for(get_tools(server_name=...),
  mcp_discovery_timeout_seconds)`；成功替换该 Server 的缓存，失败保留旧
  缓存 + warning；首次失败则该 Server 无工具，不阻断对话。
- **来源归因**：按 Server 分别取工具，`source = f"mcp:{server_name}"`；
  审计、日志、catalog 诊断都从这里拿。
- **权限**：内置 `create_ticket` 登记为 `write`；其余内置与全部 MCP 工具
  默认 `read`。MCP Server 的 `annotations` / `description` **不参与权限
  判定**；将来若要把某个 MCP 工具定为写，必须在我们这侧的
  `MCP_WRITE_TOOLS: frozenset[str]` 显式登记（本章为空集）。
- **Agent 可见清单**：`catalog.agent_tools()` 的结果在 `app/agent/tools.py`
  末尾追加 `suggest_actions`（元工具不进 catalog、不落审计、不落工具轨迹）。
- **测试钩子**：`catalog.reset_for_tests()` 清空 MCP 缓存并恢复内置快照；
  单测不启动网络。

### 5.4 工具清单快照与并发

`TurnInput` 与 `ChatState` 新增 `tool_snapshot: list[dict]`：依赖阶段
`refresh()` 之后取一次快照，本轮 ReAct 循环与 confirm 节点都只认这份快照
——同一轮里工具清单不因另一个请求的刷新而漂移。

快照里**只放纯数据**（`name / description / parameters / source /
permission / server_name`），**不放 `BaseTool`**：State 会进
`AsyncSqliteSaver`，检查点序列化不了 Python 对象。执行时按快照里的名字回
catalog 取 `BaseTool`；名字在本轮内消失（极端并发）就按「未知工具」失败
回灌。`AgentDeps` 增加 `agent_tools_for(snapshot)` 注入点，默认实现按快照
解析工具并追加 `suggest_actions`；单测注入假清单。`pending_write` 同样只
存纯 dict（工具名 + 参数 + tool_call_id），执行时回 catalog 查。

## 6. 执行引擎

### 6.1 入口

```python
async def execute(
    tool_call: dict, *,
    conversation_id: int | None,
    allow_write: bool = False,
    artifacts: TurnArtifacts | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> ToolOutcome: ...
```

所有业务工具调用（ReAct 循环、confirm 节点、两个 actions 端点）只走这一处。
`run_tool(tool, tool_call, ...)` 保留为兼容壳：构造 `ToolSpec` 后转调
`execute`，ch02–ch07 的调用点按需迁移。

### 6.2 处理顺序（顺序不能挪）

1. **查找**：catalog 里没有该名字 → `ok=False`，回灌「没有名为 X 的工具，
   可用工具是…」，审计状态「失败」，`source="unknown"`。
2. **JSON Schema 校验**：`Draft202012Validator(spec.parameters)` 逐 error
   生成中文说明（字段路径 + 原因），包成
   `参数不合法：…。请修正参数后重新调用这个工具。`；审计「校验拦下」，
   `retries=0`，不执行。
3. **权限**：`spec.permission == "write"` 且 `allow_write=False` →
   `ok=False`，回灌「该操作需要用户确认后才能执行，请先征求用户同意。」；
   审计「权限拒绝」，`retries=0`。这是防御层——正常路径下写工具根本到不了
   这里（§9）。
4. **执行**：`asyncio.wait_for(tool.ainvoke(tool_call), timeout)`；
   `tool_call` 必须带 `"type": "tool_call"`，缺 id 先补（沿用
   `ensure_tool_call_id`）。
5. **异常分诊**：
   | 异常 | 结果 | 重试 |
   |---|---|---|
   | `ToolNotFound` | `ok=True, not_found=True`，原文回灌 | 否 |
   | `ToolRefusal` | `ok=True, refused=True` | 否 |
   | `ValidationError`（兜底） | 失败，校验说明 | 否 |
   | `asyncio.TimeoutError` / `TimeoutError` | `timed_out=True`，失败文案 | 读工具可重试；写工具 0 |
   | `ConnectionError` / `httpx.TransportError` / httpcore 传输异常 | 失败文案 | 读工具可重试；写工具 0 |
   | 其它异常 | 失败文案 | 否 |
   | `asyncio.CancelledError` | 继续向上抛（断连） | — |
6. **重试预算**：读工具默认 `tool_max_retries`（1 次）；写工具默认 0；
   调用方可显式覆盖。重试只对 5 里的暂时性故障；业务空结果、拒答、校验、
   权限、其它异常一律不重试。`attempts = 1 + retries`，`retries = attempts-1`
   回填 `ToolOutcome.retries`。
7. **结果格式化**（§7），再按 `TOOL_RESULT_MAX_TOKENS` 截断（沿用 `_cap_outcome`）。
8. **审计**（§8），best-effort，不改变上面的结果。

### 6.3 `ToolOutcome` 扩展

在现有字段上新增（都有默认值，旧构造点不破）：

```python
retries: int = 0          # 实际重试次数
timed_out: bool = False   # 最终是否因超时失败
denied: bool = False      # 是否因权限拒绝/用户取消
```

SSE 的 `tool_end` 事件带上 `denied`，前端徽章可区分「已取消」与「失败」。

### 6.4 失败文案

沿用 ch02 的口径：**哪个工具、为什么、别猜**。超时写「查询超时（超过 X
秒）」+ 已重试 N 次；异常写「执行出错（类型）」。结尾固定一句「这项信息
这次没有查到，请如实告诉用户暂时查不到，不要凭常识推测。」——ch01 花整章
按住的幻觉，不能因为换了执行引擎就松掉。

## 7. 结果格式化

`app/tools/format.py` 维护 `name -> formatter` 注册表：

```python
Formatter = Callable[[dict | None, str], str]   # (structured_content, text)
```

| 工具 | 格式化行为 |
|---|---|
| 内置工具 | 原样返回（返回值本来就是给人/模型读的） |
| `query_logistics` | 取 `tracking_no` + `traces`；`status_code` 翻「已揽收 / 到达分拣中心 / 运输中 / 派送中 / 已签收」，按时间列出；丢掉内部字段 |
| `query_warranty` | 取品类、`warranty_code` 翻「在保 / 已过保」、保修截止日，输出一句结论 |
| `query_return_progress` | 取 `return_no`、`stage_code` 翻「已申请 / 审核中 / 已收货 / 退款中 / 已完成」、提交与更新时间 |
| 未注册的新 MCP 工具 | 默认：有 `structured_content` → `json.dumps(..., ensure_ascii=False)`；否则取文本。**中文不转义** |

MCP 工具的结果从 `ToolMessage.artifact["structured_content"]` 取；没有
artifact 时退回 `message.content`。格式化发生在截断和审计之前，模型与审计
看到的是同一份格式化文本（审计只截摘要）。

## 8. 审计

### 8.1 DDL（`sql/05_schema.sql`）

```sql
SET NAMES utf8mb4;

CREATE TABLE tool_audit_logs (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id BIGINT UNSIGNED NULL                    COMMENT '所属会话,不挂外键',
  tool_call_id    VARCHAR(64)     NULL                    COMMENT '本轮工具调用 id',
  tool_name       VARCHAR(128)    NOT NULL                COMMENT '工具名',
  source          VARCHAR(64)     NOT NULL                COMMENT 'builtin / mcp:<server> / unknown',
  arguments       JSON            NULL                    COMMENT '调用参数,中文不转义',
  result_summary  TEXT            NULL                    COMMENT '结果或错误摘要(截断)',
  status          ENUM('成功','失败','超时','校验拦下','权限拒绝') NOT NULL COMMENT '本次调用的结局',
  error           TEXT            NULL                    COMMENT '失败/超时/拦下的原因',
  retries         INT             NOT NULL DEFAULT 0      COMMENT '实际重试次数',
  elapsed_ms      INT             NOT NULL DEFAULT 0      COMMENT '含重试的总耗时',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '调用时间',
  PRIMARY KEY (id),
  KEY idx_audit_conversation (conversation_id),
  KEY idx_audit_tool_call (tool_call_id),
  KEY idx_audit_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='工具调用审计';
```

**不挂外键**（需求 5）。ORM 映射用通用 `Enum` / `JSON`（跨方言），主键
`BIGINT_ID`；SQLite 内存库单测可直接建表。

### 8.2 状态映射

| 结局 | status |
|---|---|
| `ok=True`（含 `not_found` / `refused`） | 成功（摘要注明「未命中 / 证据不足」） |
| 参数校验失败 | 校验拦下 |
| 权限拒绝 / 用户取消 | 权限拒绝 |
| 超时且重试用尽 | 超时 |
| 其它异常 / 未知工具 | 失败 |

`arguments` = `json.dumps(tool_call["args"], ensure_ascii=False)`；
`result_summary` = 格式化结果前 `tool_audit_summary_chars`（默认 500）字；
`error` = 失败文案或校验/权限原因；`retries` / `elapsed_ms` 来自引擎。

### 8.3 写入策略

`app/tools/audit.py::record_tool_audit(...)`：

- 独立 `async_session_factory()` 短事务，`asyncio.wait_for(..., 2s)`；
- 任何异常只 `logger.warning`，**绝不抛出**——写审计失败不能把成功的工具
  调用变成失败，也不能把权限拒绝变成工具故障；
- 不经过 `WriteQueue`（审计不参与聊天消息的顺序屏障）；
- 单测 monkeypatch 这个函数断言参数，不依赖真库。

`confirm_ticket` 的取消分支直接调 `record_tool_audit` 写「权限拒绝」，
因为那次 `create_ticket` 根本没进 engine 的执行路径。

## 9. 写操作确认流

### 9.1 图与 State

```
agent ──(pending_write 非空)──> confirm_ticket ──(无条件边)──> agent
  │                                  ▲
  └──(无 pending)──> offer_refund / finalize_log
                     或直接 finalize_log
```

`ChatState` 新增（全部可 JSON 序列化）：

| 字段 | 含义 |
|---|---|
| `pending_write: dict \| None` | 被挂起的一整步：`{"calls": [...], "ai_message_id": "...", "preamble": "...", "stage": "awaiting_confirmation"}` |
| `agent_continuation: bool` | confirm 放行后，agent 节点「接着跑」的标志 |
| `resume_decision: str \| None` | `confirm` / `cancel`，仅日志用 |
| `tool_snapshot: list[dict]` | 本轮工具清单快照（ToolSpec 的纯 dict 形式）；agent 与 confirm 共用 |

`after_agent_key` 先判 `pending_write`：非空 → `confirm_ticket`；否则走
原有 refund_form / finalize 逻辑。`confirm_ticket` 无条件边回 `agent`。

`resolve_coreference` 的正常轮清理列表加上
`pending_write=None / agent_continuation=False / resume_decision=None`，
防止上一轮的待确认状态残留。

### 9.2 Agent 侧拦截

`run_react_loop` 在拿到 `valid_calls` 后：

1. 从本轮快照查每个调用的权限；
2. 只要含 `write`，**这一步的调用全部不执行**（读工具也一起等，保证整步的
   `tool_call_id` 同时闭合）；
3. 把 `AIMessage(preamble, tool_calls=calls)` 追加进 state 与 work，不追加
   任何 `ToolMessage`；
4. 返回 `pending_write`（普通 dict，含 calls / ai_message_id / preamble）；
5. 图路由到 `confirm_ticket`。

ReAct 循环里没有任何 `allow_write=True` 的调用点。即使模型在正文里写
「已为您建单」，它也没有执行路径。

### 9.3 `confirm_ticket` 节点

```python
async def confirm_ticket(state):
    pending = state["pending_write"]
    write_call = 第一个 permission=write 的调用
    decision = interrupt({
        "type": "ticket_preview",
        "tool_call_id": write_call["id"],
        "ticket_type": write_call["args"].get("ticket_type") or "售后",
        "description": write_call["args"].get("description") or "",
    })
    # resume 后从这里继续；interrupt 之前只做纯计算，重执行安全
    confirmed = decision.get("decision") == "confirm"
    outcomes = []
    for call in pending["calls"]:
        if permission(call) == "write" and not confirmed:
            outcome = denied_outcome(call)      # 权限拒绝 + 审计
        else:
            outcome = await engine.execute(
                call, allow_write=(permission(call) == "write")
            )
        emit tool_start / tool_end
        outcomes.append(outcome)
    rows = build_trace_rows(conversation_id, rebuilt_ai_message, outcomes)
    emit tool_trace（assistant + tool 落库）
    emit citations（若有）
    return {"messages": tool_messages, "pending_write": None,
            "agent_continuation": True, "resume_decision": decision}
```

- `interrupt()` 之前只拼预览 payload，没有副作用；resume 时节点从头重执行，
  `interrupt()` 直接返回决策值。
- **取消时读工具照跑、写工具不执行**：读工具是用户本来就要的查询；写工具
  产出 `ok=False, denied=True` 的 ToolOutcome，回灌「用户取消了建单，工单
  没有创建。请告诉用户未创建，不要声称已提交。」，并直接写审计「权限拒绝」。
- `build_trace_rows` 用重建的 `AIMessage(preamble, tool_calls=calls)`（只读
  `.text` / `.tool_calls`），不重复写 state。
- 模型若再次调用 `create_ticket`，循环会再次挂起 → 再次确认；步数预算兜底。

### 9.4 Agent 续跑

`run_react_loop` 的模型视图：

```
build_agent_context(static, MySQL 历史, 当前 user, 动态合并消息)
  + state 里「最后一条 HumanMessage 之后」的所有消息
```

- 正常轮：最后一条 HumanMessage 就是当前 user，尾部为空 → 行为与 ch07 一致；
- 续跑轮：尾部 = `AIMessage(tool_calls)` + confirm 节点刚追加的 ToolMessages
  → 模型接着想下一步，不重放已生成的 token、不重复执行已完成的读工具。
- `produced` 只收续跑段新产生的消息；步数 / Token 预算从续跑段重新起算，
  `initial_used` 含尾部。
- `_fallback_work` 同步改成「从末尾找最后一条 HumanMessage」再切，不再假设
  `messages[-1]` 是当前 user；尾部同样追加。

### 9.5 中断的流式呈现

`stream_turn` 的 `updates` 分支新增：

```python
if isinstance(data, dict) and "__interrupt__" in data:
    interrupt_value = data["__interrupt__"][0].value   # {"type": "ticket_preview", ...}
    标记 interrupted = True
    yield ServerSentEvent(event=interrupt_value["type"], data=去掉 type 的 payload)
```

- `finally` 里若本轮流被中断：**不投写队列**（前言已随 AI 消息进检查点，
  resume 时由 confirm 节点连同工具轨迹一起落库），避免前言落两遍；
- 正常结束仍按原逻辑投最终 assistant 文本；
- `done` 照发，附 `interrupted: true`，前端据此恢复输入并保留预览卡。

### 9.6 Resume 接口

`POST /api/chat/resume`（SSE）：

```json
{ "session_id": "...", "user_id": "...", "conversation_id": 42, "decision": "confirm" }
```

- `conversation_id` 可选：显式传（前端从 `done` 记住）或走 session 映射；
- 依赖阶段：定会话 → `get_for_user` 归属校验（404）→ 写队列屏障 →
  `graph.aget_state`；`snapshot.interrupts` 为空 → **400**（没有待确认操作）；
- 流式阶段：`graph.astream(Command(resume={"decision": decision}), config,
  stream_mode=["custom", "updates"], version="v2")`，复用同一套事件翻译与
  收尾逻辑；`done` 带 `conversation_id`；
- **不写用户消息、不重新分类意图、不重读预算/分层**——锚点与上下文都在
  检查点/MySQL 里；
- `decision` 只接受 `confirm` / `cancel`（pydantic Literal），其它 400。

### 9.7 待确认时用户直接发新消息

用户在卡片未点时发新消息 = 放弃这次确认：

- `/api/chat` 依赖阶段发现 `snapshot.interrupts` 非空且本次不是 resume →
  给这条 `create_ticket` 补一条「权限拒绝」审计（reason：未确认即发起新
  消息）；
- 新轮正常开始；尾部悬空的 `AIMessage(tool_calls)` 由
  `resolve_coreference` 的 `sanitize_messages` 清掉；`pending_write` 同步清空；
- 实现前先用 `InMemorySaver` 写一条集成测试验证 LangGraph 对「中断中收到
  新输入」的行为。若 LangGraph 拒绝新输入，则该场景返回 **409**，前端提示
  「请先确认或取消工单预览」——不静默吞掉。

### 9.8 检查点与故障边界

- `thread_id = conversation_id`，中断随检查点持久化；进程重启后 resume 仍
  可用（客户端需带 conversation_id）。
- 残余风险：用户点确认后、`tickets` 已写入但节点更新未落检查点时进程崩溃，
  重试 resume 会重复建单。`create_ticket` 仍非幂等，本章不引入幂等键；
  与 ch02 同一量级的已知风险，写进 dev-notes。

## 10. MCP Server

### 10.1 进程与传输

```bash
uv run python -m mcp_servers.logistics     # 默认 127.0.0.1:9101/mcp
uv run python -m mcp_servers.after_sales   # 默认 127.0.0.1:9102/mcp
```

- `FastMCP("物流查询", host=..., port=...)` / `FastMCP("售后服务", host=..., port=...)`；
  `@mcp.tool()` 登记；`run(transport="streamable-http")`；
- 端口可由 `MCP_LOGISTICS_PORT` / `MCP_AFTER_SALES_PORT` 覆盖，CLI
  `--port` / `--host` 优先级更高；
- 只监听 `127.0.0.1`（默认），不做鉴权；本章不部署到远程。

### 10.2 工具与 mock 数据

| Server | 工具 | 返回（内部码） |
|---|---|---|
| 物流 | `query_logistics(order_id)` | `tracking_no` + `traces[{time, status_code}]`，`status_code ∈ {PICKED_UP, SORTING, IN_TRANSIT, DELIVERING, SIGNED}` |
| 售后 | `query_warranty(order_id)` | `category / warranty_code ∈ {IN_WARRANTY, EXPIRED} / warranty_until` |
| 售后 | `query_return_progress(order_id)` | `return_no / stage_code ∈ {APPLIED, REVIEWING, RECEIVED, REFUNDING, COMPLETED} / submitted_at / updated_at` |

- mock 口径照 ch02：`hashlib` 播种（不用内置 `hash()`）、同入参同结果、
  日期基准取今天、不接真实系统、不建表；
- 订单与物流共用 `mock_data.order.mock_order_timeline`：下单日早于第一条
  轨迹，已签收时 `signed_at` = 最后一条轨迹日期；`app.tools.order.lookup_order`
  与 MCP `query_logistics` 因此永远一致；
- 在保判定：按品类给 12 个月保修，从 `signed_at`（未签收则 `created_at`）
  起算；今天在保修期内 → `IN_WARRANTY`，否则 `EXPIRED`；
- 退货进度：按订单号播种出 5 档之一，日期在签收后 1–15 天内；
- 返回 dict（不是拼好的中文）——翻人话是客服系统执行引擎的职责（§7）。

### 10.3 客户端配置

```python
client = MultiServerMCPClient(
    {
        "logistics": {"transport": "streamable_http", "url": settings.mcp_logistics_url},
        "after_sales": {"transport": "streamable_http", "url": settings.mcp_after_sales_url},
    },
    handle_tool_errors=False,   # MCP 执行错误照常抛，由引擎分诊
    tool_name_prefix=False,     # 三个工具名两两不重名，不加前缀
)
```

- 无长连接会话：适配器默认「一次调用建一次会话」，进程里没有需要关闭的
  MCP 连接；lifespan 只在启动时做一次预热发现（失败只 warning），关停
  不需要额外收尾；
- `handle_tool_errors=False` 是关键：默认 `True` 会把 MCP 执行错误包成一条
  「成功」的 ToolMessage，绕过引擎的重试/审计分诊。

## 11. 前端（Vibe Coding，不进 TDD / code review）

- 新 SSE 事件 `ticket_preview`：`{tool_call_id, ticket_type, description}`；
- 渲染预览卡片（行级，不在气泡里，和订单卡/退款表单同级）：
  - 标题「工单预览」；
  - 两行字段：工单类型、问题描述；
  - 两个按钮：「确认提交」「取消」；
- 点击后禁用两钮 → `POST /api/chat/resume`，读同款 SSE 流，token 照常渲染
  进一个新的回复气泡；卡片标「已提交 / 已取消」，并显示后端系统提示；
- 请求失败（网络/400/503）恢复按钮并显示系统提示；中断仍在检查点，可重试；
- 卡片不随 `done` 重绘擦除；刷新页面不恢复预览卡（与订单卡一致）；
- `conversation_id` 从 `done` 事件记住，resume 时显式带上。

## 12. 上下文预算重新校准

工具集从「5 内置 + suggest_actions」变为「4 内置 + 3 MCP + suggest_actions」，
静态 System + 工具 schema 的估算变化。处理方式（用户 2026-12-09 拍板）：

1. 实现完成后，用起好两个 MCP Server 的 catalog 跑
   `estimate_static_prompt_tokens(agent_max_steps)`，得到新实际值 `M`；
2. `context_system_reserve_tokens = ceil(M / 10) * 10 + 10`（固定公式，
   不留口头「建议」）；
3. 重新计算演示配置预算（18000 / 2000 / 2000 / 3 / 1200 / top_k=5），更新：
   - `tests/test_context_budget.py`（history / layer1 / layer2 / system_reserve）
   - `tests/test_config.py`（reserve 默认值）
   - `tests/test_context_observability.py`（示例预算数字）
   - `eval/run_ch07_eval.py`（budget 用例的期望值与打印）
   - `app/config.py`、`app/context/budget.py` 的注释
4. 启动自检（`actual > reserve` warning）保留；测试
   `test_static_prompt_estimate_is_below_default_reserve` 继续成立（单测环境
   无 MCP 工具，估算只会更小）。
5. `estimate_static_prompt_tokens` 改为从 `catalog.agent_tools()` 取清单。

**换工具集必须重跑** `tests/test_context_budget.py`、`demo-cascade`，这一条
从 ch07 延续。

## 13. 配置与文件变更

### 13.1 新增配置（`app/config.py` + `.env.example`）

```dotenv
MCP_LOGISTICS_URL=http://127.0.0.1:9101/mcp
MCP_AFTER_SALES_URL=http://127.0.0.1:9102/mcp
MCP_DISCOVERY_TIMEOUT_SECONDS=3
MCP_TOOL_TIMEOUT_SECONDS=10
MCP_LOGISTICS_PORT=9101
MCP_AFTER_SALES_PORT=9102
```

- 客户端只读 `*_URL`；端口给 Server 进程自己用；
- `TOOL_TIMEOUT_SECONDS=5` / `TOOL_MAX_RETRIES=1` 继续管内置工具；
  MCP 工具默认用 `MCP_TOOL_TIMEOUT_SECONDS`；
- 新增 `TOOL_AUDIT_SUMMARY_CHARS=500`；
- `CONTEXT_SYSTEM_RESERVE_TOKENS` 按 §12 更新。

### 13.2 文件变更清单

**新增**

- `app/tools/spec.py` / `registry.py` / `catalog.py` / `engine.py` /
  `format.py` / `audit.py` / `mcp_client.py`
- `app/tools/plugins/__init__.py`
- `app/repositories/audit.py`
- `mcp_servers/__init__.py` / `logistics.py` / `after_sales.py` / `mock.py`
- `mock_data/__init__.py` / `order.py` / `warranty.py` / `return_flow.py`
- `sql/05_schema.sql`
- `eval/run_ch08_eval.py`
- `tests/test_tool_registry.py` / `test_tool_catalog.py` / `test_tool_engine.py` /
  `test_tool_audit.py` / `test_mcp_servers.py` / `test_confirm_flow.py` /
  `test_ticket_resume.py`
- `dev-notes/ch08.md`

**修改**

- `app/tools/__init__.py`（改为 catalog 兼容导出）、`runner.py`（兼容壳）、
  `order.py` / `_mock.py`（改用 `mock_data`）、`ticket.py`（描述加强）
- `app/agent/tools.py`、`tool_exec.py`、`react.py`、`nodes.py`、`graph.py`、
  `state.py`、`streaming.py`
- `app/routers/chat.py`（refresh + resume 端点）、`actions.py`（走 engine）、
  `schemas.py`（ResumeRequest）
- `app/models.py`、`app/main.py`（启动预热发现）、`app/config.py`
- `app/context/budget.py`
- `static/index.html`
- `pyproject.toml`、`.env.example`
- `tests/agent_fakes.py`、受影响的既有单测、`eval/run_ch05_eval.py` /
  `run_ch06_eval.py` / `run_ch07_eval.py` / `run_tool_eval.py`（物流用例
  前置 MCP Server）
- `scripts/bare_agent_loop.py`（不再依赖 query_logistics）
- `CLAUDE.md`、`README.md`（章节表 / 命令 / 前置条件）

**删除**

- `app/tools/logistics.py`（内置物流，由 MCP 接管）

## 14. 错误处理与边界

| 场景 | 行为 |
|---|---|
| MCP Server 未启动（发现阶段） | 该 Server 无工具，warning，不阻断对话；内置工具照常 |
| MCP Server 中途挂掉（发现失败） | 保留 last-known-good 清单；调用时连接失败 → 工具失败文案 + 审计「失败」 |
| MCP 工具执行报错 | `handle_tool_errors=False` 抛出 → 引擎分诊；不重试（非传输错误） |
| 参数校验失败 | 回灌校验说明，审计「校验拦下」，模型可改参数重调 |
| 写工具未获确认 | 引擎拒绝，审计「权限拒绝」，模型没有任何绕过路径 |
| 用户取消 | 写工具不执行，审计「权限拒绝」；读工具照跑；模型收到「未创建」 |
| resume 时没有待确认中断 | 400；前端提示 |
| resume 用户不匹配 / 会话不存在 | 404 |
| 审计表不存在 / 写审计失败 | warning；工具结果不变；服务可继续运行 |
| 工具重名（MCP 与内置 / MCP 之间） | 后到者跳过 + error；清单里不出现两个同名工具 |
| 用户待确认时发新消息 | 视为放弃确认：补「权限拒绝」审计，新轮正常（§9.7；LangGraph 若拒绝新输入则 409） |
| 断连发生在确认执行中途 | 残余风险：工单可能已建但检查点未落；本章接受并记录（§9.8） |
| 客户端断连取消工具调用 | `CancelledError` 继续上抛，不吞成工具失败（沿用 ch02） |

## 15. 测试与验收

### 15.1 单测（不打真上游、不打真库、不打真网络）

- **注册表**：`register_tool` 重名报错；临时插件目录自动发现；新插件工具
  出现在 `catalog.agent_tools()`。
- **catalog**：合并顺序；重名跳过；refresh 成功替换、失败保旧、首次失败为
  空；0.5s 合并；权限默认 read，`MCP_WRITE_TOOLS` 显式才 write。
- **engine**：JSON Schema 校验（类型 / 必填 / 越界）；校验拦截不重试；
  写权限拒绝；只读暂时性故障重试 N 次；写工具 0 重试；`ToolNotFound` /
  `ToolRefusal` 不重试；格式化（枚举翻译、中文不转义）；截断；`ToolOutcome`
  的 retries / timed_out / denied。
- **audit**：五类状态映射；参数/摘要截断；写着失败只 warning（monkeypatch
  抛错）。
- **MCP Server 纯函数**：确定性（同入参同结果）、时间线一致（订单 vs 物流）、
  在保边界、退货进度档位；直接调用 `mcp_servers.*` 里被 `@mcp.tool()`
  装饰后的原函数，不起进程。
- **确认流**：用 `InMemorySaver` + 假模型 + 假工具跑全图——
  - 写工具调用 → 图停在 confirm_ticket，SSE 事件含 `ticket_preview`；
  - `Command(resume={"decision":"confirm"})` → 工具执行一次、ToolMessage
    进 state、最终回答含工单号；
  - `cancel` → 工具未执行、ToolMessage 是「未创建」、审计权限拒绝；
  - 续跑模型视图 = 历史 + 尾部工具对，不重放 token；
  - 非 resume 新输入 → pending 被清理、审计权限拒绝（§9.7）。
- **resume 端点**：无中断 400、越权 404、decision 非枚举 400；成功流的事件
  序列与落库。
- **既有测试**：`tests/agent_fakes.py` 增加 `tool_snapshot` / 假 catalog；
  依赖 `query_logistics` 的用例改用 `query_order` 或注册假工具。

### 15.2 评估（`eval/run_ch08_eval.py`，真上游 + 真库 + 真 HTTP）

| case | 验什么 |
|---|---|
| `register` | 运行时注册新工具 → 脚本/真模型驱动 Agent 调用 → 回答含工具结果 |
| `mcp-logistics` | 起物流 Server，问「订单 1001 的物流到哪了」→ Agent 通过 MCP 查到轨迹 |
| `mcp-after-sales` | 「还在保修吗」「退货进度到哪了」→ 在保 / 退货进度 |
| `mcp-refresh` | 临时 MCP Server 子进程 → 刷新 → 重启并多注册一个工具 → 再刷新，新工具出现且主进程未重启 |
| `ticket-confirm` | 缺描述先追问（真上游）→ 预览事件 → confirm → `tickets` +1、回复带工单号、审计成功 |
| `ticket-cancel` | 预览 → cancel → `tickets` 不变、审计「权限拒绝」 |
| `timeout-read` | 假慢只读工具 → 重试 1 次、审计「超时」、retries=1、elapsed_ms > 0 |
| `timeout-write` | 假慢写工具 → 不重试、审计 retries=0 |

前置：两个 MCP Server 已启动；MySQL 已跑 `sql/05_schema.sql`；Ollama 在跑
（涉及知识类用例时）。

Prompt 类产出（建单追问规则、`AGENT_ADDENDUM` 调整、工具描述）不写单测，
用 `ticket-confirm` 的「缺描述先追问」与 `eval.run_prompt_probe` 的硬边界
断言验证；改 Prompt / 工具 schema 都要重跑 §12 的预算校准。

### 15.3 前端验证

- Node 最小 DOM 桩：`ticket_preview` → 卡片渲染 → 点确认发出 resume 请求 →
  token 渲染 → 卡片状态；点取消同理；请求失败恢复按钮。
- Chrome 无头截图 + 读图：预览卡视觉、确认后回复带工单号。

## 16. 已定设计决策（改之前先读理由）

| 决策 | 一句话理由 |
|---|---|
| **工具清单唯一来源是 catalog** | 手写清单会漏绑新工具；症状是「偶尔不调某个工具」，看起来像运气问题 |
| **内置插件目录自动发现** | 验收 1 要求「只做注册动作、不动核心代码」；目录扫描比维护一个 import 列表可靠 |
| **MCP 每轮 refresh + last-known-good** | 「现问现拿」要求 Server 重启加工具后立刻可见；失败保旧保证 Server 挂了对话不塌 |
| **重名跳过而不是覆盖** | 同名工具无法从名字归因，模型也会迷惑；内置优先保证核心能力不被外部顶掉 |
| **MCP 权限只认我们这侧** | Server 的用途声明/注解是对方写的、不可信；默认只读、写工具必须我们显式登记 |
| **JSON Schema 前置校验** | 内置与 MCP 用同一套规则；拦在引擎里才能统一回灌与审计，不依赖各工具自己的 pydantic |
| **重试只给暂时性故障** | 参数错误/业务空结果重试只是把确定失败拖成慢失败；写操作重试可能重复建单 |
| **写操作 0 自动重试** | 超时未必没执行，重复执行比失败更糟（需求 4） |
| **审计旁路、不挂外键** | 审计是观测，不是业务事实；外键会把审计写入和业务写入绑死 |
| **写工具整步挂起** | 半执行的一步会留下悬空 tool_call；整步挂起让 tool_call_id 同时闭合 |
| **confirm 节点单独成节点** | `interrupt()` resume 会重执行整个节点；放进 ReAct 循环会重跑模型、重放 token |
| **副作用在 interrupt 之后** | 重执行安全；首次运行只拼预览 payload |
| **取消时读工具照跑、写工具拒绝** | 读工具是用户本来就要的查询；取消只针对写 |
| **resume 不写用户消息、不重新分类** | 它不是一轮新对话，是同一轮的中断续跑；写消息/分类会把上下文弄脏 |
| **续跑追加「最后一条 Human 之后的消息」** | 正常轮尾部为空、行为不变；续跑轮天然只带本轮已产生的工具对 |
| **新消息顶掉待确认 = 放弃确认** | 用户已经用行为表达不要这张卡；补审计 + sanitize 清理比卡住输入更自然 |
| **MCP 结果翻人话放引擎** | 需求 4 明确要求执行引擎统一格式化；Server 只给结构化数据 + 内部码 |
| **`handle_tool_errors=False`** | 默认 True 会把 MCP 错误包成成功 ToolMessage，绕过重试/审计 |
| **无长连接 MCP 会话** | 适配器一次调用建一次会话；单进程客服系统不需要额外的连接生命周期 |
| **动作按钮路径仍直执行** | ch05 的按钮建单「点按钮本身就是用户确认」；行为保持，只补审计 |
| **预算常量随工具体重新校准** | 静态 schema 变了，旧预留不再准确；演示数字是校准产物，不是永恒常数（用户已拍板） |

## 17. 风险与后续

1. **`create_ticket` 非幂等**：确认后进程崩溃在「已写 tickets、未落检查点」
   窗口内，重试 resume 可能重复建单。后续可给 tickets 加幂等键或用审计
   tool_call_id 去重；本章不做。
2. **LangGraph「中断中收到新输入」的行为**需在实现前用 InMemorySaver 验证；
   若不支持，按 §9.7 退化为 409。
3. **MCP 工具调用的每次新会话**有连接开销（本机可忽略）；若将来远程部署，
   再引入长连接 / 连接池。
4. **审计旁路可能丢行**（库挂/超时）；这是刻意的，审计不能反压业务。
5. **断连取消的工具调用不落审计**：取消路径按 ch02 继续上抛；若要补审计，
   需要单独的审计任务队列，留给后续。
6. **前端刷新丢失预览卡**：中断仍在检查点，但没有卡片入口；用户只能发新
   消息（按放弃确认处理）。多会话/恢复 UI 留给后续。

## 18. 交付物

- spec：本文件；
- plan：`docs/superpowers/plans/2026-12-10-ch08-tool-system.md`；
- 代码：§13.2 清单；
- 单测：`uv run pytest -q` 全绿（原有 587 个 + 本章新增）；
- 评估：`eval/run_ch08_eval.py` 全 case 通过；受影响的 ch05–ch07 评估按
  新前置条件复跑；
- 文档：`dev-notes/ch08.md` 按阶段追记；`CLAUDE.md` / `README.md` 更新
  章节表、命令、MCP 前置条件与新的预算数字；
- 演示命令：
  ```bash
  # 终端 1/2：两个业务 MCP Server
  uv run python -m mcp_servers.logistics
  uv run python -m mcp_servers.after_sales

  # 终端 3：客服系统
  uv run uvicorn app.main:app --reload

  # 建审计表（一次性）
  mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/05_schema.sql

  # 验收
  uv run python -m eval.run_ch08_eval --case mcp-logistics
  uv run python -m eval.run_ch08_eval --case ticket-confirm
  uv run python -m eval.run_ch08_eval --case timeout-read
  ```
