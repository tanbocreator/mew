# Mew help · 电商智能客服

按章推进的智能客服系统。每一章是一个能独立验收的闭环。

**当前：ch10 模型微调：多标签主题分类器** —— ch01 的纯对话链路、ch02 的四张表 / 工具链
（ch08 起内置 4 个 + 3 个 MCP 工具）、ch03 的 RAG 知识库、ch04 的混合检索与重排、
ch05 的 LangGraph Workflow、ch06 的正式分流器、ch07 的三层上下文管理、ch08 的
即插即用工具系统、ch09 的可观测性与数据飞轮都已完成。ch10 给飞轮攒下的低置信度问题池
装了**微调的多标签主题分类器**：全系统唯一一份 17 类权威类目表；从问题池捞真实问题 +
大模型照术语表造 1100 条模拟问题补足，清洗（脱敏/纠错）、LLM 预标 + 40 条人工抽审、
80/10/10 多标签迭代分层、规则增强只扩训练集；哈工大讯飞 RoBERTa-wwm-ext 全参微调
（早停 + 正则 + 多标签 2 倍过采样 + 验证集阈值校准）；导出 ONNX 独立 CPU 推理服务挂在旁路，
后台 worker 攒够一批自动归类（或 CLI 手动补跑），结果写 `topic_classifications`，
飞轮后台新增 `/admin/topics` 主题分布页——哪类问题堆得多一眼看出来。实时对话主链路不调它。

## 快速开始

```bash
uv sync                                    # 装依赖（Python 3.12）
cp .env.example .env                       # 填 LLM_API_KEY 与数据库口令

mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/02_seed.sql  # 7 条 FAQ
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/03_schema.sql # ch03 两张表
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql # ch04 两张表
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/ch07-context.sql # ch07 summary 投影 + 锚点
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/ch07-layers.sql  # ch07 层锚点 + 分段摘要表
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/05_schema.sql    # ch08 tool_audit_logs 审计表
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/06_schema.sql    # ch09 review_queue/eval_runs + low_confidence 两列
mysql -h <host> -u root -p --default-character-set=utf8mb4 < sql/07_schema.sql    # ch10 topic_classifications

# ch03/ch04/ch06 前置：本地 Ollama 有 bge-m3（1024 维），Milvus 可达
# Windows 本机可先起服务：D:\ollama-0.40.11\ollama.exe serve
ollama pull bge-m3
uv run python -m scripts.smoke_embedding   # 嵌入连通性
uv run python -m scripts.smoke_milvus      # Milvus 连通性
uv run python -m scripts.smoke_hybrid      # 原生 BM25 + 中文 analyzer + hybrid_search
uv run python -m scripts.setup_reranker    # 下载 bge-reranker-v2-m3（装到 RERANK_MODEL_PATH）
uv run python -m scripts.smoke_reranker    # 重排加载、打分、CUDA 延迟
uv run python -m scripts.build_knowledge   # 文档 + FAQ + 挖掘保留项 → 知识库

# ⚠️ 从 ch03 升级到 ch04 必须重建集合（Milvus schema v2：新增 text 字段与 BM25 Function）
# uv run python -m scripts.build_knowledge --reset

# ch05：祛魅热身——不引 LangGraph 的裸 ReAct 循环，零成本演示
uv run python -m scripts.bare_agent_loop --fake

# ch07：三层上下文 / 后台摘要 / 多会话
uv run python -m eval.run_ch07_eval --case budget        # 零上游，打印 6104/4272/1831
uv run python -m eval.run_ch07_eval --case default-20    # 默认窗口 24 轮，无压缩
uv run python -m eval.run_ch07_eval --case demo-cascade  # 演示配置，层1降级→摘要→召回
uv run python -m eval.run_ch07_eval --case summary-quality
uv run python -m eval.run_ch07_eval --case sidebar-api

# ch08：两个业务 MCP Server（终端 1 / 2）
uv run python -m mcp_servers.logistics   # 127.0.0.1:9101/mcp
uv run python -m mcp_servers.after_sales # 127.0.0.1:9102/mcp

# ch09：Langfuse 自部署见 deploy/langfuse.md（VM 192.168.172.130:3000，v4.99.0）
# 验收前置：sql/06_schema.sql 已跑 + Langfuse 在跑 + 服务 localhost:8000
uv run python -m scripts.calibrate_evidence_confidence   # 阈值校准（无 CUDA 加 RERANK_DEVICE=cpu）
uv run python -m scripts.cost_by_intent --days 7         # 按意图汇总 token 花销
uv run python -m eval.run_eval_pipeline --manual         # 手动跑一轮评估落 eval_runs
uv run python -m eval.run_ch09_eval --case flywheel      # 标注样例 14/14
uv run python -m eval.run_ch09_eval --case trace         # 验收 1：Langfuse 完整 trace 树
uv run python -m eval.run_ch09_eval --case cost-by-intent # 验收 5：按意图 token 花销表
uv run python -m eval.run_ch09_eval --case loop          # 验收 2+3：兜底→待审→通过→答对
uv run python -m eval.run_ch09_eval --case feedback      # 验收 4：👎 落池→归并进待审
uv run python -m eval.run_ch09_eval --case eval-trend    # 验收 6：两轮评估趋势对比

# ch08 验收（前置：两个 MCP Server 在跑 + sql/05_schema.sql 已跑）
uv run python -m eval.run_ch08_eval --case register        # 零上游
uv run python -m eval.run_ch08_eval --case mcp-logistics   # 真 HTTP + 真上游
uv run python -m eval.run_ch08_eval --case mcp-after-sales # 真 HTTP + 真模型（需 Ollama + Milvus）
uv run python -m eval.run_ch08_eval --case mcp-refresh
uv run python -m eval.run_ch08_eval --case ticket-confirm
uv run python -m eval.run_ch08_eval --case ticket-cancel
uv run python -m eval.run_ch08_eval --case timeout-read
uv run python -m eval.run_ch08_eval --case timeout-write

# ch10 多标签主题分类器（数据管道/训练用真上游 + GPU；推理服务是独立进程）
uv run python -m scripts.topic_data collect      # 问题池真问题
uv run python -m scripts.topic_data generate     # LLM 造 1100 条模拟问题（约 84 次调用）
uv run python -m scripts.topic_data clean        # 规则脱敏/格式 + LLM 纠错 + 精确去重
uv run python -m scripts.topic_data label        # LLM 照 17 类表预标（断点续跑）
uv run python -m scripts.topic_data spotcheck    # 抽 40 条 → data/topic/spotcheck.md（人工抽审）
uv run python -m scripts.apply_topic_review      # 合并抽审纠偏 → 一致率报告
uv run python -m scripts.topic_data split        # 80/10/10 多标签分层
uv run python -m scripts.topic_data augment      # 规则增强（只扩训练集）
uv run python -m scripts.train_topic_classifier --download-base  # RoBERTa-wwm-ext 全参微调（GPU）
uv run python -m scripts.export_topic_classifier                 # 导出 ONNX + 阈值校准 + 一致性校验
uv run python -m scripts.evaluate_topic_classifier               # 测试集 P/R/F1 + 混淆矩阵报告
uv run python -m scripts.apply_topic_review --errors             # 合并人工错例复核
uv run python -m scripts.evaluate_topic_classifier               # 刷新报告
uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103  # 推理服务（独立进程 :9103）
uv run python -m scripts.classify_topics --all                   # 手动批量归类（实时主链路不调它）
uv run python -m eval.run_ch10_eval --case data                  # 零上游数据 QA
uv run python -m eval.run_ch10_eval --case metrics               # 零上游报告/错例结构
uv run python -m eval.run_ch10_eval --case multi-label           # 「买大了想退」多标签命中
uv run python -m eval.run_ch10_eval --case batch                 # 真问题归类 + 分布 API/页面

uv run uvicorn app.main:app --reload
```

打开 <http://localhost:8000/> 就是聊天页——**刷新即换新会话**，这是刻意的。
知识库的构建是**离线步骤**：不跑 `build_knowledge`，`query_faq` 只会返回“没找到”。

上游可换：改 `.env` 里的 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` 即可在
GPT / Claude / DeepSeek / Ollama 之间切换，**代码一行不动**。

## ch01 干了什么

需求四条，对应验收三条：

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 对话接口，SSE 流式逐 token 推送 | `app/routers/chat.py` + `fastapi.sse` | curl 能看到流式回复 ✅ |
| 2 | Prompt 管理，模板化 + 客服角色与行为约束 | `app/prompts/customer_service.py` | — |
| 3 | 售后描述 → 结构化字段（订单号 / 诉求类型 / 期望方案） | `app/routers/extract.py` + `with_structured_output` | 发一段描述拿到结构化 JSON ✅ |
| 4 | 多轮上下文，历史裁剪 + token 预算 | `app/memory.py` + `app/context/`（ch07 三层上下文） | 连问两轮，第二轮续上第一轮 ✅ |

### 两条请求链路

> 下面是**当前**两条请求链路。ch01 初版只有「拼 Prompt → trim_messages → astream → 写回」；
> ch02 起写队列、ch05 起改由 LangGraph 图驱动、ch07 起三层上下文、ch08 起每轮刷新
> MCP 工具清单并在写工具时中断等确认。

```
POST /api/chat                               POST /api/extract
──────────────────────────────────           ──────────────────
依赖阶段（响应流开始前）                        请求体校验（空白串 → 400）
  ├ 定会话（显式 id 或 session 映射）
  ├ 写队列屏障（等上一轮落库）                    with_structured_output(
  ├ 读历史 / 预算 / 分层（ch07）                    AfterSalesInfo,
  ├ catalog.refresh()（ch08 MCP 工具）              function_calling)
  ├ 检查点 / 种子；写 user（拿 id）                     ↓
  └ 超预算 → 400；DB 失败 → 503                 校验回来的不是 schema → 500
                                              上游失败              → 502
流式阶段（ch05+ LangGraph 图）                       ↓
  ├ resolve → classify → route → 检索/闸门/Agent   {"order_id": …,
  ├ 流式 token / tool_start / tool_end / stage     "issue_type": "换货",
  ├ 写工具 → interrupt → ticket_preview            "expected_resolution": …}
  │         → POST /api/chat/resume
  ├ 上游/图异常 → event: error
  └ 正常结束 → event: done（conversation_id / interrupted）
收尾 finally：把最终 assistant 文本投写队列（断连也写）
```

> ch02 起 user 消息在依赖阶段就落库，回复走写队列；ch08 的写工具中断流在 resume 时
> 才把前言与工具轨迹一起落库，避免重复落库。

设计上有两个刻意的选择：

- **裁剪放在 FastAPI 依赖里做。** 生成器一旦开始 `yield`，HTTP 状态码就已经发出去了、
  再也改不了。依赖在响应体开始发送之前解析，所以超预算才能拿到真正的 400 而不是流里一个 error 事件。
- **上游中途出错也把已生成的部分写回历史。** 否则用户刷新重发时，会看到自己的上一条消息出现了两次。

### SSE 事件格式

```
event: token
data: {"text":"你"}

event: tool_start                     ← ch02
data: {"name":"query_logistics","args":{"order_id":"1001"}}

event: tool_end                       ← ch02（ch04 起带 refused；ch08 起带 denied）
data: {"name":"query_logistics","ok":true,"not_found":false,"refused":false,"denied":false,"elapsed_ms":3}

event: stage                          ← ch05：节点可见性（排查/评估用）
data: {"node":"retrieve_knowledge"}

event: citations                      ← ch04/ch05：引用快照
data: {"items":[...]}

event: actions                        ← ch05：转人工 / 建工单，用户自选
data: {"items":[{"id":"transfer_human","label":"转人工"},{"id":"create_ticket","label":"建工单","ticket_type":"投诉"}]}

event: order_select                   ← ch06：缺订单号时的订单卡片
data: {"items":[{"order_id":"SO111111","product":"全价冻干猫粮","status":"已签收","amount":99.0,"created_at":"2026-11-20","signed_at":"2026-11-22"}],"intent":"退款退货","question":"我要退款"}

event: refund_form                    ← ch06：退款表单（固定类目下拉）
data: {"order_id":"SO111111","reasons":["质量问题","七天无理由","其他"],"note":"提交后由人工审核，最终结果以审核为准。"}

event: ticket_preview                 ← ch08：写操作确认（LangGraph interrupt）
data: {"tool_call_id":"c1","ticket_type":"售后","description":"屏幕坏了"}

event: error
data: {"message":"上游 500"}

event: done
data: {"session_id":"demo","conversation_id":42,"interrupted":false}
```

## ch02 干了什么

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 四张表：会话 / 消息 / FAQ / 工单 | `app/models.py` + `sql/01_schema.sql` | `scripts.smoke_db` ✅ |
| 2 | 工具链：订单 / 商品 / 物流 / FAQ / 工单（ch08 起内置 4 个 + 物流/售后 3 个 MCP 工具） | `app/tools/` | 单测 + `eval.run_tool_eval` ✅ |
| 3 | 单轮工具链编排（ch05 起由 LangGraph + ReAct 循环取代） | `app/routers/chat.py` → `app/agent/` | 三条真实用例 ✅ |
| 4 | 消息落库，响应开始后的写入走队列 | `app/repositories/` + `app/write_queue.py` | 命中 4 条 / 没找到 2 条 ✅ |

**单轮编排（历史）**：第一轮绑工具、token 照推 → 模型若调工具，执行并推 `tool_start` /
`tool_end` → **摘掉工具**把结果回灌，第二轮出最终回答。ch05 起改为 LangGraph 图 +
手写 ReAct 循环（见 ch05 节），ch08 起所有工具调用走统一执行引擎（校验 / 权限 /
重试 / 格式化 / 审计）。

### ch02 的三个刻意的选择

- **工具的形参就是送给模型的 JSON Schema。** `session` / `conversation_id` / 仓储对象
  一律不得进函数签名，要用的靠 `contextvars.ContextVar` 传——进了签名，模型就会
  开始给它编值。
- **查不到 ≠ 失败。** `ok=False` 是"工具没跑成"，`not_found=True` 是"跑了但没查到"。
  后者不重试、不标红，而且**这一对工具轨迹不落库**（只落 user + 最终回答）；
  故障照写，因为故障有诊断价值。
- **响应体开始发送之后的写入一律 `put_nowait` 投队列。** 那时 HTTP 状态码已经发出去了，
  断连时 `finally` 里的 `await` 会被立刻再次取消，什么都写不进去。

## ch03 干了什么

`query_faq` 的**入参契约一行没改**，只把数据源从 `faq` 表的 `LIKE` 换成了
稠密语义检索。四块内容：

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | Markdown 结构感知切块 | `app/rag/chunker.py` | 4 篇文档 19 块，长表格按行拆且重复表头 |
| 2 | 历史对话挖掘 QA | `scripts/mine_qa.py` + `qa_extraction_staging` | 抽取 → 精确/语义去重 → `kept/discarded` |
| 3 | MySQL 权威 + Milvus 双写 | `app/rag/build.py` + `knowledge_chunks` | 中断后重跑补齐，`pending=0` |
| 4 | 在线稠密检索 + 相关性判定 | `app/rag/search.py` + `app/rag/relevance.py` | 「邮费是多少」命中 99/10，负例全拒 |

**构建流程**（`uv run python -m scripts.build_knowledge`）：

```
knowledge/*.md ─┐
faq 表 ─────────┼→ 切块 / 去重 → knowledge_chunks(pending)
staging kept ───┘                       ↓
                                 BGE-M3 嵌入 → Milvus upsert
                                        ↓
                             vector_id 回填 → knowledge_chunks(done)
```

MySQL 是正文与元数据的权威，Milvus 只存 `id + vector`。中断只会留下 `pending`
行，重跑时同一主键 `upsert` 天然幂等，所以「构建到一半挂了」直接再跑一次即可。
`--reset` 会删集合，**只由人手动执行**。

**挖掘流程**（`uv run python -m scripts.mine_qa --limit 5 --batch-size 5`）：
按 `source_ref` 跳过已挖过的会话 → LLM 抽 QA → 与已有知识做精确 + 语义去重
（`QA_DEDUP_THRESHOLD`）→ `kept` 项由下一次 `build_knowledge` 带进知识库，
`category` 固定为 `历史对话`。挖掘**不会**自动触发构建——人看过暂存表再决定。

**在线检索**（ch03 的旧实现，**已被 ch04 取代**，`search.py` / `relevance.py`
已删除，这里只留作历史对照）：

```
用户问题 → BGE-M3 嵌入 → Milvus top-3（COSINE，低于 RAG_SCORE_THRESHOLD 丢弃）
  → top-1 >= 0.8：直接采信
  → top-1 < 0.5：判定为「库里没有」
  → 中间灰色区间：一次批量 LLM 判定，只留「直接回答」的条目
  → 一条不剩 → ToolNotFound → ok=True, not_found=True
```

### ch03 的三个刻意的选择

- **只做 dense 单路，不做关键词/混合/rerank。** 这是 ch03 的选型；ch04 已改成
  BM25 + dense 双路。灰色区间判定是 dense 召回后的精确率补丁，不是第二条
  召回路径。实测正例最低 0.6646、负例最高 0.6798，**单一绝对阈值根本分不开**，
  所以只对中间区间花一次 LLM 调用，两头都不调。
- **判定失败一律 fail-open。** 上游抖动、输出无法解析、条数对不上，全部退回
  dense 命中 + warning。判定是增强，不是检索可用性的前提。
- **切块文本 = `category + questions + answer`。** 这三段是嵌入输入；其余
  元数据（`section_path` / `content_type` / `is_key_clause` / `prev/next`）
  只入库不向量化。政策文档的 `questions` 用章节标题，商品 FAQ / 挖掘 QA
  用真实用户问法。

## ch04 干了什么

`query_faq` 的**入参契约仍然一行没改**，内部从 dense 单路升级成
「双路召回 → RRF 融合 → 精排 → 证据闸门」：

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | Milvus 原生 BM25 + 中文 analyzer | `app/rag/vector_store.py`、`scripts/smoke_hybrid.py` | 型号问题 BM25 能命中 |
| 2 | 四策略可切换检索 | `app/rag/retrieval.py` | dense / bm25 / hybrid / hybrid_rerank |
| 3 | bge-reranker-v2-m3 本地精排 | `app/rag/reranker.py`、`scripts/setup_reranker.py` | CUDA 打分，精排到 Top-10 |
| 4 | 引用编号 + 证据不足拒答 | `app/rag/evidence.py`、`app/rag/gate.py` | 引用回原文；负例 6/6 拒答并入池 |
| 5 | 40 题评估集与四策略报告 | `eval/run_rag_bench.py`、`eval/rag_bench.jsonl` | Recall/MRR/忠实度/分桶 |

**检索链路**：

```
用户问题
  → 查询理解（canonical + keywords，只用于检索侧，失败退回原话）
  → dense Top-50  ┐
  → BM25  Top-50  ┴→ RRF 融合 Top-50 → bge-reranker 精排 Top-10
  → 证据闸门：not_found / refused / ok
      ├ not_found → ToolNotFound → 「没查到」
      ├ refused   → ToolRefusal  → 「证据不足」+ 低置信度池
      └ ok        → 编号证据 [n] → 生成 → 引用映射回 chunk
```

**引用与反馈**：回答里的 `[n]` 在聊天页是可点按钮，点开显示来源 chunk 的
章节 / 问 / 答；每条回答下 👍/👎，点击即锁定并显示「已反馈」。反馈只写
浏览器 `localStorage`，本章明确不做后端采集。

### ch04 的三个刻意的选择

- **索引只做一份，改写只作用于检索侧。** 同义词扩展与口语改写都进
  `QueryPlan`，不改 `knowledge_chunks` 的正文或向量；否则一次词表变更就要
  重建全库，而且四种策略不再可比。
- **重排阈值 0，不拿分数当拒答闸门。** 2026-11-18 最终标定：正例 top-1
  最低 0.0378、负例最高 0.1385，分布不可分。任何正阈值都会误杀正例
  （0.3 时 hybrid_rerank 误拒率 20.6%），所以分数只用于排序，够不够交给
  一次 LLM 自评；自评失败 fail-open。
- **「没查到」和「证据不足」是两件事。** `ToolNotFound` 与 `ToolRefusal`
  都不重试、不落工具轨迹，但前者是库里没有，后者是有候选不敢答；两者都会
  进低置信度池，供后续补知识库。

## ch05 干了什么

对话内核从 ch02 的「单轮工具链」升级成「Workflow 确定性骨架 + 核心 Agent
节点」：

```text
START → 指代消解（透传）→ 意图识别（七类）
  → 按意图分流（写死在代码里）
      ├ 商品咨询 / 退款退货 → 强制检索 → 证据闸 → Agent
      ├ 物流 / 订单 / 售后   → Agent（自己调工具）
      ├ 投诉                 → 固定安抚 + 转人工/建工单两个选项
      └ 闲聊                 → 固定话术（零模型调用）
  → Agent 手写 ReAct 循环（多步工具、步数/token 预算）
  → 日志记录 + 检查点瘦身 → END
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | LangGraph 图骨架与四出口 | `app/agent/graph.py`、`state.py` | 单测 + `eval.run_ch05_eval` ① |
| 2 | 主力 ReAct Agent（多步工具） | `app/agent/react.py` | 订单→物流两步 ✅ |
| 3 | 知识类强制检索 + 证据闸 | `app/agent/nodes.py` | 政策类回答带引用 ✅ |
| 4 | 投诉双按钮 / 建工单端点 | `app/routers/actions.py`、`static/index.html` | 两个独立按钮，点建单才写 tickets ✅ |
| 5 | 会话状态检查点 | `AsyncSqliteSaver` + `data/checkpoints.sqlite` | 两轮共享上下文 ✅ |
| 6 | 祛魅对照：裸 ReAct 循环 | `scripts/bare_agent_loop.py` | `--fake` 看到两步收敛 ✅ |

**本章刻意没做**：指代消解正式版、意图识别正式版、Langfuse/可观测、
MCP、数据飞轮入库；转人工是前端模拟，不接真人系统。

**状态与持久化**：State 一路贯穿；`thread_id = conversation_id`；检查点只在
为空时灌 MySQL 历史，尾部残轮在下一次进入图时用 `RemoveMessage` 修掉。
ch07 起 finalize 不再按条数瘦身（State 保留完整历史）。MySQL 仍是消息审计
与业务事实源。

### ch05 的三个刻意的选择

- **分流规则写死在代码里，不让模型决定出口。** 模型只负责七类意图；
  `EXIT_BY_INTENT` 是常量，出口错配可以直接单测抓出来。
- **知识类先检索、再进 Agent，而不是让 Agent 自己决定查不查。** Agent 的
  回答是流式的，等它答完再判证据就晚了；闸门必须在进 Agent 之前。
- **转人工与建工单是两件事。** 转人工只在前端模拟；建工单才请求
  `POST /api/actions/ticket` 写 `tickets`。两个按钮互不绑定，用户不点就
  继续普通对话。

## ch06 干了什么

把 ch05 的占位分流器做成正式版：

```text
START → 指代消解 + Query 改写（一次调用，读最近 N 条纯文本历史）
  → 八类意图（物流 / 订单 / 商品咨询 / 退款退货 / 售后 / 投诉 / 闲聊 / 其他）
  → 分流（常量表）
      ├ 商品咨询           → retrieve_knowledge → 证据闸 → Agent
      ├ 退款退货 / 售后    → acquire_order
      │     ├ 缺订单       → order_select 卡片（本轮结束）
      │     └ 有订单/泛政策 → retrieve_policy（3–5 条扩写 + 多查询 RRF）
      │                      → 政策证据 → Agent 判断「这一单能不能退」
      │                      → 退款退货 + 具体订单 + gate ok → refund_form
      ├ 物流 / 订单 / 其他 → Agent（自己调工具 / 澄清）
      ├ 投诉               → 固定安抚 + 转人工/建工单
      └ 闲聊               → 固定话术
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 指代消解 + Query 改写 | `app/agent/understanding.py`、`app/prompts/coreference.py` | 多轮「这个能退吗」补成「订单 1001 能退吗」✅ |
| 2 | 八类意图 + 降级路（ch08 增建工单边界 few-shot） | `app/prompts/intent.py`、`deps.default_classify_intent` | 42 条标注准确率 100%、unseen 100%（ch08 复跑） ✅ |
| 3 | Query 扩写 + 多查询 RRF | `app/rag/query_understanding.py`、`retrieval.retrieve_multi` | 部分失败/全失败/一次回填+重排单测 ✅ |
| 4 | 退款确定性子流程 | `acquire_order`、`retrieve_policy`、`offer_refund` | 「这个能退吗」走完子流程并出表单 ✅ |
| 5 | 槽位续跑 | `ChatRequest.selected_order_id` + 检查点 pending | 选择器点选后 `resume=True`、跳过分类 ✅ |
| 6 | 前端订单卡片 / 退款表单 | `static/index.html` | DOM 桩 + Chrome 截图 ✅ |

**本章刻意没做**：微调 / BERT 意图分类、跨会话记忆、真实退款状态机、订单归属
校验；退款单落 `tickets`（type=售后），是申请入口，不是批准。

**三个刻意的选择**：

- **指代消解与改写合并为一次调用。** 分开调两次延迟翻倍；改写结果同时是检索
  的 canonical。订单号必须逐字出现在原话/历史里，否则丢弃（grounding）。
- **退款/售后先拿订单事实与政策证据，再由 Agent 判「这一单能不能退」。**
  闸门只查政策证据是否检索到（有候选直接放行），不再用「能否直接回答」的
  自评——实测它会要求政策证据重复订单号/签收时间，误拒订单特定问题。
- **扩写只在检索侧。** 3–5 条查询跑 hybrid 后跨查询 RRF，只回填一次、只重排
  一次；知识库仍只存一份，不在入库侧拆多份。

## ch07 干了什么

把 ch01 的「按 token 简单裁剪」升级成三层上下文管理：

```text
历史按 MySQL messages.id 切三段：
  id ≤ summary_upto              已进摘要（模型只看 conversations.summary）
  summary_upto < id ≤ layer1_from 层 2：用户原话 + 客服前 40 字 + 工具结果一行
  id > layer1_from               层 1：原文，一个字不压

层 1 超预算 → 按完整轮次降级到层 2（只挪 layer1_from，不搬正文）
层 2 截短后超预算 → 后台摘要任务压成新的一段
   → 插 conversation_summaries + 追 conversations.summary + 推 summary_upto
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 三层历史 + 两个锚点 | `app/context/layers.py`、`conversations` 两列 | 演示配置 38 轮真实对话触发降级/摘要 ✅ |
| 2 | 后台异步摘要 | `app/context/summary.py`、`app/prompts/summary.py` | 慢模型 `trigger` 立即返回；失败不挪锚点 ✅ |
| 3 | 从窗口倒推预算 | `app/context/budget.py` | ch08 重新校准后演示配置 6104 / 4272 / 1831 ✅ |
| 4 | 静态 System + 摘要/证据合并消息 | `app/context/assembly.py`、`app/agent/react.py` | System 不随证据/订单变化 ✅ |
| 5 | `model_ctx` / `history_ctx` | `app/context/observability.py`、`log/app.log` | 日志可 grep 到每轮实际上下文 ✅ |
| 6 | 多会话侧栏 | `static/index.html`、`app/routers/conversations.py` | DOM 桩 + Edge(Chromium) 截图；列表/历史/越权 ✅ |

**本章刻意没做**：语义检索捞历史、主题重要度抽关键事实、跨会话长期记忆、
用户画像；这三层里的后两层按需再上。

**三个刻意的选择**：

- **锚点用 MySQL `messages.id`，模型视图历史从 `messages` 读。** 新生成的
  assistant/tool 消息在调模型时还没有自增 id；直接读库最干净。每轮开头用
  写队列屏障等上一轮落库，State 仍保留完整历史/检查点。
- **Stop 掉 finalize 的 40 条瘦身。** 需求要求 State 保留完整历史；代价是
  SQLite 检查点随会话增长，本章接受。
- **System 静态、摘要+证据合成一条挂在当前 user 之后。** 上游模板会把所有
  system 上提合并；System 每轮变化会让工具定义落到可变内容之后，前缀缓存
  整段作废。

## ch08 干了什么

把 ch02 的写死工具清单升级成即插即用工具系统：

```text
工具注册中心（ToolSpec = 名 / 描述 / JSON Schema + 来源 / 权限）
  ├ 内置：app/tools/plugins/ 自动发现；4 个内置（query_logistics 下线）
  └ MCP：MultiServerMCPClient 每轮 refresh（失败保 last-known-good）
          物流 query_logistics / 售后 query_warranty + query_return_progress

统一执行引擎 engine.execute：
  JSON Schema 校验 → 写权限门 → 超时 → 暂时性故障重试（写工具 0 次）
  → 格式化（内部码翻中文）→ 审计 tool_audit_logs（best-effort）

写操作 create_ticket：ReAct 循环整步挂起
  → confirm_ticket 节点 interrupt(ticket_preview)
  → 前端预览卡（确认提交 / 取消）→ POST /api/chat/resume
  → 确认：落 tickets、回复带工单号；取消：不建单、审计「权限拒绝」
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 工具注册中心 + 插件自动发现 | `app/tools/spec.py` / `registry.py` / `plugins/` / `catalog.py` | 新工具只注册即被 Agent 调用 ✅ |
| 2 | JSON Schema 校验 + 错误回灌 | `app/tools/engine.py`（jsonschema） | 校验拦下不执行、回灌中文说明 ✅ |
| 3 | 读写权限门 | `ToolSpec.permission` + `allow_write` | 写工具无确认必拒 ✅ |
| 4 | 执行引擎（超时/重试/分诊/格式化） | `engine.py` / `format.py` | 读超时重试 1 次；写超时 0 次；审计齐全 ✅ |
| 5 | 审计 `tool_audit_logs` | `sql/05_schema.sql`、`app/tools/audit.py` | 成功/失败/超时/校验拦下/权限拒绝全落 ✅ |
| 6 | 两个业务 MCP Server | `mcp_servers/logistics.py` / `after_sales.py`、`mock_data/` | 真进程 + Streamable HTTP；物流真 HTTP 回答 ✅ |
| 7 | 动态刷新 | `catalog.refresh()` 每轮 + 0.5s 合流 | Server 重启加工具，客服不重启 ✅ |
| 8 | 建工单确认流 | `confirm_ticket` + `interrupt()` + `/api/chat/resume` | 追问→预览→确认落单；取消审计权限拒绝 ✅ |
| 9 | 前端预览卡 | `static/index.html` | DOM 桩 + 无头 Chrome 截图 ✅ |

**本章刻意没做**：Skill 机制（概念不落代码）、更多外部系统（仓储等）、
审计查询接口/报表、MCP 鉴权与远程部署、写工具持久化幂等键。

**三个刻意的选择**：

- **工具清单唯一来源是 catalog + 每轮 refresh。** 新工具 / MCP 工具一注册就进
  Agent 绑定清单；Server 挂了保 last-known-good，工具调用失败如实回灌。
- **写操作结构上不可能绕过确认。** ReAct 循环永远 `allow_write=False`；写工具
  整步挂起，只有 `confirm_ticket` 在 interrupt 返回确认后才用 `allow_write=True`
  执行；取消/未确认都落「权限拒绝」审计。
- **MCP Server 只给结构化数据 + 内部码，翻人话放执行引擎。** 格式化、字段挑选、
  审计摘要都在客服系统一侧统一做；新 MCP 工具默认 fallback 中文 JSON。

## ch09 干了什么

给客服系统装上**眼睛**（可观测）与**数据飞轮**（答不上来的问题变成知识）：

```text
Langfuse 自部署（v4.99.0，VM 192.168.172.130:3000）
  └ build_graph 编译时挂 CallbackHandler；turn_trace 自建根 span chat_turn
      └ LangGraph → 节点 → LLM(prompt/token/耗时) / 工具 / retrieve + evidence_confidence 子 span
  └ classify_intent 写 trace metadata: intent / intent_confidence
  └ scripts.cost_by_intent：Observations API v2 按根 intent 归并 generation usage → 按意图 token 表

置信度闸（ch05 位置不变）：top1 精排 + 有效证据数 + top1-top2 分差 → evidence_confidence
  阈值 0.41（ch04 评估集校准：正例 32/34、负例 6/6、Youden J=0.941）→ 低分兜底并落池

三入口落池（都带 retrieved_chunks 快照；NULL=没走检索，[]=检索无命中，list=Top5）
  ├ retrieval_low_conf：知识类闸门 / query_faq 无命中
  ├ self_check：ch04 自评（query_faq 工具路径）
  └ user_feedback：POST /api/feedback（👎；done 带 turn_id，读检查点尽力回捞当轮快照）

飞轮流水线（lifespan 后台轮询 worker）
  未归并原话 → LLM 标准化（FAQ 式问题 + 示例答案）
             → LLM 对 review_queue 待审队列查重（同义合并 occurrence_count+1 / 新建）
             → 回写 low_confidence_questions.matched_review_id
  /admin 管理页：待审列表/详情（原话 + 召回片段）、编辑核准答案 → 通过走 ch03 落库写知识库
                同页评估趋势（最新轮 ▼/▲ 下滑标红 + SVG 迷你折线）

自动化评估流水线：复用 ch04 40 题，只跑 hybrid_rerank 检索 + Faithfulness → eval_runs
  应用内定时（默认 24h，先睡后跑）+ uv run python -m eval.run_eval_pipeline --manual
  GET /api/eval/runs 趋势数据
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | Langfuse 全链路 trace | `app/tracing.py`、`graph.py` 编译挂回调、`turn_trace`/`trace_span` | trace 树含节点/工具/retrieve/evidence_confidence、根 metadata.intent、generation token 4912 ✅ |
| 2 | 按意图 token 花销 | `scripts/cost_by_intent.py`（Observations API v2 按 trace 归并） | 三种意图汇总表（商品咨询/物流/闲聊）✅ |
| 3 | `evidence_confidence` 确定性闸 | `app/rag/confidence.py` + `Nodes.confidence_gate` + 校准脚本 | 阈值 0.41，校准矩阵入档案 ✅ |
| 4 | 三入口入池 + 快照 + 👎 | `snapshot_hits`、`POST /api/feedback`、`retrieval_snapshot` 回带 | 👎 知识类 5 条快照、闲聊轮 NULL ✅ |
| 5 | 飞轮流水线 + 待审队列 | `app/flywheel.py`、`review_queue` 仓储/API、`add_reviewed_chunk` | loop：兜底→gap→审核通过→再问答对 ✅ |
| 6 | 审核管理页 `/admin` | `static/admin.html`（Vibe Coding）+ DOM 桩 | 列表/详情/编辑通过驳回/趋势 ▼ 标红 ✅ |
| 7 | 自动化评估流水线 | `eval/run_eval_pipeline.py`、`EvalScheduler`、`GET /api/eval/runs` | 两轮真评估落 `eval_runs` + 趋势对比 ✅ |

**本章刻意没做**：低置信度问题按主题归类的微调分类器（下一步）、管理页鉴权、
评估轮次跨进程互斥、改 ch04 评估集与历史报告口径。

**三个刻意的选择**：

- **确定性 `evidence_confidence` 取代知识类 LLM 自评**：ch04 已实测单看 top1 重排分不可分；
  三个信号加权成一个可记录、可进 trace 的分数，阈值只在 ch04 评估集上校准（权重先验固定防过拟合）。
  ch04 自评仍保留在 `query_faq` 工具路径，退款子流程仍按 ch06 规则放行。
- **👎 快照零新表回捞**：`done` 带服务端 `turn_id`，反馈接口读 LangGraph 检查点里当轮
  `retrieval_snapshot`；对不上/没走检索就留 NULL——分清「没检到」与「没检索」。
- **审核通过复刻 ch03 落库状态机**：`pending → 嵌入 → Milvus upsert → done`，
  同 key 幂等、失败清理新建 pending 且审核保持待审可重试——点通过后同一问题立即可答。

## ch10 干了什么

给飞轮攒下的**低置信度问题池**按 17 个主题做**多标签归类**，决定先补哪块知识：

```text
17 类权威类目表（app/topics/taxonomy.py，全系统唯一一份，每类一句边界说明）
  退换货 物流 尺码 发票 质量问题 运费 优惠活动 价保 支付 订单修改
  库存补货 商品信息 保修维修 账号 会员积分 评价 其他（只单独出现）

离线数据四步（data/topic/，不进 git）
  collect  真问题 85 行 ──去重──▶ 21 条种子
  generate LLM 照 17 类表造 1100 条模拟问题（单标签 850 / 多标签 200 / 边界硬例 50）
  clean    规则脱敏/格式（共用 text_clean）+ LLM 纠错 + 精确去重 → 1121 条
  label    LLM 照表预标（批 15、并发 4、失败重试）→ 1127 条（+6 条手写验收种子）
  spotcheck 确定性抽 40 条 → 用户审 → apply_topic_review（一致率 100%）
  split    自实现多标签迭代分层 80/10/10 → 901 / 113 / 113（验收种子强制 test）
  augment  同义词 + 句式微调，只扩训练集 → +901 条变体（训练集 1802）

训练与导出
  hfl/chinese-roberta-wwm-ext 全参微调（102M 参数，GPU fp16，8 epoch，
  weight_decay 0.01 + warmup + 早停 patience 2，验证集 macro-F1 选最优）
  多标签训练样本 2 倍过采样（训练集 2224）→ 验证集 macro-F1 0.9223@0.5 / 0.9425@0.2
  导出 ONNX（动态 batch/seq，opset 17）+ tokenizer + labels.json（阈值 0.2 由验证集网格选出）
  PyTorch vs ORT CPU logits 一致性 max_abs_diff 2.15e-06，CPU ~7.5ms/条

评测与人工复核
  测试集 113 条，阈值 0.2：macro-F1 0.9421 · micro-F1 0.9428 · 整句全对 0.8761 · hamming 0.0088
  17 类 P/R/F1 + 17 个混淆矩阵 + 跨类混淆 + 错例 14 条人工复核（14/14 model_wrong，0 label_wrong）
  报告：eval/reports/2026-12-21-ch10-topic-classifier.md

运行时旁路（实时对话主链路零改动）
  推理服务：独立 FastAPI 进程 :9103（ONNX Runtime CPU，POST /classify）
  TopicWorker：每 30s 看未归类数，≥10 才跑一批（≤64）；CLI classify_topics --all 手动补跑
  → upsert topic_classifications（question_id 唯一，labels 多标签 JSON）
  → GET /api/topics/distribution → /admin/topics 主题分布页（17 类按数量降序柱状图）
```

| # | 功能 | 实现 | 验收 |
|---|---|---|---|
| 1 | 17 类权威类目表 | `app/topics/taxonomy.py`（边界说明 + `validate_labels`「其他」互斥 + `predict_labels` 后处理） | 17 类顺序/边界单测 + 造题/预标 Prompt 内嵌 |
| 2 | 数据四步 | `topic_ml/` + `scripts/topic_data.py` | `eval.run_ch10_eval --case data`：1127 条、配额 850/200/50、17 类全覆盖、无泄漏、抽审 40 条一致率 100% ✅ |
| 3 | LLM 预标 + 人工抽审 | `PrelabelBatch` 预标 + `spotcheck.md` 文件抽审 + `apply_topic_review` | 40 条用户确认 0 纠偏、一致率 100% ✅ |
| 4 | 训练（全参、不用 LoRA） | `topic_ml/train.py` + `scripts/train_topic_classifier.py` | 可训练参数 = 总参数 102,280,721；验证 macro-F1 最优 0.9223（0.2 阈值 0.9425）✅ |
| 5 | 评测报告 | `scripts/evaluate_topic_classifier.py`（ONNX 产物 + 服务同款后处理） | macro-F1 0.9421 / micro 0.9428 / 17 混淆矩阵 + 14 条错例复核 14/14 ✅ |
| 6 | ONNX 推理服务 + 旁路批处理 | `app/topics/service.py`（:9103）、`TopicWorker`、`scripts/classify_topics.py` | 85 条低置信度问题全部归类、无孤儿行；`/api/topics/distribution` 17 项；实时对话不调用 ✅ |
| 7 | 主题分布页 `/admin/topics` | `static/topics.html`（Vibe Coding，零依赖） | 17 类按数量降序柱状图；真实分布 运费 21 / 支付 20 / 其他 16 / 商品信息 9 / 退换货 8 … ✅ |
| 8 | 多诉求句命多类 | `pred = predict_labels(probs, threshold)` | 「买大了想退」→ 退换货 + 尺码（0.911 / 0.585）✅；6 条验收种子金标全中 5/6、命中 ≥2 类 5/6（acc-06 漏商品信息 0.07，用户复核 model_wrong） |

**本章刻意没做**：LoRA / QLoRA（那是大模型手段）、embedding 微调、意图识别微调、
实时对话主链路调用分类器、管理页鉴权、重训后自动回填旧分类。

**四个刻意的选择**：

- **ONNX CPU 独立服务挂旁路**：不把模型塞进主客服进程，不占 GPU 不抢重排/Ollama 显存；
  实时主链路一行不碰，服务挂了只影响后台归类（worker 下轮重试）。
- **阈值只在验证集校准（0.2）+ 多标签训练 2 倍过采样**：固定 0.5 时多标签次标签召回偏低；
  阈值与过采样都只依据验证集（零测试集调参），阈值存 `labels.json` 可追溯可改。
- **规则式增强 + 自实现分层 + 切完冻结**：同义词/句式变换可复现且标签不变；增强只读
  train、与任何 split 文本碰撞就丢；测试集只用于最终评测与错例复核，不改分。
- **人工闸口两处**：40 条预标抽审与 14 条错例复核都停下来由用户确认/判定，一致率与错例
  归类写进报告；发现金标错也不改测试集重算分数。

## 实测结果

单测不打真实上游，评估打真实上游，两者分开。

| 验证 | 命令 | 结果 |
|---|---|---|
| 单测 | `uv run pytest -q` | **840 passed**（不打上游、不打真库） |
| 提取准确率 | `uv run python -m eval.run_extraction_eval` | `order_id` 10/10、`issue_type` 10/10（通过线 90%） |
| System Prompt 硬边界 | `uv run python -m eval.run_prompt_probe` | 8 条探针；硬断言（不得编造）每次都过，软关键词断言有模型随机性（ch08 复跑 3 次第 3 次通过），需人复核 |
| 验收 1 + 2 | `uv run python -m eval.run_chat_eval` | 20 chunk 流式到达（首 token 0.84s）；第二轮承接第一轮话题 |
| ch02 工具链验收 | `uv run python -m eval.run_tool_eval` | 三条全过；命中 4 条、拒答 2 条，工具轨迹按 `tool_call_id` 配对 |
| ch03 端到端 | `uv run python -m eval.run_rag_eval --case e2e` | 真 HTTP：强制检索 / `query_faq` → 回答含 99/10 |
| **ch05 五条验收** | `uv run python -m eval.run_ch05_eval` | **五条全过**（ch08 后复跑通过）：强制检索 / 物流工具 / 投诉双按钮+建单 / 闲聊固定话术 / 两步 ReAct |
| **ch06 意图标注集** | `uv run python -m eval.run_ch06_eval --case intent` | 42 条：解析率 100%、准确率 **100%**（ch08 改意图 Prompt 后复跑）、unseen 100%、其他类全对 |
| **ch06 五条验收** | `uv run python -m eval.run_ch06_eval` | **五条全过**（ch08 后复跑通过）：多轮物流→退款→物流、这个能退吗、选择器续跑、退款表单；真上游 + 真库 + 真 Milvus |
| ch06 ch05 兼容回归 | `run_tool_eval` / `run_rag_eval --case e2e` | 三条工具链全过；「邮费是多少」仍命中 99/10 |
| **ch07 预算** | `uv run python -m eval.run_ch07_eval --case budget` | ch08 重新校准后 history 6104 / layer1 4272 / layer2 1831 ✅ |
| **ch07 默认 20+ 轮** | `uv run python -m eval.run_ch07_eval --case default-20` | 24 轮全 200；无 `layer1_demote` / `summary trigger` / `context_hard_trim` ✅ |
| **ch07 演示级联** | `uv run python -m eval.run_ch07_eval --case demo-cascade` | 38 轮：层 1 降级 → 摘要触发/落库 → 召回答出订单 1001 ✅ |
| **ch07 摘要质量** | `uv run python -m eval.run_ch07_eval --case summary-quality` | 4/4 标注样例通过；无编造、寒暄不残留 ✅ |
| **ch07 侧栏接口** | `uv run python -m eval.run_ch07_eval --case sidebar-api` | 列表新在前、preview 正确、历史正序、越权 404 ✅ |
| **ch07 非阻塞** | `uv run python -m eval.run_ch07_eval --case nonblocking` | 慢模型下 trigger <0.5s 返回；超时不落库 ✅ |
| **ch09 阈值校准** | `uv run python -m scripts.calibrate_evidence_confidence` | ch04 40 题：阈值 0.41，正例 32/34（A01/A02 拦）、负例 6/6、Youden J=0.941 ✅ |
| **ch09 飞轮标注** | `uv run python -m eval.run_ch09_eval --case flywheel` | 8 条标准化 + 6 条判重 **14/14** ✅ |
| **ch09 验收 1 trace** | `uv run python -m eval.run_ch09_eval --case trace` | 根 span metadata.intent=商品咨询、turn_id 一致；节点/retrieve/evidence_confidence 子 span；generation token 4912 ✅ |
| **ch09 验收 5 成本** | `uv run python -m eval.run_ch09_eval --case cost-by-intent` | 近 1 天按意图汇总：商品咨询 14647 / 物流 13373 / 闲聊 3918 tokens ✅ |
| **ch09 验收 2+3 loop** | `uv run python -m eval.run_ch09_eval --case loop` | 兜底 → 待审 gap（原话 + 5 条快照）→ 审核通过写 chunk → 再问答对带引用 ✅（随机冷门商品可重复跑） |
| **ch09 验收 4 feedback** | `uv run python -m eval.run_ch09_eval --case feedback` | 知识类 👎 落池带 5 条快照；闲聊 👎 快照 NULL；飞轮归并进待审队列 ✅ |
| **ch09 验收 6 eval-trend** | `uv run python -m eval.run_ch09_eval --case eval-trend` | 两轮真评估落 `eval_runs` #1/#2：recall@1 .6912 / recall@5 .9265 / mrr@10 .7855 / faithfulness .9951，趋势对比可读 ✅ |
| **ch10 数据 QA** | `uv run python -m eval.run_ch10_eval --case data` | 1127 条（真 21 / 模拟 1100 / 验收 6），配额 850/200/50，多标签 267，17 类全覆盖，901/113/113，增强 901 无泄漏，抽审 40 条一致率 100% ✅ |
| **ch10 评测报告** | `uv run python -m eval.run_ch10_eval --case metrics` | macro-F1 **0.9421** / micro-F1 **0.9428** / 整句全对 **0.8761** / hamming **0.0088**；17 混淆矩阵 + 错例复核 14/14；最弱 商品信息 0.769 / 其他 0.833 / 物流 0.880 ✅ |
| **ch10 多标签验收** | `uv run python -m eval.run_ch10_eval --case multi-label` | 「买大了想退」→ 退换货 + 尺码（0.911 / 0.585）；6 条种子金标全中 5/6、命中 ≥2 类 5/6（acc-06 漏商品信息 0.07，用户复核 model_wrong）✅ |
| **ch10 批量归类验收** | `uv run python -m eval.run_ch10_eval --case batch` | 85 条低置信度问题全归类无孤儿；分布 API 17 项；`/admin/topics` 200；分布：运费 21 / 支付 20 / 其他 16 / 商品信息 9 / 退换货 8 / 优惠活动 7 / 库存补货 3 / 物流 1 / 会员积分 1 ✅ |
| **ch10 训练与导出** | `scripts.train_topic_classifier` / `export_topic_classifier` | 全参 102,280,721 参数；ONNX 一致性 max_abs_diff 2.15e-06、390MB、CPU ~7.5ms/条；验证集阈值 0.2（macro 0.9425）✅ |
| **ch10 人工抽审 / 错例复核** | `scripts.apply_topic_review` / `--errors` | 40 条抽审 0 纠偏一致率 100%；14 条错例复核 14/14 model_wrong、0 label_wrong ✅ |
| **ch08 注册即用** | `uv run python -m eval.run_ch08_eval --case register` | 新工具只注册即被 Agent 调用、结果回灌（脚本模型，零上游）✅ |
| **ch08 物流 MCP** | `uv run python -m eval.run_ch08_eval --case mcp-logistics` | 真 HTTP + 真上游：`tool_start=query_logistics`，回答带快递单号与中文轨迹 ✅ |
| **ch08 售后 MCP** | `uv run python -m eval.run_ch08_eval --case mcp-after-sales` | 真 HTTP + 真模型：保修问题调 `query_warranty` 答「在保」，退货进度调 `query_return_progress` 答「已申请」；另有真 Server + 脚本模型工具链检查 ✅ |
| **ch08 后回归** | `run_tool_eval` / `run_ch05_eval` / `run_ch06_eval` / `run_ch07_eval` | 2026-12-15 在 MCP + Ollama + Milvus 就绪后四条完整评估全部复跑通过（0 FAIL）✅ |
| **ch08 刷新** | `uv run python -m eval.run_ch08_eval --case mcp-refresh` | 重启 Server 加工具 → 客服进程不重启刷新发现新工具 ✅ |
| **ch08 工单确认** | `uv run python -m eval.run_ch08_eval --case ticket-confirm` | 追问 → 预览卡 → 确认 → `tickets +1`、回复带 `T\d{11}` 工单号、审计成功 ✅ |
| **ch08 工单取消** | `uv run python -m eval.run_ch08_eval --case ticket-cancel` | 预览 → 取消 → `tickets` 不变、审计「权限拒绝」✅ |
| **ch08 读超时** | `uv run python -m eval.run_ch08_eval --case timeout-read` | 只读工具超时重试 1 次；审计 `status=超时 retries=1 elapsed_ms>0` ✅ |
| **ch08 写超时** | `uv run python -m eval.run_ch08_eval --case timeout-write` | 写工具超时不重试；审计 `retries=0` ✅ |
| ch05 祛魅裸循环 | `uv run python -m scripts.bare_agent_loop --fake` | `第 1 步 query_order → 第 2 步 query_product → 收敛` |
| ch03 中断续做 | `uv run python -m eval.run_rag_eval --case resume` | 1 done + 2 pending → 重跑 3 done |
| ch04 四策略检索 | `uv run python -m eval.run_rag_bench --case retrieval` | MRR@10：dense 0.805 / bm25 0.757 / **hybrid 0.822** / hybrid_rerank 0.786；hybrid 综合最优 |
| ch04 生成与拒答 | `uv run python -m eval.run_rag_bench --case full` | hybrid_rerank 误拒率 5.9%、Faithfulness 0.990、引用有效率 100%；负例 6/6 拒答、低置信度池 +6 |
| ch04 完整报告 | `eval/reports/2026-11-18-ch04-rag.md` | 四策略 × 五桶、生成表、裁判 8 条抽查、四条验收全过 |

> ⚠️ 评估脚本必须用 `-m` 形式，且必须在仓库根目录跑。非打包布局下按路径运行
> 会把 `sys.path[0]` 设成脚本目录，`import app` 直接失败。

**curl 版验收**

```bash
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","user_id":"visitor-1","message":"你好，我想咨询退货"}'

# ch02：会先推 tool_start / tool_end，再出基于工具数据的回答
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo2","user_id":"visitor-1","message":"订单 1001 的物流到哪了"}'

# ch04：query_faq 走「双路召回 → 重排 → 自评」，回答带 [n] 引用
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo3","user_id":"visitor-1","message":"邮费是多少"}'

# 知识库里没有的主题：拒答（refused 或 not_found），并进低置信度池
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo4","user_id":"visitor-1","message":"支持货到付款吗"}'

# ch05：知识类先走强制检索，回答带 [n]；有 stage 事件
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo5","user_id":"visitor-1","message":"退货政策是什么"}'

# ch05：投诉 → 固定安抚 + actions（前端两个按钮）
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo6","user_id":"visitor-1","message":"我要投诉"}'

# ch05：用户点「建工单」才写 tickets
curl -X POST localhost:8000/api/actions/ticket -H 'Content-Type: application/json' \
  -d '{"session_id":"demo6","user_id":"visitor-1","description":"我要投诉：商品破损","ticket_type":"投诉"}'

# ch06：无订单退款 → order_select 卡片；点卡片后带 selected_order_id 续跑
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo7","user_id":"visitor-1","message":"我要退款"}'
curl -N -X POST localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo7","user_id":"visitor-1","message":"我选择订单 SO111111，继续申请退款","selected_order_id":"SO111111"}'

# ch06：退款表单提交（写 tickets，type=售后）
curl -X POST localhost:8000/api/actions/refund -H 'Content-Type: application/json' \
  -d '{"session_id":"demo7","user_id":"visitor-1","order_id":"SO111111","reason":"质量问题"}'

curl -X POST localhost:8000/api/extract -H 'Content-Type: application/json' \
  -d '{"text":"订单 2024051234 的鞋子尺码不对，我想换成大一码的"}'
# → {"order_id":"2024051234","issue_type":"换货","expected_resolution":"换成大一码的"}
```

## 目录

```
app/
  config.py        配置唯一来源（pydantic-settings）
  db.py            全仓库唯一的建引擎处 + Base + get_session
  models.py        十三张表的 ORM 映射（含 knowledge_chunks / qa_extraction_staging /
                   low_confidence_questions / faith_cases / conversation_summaries /
                   tool_audit_logs / review_queue / eval_runs / topic_classifications）
  repositories/    conversations / messages / summaries / faq / tickets / knowledge /
                   low_confidence / faith_cases / transcripts / audit / review_queue /
                   eval_runs / topic_classifications
  topics/          ch10 主题分类器运行时：taxonomy（17 类唯一来源）/ text_clean /
                   classifier（OnnxTopicClassifier）/ service（独立 FastAPI :9103）/
                   client / batch / worker（TopicWorker）
  context/         ch07 三层上下文：tokens / budget / layers / assembly /
                   summary / observability
  tools/           ch08 工具系统：spec / registry / builtins / catalog / mcp_client /
                   engine / format / audit / runner + plugins/ + 四个内置工具
  rag/             chunker / embedding / vector_store / build / mining /
                   query_understanding / retrieval / reranker / evidence / gate /
                   low_confidence / lifecycle / confidence（ch09）
  tracing.py       ch09 Langfuse：client / CallbackHandler / turn_trace / trace_span / flush
  flywheel.py      ch09 飞轮：标准化 / 查重 / 归并 + FlywheelWorker 后台轮询
  eval_scheduler.py ch09 评估定时器
  write_queue.py   响应开始后的写入队列
  llm.py           模型工厂：配置 → 一个 OpenAI 协议客户端
  memory.py        会话映射 + 消息行还原（裁剪在 app/context）
  schemas.py       请求体与提取结果模型
  agent/           LangGraph：state / graph / nodes（含 confirm_ticket）/ react /
                   tool_exec / streaming / runtime / deps / tools / understanding
  prompts/         客服 / 提取 / 挖掘 / 意图 / 固定话术 / 指代 / 扩写 / 退款 / 摘要 / 飞轮 / 主题 Prompt
  routers/         chat.py（SSE 转发 + /api/chat/resume）、actions.py（建工单 / 退款）、
                   extract.py、conversations.py（侧栏列表 / 历史）、
                   feedback.py（👎 落池）、review.py（审核 API）、eval_runs.py（趋势 API）、
                   topics.py（主题分布 API）
  main.py          只做装配（/admin/topics、topic worker 启停）
mock_data/          纯 stdlib 确定性 mock（order / warranty / return_flow）
mcp_servers/        两个业务 MCP Server（logistics / after_sales，FastMCP，独立进程）
knowledge/          9 篇 Markdown 知识文档（切块前原文，73 个 chunk）
scripts/            build_knowledge / mine_qa / bare_agent_loop / 连通性 smoke /
                   calibrate_evidence_confidence / cost_by_intent /
                   topic_data / apply_topic_review / train_topic_classifier /
                   export_topic_classifier / evaluate_topic_classifier / classify_topics
topic_ml/           ch10 离线 ML 管道：generate / clean / label / review / split / augment /
                   metrics / train / export_onnx / evaluate / paths / io
sql/                建表与种子数据（教程版本 DDL；ch07 两个文件、05~07_schema.sql 手动 apply）
eval/               40 题评估集 + ch06 意图标注集 + ch07 摘要样例 + ch08 验收脚本 +
                   ch09 飞轮样例 / run_eval_pipeline.py / run_ch09_eval.py /
                   run_ch10_eval.py；reports/2026-12-21-ch10-topic-classifier.md
tests/              840 个单测，不打上游、不打真库
static/index.html   单文件聊天页（侧栏 + 引用 + 反馈 + 双动作 + 订单卡片 + 退款表单 + 工单预览卡）
static/admin.html   ch09 审核管理页（待审队列 + 详情 + 评估趋势）
static/topics.html  ch10 主题分布页（17 类按数量降序柱状图）
deploy/langfuse.md  Langfuse 自部署记录（v4.99.0 官方 compose / 端口覆盖 / events_only）
data/               本地 LangGraph 检查点 + ch10 语料/模型产物（.gitignore，不进 git）
log/                运行期 app.log（.gitignore，不进 git）
dev-notes/          ch01.md ~ ch10.md，逐阶段开发留痕（含翻车与返工）
docs/superpowers/   各章的 spec 与实施计划
```

## 关键取舍

- **业务事实只能来自工具返回**：System Prompt 明令「用工具查、只信查到的、查不到就直说」。
  单号、金额、时效一律不许编——幻觉订单号比答不上来严重得多。
- **工具的形参就是 JSON Schema**：会话 id、仓储对象不许出现在函数签名里，靠
  `contextvars.ContextVar` 传。这是 ch02 最容易犯、后果最隐蔽的错：多一个参数，
  模型就会给它编一个值。
- **当前轮的用户消息不参与裁剪**：它是「请求本身」，不是可权衡的历史。裁剪只能删历史。
- **会话两道上限**（`MAX_SESSIONS` / `SESSION_TTL_SECONDS`）：分别管「调用方不停传
  new session_id」和「会话建了再也不回来」。ch01 的 `SESSION_MAX_TURNS` 已随落库退场——
  历史在 `messages` 表里，读取由 `CONVERSATION_HISTORY_LIMIT` 在 SQL 侧限死。
- **`LLM_EXTRA_BODY` 是厂商私有参数的逃生口**：DeepSeek V4 默认开 thinking，
  首 token 要 5 秒，且思维链走 `reasoning_content` 字段会被 LangChain 丢掉——用户纯等 5 秒黑屏。
  留空则请求体是纯 OpenAI 协议，这是换上游最安全的默认值。
- **MySQL 是知识库的唯一权威，Milvus 只存 id + vector**：正文、元数据、状态都在
  `knowledge_chunks`；删库重建向量不影响正文。写入按 `pending → Milvus → done`
  推进，中断后重跑即可补齐。
- **ch04 用 dense + BM25 双路 RRF，不押单路**：型号/参数靠 BM25 词面命中，
  口语问题靠 dense 语义；RRF 不需要给两路分数做归一化。查询改写与同义词
  扩展只作用于检索侧，索引文本一份不动。
- **重排分数只排序，不当拒答闸门**：2026-11-18 标定正例最低 0.0378、
  负例最高 0.1385，分布不可分；`RAG_RERANK_MIN_SCORE=0`，证据够不够交给
  一次 LLM 自评，失败 fail-open。
- **「没查到」与「证据不足」分开**：`ToolNotFound` 是库里没有，
  `ToolRefusal` 是有候选但不敢答；两者都不重试、不落工具轨迹，都会进
  低置信度池。
- **反馈只存浏览器 localStorage**：本章明确不做后端采集，`mew.feedback.v1`
  最多 200 条，不上传。
- **挖掘不自动入库**：`mine_qa` 只写暂存表，`kept` 项要人看过、再跑
  `build_knowledge` 才进知识库。
- **ch05 用 Workflow 做骨架、Agent 只做一个节点**：分流、检索、闸门、固定
  出口都是确定性代码；ReAct 循环封在 `agent` 节点里，步数/Token 预算可控。
- **检查点只在为空时灌历史**：否则每一轮都会把 MySQL 历史再追加一遍，
  消息翻倍；尾部残轮进图前先修，finalize 按条数瘦身。
- **转人工与建工单分开**：转人工是前端模拟；建工单才写 `tickets`。两个按钮
  互不绑定，用户不点就继续普通对话。
- **指代消解 + 改写一次调用，订单号 grounding**：订单号必须逐字出现在原话/
  历史里；`needs_order` 保留模型判断，幻觉订单号只丢号、不丢「需要订单」。
- **退款子流程的闸门只看政策证据是否存在**：有候选直接放行交给 Agent 判
  「这一单能不能退」；无候选 not_found、检索故障 error。自评仍用于知识类。
- **扩写只作用于检索侧**：3–5 条查询 hybrid 后跨查询 RRF，只回填一次、只重排
  一次；索引侧知识仍只存一份。
- **槽位续跑走同一条 `/api/chat`**：点订单卡片 = 可见消息 + 隐藏
  `selected_order_id`；检查点存 pending，续跑轮跳过意图分类但仍补全指代。
- **退款表单只在退款退货 + 具体订单 + gate ok 时推**：售后可能是维修/发票，
  自动弹「申请退款」会误导；表单是申请入口，不是批准。
- **Mock 订单与物流共用时间线**：下单日早于第一条轨迹，已签收时 `signed_at`
  等于最后一条轨迹日期；退款端点还会校验订单归属（用户订单列表或当前会话
  的 `refund_order`），并按「同会话 + 同订单 + 同原因」返回已有工单号。
- **ch07 锚点用 MySQL `messages.id`，模型视图历史从 `messages` 读**：当前轮
  新消息还没有自增 id；每轮开头用写队列屏障等上一轮落库，State 仍保留完整
  历史/检查点。`layer1_from` 是排他边界（`id > layer1_from` 才是层 1）。
- **ch07 停止 finalize 的检查点瘦身**：需求要 State 保留完整历史；代价是
  SQLite 随会话增长，本章接受。
- **摘要 append-only、不合并旧段**：一段一行追加到 `conversation_summaries`；
  旧段只作为 `conversations.summary` 背景给模型看，不参与新摘要生成，避免同一
  事实被反复有损压缩。
- **System 静态，摘要+证据+订单合成一条 HumanMessage 挂在当前 user 之后**：
  上游模板会把所有 system 上提；System 每轮变化会让工具定义落到可变内容之后，
  前缀缓存整段作废。
- **预算常量与中文 token 口径一起校准**：ch08 实测 M=2627 后
  `CONTEXT_SYSTEM_RESERVE_TOKENS=2640`（ch07 的 3094 已退役）；演示数字
  6104 / 4272 / 1831。只改估算比例或只改常量，净效果会反向；改 Prompt/工具集
  要重跑 `tests/test_context_budget.py` 与 `demo-cascade`。
- **工具结果执行时按 `TOOL_RESULT_MAX_TOKENS` 截断**：State、MySQL、模型视图
  三处一致；代价是审计里也看不到尾部。
- **侧栏历史只还原 user/assistant 正文**：引用快照/工具徽章/反馈是当轮瞬时
  UI，未落库；不伪造历史。
- **工具清单唯一来源是 catalog + 每轮 refresh**：内置插件自动发现，MCP 工具由
  `MultiServerMCPClient` 现问现拿；Server 失败保 last-known-good，重名跳过。
- **统一执行引擎一处管全部**：JSON Schema 前置校验、读写权限门、超时、暂时性
  故障重试、格式化、审计；业务空结果/拒答/校验失败不重试，写操作默认 0 重试。
- **写操作结构上不可能绕过确认**：ReAct 循环永远 `allow_write=False`；写工具
  整步挂起，`confirm_ticket` 节点 interrupt 出预览卡，用户确认才执行；取消/
  未确认落「权限拒绝」审计。权限只看我们这侧规则，不信 MCP Server 声明。
- **审计不挂外键、best-effort**：每次工具调用（含被校验拦、被权限拒）一行；
  写审计失败只 warning，不反向拦工具。
- **MCP Server 只给结构化数据 + 内部码**：翻人话、挑字段、中文不转义都在客服
  系统执行引擎的 formatter 做；新 MCP 工具默认 fallback 中文 JSON。
- **ch09 可观测性：自建根 span + 编译时挂回调**：Langfuse v4 没有
  `update_current_trace`，自建 `chat_turn` 根 span 后 `classify_intent` 能后置写
  `intent` metadata，LangGraph 树也正确嵌套；tracing 全程 best-effort，不阻断对话。
- **按意图 token 走 Observations API 本地归并**：Metrics API v2 没有 metadata 分组维度，
  子 observation 也不继承根 metadata；`scripts/cost_by_intent` 按 trace 归并根 intent 与生成 usage。
- **确定性 `evidence_confidence` 闸（阈值 0.41）**：0.5·top1 + 0.25·有效证据数归一 +
  0.25·相对分差，权重固定、阈值用 ch04 评估集 Youden J 校准；知识类不再调 LLM 自评，
  `self_check` 仅保留在 `query_faq` 工具路径；退款子流程规则不变。
- **`retrieved_chunks` 三态、👎 读检查点**：NULL / `[]` / Top5 快照；`done` 带 `turn_id`，
  每轮入口清空 snapshot 防串轮；业务轮 `query_faq` 快照经 artifacts 回带 state。
- **飞轮应用内轮询 + 审核写回复用 ch03**：标准化/查重/归并同事务回写 `matched_review_id`，
  失败退避；模型给非法 id 当新问题；审核通过 `add_reviewed_chunk` 幂等、失败清理 pending 留待审。
- **评估只跑生产策略 + 失败整轮不写表**：hybrid_rerank 检索 Recall/MRR + Faithfulness，
  定时（先睡后跑）+ `--manual`；半截数据的趋势会误导，任一卷题失败不写 `eval_runs`。
- **ch10 17 类类目表全系统唯一一份**：造题/预标 Prompt、训练标签序、推理后处理、API 与
  前端顺序全取 `app/topics/taxonomy.py`；「其他」只单独出现，推理后处理有具体类就剔除，
  全低于阈值取 top-1 保证每条问题至少一个主题。
- **ch10 ONNX CPU 独立服务挂旁路**：模型不加载进主客服进程，不抢 GPU；实时主链路零改动，
  `TopicWorker` 30s 轮询、未归类 ≥10 才跑一批（≤64），服务挂了只 warning 下轮重试。
- **ch10 阈值只在校验集校准（0.2）+ 多标签 2 倍过采样**：固定 0.5 多标签次标签召回偏低；
  只依据验证集选择（零测试集调参），阈值写 `labels.json` 可追溯可改；评测直接走 ONNX 产物 +
  与服务同一个 `predict_labels`，报告数字即部署行为。
- **ch10 切完冻结 + 两道人工闸口**：增强只读 train 且碰撞即丢；40 条抽审与 14 条错例都由
  用户确认/判定，发现金标错也不改测试集重算分数。

## 后续章节明确不做（ch11+）

跨会话记忆、用户画像、真实退款状态机与审核打款、鉴权与限流、
意图/指代的进一步调优。

ch10 明确不做：LoRA / QLoRA（那是大模型手段）、embedding 微调、意图识别微调、
实时对话主链路调用主题分类器、管理页鉴权、重训后自动回填旧分类。

ch09 明确不做（其中主题分类器 ch10 已补）：管理页登录鉴权、评估轮次跨进程互斥、
改 ch04 评估集与历史报告口径。

ch08 明确不做：Skill 机制（只是生态概念）、更多外部系统（仓储等）、审计查询
接口/报表、MCP 鉴权与远程部署、写工具持久化幂等键。

ch07 明确不做：语义检索捞历史、主题重要度抽关键事实（滑窗 + 摘要够用，
另外两层按需再上）、跨会话长期记忆、用户画像。

架构不得阻碍它们——依赖单向，`routers/` 不被下层 import，后续章节的层能直接插进来。

## 文档

| 文档 | 给谁看 |
|---|---|
| `docs/superpowers/specs/2026-10-10-…-design.md` | ch01 的 spec，**冲突时以它为准** |
| `docs/superpowers/specs/2026-10-13-…-function-calling-design.md` | ch02 的 spec，**ch02 冲突时以它为准** |
| `docs/superpowers/specs/2026-10-22-…-rag-design.md` | ch03 的 spec，**ch03 冲突时以它为准** |
| `docs/superpowers/specs/2026-10-29-…-hybrid-rerank-design.md` | ch04 的 spec，**ch04 冲突时以它为准** |
| `docs/superpowers/specs/2026-11-20-…-langgraph-workflow-design.md` | ch05 的 spec，**ch05 冲突时以它为准** |
| `docs/superpowers/specs/2026-11-26-…-intent-routing-design.md` | ch06 的 spec，**ch06 冲突时以它为准** |
| `docs/superpowers/specs/2026-12-05-ch07-context-management-design.md` | ch07 的 spec，**ch07 冲突时以它为准** |
| `docs/superpowers/specs/2026-12-10-ch08-tool-system-design.md` | ch08 的 spec，**ch08 冲突时以它为准** |
| `docs/superpowers/specs/2026-12-18-ch09-observability-flywheel-design.md` | ch09 的 spec，**ch09 冲突时以它为准** |
| `docs/superpowers/specs/2026-12-20-ch10-topic-classifier-design.md` | ch10 的 spec，**ch10 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-10-…-pure-conversation.md` | ch01：9 个任务的实施计划 |
| `docs/superpowers/plans/2026-10-14-…-function-calling.md` | ch02：12 个任务的实施计划 |
| `docs/superpowers/plans/2026-10-23-…-rag.md` | ch03：15 个任务的实施计划 |
| `docs/superpowers/plans/2026-10-29-…-hybrid-rerank.md` | ch04：20 个任务的实施计划 |
| `docs/superpowers/plans/2026-11-20-…-langgraph-workflow.md` | ch05：12 个任务的实施计划 |
| `docs/superpowers/plans/2026-11-26-…-intent-routing.md` | ch06：13 个任务的实施计划 |
| `docs/superpowers/plans/2026-12-06-ch07-context-management.md` | ch07：17 个任务的实施计划 |
| `docs/superpowers/plans/2026-12-10-ch08-tool-system.md` | ch08：14 个任务的实施计划 |
| `docs/superpowers/plans/2026-12-18-ch09-observability-flywheel.md` | ch09：19 个任务的实施计划 |
| `docs/superpowers/plans/2026-12-20-ch10-topic-classifier.md` | ch10：14 个任务的实施计划 |
| `deploy/langfuse.md` | Langfuse 自部署参考（v4.99.0 官方 compose、端口覆盖、events_only 注意） |
| `docs/operations.md` | 全部可执行操作速查（建库 / 启动 / 冒烟 / 测试 / 各章评估 / ch10 流水线与验收前置） |
| `dev-notes/ch01.md` · `ch02.md` · `ch03.md` · `ch04.md` · `ch05.md` · `ch06.md` · `ch07.md` · `ch08.md` · `ch09.md` · `ch10.md` | 开发过程留痕：关键原话、裁定、翻车与返工 |
| `eval/reports/2026-11-18-ch04-rag.md` | 四策略检索、生成质量与负例拒答的验收报告（11-11 / 11-17 为历史中间报告） |
| `eval/reports/2026-12-21-ch10-topic-classifier.md` | ch10 测试集 17 类 P/R/F1、混淆矩阵、错例复核与验收结论 |
| `CLAUDE.md` | 给 Claude Code 的工作约定 |
