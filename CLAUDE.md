# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 这是什么

电商智能客服系统，**按章推进**——每一章是一个能独立验收的闭环，不是按层堆叠。
面向人的总览（快速开始、验收结果、关键取舍）在 `README.md`；本文件只写给改代码的人。

| 章 | 主题 | 状态 |
|---|---|---|
| **ch01** | **纯对话链路**：SSE 流式对话 + Prompt 模板 + 结构化提取 + 最简多轮上下文 | ✅ 已完成 |
| **ch02** | **Function Calling 工具链**：四张表落库 + 工具链（ch08 起 4 个内置 + 3 个 MCP 工具）+ 单轮编排（ch05 起演进为 ReAct） | ✅ **已完成**（12 个任务 + 评审修复） |
| **ch03** | **RAG 知识库**：Markdown 切块 + 对话挖掘 + MySQL/Milvus 双写 + 稠密检索 + 灰色区间判定 | ✅ **已完成**（15 个任务 + 评审修复） |
| **ch04** | **混合检索与重排**：BM25 + dense + RRF + bge-reranker-v2-m3 + 引用/拒答 + 四策略评估 | ✅ **已完成**（20 个任务 + 整分支评审） |
| **ch05** | **LangGraph Workflow + 主力 ReAct Agent**：七类意图四出口 + 强制检索/证据闸 + 多步工具循环 + AsyncSqliteSaver + 转人工/建工单 | ✅ **已完成**（12 个任务 + 真实验收） |
| **ch06** | **正式分流器**：指代消解 + Query 改写/扩写 + 八类意图 + 退款确定性子流程 + 订单选择器/退款表单 | ✅ **已完成**（13 个任务 + 真实验收） |
| **ch07** | **会话上下文管理**：三层历史（原文/截短/后台摘要）+ 窗口倒推预算 + `model_ctx`/`history_ctx` + 多会话侧栏 | ✅ **已完成**（17 个任务 + 真实验收） |
| **ch08** | **即插即用工具系统**：工具注册中心 + 插件自动发现 + 统一执行引擎（JSON Schema 校验/读写权限/重试/格式化）+ `tool_audit_logs` 审计 + 两个业务 MCP Server + 建工单 interrupt 确认流 + 前端预览卡 | ✅ **已完成**（14 个任务 + 真实验收） |
| **ch09** | **可观测性与数据飞轮**：Langfuse 全链路 trace + 按意图 token 统计 + `evidence_confidence` 确定性闸（ch04 评估集校准）+ 三入口落池（带召回快照/👎 检查点回捞）+ 飞轮流水线（标准化/查重/待审队列）+ 审核写回知识库 + 评估流水线（`eval_runs` 趋势）+ `/admin` 管理页 | ✅ **已完成**（19 个任务 + 真实验收） |
| **ch10** | **模型微调：多标签主题分类器**：17 类权威类目表 + 四步数据管道（LLM 造题/清洗/预标+抽审/分层/增强）+ RoBERTa-wwm-ext 全参微调（早停/正则/多标签过采样 + 验证集阈值校准）+ ONNX CPU 推理服务（旁路 TopicWorker + CLI）→ `topic_classifications` + `/admin/topics` 主题分布页 | ✅ **已完成**（14 个任务 + 真实验收） |
| ch11+ | 跨会话记忆 / 真实退款系统 | 未开始 |

### 分支现状（远程 `origin`：`git@github.com:tanbocreator/mew.git`，2026-12-01 添加）

```
main                     ← 真身：ch01 + ch02 + ch03 + ch04 + ch05 + ch06 + ch07 + ch08 + ch09 + ch10
                           （2026-12-18 本地合并 ch09；2026-12-20 已推送远程 origin/main；
                            2026-12-21 本地合并 ch10（fast-forward 到 667be67）并推送 origin/main）
ch06-intent-routing      ← 历史分支（已合并；远程保留备份）
ch01-pure-conversation   ← 历史台阶（ch01 实现 + 误带的 ch02 spec），不再用
```

`ch02-function-calling`、`ch03-rag`、`ch04-hybrid-rerank`、
`ch05-langgraph-workflow` 都已合并进 main 后删除；`ch06-intent-routing`
已合并，远程分支保留作历史备份；`ch07-context-management`、
`ch08-tool-system`、`ch09-observability-flywheel`、`ch10-topic-classifier`
本地合并后已删除。
**不要直接改 main**；后续章节从 `main` 开新分支。`origin` 用 SSH。本机 Git 的 HTTPS transport 已从官方
PortableGit 2.56.0.2 补回 `git-remote-http/https/ftps`（2026-12-01，
安装位置不变）；但本机到 `github.com:443` 的网络当前不稳定，仓库统一走
SSH。不要设置带空格的 `GIT_SSH_COMMAND`（本机 Git 会段错误），需要 SSH
选项写 `~/.ssh/config`。

### 权威文档（改代码前先读）

| 文档 | 是什么 |
|---|---|
| `docs/superpowers/specs/2026-10-10-ch01-pure-conversation-design.md` | ch01 的 spec，**冲突时以它为准** |
| `docs/superpowers/specs/2026-10-12-ch02-data-layer-design.md` | ch02 数据层设计（四张表） |
| `docs/superpowers/specs/2026-10-13-ch02-function-calling-design.md` | ch02 工具链 spec，**ch02 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-14-ch02-function-calling.md` | 12 个任务的实施计划，是 spec 的论证 |
| `docs/superpowers/specs/2026-10-22-ch03-rag-design.md` | ch03 RAG spec（含 §9.4 灰色区间判定变更），**ch03 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-23-ch03-rag.md` | 15 个任务的实施计划 |
| `docs/superpowers/specs/2026-10-29-ch04-hybrid-rerank-design.md` | ch04 混合检索 / 重排 / 引用拒答 / 评估 spec，**ch04 冲突时以它为准** |
| `docs/superpowers/plans/2026-10-29-ch04-hybrid-rerank.md` | 20 个任务的实施计划 |
| `docs/superpowers/specs/2026-11-20-ch05-langgraph-workflow-design.md` | ch05 Workflow / ReAct Agent / 检查点 / 双动作 spec，**ch05 冲突时以它为准** |
| `docs/superpowers/plans/2026-11-20-ch05-langgraph-workflow.md` | 12 个任务的实施计划 |
| `docs/superpowers/specs/2026-11-26-ch06-intent-routing-design.md` | ch06 指代消解 / 八类意图 / 退款子流程 / 槽位 spec，**ch06 冲突时以它为准** |
| `docs/superpowers/plans/2026-11-26-ch06-intent-routing.md` | 13 个任务的实施计划 |
| `docs/superpowers/specs/2026-12-05-ch07-context-management-design.md` | ch07 三层上下文 / 窗口倒推预算 / 摘要 / 多会话 spec，**ch07 冲突时以它为准** |
| `docs/superpowers/plans/2026-12-06-ch07-context-management.md` | 17 个任务的实施计划 |
| `docs/superpowers/specs/2026-12-10-ch08-tool-system-design.md` | ch08 工具系统 / MCP / 审计 / 确认流 spec，**ch08 冲突时以它为准** |
| `docs/superpowers/plans/2026-12-10-ch08-tool-system.md` | 14 个任务的实施计划 |
| `docs/superpowers/specs/2026-12-18-ch09-observability-flywheel-design.md` | ch09 可观测性 / 置信度闸 / 飞轮 / 评估流水线 spec，**ch09 冲突时以它为准** |
| `docs/superpowers/plans/2026-12-18-ch09-observability-flywheel.md` | 19 个任务的实施计划 |
| `docs/superpowers/specs/2026-12-20-ch10-topic-classifier-design.md` | ch10 多标签主题分类器 / 数据四步 / 训练导出 / ONNX 服务 / 主题分布页 spec，**ch10 冲突时以它为准** |
| `docs/superpowers/plans/2026-12-20-ch10-topic-classifier.md` | ch10 的 14 个任务实施计划 |
| `deploy/langfuse.md` | Langfuse v4.99.0 自部署记录（官方 compose、端口覆盖、events_only 注意） |
| `docs/operations.md` | 全部可执行操作速查（建库 / 启动服务 / 冒烟 / 测试 / 各章评估 / ch10 流水线与验收前置） |
| `dev-notes/ch01.md` · `ch02.md` · `ch03.md` · `ch04.md` · `ch05.md` · `ch06.md` · `ch07.md` · `ch08.md` · `ch09.md` · `ch10.md` | 逐阶段开发留痕，翻车与返工都在里面，**排查问题先看它** |

## 常用命令

```bash
uv sync                                  # 装依赖（Python 3.12，uv 非打包布局）
uv run uvicorn app.main:app --reload     # 起服务；聊天页在 http://localhost:8000/
uv run python -m mcp_servers.logistics   # 物流 MCP Server（127.0.0.1:9101/mcp）
uv run python -m mcp_servers.after_sales # 售后 MCP Server（127.0.0.1:9102/mcp）

uv run pytest -q                         # 全部单测，840 个，不碰真实上游、不碰真库
uv run pytest tests/test_db.py -q        # 单个文件
uv run pytest 'tests/test_db.py::test_name' -q   # 单条用例

# 未配置 lint / formatter（pyproject 里没有 ruff / black / mypy），别自创检查命令

# 连通性冒烟
uv run python -m scripts.smoke_llm       # 上游模型
uv run python -m scripts.smoke_db        # MySQL：版本 + 中文 ENUM 往返 + 回滚，连不上就是配置错
uv run python -m scripts.smoke_embedding # Ollama BGE-M3，验维度 1024
uv run python -m scripts.smoke_milvus    # Milvus：建临时集合、写入、检索、删除
uv run python -m scripts.smoke_hybrid    # Milvus 原生 BM25 + 中文 analyzer + hybrid_search
uv run python -m scripts.smoke_reranker  # bge-reranker-v2-m3：加载、打分、CUDA 延迟

# ch04 重排模型（一次性安装，默认装到 .env 的 RERANK_MODEL_PATH）
uv run python -m scripts.setup_reranker
uv run python -m scripts.setup_reranker --hf-endpoint https://hf-mirror.com

# 知识库（Ollama + Milvus + MySQL 都要在）
uv run python -m scripts.build_knowledge             # 文档 + FAQ + 挖掘保留项 → 知识库
uv run python -m scripts.build_knowledge --vectorize-only   # 只补 pending
uv run python -m scripts.build_knowledge --reset     # 破坏性，只能人手动跑
uv run python -m scripts.mine_qa --limit 5 --batch-size 5   # 挖掘 QA 到暂存表

# ch05 祛魅热身：不引 LangGraph 的裸 ReAct 循环（只绑 4 个内置工具，不含 MCP）
uv run python -m scripts.bare_agent_loop --fake             # 零成本：订单→商品→收敛
uv run python -m scripts.bare_agent_loop --message "订单 1001 的状态"  # 打真上游

# 真实模型验收（会花钱打上游），都必须在仓库根目录用 -m 形式跑
uv run python -m eval.run_extraction_eval   # 提取准确率，≥90% 才退出码 0
uv run python -m eval.run_prompt_probe      # System Prompt 硬边界（关键词断言，需人复核）
uv run python -m eval.run_chat_eval         # 验收 1（流式）+ 验收 2（多轮续接）
uv run python -m eval.run_tool_eval         # ch02 三条工具链验收（真上游 + 真库）
uv run python -m eval.run_rag_eval          # ch03 兼容回归：e2e + resume
uv run python -m eval.run_rag_eval --case e2e
uv run python -m eval.run_rag_bench         # ch04 全部：标定 + 四策略检索 + 生成 + 负例
uv run python -m eval.run_rag_bench --case calibrate-rerank   # 只打印重排分分布
uv run python -m eval.run_rag_bench --case retrieval          # 只跑四策略检索
uv run python -m eval.run_ch05_eval         # ch05 五条：强制检索/物流/投诉/闲聊/两步 ReAct
uv run python -m eval.run_ch06_eval         # ch06 五条：标注集/多轮/指代退款/选择器/退款表单
uv run python -m eval.run_ch06_eval --case intent   # 只跑 42 条意图标注
uv run python -m eval.run_ch06_eval --case picker   # 只跑订单选择器 + 续跑
uv run python -m eval.run_ch07_eval --case budget        # 预算 6104/4272/1831（零上游）
uv run python -m eval.run_ch07_eval --case default-20    # 默认窗口 24 轮，无压缩
uv run python -m eval.run_ch07_eval --case demo-cascade  # 演示配置：降级→摘要→召回
uv run python -m eval.run_ch07_eval --case summary-quality
uv run python -m eval.run_ch07_eval --case sidebar-api
uv run python -m eval.run_ch07_eval --case nonblocking
uv run python -m eval.run_ch08_eval --case register        # ch08 注册即用（零上游）
uv run python -m eval.run_ch08_eval --case mcp-logistics   # 物流 MCP（真 HTTP + 真上游）
uv run python -m eval.run_ch08_eval --case mcp-after-sales # 售后两个 MCP 工具（真 Server + 脚本模型 + 真 HTTP 真模型）
uv run python -m eval.run_ch08_eval --case mcp-refresh     # Server 重启加工具，客服不重启
uv run python -m eval.run_ch08_eval --case ticket-confirm  # 工单确认流（真上游 + 真库）
uv run python -m eval.run_ch08_eval --case ticket-cancel   # 取消 + 权限拒绝审计
uv run python -m eval.run_ch08_eval --case timeout-read    # 读工具超时重试（零上游）
uv run python -m eval.run_ch08_eval --case timeout-write   # 写工具超时不重试（零上游）

# ch09 可观测性与数据飞轮（前置：Langfuse 自部署见 deploy/langfuse.md；
# sql/06_schema.sql 已跑；trace/cost/loop/feedback/eval-trend 需服务在 :8000）
uv run python -m scripts.calibrate_evidence_confidence   # 阈值校准（无 CUDA 加 RERANK_DEVICE=cpu）
uv run python -m scripts.cost_by_intent --days 7         # 按意图汇总 token 花销
uv run python -m eval.run_eval_pipeline --manual         # 手动跑一轮评估落 eval_runs
uv run python -m eval.run_ch09_eval --case flywheel
uv run python -m eval.run_ch09_eval --case trace
uv run python -m eval.run_ch09_eval --case cost-by-intent
uv run python -m eval.run_ch09_eval --case loop          # 验收 2+3（会写知识库，可重复运行）
uv run python -m eval.run_ch09_eval --case feedback      # 验收 4
uv run python -m eval.run_ch09_eval --case eval-trend    # 验收 6（两轮真评估，较慢）

# ch10 多标签主题分类器（前置：sql/07_schema.sql 已跑；数据管道/训练用真上游 + GPU）
uv run python -m scripts.topic_data collect      # 低置信度池真问题 → raw_real.jsonl
uv run python -m scripts.topic_data generate     # LLM 照 17 类表造 1100 条模拟问题（约 84 次调用）
uv run python -m scripts.topic_data clean        # 规则脱敏/格式 + LLM 纠错 + 精确去重
uv run python -m scripts.topic_data label        # LLM 照 17 类表预标（断点续跑，退出码 1 则重跑）
uv run python -m scripts.topic_data spotcheck    # 抽 40 条导出 data/topic/spotcheck.md（人工抽审）
uv run python -m scripts.apply_topic_review      # 合并抽审纠偏 → labeled.jsonl + 一致率报告
uv run python -m scripts.topic_data split        # 多标签迭代分层 80/10/10
uv run python -m scripts.topic_data augment      # 同义词/句式增强（只扩训练集）
uv run python -m scripts.train_topic_classifier --download-base  # RoBERTa-wwm-ext 全参微调（GPU fp16）
uv run python -m scripts.export_topic_classifier                 # 导出 ONNX + 验证集阈值校准 + 一致性校验
uv run python -m scripts.evaluate_topic_classifier               # 测试集指标/混淆矩阵报告 + 错例清单
uv run python -m scripts.apply_topic_review --errors             # 合并人工错例复核
uv run python -m scripts.evaluate_topic_classifier               # 刷新报告里的错例复核结论
uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103  # 独立推理服务（ONNX CPU）
uv run python -m scripts.classify_topics --all                   # 手动批量归类（--limit N 只跑一批）
uv run python -m eval.run_ch10_eval --case data          # 零上游：语料/分层/增强/抽审 QA
uv run python -m eval.run_ch10_eval --case metrics       # 零上游：报告结构 + 错例复核 14/14
uv run python -m eval.run_ch10_eval --case multi-label   # 验收 3（需推理服务 :9103）
uv run python -m eval.run_ch10_eval --case batch         # 验收 2（需推理服务 + 主应用 :8000 + MySQL）

# 完整验收前确保 Ollama 在跑（本机：D:\ollama-0.40.11\ollama.exe serve）
# ch08 评估前置：两个 MCP Server 在跑 + MySQL 已跑 sql/05_schema.sql
# ch09 评估前置：Langfuse 自部署 + sql/06_schema.sql + 服务在 :8000
# ch10 评估前置：推理服务 :9103 + 主应用 :8000（验收时可设 FLYWHEEL_ENABLED=false
#   EVAL_SCHEDULE_ENABLED=false TOPICS_ENABLED=false 临时关后台任务）+ MySQL 已跑 sql/07_schema.sql
uv run python -m <任何脚本>                 # ⚠️ 一律用 -m，见下「四十八个坑」
```

**建库灌数据**（库在 Docker @192.168.172.130，口令只在本机 `.env`）：

```bash
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/02_seed.sql   # 7 条 FAQ
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/03_schema.sql # ch03 两张表
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql # ch04 低置信度池 / 忠实度个案
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/ch07-context.sql # ch07 summary 投影 + 锚点
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/ch07-layers.sql  # ch07 层锚点 + 分段摘要表
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/05_schema.sql  # ch08 tool_audit_logs 审计表
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/06_schema.sql  # ch09 review_queue/eval_runs + low_confidence 两列
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/07_schema.sql  # ch10 topic_classifications
```

## 硬约束

1. **技术栈定死**：Python 3.12 + FastAPI + LangChain + **SQLAlchemy 2.x 异步 / MySQL**，
   **单进程直连上游**，应用侧统一说 OpenAI 协议，地址 / 模型名 / 密钥全在 `.env`。
   不用 LiteLLM、**不用 `create_react_agent` / `create_agent`**，不引任何中间网关。
   **LangGraph 的适用范围：ch01–ch04 不用；ch05 起用 LangGraph 做确定性骨架，
   但 Agent 循环仍必须手写**（见 spec §4）。
   ch08 起工具层接入 MCP：Server 用官方 Python SDK 1.30（FastMCP，Streamable HTTP），
   Client 用 `langchain-mcp-adapters` 的 `MultiServerMCPClient`；工具结果统一走
   自建执行引擎（JSON Schema 校验 / 权限 / 重试 / 格式化 / 审计）。
   换 GPT / Claude / DeepSeek / Ollama **只改 `.env`，代码一行不动**——这是这套设计的前提。
2. **涉及具体库、框架、API 的用法，先用 Context7 MCP 查最新官方文档再动手**，不要凭记忆写。
   版本对不上的 API 是返工重灾区（本项目已实测踩到 `fastapi.sse` 的用法差异）。
3. **`.env` 不进 git**。**DB 口令只写本地 `.env`，`.env.example` 里保持空**——
   连不上就是配置错误，模板里不许放任何"看起来能连"的假默认。
   改配置项时**必须同步更新 `.env.example`**，它是新同学唯一的配置文档。
4. **发现选型矛盾或走不通时，停下来问**，不要自行换方案。**换库属于选型变更，必须用户明示。**
5. 本仓库是独立项目仓库，`rm -rf *` 之类的破坏性操作需要先确认。
6. `sql/` 每个脚本开头写 `SET NAMES utf8mb4;`；`sql/` 里的表结构是**教程版本**，不追求生产级 DDL。

## 布局与依赖方向

```
app/config.py        ← 配置唯一来源（pydantic-settings）
   ↓
app/db.py            ← 全仓库唯一的建引擎处 + Base + get_session 依赖
   ↓
app/models.py        ← 十三张表的 ORM 映射（含 knowledge_chunks / qa_extraction_staging /
                        low_confidence_questions / faith_cases / conversation_summaries /
                        tool_audit_logs / review_queue / eval_runs / topic_classifications）
   ↓
app/repositories/    ← 仓储层（conversations / messages / summaries / faq / tickets /
                        knowledge / low_confidence / faith_cases / transcripts / audit /
                        review_queue / eval_runs / topic_classifications）
   ↓
app/rag/             ← 切块 / 嵌入 / Milvus / 构建 / 挖掘 / 查询理解 / 混合检索 /
                        重排 / 证据闸门 / 引用 / 低置信度池 / 生命周期 / ch09 confidence
   ↓
app/context/         ← ch07 上下文：tokens / budget / layers / assembly /
                        summary / observability
   ↓
app/agent/           ← LangGraph 编排：state / graph / nodes（含 confirm_ticket）/ react（写拦截+续跑）/
                        tool_exec / streaming / runtime / deps / tools（agent_tools_for + suggest_actions）/
                        understanding（指代消解）
app/tools/           ← ch08 工具系统：spec / registry / builtins / catalog / mcp_client /
                        engine / format / audit / runner（兼容壳）/ plugins/ + 四个内置工具；
                        order.py 另有 lookup_order / list_orders_for_user（只给确定性节点用）
app/topics/          ← ch10 主题分类器运行时：taxonomy（17 类唯一来源）/ text_clean /
                        classifier（OnnxTopicClassifier）/ service（独立 FastAPI :9103）/
                        client / batch / worker（TopicWorker）
topic_ml/            ← ch10 离线 ML 管道（app 运行时不 import 它）：generate / clean /
                        label / review / split / augment / metrics / train / export_onnx /
                        evaluate / paths / io；scripts/topic_data.py 等 CLI 调它
mock_data/           ← 纯 stdlib 确定性 mock（order / warranty / return_flow），app 与 MCP Server 共用
mcp_servers/         ← 两个独立进程业务 MCP Server（logistics / after_sales，FastMCP，不 import app）
app/write_queue.py   ← 响应开始后的写入队列（后台 worker 落库）
app/llm.py           ← 模型工厂，把配置翻译成一个 ChatOpenAI（支持 model 覆盖、stream_usage=True）
app/tracing.py       ← ch09 Langfuse：client / CallbackHandler / turn_trace / trace_span / flush
app/flywheel.py      ← ch09 飞轮流水线 + FlywheelWorker 后台轮询
app/eval_scheduler.py ← ch09 评估定时器（先睡后跑）
app/prompts/         ← Prompt 模板（customer_service / extraction / qa_mining / rag /
                        intent / workflow / coreference / expansion / refund / summary /
                        flywheel / topic）
app/memory.py        ← 会话映射 + 消息行还原（裁剪在 app/context）
app/schemas.py       ← 请求体与提取结果模型
   ↓
app/routers/         ← chat.py（SSE 转发 + /api/chat/resume）/ extract.py /
                        actions.py（建工单 / 退款）/ conversations.py（侧栏列表 / 历史）/
                        feedback.py（👎 落池）/ review.py（审核队列 API）/
                        eval_runs.py（评估趋势 API）/ topics.py（主题分布 API）
   ↓
app/main.py          ← 只做装配：建 app、挂路由、异常处理器、静态页、/admin、/admin/topics、
                        lifespan 启停 flywheel worker / topic worker / eval scheduler / flush tracing
```

`knowledge/` 是切块前的 Markdown 原文，`scripts/` 是构建、挖掘与连通性入口，ch10 的
`topic_data.py` / `apply_topic_review.py` / `train_topic_classifier.py` /
`export_topic_classifier.py` / `evaluate_topic_classifier.py` / `classify_topics.py` 也在这里；
`static/topics.html` 是 `/admin/topics` 主题分布页（前端 Vibe Coding）。
`mock_data/` 与 `mcp_servers/` 在 `app/` 之外、**不 import `app`**：MCP Server
是独立进程，只与 `app.tools.mcp_client` 通过 Streamable HTTP 交互。

**依赖单向，不许反向。** `routers/` 不被任何下层 import，`main.py` 只做装配不做业务——
这是为了后续章节能插进来而不动已有代码。

`eval/` 跑真实验收，`tests/` 是单测，两者**不共用代码路径**是刻意的：
单测不打上游也不打真库，评估打真实上游，混在一起会导致单测变慢变贵。

## 功能地图：实现了什么、怎么实现

### ch01 · 纯对话链路

**1. SSE 流式对话 `POST /api/chat`** —— `app/routers/chat.py`

请求分两段，界限是「HTTP 状态码有没有发出去」：

- **依赖阶段** `_turn_dep`：`session_id → conversation_id`（没有就建会话）→ 读历史/
  预算/分层 → **`await` 落库本轮 user**。ch07 起旧的 `build_context` 与
  `HISTORY_READ_LIMIT` 已退役，改为三层上下文 + 写队列屏障，见下文 ch07 节。
  超预算返 400，DB 失败返 503。
- **流式阶段**（ch05 起）`app/agent/streaming.py::stream_turn` 驱动 LangGraph 图，把
  `custom/updates` 翻成 `token / tool_start / tool_end / citations / actions / stage /
  order_select / refund_form / ticket_preview` 等 SSE 事件；上游/图异常推 `event: error`，
  正常结束推 `event: done`（带 `conversation_id` 与 `interrupted`）。ch01 的
  `_stream_reply` 已删除。收尾统一在 `finally` 投写队列（断连也写，经
  `contextlib.aclosing` 把 close 转发进 `_stream_graph`）。ch08 的 `/api/chat/resume`
  用 `Command(resume=...)` 驱动同一套翻译。

**2. Prompt 模板与能力边界** —— `app/prompts/customer_service.py`

模板化 System Prompt（品牌名 / 类目可注入）。核心不是话术，是**能力边界**：ch02 起从
「不能查」改成「必须用工具查、只信工具返回、查不到直说」；禁止承诺金额/时效、禁止
编造单号、不许提工具名。ch08 起补建单规则：只在用户明确要求时发起，描述清楚就
直接调 `create_ticket`（订单号可选、不要先查订单），确认由工单预览卡完成，工具返回
前不许声称已建单。内容正确性由 `eval.run_prompt_probe` 验证，不做单测。

**3. 结构化提取 `POST /api/extract`** —— `app/routers/extract.py`

`with_structured_output(AfterSalesInfo, method="function_calling")` + `ainvoke`。
上游失败返 502；输出不符合 schema 返 500 并带回原始输出。`app/schemas.py` 的
`Field(description=...)` 和枚举**就是 Prompt**；`app/prompts/extraction.py` 补
schema 表达不了的规则（没提订单号必须 null，不许编）。

**4. 多轮上下文** —— `app/memory.py`

- `SessionStore`：内存 `session_id → conversation_id`，两道上限
  （`MAX_SESSIONS` / `SESSION_TTL_SECONDS`），惰性淘汰 + LRU，读也算活动；
  重启丢映射是刻意接受的。
- `rows_to_langchain`：库里原样 OpenAI 线格式 → LangChain 消息，
  `function.arguments` 要 `json.loads` 回对象。
- `build_context`：ch01 的 `trim_messages` 裁剪已在 ch07 退役（`app/memory.py` 不再
  定义它）；当前历史读取、分层与装配见 ch07 §35–§40（`app/context/`）。

### ch02 · Function Calling 工具链

**5. 四张表与仓储** —— `app/models.py`、`app/repositories/`

`conversations` / `messages` / `faq` / `tickets`。跨方言要点集中在 `models.py`
（`BIGINT_ID` 的 `with_variant`、中文 ENUM 默认值给在 Python 侧）。仓储统一
「一个函数一个完整短事务，写函数自带 commit」。细节：

- `recent()` 按自增 id 倒序取 N 条再反转——秒级时间戳分不出同一轮里几条消息的先后。
- FAQ 检索：`question` / `answer` 任一列 LIKE，通配符必须转义，空关键词返空。
- 工单号 `T + YYYYMMDD + 3 位当天序号`，并发撞号靠主键约束兜底，rollback 后重试一次。

**6. 工具链（ch02 五个内置 → ch08 起 4 内置 + 3 MCP）** —— `app/tools/`

| 工具 | 实现要点 |
|---|---|
| `query_order` / `query_product` | 内置；确定性 mock：`hashlib` 播种，同入参同结果 |
| `query_faq` | 内置；真查表；没命中抛 `ToolNotFound` → `ok=True, not_found=True` |
| `create_ticket` | 内置写工具；ch08 起必须经用户确认才执行（`confirm_ticket` + interrupt），先建单、再置会话「已转人工」；`conversation_id` 走 `ContextVar` |
| `query_logistics` | ch08 起由物流 MCP Server 同名接管；收**订单号**；mock 与订单共用 `mock_data.order` |
| `query_warranty` / `query_return_progress` | ch08 售后 MCP 工具（在保 / 退货进度），返回内部码由引擎 formatter 翻中文 |

ch08 起 `run_tool` 只是兼容壳（转调 `engine.execute`，`allow_write=True` 服务按钮/已确认入口）；
执行管线（JSON Schema 校验 / 读写权限 / 超时与暂时性故障重试 / 格式化 / 审计）见 ch08 §44–§45；
`ToolNotFound` / `ToolRefusal` / 未知工具 / 故障都变成工具结果回灌，缺 `tool_call_id` 时补一个。

**7. 单轮工具链编排（ch05 起已被 LangGraph + ReAct 循环取代）** —— `app/routers/chat.py`

```
第 1 轮 bind_tools(5 个) → token 照推
   └ 有 tool_call → tool_start → 执行第一个（多给的丢弃 + warning）→ tool_end
       → 「前言 + tool_call」和「工具结果」整对落库
           └ not_found 时整对不落库，只留 user + 最终回答
第 2 轮 不绑工具，回灌结果 → token 流；一个字没吐则按成败说兜底话术
```

> 以上是 ch02 时的单轮实现。**ch05 起 `/api/chat` 改走 LangGraph 图 + 手写 ReAct
> 循环**（多步工具、预算、续跑，见 ch05–ch08 节）；`invalid_tool_calls` 按故障回灌
> 的规则保留在 `app/agent/react.py`。`app/routers/chat.py` 现在只做依赖阶段
> （`_turn_dep` / `_resume_dep`）与流式转发。

**8. 消息落库与写队列** —— `app/write_queue.py`、`app/main.py`

响应开始前 user 直接 `await` 写库；开始后一律 `put_nowait` 投队列（断连时
`finally` 里的 `await` 会被再次取消）。队列满 / 落库失败丢弃并记 `dropped`。
关停顺序：先 `drain()` 再 `engine.dispose()`。

**9. 聊天页面** —— `static/index.html`

单文件零依赖。手写 SSE 解析（`fetch + getReader`，`EventSource` 只支持 GET）；
`sessionId` 刷新即换、`userId` 存 localStorage 跨会话稳定；流式渲染用
`appendChild` 文本节点；工具徽章区分已完成 / 没查到 / 失败；出错不自动重发。

### ch03 · RAG 知识库

**10. Markdown 结构感知切块** —— `app/rag/chunker.py`

front matter 只认 `type` / `key_clause` / `title`；标题栈决定 `category` /
`section_path`；正文超
`CHUNK_MAX_CHARS` 递归切，优先句末标点，带 `CHUNK_OVERLAP_CHARS` 重叠；
大表格按行拆且每块重复表头；代码块围栏内不切。**嵌入文本只拼
`category + questions + answer`**，`section_path` / `content_type` /
`is_key_clause` / `prev/next` 只入库不向量化。政策文档 `questions` 用章节标题，
FAQ / 挖掘 QA 用真实用户问法。

**11. 两张表与双写构建** —— `app/models.py`、`app/rag/build.py`

`knowledge_chunks` 权威（正文 + 元数据 + `status`/`vector_id`），
`qa_extraction_staging` 是挖掘暂存。构建顺序固定：MySQL 写 `pending` →
BGE-M3 嵌入 → Milvus `upsert`（pk = chunk id）→ 回填 `vector_id`、置 `done`。
中断只会留 `pending`，重跑同一主键 upsert 天然幂等。`--reset` 删集合，
**只能人手动跑**。FAQ 表行和 `kept` 暂存行也在同一次构建里入库。

**12. 对话挖掘** —— `app/rag/mining.py`、`scripts/mine_qa.py`

按 `source_ref` 跳过已挖过的会话 → `with_structured_output(QaExtraction)` 抽
QA → 先精确归一化去重，再与「已有知识问题 + 本批保留项」做余弦去重
（`QA_DEDUP_THRESHOLD`）→ `kept/discarded`。挖掘**不自动构建**，人看过
暂存表再跑 `build_knowledge`。

**13. 在线检索（ch03 的旧实现已被 ch04 取代）**

ch03 的 `search_faq`（dense top-K + `RAG_SCORE_THRESHOLD` + MySQL 回填）与
`filter_relevant`（灰色区间 LLM 判定）在 ch04 被 `retrieval.retrieve` +
`gate.assess_evidence` 取代，`app/rag/search.py` / `relevance.py` 已删除。
`search_faq` 只留兼容包装（legacy `RAG_TOP_K` / `RAG_SCORE_THRESHOLD`），
`query_faq` 走下面的新链路。

**14. 生命周期** —— `app/rag/lifecycle.py`、`app/main.py`

lifespan 启动时预热嵌入（失败只 warning，不阻断起服务）；关闭时按
「关 Milvus → 关嵌入 / 重排 → dispose 引擎」顺序收尾。

### ch04 · 混合检索与重排

**15. 查询理解** —— `app/rag/query_understanding.py`

`build_query_plan(question)` 一次 LLM 调用产出 `QueryPlan(canonical, keywords)`：
`canonical` 是补全后的检索句，`keywords` 是同义词/型号扩展词。**只用于检索侧**，
索引文本一份不动。失败、超时、解析不了都 fail-open 退回原话，四种策略共用
同一份 plan（评估缓存 `eval/.cache/query_plans.jsonl`）。

**16. 四策略检索** —— `app/rag/retrieval.py`、`app/rag/vector_store.py`

`retrieve(question, *, strategy, top_k, category, plan, ...)`：

| 策略 | 做什么 |
|---|---|
| `dense` | BGE-M3 问题向量 → Milvus `search` |
| `bm25` | Milvus 原生 BM25（`text` 字段挂 Function，中文 `chinese` analyzer） |
| `hybrid` | dense + BM25 各 Top-50 → `hybrid_search` + `RRFRanker(k=60)` |
| `hybrid_rerank` | hybrid Top-50 → bge-reranker-v2-m3 精排到 Top-10 |

Milvus 只存 id + vector，正文与元数据由 MySQL 回填；回填后**保持 Milvus 顺序**。
`category` 用 `expr` 预过滤（只对 dense/hybrid 生效，BM25 子请求也带同一 expr）。
行数不一致抛 `RagInconsistentError`，不静默丢证据。

**17. 重排** —— `app/rag/reranker.py`

`bge-reranker-v2-m3` 本地 `CrossEncoder`，懒加载 + `threading.Lock` +
`asyncio.to_thread`（GPU 推理不能阻塞事件循环）。目录为空 / 不存在 / 加载失败
抛 `RagConfigError`，**不静默退化成 hybrid**。分数 sigmoid 到 0–1；
`RAG_RERANK_MIN_SCORE` 只是短路优化，2026-11-18 标定不可分后设 0，
证据是否足够交给自评。

**18. 证据闸门、引用与拒答** —— `app/rag/gate.py`、`app/rag/evidence.py`、`app/tools/faq.py`

`assess_evidence` 三种结局：`ok` / `not_found`（没有候选）/ `refused`
（有候选但自评说证据不足）。自评失败 **fail-open 退回检索命中**，不因裁判挂掉
而拒答。`ok` 时 `build_citations` 把证据按「头尾最相关」排序并编号，
`render_evidence` 以 `[n]` 拼接给模型；回答里的 `[n]` 通过 SSE `citations`
事件映射回 `chunk_id / section_path / question / answer`。

`query_faq` 契约不变：`not_found` 仍抛 `ToolNotFound`；新增 `ToolRefusal`
表示「有候选但证据不足」。两者都**不重试、不落工具轨迹**；真正的故障照写。
被拒的问题写 `low_confidence_questions`（`rag_pool_timeout_seconds` 内完成，
超时只 warning，不阻断拒答）。

**19. 聊天页引用与反馈** —— `static/index.html`

等 `done` 后用完整 `turn.text` 重绘，正则只把 `1 <= n <= citations.length`
的 `[n]` / `【n】` 换成按钮；点开显示来源 chunk 的章节 / 问 / 答。
每条回答下 👍/👎，点击即锁定、显示「已反馈」，记录只进
`localStorage["mew.feedback.v1"]`（最多 200 条），**不上传后端**。

**20. 评估体系** —— `eval/run_rag_bench.py`、`eval/metrics.py`、`eval/rag_bench.jsonl`

40 题带难度梯度（A 政策 / B 型号 / C 口语 / D 负例 / E 多证据），每题标
`expected_evidence`（`section_path|questions` + 必含串）与 `answer_points`。
四策略各跑 Recall@1/3/5/10 与 MRR@10（题内先平均）；生成段只跑
`hybrid` / `hybrid_rerank`，用裁判模型算 Faithfulness，引用编号必须落在
本轮 `citations` 范围内。负例走生产 `query_faq` 路径，拒答且入池才算通过。
报告写到 `eval/reports/<date>-ch04-rag.md`，含四策略总表 / 分桶 / 难度 /
生成 / 编造个案 / 验收结论 / 失败清单。

### ch05 · LangGraph Workflow 与主力 ReAct Agent

**21. 图骨架与状态** —— `app/agent/graph.py`、`state.py`

一张 `StateGraph`：`resolve_coreference → classify_intent → route_by_intent`，
按 `knowledge / business / complaint / chitchat` 四出口分流；知识类先
`retrieve_knowledge → confidence_gate`，证据够才进 `agent`；`agent` 收敛
后统一 `finalize_log`。`EXIT_BY_INTENT` 是常量，**分流不交给模型**。
`ChatState.messages` 用 `add_messages`；ch05 当时未知意图/分类失败 fail-open 到售后。
（ch06 起改为八类 + fail-open 到「其他」，并把退款/售后接进退款子流程。）

**22. 意图识别与固定出口** —— `app/agent/nodes.py`、`app/prompts/intent.py`

`classify_intent` 一次 `with_structured_output` 判七类，5s 超时；失败
fail-open。投诉、闲聊、弱证据三条固定出口**不调模型**，且都必须把
`AIMessage` 追加进 `messages`——否则下一轮 `sanitize_messages` 会把这一轮
当成没回答的半轮丢掉。

**23. 知识检索与置信度闸** —— `retrieve_knowledge`、`confidence_gate`

强制 `build_query_plan + retrieve(HYBRID_RERANK)`；`RetrievedChunk` 转 dict
进检查点，闸门节点还原后调 `assess_evidence`。`not_found/refused` 写低置信度
池；检索故障单独 `gate_status="error"`，不写池、不伪装成「没查到」；自评
异常 fail-open 放行。

**24. 主力 Agent** —— `app/agent/react.py`、`tool_exec.py`

节点内手写 `bind_tools().astream()` 循环：流式 token、一步多工具、单步
截断、非法调用按故障回灌、多步收敛。三层预算：`AGENT_MAX_STEPS` /
`AGENT_TOKEN_BUDGET` / `AGENT_MAX_OUTPUT_TOKENS`，到顶回
`AGENT_BUDGET_REPLY` + 转人工建议。工具轨迹由 `build_trace_rows` 生成：
`not_found/refused` 剔除、故障保留、assistant 行的 `tool_calls` 只留落地调用。
ch08 起：工具取自 `deps.agent_tools_for(state["tool_snapshot"])`；单步含写工具时
**整步挂起**交 `confirm_ticket`，续跑时模型视图追加「最后一条 Human 之后的消息」；
工具调用统一经 `app/tools/engine.py`。

**25. `suggest_actions` 元工具** —— `app/agent/tools.py`

不在 catalog / `ALL_TOOLS` 里，只对 Agent 可见。不查数据、不写库、不落工具轨迹、
不落审计（引擎 `_done` 按名字跳过）；执行器拦截后推 `actions` 事件，让用户在页面上
自己选「转人工 / 建工单」。

**26. 流式路由与检查点** —— `app/agent/streaming.py`、`runtime.py`、
`app/routers/chat.py`、`app/main.py`

`stream_turn` 把 `custom/updates` 翻成 SSE：`token/tool_start/tool_end/
citations/actions/stage`；`tool_trace` 是内部事件，收到就 `queue.enqueue` 并
清空可见缓冲。`thread_id = conversation_id`，`AsyncSqliteSaver` 落
`data/checkpoints.sqlite`；首轮种子只在检查点为空时灌 MySQL 历史，尾部残轮在
`resolve_coreference` 用 `RemoveMessage` 修掉。**ch07 起 `finalize_log`
不再按条数瘦身**，State 保留完整历史；lifespan 关闭顺序改为
`写队列 drain → 摘要 drain → 关 RAG → 关检查点 → dispose`。

**27. 建工单端点与前端双按钮** —— `app/routers/actions.py`、
`static/index.html`

`POST /api/actions/ticket` 按 `session_id` 重解析会话，写 `tickets` 并置
`已转人工`；`max_retries=0`（建单非幂等），且**不写 messages**。转人工没有
后端端点，纯前端模拟；两个按钮互不绑定，都不点就继续普通对话。

### ch06 · 正式分流器：指代消解、意图识别与退款子流程

**28. 指代消解 + Query 改写** —— `app/agent/understanding.py`、`app/prompts/coreference.py`

一次结构化调用读最近 N 条纯文本历史，输出 `resolved_query / keywords /
order_id / needs_order`；问题已完整就原样透传；订单号必须在原话/历史里逐字
出现（grounding），否则丢弃；`selected_order_id` 槽位回填优先于模型判断。
失败 fail-open 到原话；续跑时兜底必须保住已选订单号。

**29. 八类意图 + 降级路** —— `app/prompts/intent.py`、`deps.default_classify_intent`

七类 + 「其他」；schema **只有** `intent / confidence`；枚举 + 边界 few-shot
（ch08 增建工单示例：「帮我建个工单」/ 补描述 → 其他）+ 拿不准归其他。默认主模型；`INTENT_MODEL` 可配小模型，置信度低于
阈值才升级主模型重判一次。分类失败 fail-open 到「其他」（不是售后）。
`classify_intent` 的 `stage` 在分类**之后**发，必须带 intent/confidence——
多轮评估按它断言。

**30. Query 扩写与多查询 RRF** —— `app/rag/query_understanding.py`、
`retrieval.retrieve_multi`

退款/售后子流程里把问题扩成 3–5 条查询（只输出 `queries`）；每条跑 hybrid，
跨查询做第二层 RRF 去重；**只回填一次、只重排一次**（canonical）。canonical
的 BM25 带 keywords，扩写查询只用自己的文本；部分查询失败用成功的，全失败
才报错；索引侧零改动。

**31. 退款确定性子流程** —— `acquire_order`、`retrieve_policy`、
`confidence_gate`、`offer_refund`

订单号优先级 `selected_order_id` > understanding；缺订单且 `needs_order`
推 `order_select` 卡片并结束本轮；有订单则 `lookup_order` + 扩写检索政策。
**退款子流程有政策候选时跳过 LLM 自评直接 gate ok**（自评按「能否给出确定
结论」判，实测会误拒「订单 1001 能退吗」）；无候选仍 `not_found`、检索故障
仍 `error`。Agent 结合订单事实与政策证据判断「这一单能不能退」。
退款退货 + 具体订单 + gate ok 才推 `refund_form`；售后不自动弹。

Mock 订单与物流共用 `mock_data.order.mock_order_timeline`（`app/tools/_mock.py`
保留兼容 re-export）：下单日 6–20 天前，第一条
轨迹在下单后第 1 天；已签收时 `signed_at` = 最后一条轨迹日期。退款端点
`POST /api/actions/refund` 校验订单归属（用户订单列表或检查点 `refund_order`），
并按「同会话 + 同订单 + 同原因」幂等：重复提交返回已有工单号，不建新单。

**32. 槽位续跑** —— `ChatRequest.selected_order_id`、
`ChatState.awaiting_slot / pending_*`

点订单卡片 = 一条可见消息 + 隐藏字段 `selected_order_id`；检查点存
`pending_intent / pending_query`；下一轮 `resolve_coreference` 用已选订单
再补全一次，**跳过意图分类**，直接 `acquire_order`。正常轮显式清 pending；
续跑无 pending 退化为普通轮；每轮 `_graph_input` 都带 `selected_order_id`
（None 也带，防残留）。

**33. SSE 与前端** —— `app/agent/streaming.py`、`static/index.html`

新增 `order_select`（订单卡片）与 `refund_form`（固定类目下拉）事件；卡片/
表单行在气泡外，`done` 重绘不擦掉；点选自动发下一轮，表单提交
`POST /api/actions/refund` 写 `tickets`（type=售后），不写 messages。

**34. 评估** —— `eval/run_ch06_eval.py`、`eval/ch06_intent_samples.jsonl`

42 条意图标注（解析率 100%、准确率 ≥90%、其他全对）+ 多轮切换 +
「这个能退吗」+ 无订单选择器续跑 + 退款表单提交；`run_ch05_eval` 用例 1
改断言 `retrieve_policy`，`run_tool_eval` 接受 `retrieve_policy`。

### ch07 · 会话上下文管理

**35. 数据模型与锚点** —— `app/models.py`、`app/repositories/summaries.py`、
`sql/ch07-context.sql`、`sql/ch07-layers.sql`

`conversations` 加 `summary` 投影 + `summary_upto_msg_id` + `layer1_from_msg_id`
（后两者是 `messages.id`，BIGINT）；新表 `conversation_summaries` 一段一行
append-only。`summary_upto` 含头、`layer1_from` 排他：`id > layer1_from`
才是层 1。`append_and_advance` 在一个事务里插段 + 追投影 + 推锚点。

**36. 中文 token 与预算** —— `app/context/tokens.py`、`budget.py`

CJK 1 token/字、其他 4 字符/token、每条消息 +3；预算从窗口倒推：
`window − 输出预留 − 用户输入上限 − ReAct 峰值 − 静态 system/工具 − 证据 −
梗概 − 安全余量 = 历史预算`，再取「想留轮数 × 每轮稳态」与窗口匀出的较小值；
层 1 七成、层 2 三成。演示配置（ch08 重新校准后）= 6104 / 4272 / 1831。

**37. 三层划分** —— `app/context/layers.py`

按 `HumanMessage` 切成完整轮次，工具组整组进出；层 1 超预算时把最老完整组
移到层 2，只改 `layer1_from`；层 2 用户原话不动、客服前 40 字、工具结果一行。
`min_raw_turns` 保底，最后一组仍超预算记 `layer1_overflow`。

**38. 后台摘要** —— `app/context/summary.py`、`app/prompts/summary.py`

层 2 截短后超预算才 `trigger`；`asyncio.create_task` 立即返回，慢模型不阻塞
聊天。摘要只提炼商品/订单号/手机号/诉求/未解决问题，不许编；成功落
`conversation_summaries` + 投影 + 锚点，失败/超时/取消不写库。旧段不回炉。

**39. 上下文装配** —— `app/context/assembly.py`、`app/agent/react.py`

System 每轮静态（人设 + 红线 + `AGENT_ADDENDUM`）；层 2 截短 → 层 1 原文 →
当前 user → 一条合并 HumanMessage（梗概 + 证据 + 订单事实 + 退款规则）。
摘要绝不能单独占 System。每次调模型前打 `model_ctx`；工具结果按
`TOOL_RESULT_MAX_TOKENS` 截断；`load_history` 失败走 `history_fallback`。

**40. 路由、State 与写屏障** —— `app/routers/chat.py`、`app/write_queue.py`

`_turn_dep`：定会话（显式 `conversation_id` 或 session 映射）→ 写队列屏障 →
读 conversation/历史 → `history_ctx` 日志 → 预算 → 分层/降级/触发摘要 →
检查点/种子 → 写 user（拿 id）。State 新增 `history_ctx / 锚点 / 预算 /
current_user_msg_id`；`finalize_log` 不再瘦身。`done` 带 `conversation_id`。

**41. 多会话侧栏** —— `app/routers/conversations.py`、`static/index.html`

`GET /api/conversations`（新在前、preview、已摘要）与
`GET /api/conversations/{id}/messages`（归属 404、id 正序）；前端左侧栏切换
回载正文、新对话不丢旧会话、侧栏失败静默。引用/工具徽章/反馈不回载。

**42. 评估** —— `eval/run_ch07_eval.py`、`eval/ch07_summary_samples.jsonl`

`budget`（零上游）、`default-20`（默认窗口 24 轮无压缩）、`demo-cascade`
（演示配置 38 轮：降级 → 摘要 → 召回）、`summary-quality`（4 条标注）、
`sidebar-api`、`nonblocking`。

### ch08 · 即插即用工具系统

**43. 注册中心 / 插件自动发现 / 工具目录** —— `app/tools/spec.py` / `registry.py` / `builtins.py` / `catalog.py` / `plugins/`

- `ToolSpec` 三要素：工具名 / 用途描述 / JSON Schema 参数定义，外加 `source`（`builtin` / `mcp:<server>`）、`permission`（`read`/`write`）、`timeout_seconds`、`max_retries`。
- 新内置工具 = 在 `app/tools/plugins/` 放一个 `.py` 文件、模块里 `register_tool(...)`；`app/tools/__init__.py` import 时 `register_builtins()` + `load_plugins()`。内置只剩 4 个（`query_order / query_faq / query_product / create_ticket`）；`query_logistics` 由物流 MCP Server 同名接管。
- `ToolCatalog` 合并内置 + MCP：每轮 `/api/chat` 与 `/api/chat/resume` 依赖阶段 `refresh()`（0.5s 合流、每 Server 3s 超时、失败保 last-known-good、重名跳过）；`snapshot()` 只出纯 dict（可进检查点，**不能带 `BaseTool`**）；`AgentDeps.agent_tools_for` 按快照解析工具。
- `suggest_actions` 是元工具：不进 catalog、不落审计、不落轨迹。

**44. 统一执行引擎** —— `app/tools/engine.py` / `format.py`

- `execute()` 顺序：查找 → `jsonschema` 前置校验 → 写权限门（`allow_write`）→ `wait_for` 超时 → 暂时性故障重试（读工具 `tool_max_retries`；`query_faq` 注册为 RAG 15s + 0 重试；**写工具 0 自动重试**）→ 格式化。`ToolOutcome` 带 `retries / timed_out / denied`。
- 分诊：校验失败 / 权限拒绝不重试；`ToolNotFound` / `ToolRefusal` 是确定结果；超时/连接类暂时性故障读工具重试；其它异常不重试。
- 格式化：内置原样；MCP 优先 `artifact.structured_content`，FastMCP 的文本块 JSON 也能解析；`query_logistics` / `query_warranty` / `query_return_progress` 把内部码翻中文；默认 `json.dumps(..., ensure_ascii=False)`。

**45. 审计** —— `sql/05_schema.sql` + `app/tools/audit.py` + `app/repositories/audit.py`

- `tool_audit_logs` 每次工具调用一行：`conversation_id / tool_call_id / tool_name / source / arguments / result_summary / status（成功/失败/超时/校验拦下/权限拒绝）/ error / retries / elapsed_ms / created_at`；**不挂外键**。
- best-effort：独立会话 + 2s 超时，失败只 warning，绝不反向拦工具；单测由 conftest 默认 no-op（`@pytest.mark.real_tool_audit` 例外）；`catalog.refresh` 同理（`real_catalog_refresh`）。

**46. 两个业务 MCP Server** —— `mcp_servers/logistics.py` / `after_sales.py` + `mock_data/`

- 独立进程、Streamable HTTP（官方 SDK 1.30 FastMCP，默认 127.0.0.1:9101/9102）；只依赖 `mock_data` 纯 stdlib，不 import `app`。
- 物流 `query_logistics`；售后 `query_warranty` / `query_return_progress`；返回内部码，由引擎 formatter 翻人话；订单与物流共用 `mock_data.order.mock_order_timeline`。

**47. 写操作确认流** —— `Nodes.confirm_ticket` + `interrupt()` + `POST /api/chat/resume` + 前端预览卡

- ReAct 循环遇到写工具调用**整步挂起**（不执行、返回 `pending_write`）；`after_agent_key` 路由到 `confirm_ticket`；节点 `interrupt({type:"ticket_preview", ticket_type, description})`。
- 前端 `ticket_preview` 渲染预览卡（确认提交 / 取消）；确认/取消 `POST /api/chat/resume` → `Command(resume={"decision": ...})`。
- 确认：`allow_write=True` 执行整步落 tickets；取消：读工具照跑、写工具 `denied` + 审计「权限拒绝」；续跑模型视图 = 上下文 + state 最后一条 HumanMessage 之后的工具对。
- 中断流 `finally` 不落库前言（`contextlib.aclosing` 保证断连也能转发关闭），`done` 带 `interrupted`；待确认时发新消息 = 放弃确认，依赖阶段补「权限拒绝」审计，`sanitize_messages` 清悬空尾。
- Agent 循环永远拿不到 `allow_write=True`；`/api/actions/ticket|refund` 按钮路径保持直执行（= 用户确认），内部走同一 engine 并留审计。

**48. 评估** —— `eval/run_ch08_eval.py`

`register` / `mcp-logistics` / `mcp-after-sales` / `mcp-refresh` / `ticket-confirm` / `ticket-cancel` / `timeout-read` / `timeout-write`；前置：两个 MCP Server + MySQL（`sql/05_schema.sql`）+ 真上游；售后/退款类完整对话还需要 RAG。

### ch09 · 可观测性与数据飞轮

**49. Langfuse 可观测性** —— `app/tracing.py`、`app/agent/graph.py`、`app/agent/streaming.py`

- 三项 `LANGFUSE_BASE_URL/PUBLIC_KEY/SECRET_KEY` 都非空才启用，否则全 no-op；client 显式传参
  （pydantic-settings 不写 `os.environ`）。`build_graph` 编译后 `with_config({"callbacks": [handler]})`
  挂一次 `CallbackHandler`。
- `turn_trace` 在 `stream_turn`/`stream_resume` 外层 `propagate_attributes(user_id, session_id=str(conversation_id),
  trace_name="chat_turn")` + 根 span `chat_turn`（input=用户消息，metadata 初始含 conversation_id/turn_id），
  根 span 句柄 + metadata 存 ContextVar；`classify_intent` 写 `intent/intent_confidence`（成功与 fail-open 都写），
  `confidence_gate` 写 `gate_status/evidence_confidence`，`confirm_ticket` 在 interrupt **之后**补写 state 的 intent；
  `update_trace_metadata` 每次传完整 metadata 字典（SDK update 覆盖 key）。
- `trace_span` 只在活跃 turn trace 内生效：`retrieval.retrieve` 包 `retrieve` span（input 查询/策略/top_k/category，
  output Top 命中+answer 截 300 字）；`confidence_gate` 包 `evidence_confidence` 子 span（三信号+总分）；工具调用经
  `tool.ainvoke` 自动成 TOOL span。所有 tracing 异常吞掉只 warning；`stream_usage=True` 让流式 generation 带 token usage；
  探测到 `flush_tracing()` 在 lifespan 关停 engine.dispose 之前。

**50. 按意图成本统计** —— `scripts/cost_by_intent.py`

- Langfuse v4 events_only：读路径走 **Observations API v2**（`/api/public/v2/observations`，
  `fields=core,basic,usage,metadata,trace_context`，cursor 翻页）；按 trace 归并根 span metadata.intent 与
  GENERATION usageDetails/totalCost，按意图降序打印 traces/tokens/占比/cost/平均 tokens。
- Metrics API v2 不支持按 metadata 分组且子 observation 不继承根 metadata，所以不走它。

**51. 证据置信度闸** —— `app/rag/confidence.py`、`app/agent/nodes.py::confidence_gate`

- `evidence_confidence = 0.5·top1 + 0.25·(min(有效证据数,3)/3) + 0.25·相对分差`（有效证据 = rerank≥top1×0.5；
  分差=(top1−top2)/top1；无候选/top1≤0 全 0）。阈值 0.41 由 `scripts/calibrate_evidence_confidence` 在 ch04 评估集
  40 题上校准（32/34 正例通过、6/6 负例拦截、Youden J=0.941）。
- 知识类 `confidence_gate`：无 hits→`not_found`（池 `retrieved_chunks=[]`）；分数<阈值→`refused`（池带快照，
  reason 含分数/阈值/三信号）；≥阈值→`ok`；退款 `refund_order+hits` 仍直接 ok；`retrieval_error`→error 不写池；
  stage 带 `evidence_confidence`。不再调 LLM 自评（`AgentDeps.assess` 已删）；`app/rag/gate.py::assess_evidence`
  保留给 `query_faq` 工具路径（`self_check` 入口）与评估脚本。

**52. 三入口入池、召回快照与 👎** —— `app/rag/evidence.py::snapshot_hits`、`app/routers/feedback.py`

- `retrieved_chunks` 三态：NULL=没走检索；`[]`=检索过但零命中；list=Top5 快照（`chunk_id/section_path/question/answer/score/rerank_score`，原文不截断）。
- 三入口：`retrieval_low_conf`（知识类闸门 + query_faq 无命中）、`self_check`（query_faq 自评拒绝）、
  `user_feedback`（`POST /api/feedback` rating=down）。
- `ChatState.retrieval_snapshot`：`retrieve_knowledge`/`retrieve_policy` 写入；`query_faq` 经 `TurnArtifacts` 回带，
  `run_react_loop` 所有 return 经 `_with_snapshot` 带进 state；`resolve_coreference` 每轮入口清空
  `candidates/citations/retrieval_snapshot/retrieval_error` 防串轮。SSE `done` 带服务端 `turn_id`（resume 从检查点取原轮编号）。
- 👎 接口：校验会话归属（404）；👍 不落池不读检查点；👎 读检查点，`state.turn_id == turn_id` 才用
  `user_message` + `retrieval_snapshot`（对不上用请求 question 且快照 NULL；检查点异常降级仍落池）；
  前端 👎 保存 `serverTurnId` 并 POST `/api/feedback`（失败静默、仍写 localStorage 台账与锁定）。

**53. 飞轮流水线与审核写回** —— `app/flywheel.py`、`app/routers/review.py`、`app/rag/build.py::add_reviewed_chunk`

- `FlywheelWorker` 每 `FLYWHEEL_POLL_INTERVAL_SECONDS` 扫 `matched_review_id IS NULL` 原话：标准化
  （`GapNormalization`：标准问题 + 示例答案）→ 对待审 `review_queue` 查重（`GapDedupe`，非法 id 当新问题）→
  `merge_and_link`（occurrence_count+1）/ `create_and_link`（新建缺口）同事务回写 `matched_review_id`；失败退避
  `min(10·2^(n-1),300)` 秒。lifespan 启动并在关停最先停。
- 审核 API：`GET /api/review/queue?status=`、`GET .../{id}`（带归并原话与快照）、`POST .../{id}/approve`
  （`approved_answer` 必填、可改 `normalized_question`；仅待审可操作；`add_reviewed_chunk` 走 ch03 落库：
  MySQL pending → 嵌入 → Milvus upsert → done，同 key 幂等、失败清新建 pending/保留复用 pending，失败返 502
  审核状态仍待审）、`POST .../{id}/reject`。
- `/admin` 管理页（`static/admin.html` 零依赖）：待审列表/详情/原话+快照/编辑通过驳回 + 评估趋势表（最新轮
  对比上一轮 ▼/▲ 下滑标红 + 内联 SVG 迷你折线）。

**54. 自动化评估流水线** —— `eval/run_eval_pipeline.py`、`app/eval_scheduler.py`、`app/routers/eval_runs.py`

- `run_round("定时"|"手动")`：复用 ch04 评估集 40 题/plan 缓存/指标函数，只跑生产策略 `hybrid_rerank` 检索 +
  生成段 Faithfulness（同 ch04 口径，拒答不计入均值；不写 faith_cases）；任一卷题失败整轮不写 `eval_runs`；
  写六指标 `recall_at_1/3/5/10, mrr_at_10, faithfulness`。
- `--manual` CLI；lifespan 里 `EvalScheduler` 先睡 `EVAL_SCHEDULE_INTERVAL_HOURS`（默认 24h）再跑 `定时`，
  异常 warning 继续；`GET /api/eval/runs?limit=30`（1..100，升序旧→新）。

### ch10 · 模型微调：多标签主题分类器

**55. 17 类权威类目表与清洗规则** —— `app/topics/taxonomy.py`、`app/topics/text_clean.py`

- `TAXONOMY` 17 类按序（退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、
  订单修改、库存补货、商品信息、保修维修、账号、会员积分、评价、其他），每类一条 `boundary`
  边界说明；**全系统唯一来源**（造题/预标 Prompt、训练标签序、服务后处理、API/前端顺序全取它）。
- `validate_labels`：非空、17 类之一、去重按序、**「其他」只单独出现**（与具体类目共存抛
  ValueError）。`predict_labels`：概率 ≥ 阈值 → 标签；一个都没有取 top-1（保证至少 1 个主题）；
  有具体类目时去掉「其他」。`to_multihot` 17 维 float。
- `text_clean.clean_rules`（离线与推理服务共用）：先格式（去零宽、全角字母数字转半角、空白
  合并）再脱敏（邮箱/身份证/手机号/银行卡/订单号 → `[订单号]` 等占位符），幂等。

**56. 离线数据四步 + 标注 + 人工抽审** —— `topic_ml/`、`scripts/topic_data.py`、`scripts/apply_topic_review.py`

- `collect`：捞 `low_confidence_questions` 全表（85 行）→ 去重后 21 条真实种子；
  `generate`：LLM 照 17 类边界表造 **1100 条**（单标签 17×50、多标签 40 组合×5、
  边界硬例 10 桶×5，`generate_all` 最多 3 轮补造 + 归一化去重）；`clean`：规则清洗 +
  LLM 纠错（失败回退规则文本）+ 精确去重（real > acceptance > synthetic）；
  `label`：LLM 预标 `PrelabelBatch` 每批 15、并发 4（批失败/非法标签→整批重试→拆单条→
  仍失败入 `label_errors.jsonl` 退出 1；已有 id 断点续跑；追加 6 条手写验收种子
  `acc-01..06`，其中 `acc-01 买大了想退` = 退换货 + 尺码）；`spotcheck`：确定性抽 40 条
  （17 类每条 ≥1、多标签 ≥10、真实 ≥4、边界 ≥8）→ `data/topic/spotcheck.md`；
  `apply_topic_review`（默认）：合并 `spotcheck_corrections.json` 写回 `labeled.jsonl` +
  `spotcheck_report.json`（本机抽审一致率 100%）。
- `split`：自实现多标签迭代分层（seed 42，80/10/10，验收种子强制 test）→ 901/113/113；
  `validate_split` 校验无 id/文本泄漏、17 类三份齐全、类目占比 5–15%、整体 78–82/8–12/8–12%。
- `augment`：70 组领域同义词 + 礼貌前缀/问句尾巴/句式微调，只读 train、每条产 1 条
  `aug-*` 变体（901 条）、与三份文本碰撞则丢弃。

**57. 训练、验证集校准与 ONNX 导出** —— `topic_ml/train.py`、`topic_ml/export_onnx.py`、
`scripts/train_topic_classifier.py`、`scripts/export_topic_classifier.py`

- `hfl/chinese-roberta-wwm-ext`（hf-mirror 拉到 `data/topic/base_model/`）全参微调
  （可训练 = 总参数 102,280,721），`problem_type="multi_label_classification"`（BCE）+
  Trainer：lr 2e-5、weight_decay 0.01、warmup_ratio 0.1（transformers 5.22 无 `warmup_ratio`
  字段 → 换算 `warmup_steps=56`）、fp16、8 epoch、每 epoch 验 macro-F1、早停 patience 2、
  `load_best_model_at_end` → `data/topic/model/best`。
- **多标签过采样**：`replicate_multilabel(records, 2)`（`--multi-replicate` 默认 2）把多标签
  训练样本额外复制 1 份（加 `dup1-` id，不改数据文件）→ 训练集 901+901+422 = **2224**；
  验证集 macro-F1 0.9223 @0.5、阈值网格最优 **0.2 → 0.9425**（多标签子集全对 0.714→0.786）。
- `export_topic_classifier`：TorchScript 导出器 `dynamo=False`、opset 17、动态 batch/seq 轴 →
  `model.onnx`（390MB）；tokenizer/；`labels.json`（17 类 + `threshold`（**验证集网格 0.15–0.60
  按 macro-F1 选出 0.2**）+ max_length 128 + val_metrics）；`verify_parity` 对比 PyTorch/ORT
  CPU logits（实测 max_abs_diff 2.15e-06，CPU ~7.5ms/条）。

**58. 评测、报告与错例复核** —— `topic_ml/metrics.py`、`topic_ml/evaluate.py`、`topic_ml/review.py`、
`scripts/evaluate_topic_classifier.py`

- `metrics`：`summary_scores`（macro/micro/weighted F1、subset_accuracy、hamming_loss、
  multilabel_subset_accuracy）、`per_class_report`（17 类 support/TP/FP/FN/TN/P/R/F1）、
  `confusion_matrices`（每类 2×2）、`cross_confusions`（金标→误判类）。
- 评测走**导出后的 ONNX 产物 + 与线上服务同一预测代码**：测试集 113 条，阈值 0.2 →
  macro-F1 **0.9421**、micro 0.9428、整句全对 0.8761、hamming 0.0088、错 14 条；
  报告 `eval/reports/2026-12-21-ch10-topic-classifier.md`（17 类指标 + 17 个混淆矩阵 +
  跨类混淆 + 抽审一致率 + 错例复核结论），原始 JSON 在 `eval/results/`（gitignore）。
- 错例复核：前 20 条整句错例 → `data/topic/eval/error_review.md/json`；
  `apply_topic_review --errors` 合并人工判定（本机 14/14 `model_wrong`、0 `label_wrong`）→
  `error_review_report.json`；重跑评测刷新报告结论。发现金标错也不改测试集重算分数。

**59. ONNX 推理服务与旁路批处理** —— `app/topics/service.py`、`classifier.py`、`client.py`、
`batch.py`、`worker.py`、`scripts/classify_topics.py`

- 推理服务独立进程（`uvicorn app.topics.service:app --host 127.0.0.1 --port 9103`）：
  ONNX Runtime CPU + tokenizer；`GET /health`；`POST /classify`（1–64 条、≤512 字、先过
  `clean_rules`、`asyncio.to_thread` 加锁推理、概率 4 位小数，标签按 17 类顺序）；
  模型目录/标签缺失启动即抛 `TopicModelError`。
- `TopicClient`（httpx）/ `classify_pending`（捞未归类 → 调服务 → 校验标签 → upsert；
  坏数据/服务异常不写半截）/ `classify_all_pending`（循环跑完所有未归类，CLI `--all` 用）。
- `TopicWorker`（lifespan 启停，`TOPICS_ENABLED`）：30s 轮询，未归类 ≥ 10 才跑一批（≤64），
  服务不可达只 warning 下轮重试；`scripts/classify_topics --all|--limit N` 手动补跑；
  实时聊天主链路不 import/call 分类器。
- `topic_classifications`：`question_id` 唯一（按 question_id 幂等 upsert），`labels` JSON，
  `classified_at`；`distribution` 按 17 类顺序计数（多标签一条计多次）。

**60. 主题分布 API 与 `/admin/topics` 页** —— `app/routers/topics.py`、`static/topics.html`

- `GET /api/topics/distribution` → `{total_classified, unclassified, items:[{label,count,ratio}×17]}`
  （ratio = count/total_classified，空库 0.0；DB 异常 503）。
- `static/topics.html`（Vibe Coding 零依赖）：暖纸色同 admin；已归类/待归类/口径说明；
  17 类按 count 降序横向柱状图（纯 CSS，条数 + 占比，0 条弱化）；空态提示
  `uv run python -m scripts.classify_topics --all`；刷新按钮；`/admin` 页头链接。
  实测存量 85 条归类分布：运费 21、支付 20、其他 16、商品信息 9、退换货 8、优惠活动 7 等。

### 验收脚本各自验什么

| 脚本 | 验什么 |
|---|---|
| `scripts.smoke_llm` / `scripts.smoke_db` | 上游、MySQL 连通性 |
| `scripts.smoke_embedding` / `scripts.smoke_milvus` | Ollama BGE-M3（维度 1024）、Milvus 建集合/写入/检索/删除 |
| `scripts.smoke_hybrid` | Milvus 原生 BM25 + 中文 analyzer + `hybrid_search` + RRF |
| `scripts.smoke_reranker` | bge-reranker-v2-m3 加载、打分、CUDA 延迟 |
| `eval.run_extraction_eval` | 提取准确率 ≥90%（字段级） |
| `eval.run_prompt_probe` | Prompt 边界两头：没工具不许编、有工具必须真查（关键词断言，需人复核） |
| `eval.run_chat_eval` | 流式多 chunk + 多轮续接 |
| `eval.run_tool_eval` | 真上游 + 真库 + 真 HTTP：工具事件序列、命中落 4 条、没找到落 2 条 |
| `eval.run_rag_eval --case e2e` | 真 HTTP：「邮费是多少」→ `query_faq` → 回答含 99/10 |
| `eval.run_rag_eval --case resume` | 临时集合：1 done + 2 pending → 重跑全 done |
| `eval.run_rag_bench --case calibrate-rerank` | 打印正/负例 top-1 重排分与建议阈值 |
| `eval.run_rag_bench --case retrieval` | 四策略 × 40 题的 Recall/MRR 与分桶报告 |
| `eval.run_rag_bench --case full` | 标定 + 检索 + 生成 + 负例 + 四条验收，退出码即结论 |
| `eval.run_ch05_eval` | ch05 五条：强制检索 / 物流 / 投诉双按钮+建单 / 闲聊 / 两步 ReAct；ch08 后复跑通过 |
| `eval.run_ch06_eval --case intent` | 42 条意图标注：解析率 100%、准确率 ≥90%、其他全对 |
| `eval.run_ch06_eval --case multi-turn` | 物流 → 退款 → 物流：逐轮 stage.intent / resolved |
| `eval.run_ch06_eval --case refund-coref` | 「这个能退吗」：指代补全 + 退款子流程 |
| `eval.run_ch06_eval --case picker` | 无订单退款：`order_select` + 续跑跳过分类 |
| `eval.run_ch06_eval --case refund-form` | 退款表单 + 提交端点 `tickets +1` |
| `eval.run_ch07_eval --case budget` | 演示配置预算 6104 / 4272 / 1831（ch08 重新校准，零上游） |
| `eval.run_ch07_eval --case default-20` | 默认窗口 24 轮全 200；无降级/摘要/硬溢出 |
| `eval.run_ch07_eval --case demo-cascade` | 演示配置 38 轮：`layer1_demote` → `summary trigger` → `summary done`；召回含订单 1001 |
| `eval.run_ch07_eval --case summary-quality` | 4 条标注摘要：事实命中、无编造、寒暄不残留 |
| `eval.run_ch07_eval --case sidebar-api` | 侧栏列表新在前、历史正序、越权 404 |
| `eval.run_ch07_eval --case nonblocking` | 慢模型下 trigger 立即返回；超时不落库 |
| `eval.run_ch08_eval --case register` | 新工具只注册即被 Agent 调用（脚本模型，零上游） |
| `eval.run_ch08_eval --case mcp-logistics` | 真 HTTP + 真上游：物流轨迹走 MCP `query_logistics`，回答含轨迹 |
| `eval.run_ch08_eval --case mcp-after-sales` | 真实售后 MCP Server 发现 + Agent 循环调 `query_warranty` / `query_return_progress`；真 HTTP + 真模型查在保 / 退货进度 |
| `eval.run_ch08_eval --case mcp-refresh` | 只重启 MCP Server 加工具，客服不重启刷新发现新工具 |
| `eval.run_ch08_eval --case ticket-confirm` | 追问 → 预览卡 → 确认 → `tickets +1`、回复带工单号、审计成功 |
| `eval.run_ch08_eval --case ticket-cancel` | 预览 → 取消 → `tickets` 不变、审计「权限拒绝」 |
| `eval.run_ch08_eval --case timeout-read` | 只读工具超时重试 1 次；审计状态超时 / retries=1 / 耗时 > 0 |
| `eval.run_ch08_eval --case timeout-write` | 写工具超时不重试；审计 retries=0 |
| `scripts.calibrate_evidence_confidence` | 40 题真检索校准 `evidence_confidence` 阈值（0.41）与混淆矩阵 |
| `scripts.cost_by_intent --days N` | Observations API v2 按根 span intent 汇总 token 花销 |
| `eval.run_eval_pipeline --manual` | 一轮评估（hybrid_rerank 检索 + Faithfulness）写 `eval_runs` |
| `eval.run_ch09_eval --case flywheel` | 8 条标准化 + 6 条判重标注样例真上游验证（14/14） |
| `eval.run_ch09_eval --case trace` | 真 HTTP + Langfuse：根 metadata.intent/turn_id、图节点/retrieve span、generation token |
| `eval.run_ch09_eval --case cost-by-intent` | 三种意图各一轮 → 脚本输出按意图 token 表 |
| `eval.run_ch09_eval --case loop` | 验收 2+3：兜底 → 待审队列详情（原话+快照）→ 通过写库 → 再问答对 |
| `eval.run_ch09_eval --case feedback` | 验收 4：👎 落池带快照 / 无检索轮 NULL → 流水线归并进待审队列 |
| `eval.run_ch09_eval --case eval-trend` | 验收 6：两轮真评估落表 → 趋势 API 对比 |
| `scripts.topic_data` + `scripts.apply_topic_review` | ch10 数据四步（85 真问题去重 21 + 1100 模拟 + 6 验收种子）、40 条抽审一致率、901/113/113 分层、901 条增强 |
| `scripts.train_topic_classifier` / `export_topic_classifier` / `evaluate_topic_classifier` | 全参微调（102,280,721 参数）→ ONNX（max_abs_diff 2.15e-06）→ 测试集报告 |
| `scripts.evaluate_topic_classifier` 报告 | macro-F1 0.9421 / micro 0.9428 / 整句全对 0.8761 / hamming 0.0088；14 条错例复核 14/14 model_wrong |
| `scripts.apply_topic_review --errors` | 合并错例人工复核 → `error_review_report.json`，重跑评测刷新报告结论 |
| `scripts.classify_topics --all` | 85 条低置信度问题全量归类写 `topic_classifications`（多标签计数和 ≥ 条数，无孤儿行） |
| `eval.run_ch10_eval --case data` | 零上游：1127 条语料、配额 850/200/50、17 类全覆盖、无泄漏、抽审 40 条 |
| `eval.run_ch10_eval --case metrics` | 零上游：指标/混淆矩阵/报告/错例复核结构完整，打印最弱 3 类 |
| `eval.run_ch10_eval --case multi-label` | 6 条验收种子真服务：「买大了想退」命中 退换货+尺码；金标全中 5/6（acc-06 商品信息漏，已复核 model_wrong） |
| `eval.run_ch10_eval --case batch` | 真 CLI + HTTP：85 条全归类、分布 API 200（17 项）、`/admin/topics` 200、DB 与孤儿行检查 |
| `uv run pytest -q` | 840 个单测，不打上游、不打真库 |

## 四十八个坑（都已踩过一次，别再踩）

1. **`fastapi.sse` 的两种用法只有一种对。**
   必须用装饰器形式 `@router.post(..., response_class=EventSourceResponse)` + async generator
   handler；`return EventSourceResponse(gen())` 会在运行时炸 `AttributeError`。
   另：`ServerSentEvent(data=dict)` **会自动 JSON 编码**，再 `json.dumps` 一次会静默双重编码。

2. **脚本一律 `uv run python -m <module>`，不要 `uv run python path/to/script.py`。**
   本项目是 uv 非打包布局（`pyproject.toml` 里**没有** `[build-system]`），按路径运行会把
   `sys.path[0]` 设成脚本所在目录，`import app` 直接 `ModuleNotFoundError`。

3. **Windows 控制台默认 GBK**，脚本里打印 `✓` / `✗` 这类符号会 `UnicodeEncodeError`。
   所有带输出的脚本结尾都有 `sys.stdout.reconfigure(encoding="utf-8")`，照抄即可。

4. **SQLAlchemy 异步的两处依赖别漏**（ch02 实测返工两次）：
   - 必须装 **`sqlalchemy[asyncio]`**，裸 `sqlalchemy` 不带 `greenlet`，一 await 就炸；
   - MySQL 8 的 **`caching_sha2_password`** 认证需要 **`cryptography`**（列为主依赖，不是可选）。

5. **跨方言的类型差异集中在 `app/models.py`**：
   - 主键必须 `BIGINT_ID = BigInteger().with_variant(Integer, "sqlite")`——
     SQLite 只有 `INTEGER PRIMARY KEY` 才自增、才回填 id，声明 BIGINT 直接炸；
   - 中文 ENUM 两边都落得住，但**默认值给在 Python 侧**（`default=`），不依赖 DDL 的
     `server_default`；
   - 连接串上的 `?charset=utf8mb4` 必须带（MySQL 客户端默认 latin1，中文 ENUM 写进去就是乱码）。

6. **`str(URL)` 会把口令渲染成 `***`。**
   `app/db.py` 用 `URL.create(...)` 拼连接串，但 SQLAlchemy 的 `URL.__str__`
   默认 `hide_password=True`（防日志泄露）。直接 `str(url)` 去连库就是拿星号当口令，
   症状是"口令明明对却认证失败"。必须 `render_as_string(hide_password=False)`。

7. **Milvus 的一致性级别必须显式传。** pymilvus 3.x 的 fast client 不会从
   client / collection 级继承：`create_collection` 与**每一次** `search` 都要
   `consistency_level="Strong"`。漏了 `search` 那条的症状是"刚构建完检索为空"。

8. **BGE-M3 是 1024 维，维度写进 Milvus schema。** 换嵌入模型或改 `EMBED_DIM`
   必须先 `--reset` 重建集合，否则 upsert 报维度不匹配。Ollama 空闲会卸模型，
   首条实测 4.1s，所以 `EMBED_TIMEOUT_SECONDS=30` + 启动预热，别把冷启动当故障。

9. **pymilvus 3.x 的 BM25 / hybrid API 有三个反直觉点**（ch04 实测）：
   - `IndexParams` 在 `pymilvus` 顶层导出，别去 `pymilvus.orm` 里找；
   - `schema.functions` 是 **dict**（key 是函数名），不是 list；
   - `RRFRanker` 没有公开的 `.k` 属性，想断言常数只能看构造参数或行为。

10. **重排模型是本进程内的 CrossEncoder，不是 Ollama。** 模型目录由
    `RERANK_MODEL_PATH` 指定（本项目在 `D:\MewHelp-Reranker\models\...`），
    目录为空/不存在就抛 `RagConfigError`，**不会退化**。GPU 推理必须
    `asyncio.to_thread` + 锁，否则一次重排卡死整个事件循环。

11. **`query_faq` 的工具超时是 15s，且 `max_retries=0`（ch08 起登记在
    catalog spec 的 `timeout_seconds` / `max_retries`）。** 一次调用里含改写 +
    嵌入冷启动 + 混合检索 + 重排 + 自评；重试会把 15s 翻倍，还可能重复写
    低置信度池。超时按故障回灌，不重试。

12. **`get_collection_stats` 的 `row_count` 会滞后。** `upsert` 后不 flush 时
    仍报旧值（实测 MySQL 73 条、stats 报 30）；核对条数用
    `query(filter="id >= 0", output_fields=["id"])` 或直接查 MySQL。

13. **`knowledge_chunks` 的状态列叫 `vectorize_status`，不叫 `status`。**
    写 SQL 核对构建结果时别想当然。

14. **`AsyncSqliteSaver.from_conn_string(...)` 是 async context manager，
    且会自动建表。** 不用显式 `setup()`；连接必须由 lifespan 的
    `AsyncExitStack` 持有，关闭顺序在写队列 drain 与 RAG 关闭之后。
    单测用 `InMemorySaver`，不落 `data/`。
15. **`graph.astream(..., stream_mode=["custom","updates"], version="v2")`
    的 chunk 是 `{"type": "...", "data": ...}`。** `custom` 的 `data` 是节点
    `get_stream_writer()` 推的事件；`updates` 的 `data` 是 `{node: update}`。
    非图环境里 `get_stream_writer()` 不能假设可用，必须 no-op 兜底。
16. **检查点三条铁律：空才灌历史、尾部残轮先修、ch07 起不再按条数瘦身。**
    State 保留完整历史；旧的 `HISTORY_READ_LIMIT=40` 瘦身已退役。代价是
    SQLite 随会话增长，本章接受。
    每轮都灌 MySQL 历史会让消息翻倍；进程死在工具执行后会留下悬空
    `tool_call`，下一轮喂上游是协议违规；不瘦身则 SQLite 文件随会话无限长。
    `thread_id` 用 `conversation_id`，不要用 `session_id`（重启即换）。
17. **`suggest_actions` 不是业务工具，`create_ticket` 端点不能重试。**
    元工具不进 catalog / `ALL_TOOLS`、不落 `tool_trace`、不推工具徽章、
    不落审计（ch08 起）；建单端点 `max_retries=0`，因为 `create_ticket`
    非幂等，超时重试会重复建单。

18. **意图 `stage` 必须在分类之后发，且带 `intent/confidence`。**
    ch06 评估按 `stage.intent` 断言多轮意图；把 `_stage` 放在分类前只剩
    node 名，路由对、评估全红。失败分支也要发 `intent=其他/confidence=0`。

19. **退款子流程的闸门不能复用「能否直接回答」的 LLM 自评。**
    自评会要求政策证据重复订单号/签收时间，实测把「订单 1001 能退吗」误拒；
    有政策候选直接 `gate ok`，无候选 `not_found`、检索故障 `error`，由 Agent
    结合订单事实判断。自评仍用于知识类（无订单）路径。

20. **订单号 grounding 只丢订单号，不丢 `needs_order`。**
    模型幻觉的订单号必须丢弃；但「这个能退吗」本身仍需要一张具体订单，
    `needs_order=true` 才会弹选择器。

21. **多查询检索只回填/重排一次。** 每条查询 hybrid 后跨查询 RRF；canonical
    的 BM25 带 keywords，扩写查询不带；部分查询失败用成功的，全失败才报错；
    空结果直接返回，不打开数据库。

22. **槽位续跑每轮都要显式传 `selected_order_id`（None 也传）。**
    不传会让上一轮的隐藏值残留；正常轮清 pending，续跑轮跳过意图分类但仍做
    一次带已选订单的指代补全。退款表单只在「退款退货 + 具体订单 + gate ok」
    时推，售后不自动弹。

23. **订单与物流共用 mock 时间线。** 各自播种会造出「11-26 下单、11-23
    已签收」的矛盾，模型会当场指出来；`mock_data.order.mock_order_timeline`
    保证 created_at 早于第一条轨迹，已签收时 signed_at = 最后一条轨迹日期
    （ch08 起 `app/tools/_mock.py` 只是兼容 re-export）。

24. **退款端点校验订单归属并做幂等。** 订单必须属于用户订单列表，或正是
    当前会话检查点的 `refund_order`；同会话 + 同订单 + 同原因返回已有工单号。
    并发双提交仍需唯一键，本章只保证顺序重复不重复建单。

25. **写队列屏障只保证「已入队」的写入。** 每轮读 `messages` 前
    `wait_writes` 等上一轮落库；**超时/队列满返 503**，不再 warning 继续
    （继续会让上一轮迟到的行拿到更大 id，历史按 id 分组把旧答案错配到新
    问题）。屏障成功后要 `session.commit()` + `populate_existing` 重读
    conversation，否则看不到屏障期间摘要任务提交的投影/锚点。它看不见还
    没入队的并发轮次，所以同会话并发两轮不在本章保证范围。摘要任务要写库，
    lifespan 必须「队列 drain → 摘要 drain → 关 RAG/检查点 → dispose」，不能反。

26. **`layer1_from_msg_id` 是排他边界。** `id > layer1_from` 才是层 1；
    `summary_upto < id <= layer1_from` 是层 2。锚点是 MySQL `messages.id`
    （BIGINT），不是 LangChain UUID；新跑 `sql/ch07-*.sql` 之前，
    `conversations` 缺列会让聊天直接 503——先 `SHOW COLUMNS` 核对。

27. **预算常量与中文 token 口径是一组校准。** ch08 按新工具体重新实测
    M=2627，`CONTEXT_SYSTEM_RESERVE_TOKENS=2640`；估算口径 CJK 1 token/字。
    只改一边、不改另一边，净效果会反向。改 Prompt/工具集/`max_steps` 都要
    重跑 `tests/test_context_budget.py`、`demo-cascade` 与
    `run_ch07_eval --case budget`；演示数字 6104/4272/1831 是当前校准产物
    （ch07 的 3094 / 5650 / 3954 / 1695 已退役）。

28. **`MAX_OUTPUT_TOKENS` 是预算预留，`AGENT_MAX_OUTPUT_TOKENS` 才是单次
    生成硬上限。** 两者不要合并；演示配置只影响预算，不改生成上限。同理
    `RERANK_TOP_K` 覆盖 `RAG_RERANK_TOP_N`，检索与证据预留必须用同一个
    `effective_rerank_top_k()`。

29. **demo-cascade 需要「足够长」的对话才触发级联。** 32 轮短消息层 1 都没
    到 4272；本章用 38 轮带口语补充的剧本才触发层 1 降级、层 2 摘要。若
    RAG/Ollama 当前不可用，知识类问题会走「知识库暂时不可用」兜底；召回
    问题要带订单号走业务出口，否则验的是 RAG 故障而不是摘要。

30. **`AGENT_TOKEN_BUDGET` 只算 ReAct 循环增量，不算初始上下文。**
    ch07 默认历史预算 60k；拿整个 `work` 的绝对 token 和 12k 比，会让所有
    用工具的订单/物流/退款轮直接走 `AGENT_BUDGET_REPLY`（转人工兜底）。
    比较 `used - initial_used`；评估要断言回复不是该兜底话术。

31. **MCP Python SDK 装到的是 PyPI 最新稳定 1.30.0（FastMCP），不是
    Context7 上的 2.x `MCPServer`。** 实际写法：`from mcp.server.fastmcp import
    FastMCP`，`host` / `port` / `streamable_http_path` 传构造函数，
    `mcp.run(transport="streamable-http")`。别照 2.x 文档找 `mcp.server.mcpserver`。

32. **FastMCP 对返回 `dict` 的工具把结果放在文本块里，适配器的
    `message.artifact` 是 `None`。** 引擎的 `format.py` 必须能从 content
    文本块/JSON 字符串解析回对象；默认 formatter 用
    `json.dumps(..., ensure_ascii=False)`。客户端必须设
    `handle_tool_errors=False`，否则 MCP 执行错误会被包成「成功」的
    ToolMessage，绕过重试/审计分诊。

33. **检查点只存纯 dict 工具快照。** `ToolSpec` 里的 `BaseTool` 不能被
    `AsyncSqliteSaver` 序列化：`tool_snapshot` / `pending_write` 只放
    名字/参数/tool_call_id；执行时回 catalog 取真对象。测试里
    `load_plugins` 后要 `catalog.reset_for_tests()` 重建快照。

34. **写工具整步挂起 + `interrupt()` 副作用必须在 interrupt 之后。**
    resume 时节点从头重执行，interrupt 之前只能做纯计算；确认/取消都在
    `confirm_ticket` 节点里。取消时读工具照跑、写工具 `denied` 并落
    「权限拒绝」审计；写工具 0 自动重试；`suggest_actions` 元工具不在
    catalog、不落审计（引擎 `_done` 按名字跳过）。

35. **中断流不落库前言，断连要把 `close` 转发进 `_stream_graph`。**
    把 `finally` 挪进内层生成器后，`stream_turn` 被 `aclose()` 时异步 for
    不会自动关闭内层；用 `contextlib.aclosing` 包住。中断的流 `finally`
    不投写队列，前言随 AI 消息进检查点，resume 时由 confirm 节点连同工具
    轨迹一起落库。

36. **建工单的意图路由与 Prompt 缺一不可。** 意图分类器要补边界：明确
    要求建工单 / 上一轮建单、这一轮补描述 → 「其他」交 Agent（否则第二轮
    「屏幕坏了」会被判成售后进而走退款子流程）。Agent Prompt 要写清
    「订单号可选、描述清楚就直接调 `create_ticket`、确认由预览卡完成、
    不要先查订单」并给出示例——否则模型会反问订单号或重复澄清。

37. **ch08 重新校准后的预算数字是 2640 / 6104 / 4272 / 1831。** 任何
    Prompt / 工具 schema 改动都要重跑 `estimate_static_prompt_tokens`
    测量与三个预算测试 + `run_ch07_eval --case budget`；更新断言时
    别漏 `test_config.py`、`test_context_observability.py`。

38. **Langfuse v4 是 events_only 模式，旧 REST 读接口不可用。** `GET /api/public/traces`
    会返回 "events_only mode" 提示；读 observation 走 `/api/public/v2/observations`
    （`fields=core,basic,usage,metadata,trace_context`，cursor 翻页），自部署实例的 OpenAPI 在
    `/api/openapi.yaml`。Metrics API v2 支持 `metadata` 过滤但**没有 metadata 分组维度**，且
    子 observation 不继承根 span 后置 metadata——按意图统计 token 只能走 Observations API
    本地按 trace 归并（`scripts/cost_by_intent.py`）。自部署端口/部署记录见 `deploy/langfuse.md`
    （VM 上 Redis/ClickHouse/MinIO 端口与 realtimehub-redis、milvus 冲突已用 override 挪开）。

39. **Langfuse 根 span 后置 metadata 必须传完整字典。** `update_trace_metadata` 每次都把合并后的
    整个 metadata 传给根 span `.update(metadata=...)`（SDK 覆盖该 key）；v4 没有
    `update_current_trace`，靠自建根 span `chat_turn` + `propagate_attributes(user_id/session_id/
    trace_name)` 才能让 LangGraph 树正确嵌套并在 `classify_intent` 后置写 intent。
    `trace_span` 只在活跃 turn trace 内生效（评估脚本检索不污染 Langfuse）；所有 tracing 函数
    try/except 吞掉 SDK 异常只 warning。流式 token usage 需要 `ChatOpenAI(stream_usage=True)`
    （真上游已验，trace 合计 4912 tokens）；不支持就停下问用户，别改估算。

40. **`evidence_confidence` 阈值 0.41 是校准产物，不许拍脑袋改。** 公式权重固定
    （0.5/0.25/0.25），阈值由 `scripts/calibrate_evidence_confidence` 在 ch04 评估集上按
    Youden J 选（正例 32/34 过、A01/A02 被拦；负例 6/6 拦；J=0.941）；改信号/权重/评估集要重跑。
    知识类闸门已不再调 LLM 自评（`AgentDeps.assess` 已删），`self_check` 入口只在
    `query_faq` 工具路径 / ch04 `assess_evidence`；退款子流程 `refund_order+hits` 仍直接 ok。

41. **落池 `retrieved_chunks` 三态与 👎 回捞。** NULL=没走检索、`[]`=检索过但零命中、
    list=Top5 快照（原文不截断）。`done` 带服务端 `turn_id`（resume 从检查点取原轮编号）；
    每轮入口 `resolve_coreference` 清空 `candidates/citations/retrieval_snapshot/retrieval_error`
    防串轮；`query_faq` 的检索快照经 `TurnArtifacts.retrieval_snapshot` 回到 state（业务轮也
    能回捞）。👎 检查点读失败只降级为快照 NULL 仍落池；`turn_id` 对不上用请求 question 且快照 NULL。

42. **ch09 后台任务与关停顺序。** lifespan `finally`：停 flywheel worker → 停 eval scheduler →
    写队列 drain → 摘要 drain → 关 RAG → 关检查点 → `flush_tracing()` → `engine.dispose()`。
    conftest autouse 默认关闭 tracing / flywheel / eval scheduler（`_no_langfuse_tracing` /
    `_no_ch09_background`）。飞轮失败冷却 `min(10·2^(n-1), 300)` 秒、模型幻觉 `matched_id`
    当新问题；评估任一卷题失败整轮不写 `eval_runs`（半截趋势会误导）。

43. **SQLite 测试库的索引名全局唯一。** 新 ORM 索引名用 `idx_review_queue_status` /
    `idx_eval_runs_created_at` / `idx_lcq_matched_review_id`（MySQL DDL 里仍是
    idx_review_status / idx_created_at / idx_matched_review_id）；与既有 `idx_created_at` 撞名会让
    `Base.metadata.create_all` 在 SQLite 直接报错。

44. **ch09 真实验收会改共享库/真上游。** `eval.run_ch09_eval --case loop` 会写审核队列与知识库，
    所以随机挑一个 `review_queue` 里没出现过的冷门商品问「你们有卖 X 吗？」，审核时覆盖
    `normalized_question=原问句`——否则同一问题通过后第二轮就不会再兜底。`cost-by-intent`
    需轮询等 Langfuse ingest（旧 trace 会提前满足 token>0）；子进程输出在 Windows 可能混入
    非 UTF-8 字节，`subprocess.run(..., encoding="utf-8", errors="replace")`。

45. **transformers 5.22 的 Trainer 有四处和 4.x 记忆不同。**
    - 必须装 **`accelerate>=1.1.0`**，否则 `Trainer` 一构造就 `ImportError`；
    - `TrainingArguments` 只有 **`eval_strategy`**（`evaluation_strategy` 已删）；
    - **`warmup_ratio` 字段已移除**（只剩 `warmup_steps`）→ 按
      `warmup_steps = max(1, round(warmup_ratio × ceil(train/batch) × epochs))` 换算并写进
      `training_args.json`；
    - `DataCollatorWithPadding` 不会把自定义 `labels` 转成 float 张量 → 用薄包装把 labels 单独
      `torch.tensor(..., dtype=torch.float)`（`TopicDataset` 的 labels 是 17 维 multi-hot +
      `problem_type="multi_label_classification"` 自动 BCE）。

46. **ONNX 导出（torch 2.14）两个硬需求。** ① 需另装 `onnx` 包，否则
    `torch.onnx.export` 报 `Module onnx is not installed!`；② torch 2.14 默认 `dynamo=True`，
    走 `dynamic_shapes` 新接口，本项目改用传统导出器 **`dynamo=False` + `dynamic_axes`**
    （opset 17，batch/seq 动态）最稳。导出后必须做 **PyTorch vs ORT CPU logits 一致性校验**
    （`verify_parity`，实测 2.15e-06 < 1e-3），并把 `labels.json` 的 17 类顺序与
    `taxonomy.LABELS` 逐一比对；`model.onnx` ~390MB、CPU ~7.5ms/条，服务只认
    `model.onnx + tokenizer/ + labels.json` 三件套，缺一件启动即失败。

47. **ch10 数据与标注的坑。**
    - 真池量薄：`low_confidence_questions` 85 行去重后只有 **21 条**不重复原话 → 训练靠
      1100 条 LLM 模拟语料（单标签 850 / 多标签 200 / 边界 50）+ 6 条验收种子；
    - 多标签桶**不能含「其他」**（taxonomy 硬规则：其他只单独出现）——计划里 bucket 测试
      曾断言覆盖全 17 类，已按 spec 改；
    - 预标结果与生成配额桶不一致（125/1127，例：「尺码不合适，能退吗」配额单标签、预标
      `退换货+尺码`）是**正常的**（字面多标签规则优先），只写 `label_qa.json` 不改标签；
    - 增强（同义词/句式）只读 train、变体与三份文本归一化键碰撞就丢弃；分层自实现
      （`skmultilearn` 未装），验收种子强制 test、seed 固定；切完冻结，不许再动 val/test。

48. **ch10 阈值/采样/服务验收的坑。**
    - 固定 0.5 阈值下多标签次标签召回偏低（验证集多标签子集全对仅 0.714）：改为**只在验证集**
      网格（0.15–0.60 步长 0.05）按 macro-F1 选阈值（选出 **0.2**）写入 `labels.json`，并对
      多标签训练样本 **2 倍过采样**（`--multi-replicate 2`，训练 2224 条）——**不在测试集上
      调阈值**；验证集 macro 0.9223@0.5 / 0.9425@0.2；
    - 验收种子 `acc-06「这个什么时候补货？有 5kg 装吗？」` 漏「商品信息」（0.07），用户复核
      为 `model_wrong`；`--case multi-label` 断言：acc-01 必中 退换货+尺码、每条至少 1 个金标
      且无「其他」、金标全中 ≥4/6 且命中 ≥2 类 ≥4/6（实测 5/6、5/6）；
    - 推理服务必须独立进程先起（`uvicorn app.topics.service:app --port 9103`），主应用启动
      自带 RAG 预热约 40s；验收 `batch` 要主应用在同一 shell 里活着（挂掉时环境代理可能给
      localhost:8000 回 503 而非连接失败）；验收期可设 `FLYWHEEL_ENABLED=false
      EVAL_SCHEDULE_ENABLED=false TOPICS_ENABLED=false` 临时关后台任务；
    - 单测 conftest 新增 autouse `_no_ch10_background`（`topics_enabled=False`）；服务单测用
      `create_app(FakeClassifier)` 不碰真 ONNX；lifespan 入口先把 `app.state.topic_worker = None`
      避免上一测试残留。

## 测试约定

- `pytest`，配置在 `pyproject.toml` 的 `[tool.pytest.ini_options]`，`testpaths = ["tests"]`。
- **pytest-asyncio 是 STRICT 模式**：异步测试必须显式加 `@pytest.mark.asyncio`，
  异步 fixture 用 `@pytest_asyncio.fixture`。
- **单测永不打真实上游、永不打真库**。`tests/conftest.py` 提供 `FakeChatModel`（产出真实的
  `AIMessageChunk`）与 `client` / `store` fixtures，通过 `app.dependency_overrides` 注入；
  fixture 退出时 `dependency_overrides.clear()`。仓储测试跑 **SQLite 内存库**。
- **跳过高层的假替代**：测试用假模型，但假模型吐的是真的 LangChain 消息对象，
  路由、SSE 序列化、裁剪逻辑走的全是生产代码路径。
- 断连路径的自定义测试**不走 HTTP**——`TestClient` 没法在流中途掐断，
  所以直接驱动 `stream_turn`（ch08 起经 `contextlib.aclosing` 把 close 转发进
  `_stream_graph`）并 `aclose()` 模拟客户端断连。
- ch08 新增两个 autouse stub：`tests/conftest.py` 默认把
  `app.tools.audit.record_tool_audit` 与 `catalog.refresh` 换成 no-op
  （不连真库 / 不连 MCP 端口）；要测真实实现的用例分别加
  `@pytest.mark.real_tool_audit` / `@pytest.mark.real_catalog_refresh`。
- ch09 新增三个 autouse 开关：`_no_langfuse_tracing`（清空三项 Langfuse 配置，单测不发 trace）、
  `_no_ch09_background`（关 flywheel worker 与 eval scheduler，单测不启后台任务）；启用分支的用例
  自行 monkeypatch 覆盖。前端管理页/👎 用 Node 最小 DOM 桩（`tests/dom/admin_check.mjs`、
  `feedback_check.mjs`），Node 不在 PATH 时 skip。
- ch10 新增 autouse `_no_ch10_background`（默认 `topics_enabled=False`，单测不启 TopicWorker）；
  推理服务单测用 `create_app(FakeClassifier)` 注入假分类器，不加载真 ONNX；数据管道测试都是纯函数
  （分层/增强/抽审/纠偏/指标/错例行）不碰真上游；`/admin/topics` 只做路由可达断言（页面脚本行为
  用临时 Node DOM 桩手工验，不入库）。

## 已经定下来的设计决策（改之前先读理由）

这些都在代码注释和 dev-notes 里有完整论证，**不要在没有理由的情况下推翻**：

| 决策 | 一句话理由 |
|---|---|
| 当前轮的 user 消息**不参与** token 裁剪 | 它是「请求本身」，不是可权衡的历史；裁剪只能删历史 |
| 生成器里全程同步、`await` 只在 `astream` 上 | 客户端断连时 `finally` 里的 `await` 会被立刻再次取消，写不进东西 |
| 断连也要把 user + 已生成的部分写回历史 | 否则用户重发时看到自己的上一条出现了两次 |
| 会话**两道**上限（`MAX_SESSIONS` / `SESSION_TTL_SECONDS`） | ch01 的 `SESSION_MAX_TURNS` 随落库退场，历史读取由 `CONVERSATION_HISTORY_LIMIT` 在 SQL 侧限死；剩下两道管「不停换 session」与「建了不回来」 |
| **查不到 ≠ 失败**：`ok=False` 是没跑成，`not_found=True` 是跑了没查到 | 后者不重试、不标红，且**这一对工具轨迹不落库**；故障照写，因为故障有诊断价值（用户 2026-10-19 的规矩） |
| `LLM_EXTRA_BODY` 这个 JSON 逃生口 | 厂商私有参数（如 DeepSeek 的 `thinking`）必须能关掉；留空则请求体是纯 OpenAI 协议 |
| 参数校验失败返 **400** 而不是 FastAPI 默认的 422 | spec §10 把「参数错误」和「上下文超预算」都定为 400——对客户端它们是同一件事：没打到上游，改请求再试 |
| `app/schemas.py` 里的 `Field(description=...)` 和枚举 | **它们是 Prompt 的一部分**，会进入送给模型的 JSON schema。改描述等于改 Prompt，要重跑评估 |
| **工具的形参就是送给模型的 JSON Schema** | `session` / `conversation_id` / 仓储对象一律不得出现在函数签名里；要传的靠 `contextvars.ContextVar` |
| **响应体开始发送之后的写入一律 `put_nowait` 投队列** | 那时 HTTP 状态码已经发出去了；队列满就丢弃 + warning，绝不在流里 await 数据库 |
| 依赖阶段 DB 失败返 **503**，不静默降级成"没有历史" | 静默降级会让"查不到历史"和"库挂了"永远分不出来 |
| 编排第二轮**摘掉工具**回灌，而不是"绑着但忽略" | 绑着就等于再给模型一次胡说八道的机会；摘掉才是真的收敛 |
| `query_logistics` 收**订单号**不收快递单号 | 模型手上只有订单号；多一次查表换快递单号是多余的一跳 |
| `create_ticket` 用 `contextvars.ContextVar` 拿 `conversation_id` | 见上「工具形参」——它是隐式上下文，不是模型该填的参数 |
| **ch03 不改 `query_faq` 的契约** | 模型看到的签名、返回格式、`ToolNotFound` 语义都不变，只换内部检索实现 |
| **MySQL 是知识库唯一权威，Milvus 只存 id + vector** | 删集合重建不碰正文；`pending → done` 状态机让中断续做天然幂等 |
| **ch03 的 dense 单路 + 灰色区间判定已被 ch04 取代** | ch03 实测绝对阈值不可分（正例最低 0.6646 < 负例最高 0.6798）；ch04 改为 hybrid + rerank + 自评，`filter_relevant` 与两个 judge 阈值一并退役 |
| **ch04 用 dense + BM25 双路 RRF，不押单路** | 型号/参数类问题靠 BM25 词面命中，口语问题靠 dense 语义；RRF 不需要给两路分数做归一化 |
| **重排是本进程 CrossEncoder，不走 Ollama/API** | Ollama 实测不支持 rerank；本地 `bge-reranker-v2-m3` + CUDA 延迟最低，目录缺失时显式报错而不是静默退化 |
| **`RAG_RERANK_MIN_SCORE=0`，证据是否够交给自评** | 2026-11-18 最终标定正例最低 0.0378 < 负例最高 0.1385，分数不可分；任何正阈值都会误杀正例 |
| **引用编号只对本轮检索到的 chunk 有效** | `build_citations` 按头尾最相关排序并编号，页面上 `[n]` 映射回 `section_path/question/answer`；越界编号不渲染成按钮 |
| **`ToolNotFound` 与 `ToolRefusal` 分开** | 前者是「查了没有」，后者是「有候选但证据不足」；两者都不重试、不落工具轨迹，但拒答文案与低置信度池来源不同 |
| **低置信度入池是尽力而为** | 写池有 2s 超时，失败只 warning；不能因为池子写不进去就把「明确拒答」变成「工具故障」 |
| **反馈只存浏览器 localStorage** | 本章明确不做后端反馈采集；`mew.feedback.v1` 最多 200 条，不上传 |
| **知识库扩容后要校正评估负例** | 2026-11-11 新增 product-faq 覆盖了「优惠券」，原 D04 因此换成「以旧换新」；负例题面词必须继续全库缺席 |
| **嵌入文本 = `category + questions + answer`** | 只有这三段进向量；改它等于重建全部向量，其余元数据只入库 |
| **挖掘不自动入库** | 暂存表先给人看，`kept` 项由下一次 `build_knowledge` 带进知识库 |
| **ch05 用 LangGraph 做骨架，但 Agent 循环手写** | 用户明确要 Workflow 确定性编排；不用 `create_react_agent`，循环必须可见、可测、可加停止条件 |
| **分流表是常量，不让模型决定出口** | 模型只负责七类意图；出口错配可以直接单测抓出来 |
| **意图分类失败 fail-open 到「其他」（ch06 起）** | ch05 曾到售后；ch06 售后会进退款子流程，fail-open 到售后会把用户推进要订单的子流程。其他进 Agent 澄清，不卡入口 |
| **知识类先强制检索再进 Agent** | Agent 的回答是流式的，答完再判证据就晚了；闸门必须在进 Agent 之前 |
| **置信度闸复用 ch04 `assess_evidence`** | 重排分已被 ch04 实测证明不可分；不引入第二套阈值 |
| **检索故障与证据不足分开** | 「库挂了」和「库里没有」对用户和运维是两件事；故障不写低置信度池 |
| **固定出口也把 AIMessage 写回 state** | 否则下一轮 `sanitize_messages` 会把投诉/闲聊/兜底轮当成没回答的半轮丢掉 |
| **`suggest_actions` 用元工具而不是正文标记** | 标记会被流式吐给用户；元工具让 Agent 的判断变成确定性事件 |
| **元工具不落 MySQL、不推工具徽章** | 它不是业务查询；MySQL 审计业务数据，UI 通道只影响页面 |
| **`AsyncSqliteSaver` 做检查点** | 官方 sqlite 包、零外部服务；生产级 Postgres 留给有 Postgres 的章节 |
| **检查点空才灌 MySQL 历史** | 否则每轮都会把历史再追加一遍，消息翻倍 |
| **尾部残轮在入口用 `RemoveMessage` 修** | 进程死在 Agent 循环会留下悬空 tool_call；不修下一轮上游协议违规 |
| **建工单端点 `max_retries=0`、不写 messages** | 建单非幂等，超时重试会重复建单；点击动作不是一轮对话 |
| **订单列表用确定性 mock，不建 orders 表** | 仓库没有订单库；现有 mock 工具按入参播种。新建表会把「接真实订单系统」这件没做的事伪装成做了 |
| **订单选择器只在 `needs_order` 时弹** | 泛政策问题（「退货政策是什么」）弹选择器是错的；指代消解一次判出是否需要具体订单 |
| **退款单落 `tickets`（type=售后），不建 refunds 表** | 不新增表/ENUM，立刻可查；真实退款状态机不是本章范围 |
| **指代消解与 Query 改写合并为一次调用** | 分开调两次延迟翻倍；改写结果本来就要用于检索 |
| **意图 schema 只有 `intent/confidence`** | 用户明确要求；reason 只增加输出 token，不参与路由 |
| **默认主模型，降级路配置化** | 先把准确率做上去；小模型 + 低置信度升级是成本吃紧时的开关 |
| **扩写只在退款/售后子流程、检索侧** | 索引侧拆存多份会稀释 dense 召回；改知识要重建 |
| **多查询 RRF 合并 + 一次重排** | 跨查询分数不可比；RRF 只看名次；一次重排控制延迟 |
| **退款子流程有政策候选跳过自评** | 自评按「能否给出确定结论」判，会误拒订单特定的「能不能退」；政策证据存在即交给 Agent 判 |
| **订单事实只进 Agent Prompt，不进自评** | 试过塞进自评仍被要求确定结论；自评回退到 ch04 原样，避免无谓 prompt 漂移 |
| **槽位续跑走 `/api/chat` + `selected_order_id`** | 不新增 SSE 端点；检查点本来能存 pending；点卡片就是一轮真实对话 |
| **续跑仍做一次带已选订单的指代补全** | 「这个能退吗」选完订单后必须变成「订单 X 能退吗」，否则检索和 Agent 拿到的还是模糊问题 |
| **退款表单只在退款退货 + 具体订单 + gate ok 时推** | 售后可能是维修/发票，自动弹退款会误导；表单是申请入口，不是批准 |
| **Mock 订单补 `signed_at/category/product`** | 政策是「签收 7 天内」「例外商品」；没有签收时间和品类，Agent 只能猜 |
| **订单/物流共用 mock 时间线** | 各自播种会造出「11-26 下单、11-23 已签收」的矛盾；共用时间线让订单日期、状态、签收日与轨迹一致 |
| **退款端点校验订单归属 + 同会话幂等** | 防止表单提交别人的订单/重复建单；并发唯一键留给正式退款系统 |
| **ch07 锚点用 MySQL `messages.id`，模型视图历史从 `messages` 读** | 新消息在调模型时没有自增 id；每轮写队列屏障等上一轮落库，State 仍保留完整历史/检查点 |
| **ch07 停止 `finalize_log` 检查点瘦身** | 需求要 State 保留完整历史；代价是 SQLite 随会话增长，本章接受 |
| **摘要 append-only、不合并旧段** | 一段一行追加；旧段只作 `conversations.summary` 背景，不参与新摘要，避免同一事实被反复有损压缩 |
| **System 静态，摘要+证据+订单合成一条 HumanMessage 挂在当前 user 之后** | 上游模板会上提所有 system；System 每轮变化会让工具定义落到可变内容后，前缀缓存整段作废 |
| **预算常量与中文 token 口径一起校准** | `CONTEXT_SYSTEM_RESERVE_TOKENS=2640`（ch08 重新校准；原 3094 退役）是默认 Prompt/工具集的校准值；只改一边净效果反向 |
| **工具结果执行时截断，State/MySQL/视图一致** | 防止单条工具结果撑爆层 1；代价是审计也看不到尾部 |
| **侧栏历史只还原 user/assistant 正文** | 引用/工具徽章/反馈是当轮瞬时 UI，未落库；不伪造历史 |
| **多会话续聊用显式 `conversation_id`** | SessionStore 重启就丢；显式 id 让刷新/重启后仍能接旧会话，归属校验防越权 |
| **屏障超时/队列满返 503，不 warning 继续** | 继续会让上一轮迟到的行拿到更大 id，历史按 id 分组把旧答案错配到新问题 |
| **`AGENT_TOKEN_BUDGET` 只算循环增量** | ch07 历史预算 60k；拿整个上下文绝对值和 12k 比会误杀所有用工具的业务轮 |
| **在线历史只读最近 `CONVERSATION_HISTORY_LIMIT` 条** | 摘要长期失败/在飞时防止层 2 无限增长；尾部读取不把整段历史搬进内存 |
| **摘要区间已覆盖则拒绝追加** | 迟到的重复触发不能追加重叠段；否则投影重复事实、白耗预算 |
| **工具清单唯一来源是 catalog** | 手写清单会漏绑新工具；症状是「偶尔不调某个工具」，看起来像运气问题 |
| **内置插件目录自动发现** | 验收要求「只做注册动作、不动核心代码」；目录扫描比维护 import 列表可靠 |
| **MCP 每轮刷新 + last-known-good** | 「现问现拿」要求 Server 重启加工具后立刻可见；失败保旧保证 Server 挂了对话不塌 |
| **重名跳过而不是覆盖** | 同名无法归因；内置优先保证核心能力不被外部顶掉 |
| **MCP 权限只认我们这侧** | Server 的用途声明/注解不可信；默认只读，写工具必须我们显式登记 |
| **JSON Schema 前置校验** | 内置与 MCP 同一套规则；拦在引擎里才能统一回灌与审计 |
| **重试只给暂时性故障、写操作 0 自动重试** | 参数错误/空结果重试只是把确定失败拖慢；写操作超时未必没执行，重复执行比失败更糟 |
| **审计旁路、不挂外键、best-effort** | 审计是观测不是业务事实；写审计失败不能反向拦工具 |
| **写工具整步挂起 + 独立 confirm 节点** | `interrupt()` resume 会重执行整个节点；放进 ReAct 循环会重跑模型、重放 token |
| **副作用在 interrupt 之后** | resume 重执行安全；首次运行只拼预览 payload |
| **取消时读工具照跑、写工具拒绝** | 读工具是用户本来就要的查询；取消只针对写 |
| **resume 不写用户消息、不重新分类** | 它是同一轮的中断续跑，不是新对话 |
| **续跑追加「最后一条 Human 之后的消息」** | 正常轮尾部为空；续跑轮天然只带本轮已产生的工具对 |
| **新消息顶掉待确认 = 放弃确认** | 用户已经用行为表达不要这张卡；补审计 + sanitize 清理比卡住输入自然 |
| **MCP 结果翻人话放引擎** | 需求要求执行引擎统一格式化；Server 只给结构化数据 + 内部码 |
| **`handle_tool_errors=False`** | 默认 True 会把 MCP 错误包成成功 ToolMessage，绕过重试/审计 |
| **预算常量随工具体重新校准（2640 / 6104 / 4272 / 1831）** | 静态 schema 变了旧预留不再准确；演示数字是校准产物（用户 2026-12-09 拍板） |
| **Langfuse 自部署 + 编译时挂回调 + 自建根 span `chat_turn`** | 数据不出自家服务器；实测只有自建根 span 才能让 `intent` 后置写进 trace 级 metadata 且 LangGraph 树嵌套正确 |
| **按意图 token 走 Observations API v2 本地归并** | Metrics API v2 没有 metadata 分组维度，子 observation 也不继承根 metadata |
| **`evidence_confidence` 确定性多信号闸（用户选 A）** | ch04 已证单看 top1 不可分；单分数可记录可比较；省掉知识类每问一次 LLM 自评；权重先验固定只校准阈值防小样本过拟合 |
| **快照三态 + 👎 读 LangGraph 检查点（用户选 A）** | 零新表；`done` 带 `turn_id` 对齐当轮；区分「没走检索」NULL 与「检索无结果」`[]` |
| **飞轮应用内后台轮询（用户选 A）** | 问完自动出现在待审队列；重启可续、失败退避重试、对话零延迟；模型非法 `matched_id` 当新问题防误合并 |
| **审核通过复用 ch03 原语 `add_reviewed_chunk`** | 走同一条 pending→嵌入→Milvus→done 状态机；精确去重幂等、失败清新建 pending 留待审可重试 |
| **评估只跑生产策略 `hybrid_rerank` + 应用内定时/CLI 手动（用户选 A）** | 控制时间与费用；与 ch04 报告口径可比；任一卷题失败整轮不写表防半截趋势 |
| **管理页 `/admin` 无鉴权** | 沿用当前系统无登录、内部工具口径；本章不做鉴权 |
| **ch10 17 类权威类目表唯一来源 `app/topics/taxonomy.py`** | 造题/预标/训练标签序/服务后处理/API/前端全取它；改类目必须重训重导出，不许第二份表 |
| **多标签用 17 个独立 sigmoid + BCE，`其他` 只单独出现** | 类目不强互斥（「积分抵运费」同命中两类）；「其他」推理后处理有具体类就剔除；全低于阈值取 top-1 保证至少一个主题 |
| **ch10 清洗规则层离线与服务共用 `text_clean.clean_rules`** | 训练文本与线上推理都经过同一脱敏/格式规范化，占位符一致不漂移 |
| **增强用规则式同义词 + 句式微调（不调 LLM）** | 可复现、零成本、语义与标签可证明不变；LLM 改写可能悄悄增删诉求 |
| **分层自实现多标签迭代分层，切完冻结** | 不引 skmultilearn 新依赖；每类三份按 8:1:1、验收种子强制 test；增强只读 train 且避开所有 split |
| **阈值只在验证集网格校准（0.2）+ 多标签 2 倍过采样** | 固定 0.5 多标签次标签召回低；只在验证集选阈值/训练加权，不在测试集调；阈值写 labels.json 可追溯、可改 |
| **评测走导出后的 ONNX + 与服务同一 `predict_labels`** | 报告数字即部署行为，避免 PyTorch 评测/ONNX 上线两条路径漂移 |
| **推理服务独立进程 ONNX Runtime CPU + 主应用只经 HTTP** | 符合旁路要求；CPU 不抢重排/Ollama 显存；服务挂了不影响聊天；TopicWorker 与 CLI 共用 `classify_pending` |
| **验收/错例复核人工闸口** | 抽审 40 条与 14 条错例由用户确认/判定，不替用户填；发现金标错也不改测试集重算分数 |

## 工作方式

用户要求走 **Superpowers 流程**（brainstorm → 写计划 → 执行 → code review → finish）：

- 执行用 **executing-plans 的内联模式**（每任务自己写、自己测，最后整分支一次 code review）。
- 产出**不是可单测代码**的任务（纯 Prompt、评估集、数据类），把 TDD 那步换成**拿标注样例或评估集跑一遍验证**。
- **聊天页面是例外**：`static/index.html`（以及 ch09 `admin.html`、ch10 `topics.html`）用 Vibe Coding 直接做，不套 brainstorm / TDD / code review。
- 每完成一个阶段就往**当章**的 `dev-notes/ch0N.md` **追记一段**（关键原话、关键产出、拒绝与纠偏、翻车与返工），
  **不许收尾时一次性补记**。
- 后端验证手法：Node 最小 DOM 桩驱动页面真实脚本（验行为）、Chrome 无头截图 + 读图（验视觉），
  见 `dev-notes/ch01.md` 阶段 11/12。
