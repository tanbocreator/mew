# 可执行操作速查（ch01–ch10）

> 最后更新：2026-12-22。所有 Python 入口都**在仓库根目录**用 `uv run python -m <module>` 运行
> （非打包布局，按路径直接跑会 `ModuleNotFoundError`）；任何脚本 `--help` 可看完整参数。
> 标 ⚠️ 的是破坏性操作或会真实花钱打上游；验证前先看对应脚本 docstring 的前置条件。
> 当前单测：**840** 个（`uv run pytest -q`，不打上游、不打真库）。

## 1. 环境与初始化

```bash
uv sync                                   # 安装依赖（Python 3.12）
cp .env.example .env                      # 填 LLM_API_KEY / DB_PASSWORD 等（.env 不进 git）
```

配置项说明见 `.env.example`；修改配置后同步更新该模板。上游换 GPT / Claude / DeepSeek / Ollama 只改 `.env`。

### 数据库建表（库在 Docker @192.168.172.130，口令只在本机 `.env`）

```bash
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/01_schema.sql
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/02_seed.sql        # 7 条 FAQ
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/03_schema.sql      # ch03 knowledge_chunks / qa_extraction_staging
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/04_schema.sql      # ch04 low_confidence_questions / faith_cases
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/ch07-context.sql   # ch07 conversation_summaries + conversations 锚点
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/ch07-layers.sql    # ch07 layer1_from_msg_id
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/05_schema.sql      # ch08 tool_audit_logs
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/06_schema.sql      # ch09 review_queue / eval_runs + low_confidence 两列
mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/07_schema.sql      # ch10 topic_classifications
```

顺序按上表即可；每脚本开头都有 `SET NAMES utf8mb4;`。

## 2. 启动服务（各占一个进程）

```bash
uv run uvicorn app.main:app --reload     # 主应用 :8000；聊天页 http://localhost:8000/
uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103  # ch10 ONNX 推理服务（CPU）
uv run python -m mcp_servers.logistics   # 物流 MCP Server :9101/mcp
uv run python -m mcp_servers.after_sales # 售后 MCP Server :9102/mcp
```

依赖的外部服务：MySQL / Milvus 在 `192.168.172.130`；本地 Ollama（嵌入 `bge-m3`）：

```bash
ollama pull bge-m3
D:\ollama-0.40.11\ollama.exe serve
```

Langfuse 自部署与端口记录见 `deploy/langfuse.md`；Milvus / 重排模型环境说明见 `deploy/README.md`。

## 3. 页面与 HTTP 操作（主应用 :8000）

**页面**

- `/`：聊天页（发送对话、侧栏切换/新建会话、引用、👍/👎、订单卡片、退款表单、工单确认/取消）
- `/admin`：审核后台（待审队列列表/详情/编辑核准答案/通过/驳回 + 评估趋势）
- `/admin/topics`：ch10 主题分布页（17 类按数量降序柱状图 + 已归类/待归类）
- `/health`：存活检查

**接口**

| 方法 | 路径 | 用途 |
|---|---|---|
| POST | `/api/chat` | SSE 流式对话（`session_id` / `conversation_id` / `selected_order_id`） |
| POST | `/api/chat/resume` | 工单预览确认/取消后续跑（`Command(resume=...)`） |
| POST | `/api/extract` | 售后描述 → 结构化字段 |
| POST | `/api/actions/ticket` | 建工单（`tickets` 落库 + 会话置「已转人工」） |
| POST | `/api/actions/refund` | 退款申请（校验订单归属 + 同会话幂等） |
| GET | `/api/conversations` | 侧栏会话列表 |
| GET | `/api/conversations/{conversation_id}/messages` | 指定会话历史 |
| POST | `/api/feedback` | 👎 落低置信度池（带检查点召回快照回捞） |
| GET | `/api/review/queue?status=` | 待审队列列表 |
| GET | `/api/review/queue/{gap_id}` | 缺口详情（归并原话 + 召回快照） |
| POST | `/api/review/queue/{gap_id}/approve` | 审核通过 → `add_reviewed_chunk` 写知识库 |
| POST | `/api/review/queue/{gap_id}/reject` | 驳回缺口 |
| GET | `/api/eval/runs?limit=30` | 评估趋势数据 |
| GET | `/api/topics/distribution` | ch10 主题分布（17 类计数 + 已/未归类数） |

**推理服务独立端口 :9103**：`GET /health`、`POST /classify`（`{"texts":[...]}`，1–64 条、≤512 字）。

## 4. 连通性冒烟、重排模型与知识库

```bash
uv run python -m scripts.smoke_llm         # 上游模型
uv run python -m scripts.smoke_db          # MySQL：版本 + 中文 ENUM 往返 + 回滚
uv run python -m scripts.smoke_embedding   # Ollama BGE-M3（维度 1024）
uv run python -m scripts.smoke_milvus      # Milvus 建临时集合/写入/检索/删除
uv run python -m scripts.smoke_hybrid      # Milvus 原生 BM25 + 中文 analyzer + hybrid_search
uv run python -m scripts.setup_reranker [--hf-endpoint https://hf-mirror.com] [--force]
uv run python -m scripts.smoke_reranker    # bge-reranker-v2-m3 加载、打分、CUDA 延迟

uv run python -m scripts.build_knowledge [--dry-run] [--vectorize-only] [--reset ⚠️删集合重建，只能人手动跑]
uv run python -m scripts.mine_qa [--limit N] [--batch-size N] [--dry-run]
```

前置：`build_knowledge` 需要 Ollama + Milvus + MySQL；`mine_qa` 调真上游 LLM。

## 5. 单元测试

```bash
uv run pytest -q                          # 全部 840 个单测（不打上游、不打真库）
uv run pytest tests/test_db.py -q         # 单文件
uv run pytest 'tests/test_db.py::test_name' -q  # 单条用例
```

项目未配置 ruff / black / mypy，不要自创检查命令。

## 6. 可观测性与数据飞轮（ch09）

```bash
uv run python -m scripts.calibrate_evidence_confidence   # 无 CUDA 加 RERANK_DEVICE=cpu
uv run python -m scripts.cost_by_intent --days 7 [--from ISO --to ISO]
uv run python -m eval.run_eval_pipeline --manual         # 手动一轮评估写 eval_runs
```

前置：`cost_by_intent` 需要 Langfuse 自部署且 `.env` 配好 `LANGFUSE_*`；`run_eval_pipeline` 需要 Ollama + Milvus + MySQL；需要主应用在 `:8000` 的 case 见第 8 节。

## 7. 多标签主题分类器全流程（ch10）

前置：`sql/07_schema.sql` 已执行；数据管道 / 预标 / 训练用真实 LLM 上游（会花钱），训练需 CUDA GPU；产物全部在 `data/topic/`（gitignore，不进 git）。

```bash
# 数据四步 + 标注 + 分层 + 增强
uv run python -m scripts.topic_data collect      # MySQL 低置信度池 → raw_real.jsonl
uv run python -m scripts.topic_data generate     # LLM 照 17 类表造 1100 条模拟问题（约 84 次调用）
uv run python -m scripts.topic_data clean        # 规则脱敏/格式 + LLM 纠错 + 精确去重
uv run python -m scripts.topic_data label        # LLM 预标（断点续跑；退出码 1 则重跑补失败 id）
uv run python -m scripts.topic_data spotcheck    # 抽 40 条 → data/topic/spotcheck.md
# 人工看 spotcheck.md；要纠偏就改 data/topic/spotcheck_corrections.json，然后：
uv run python -m scripts.apply_topic_review      # 合并纠偏 → labeled.jsonl + spotcheck_report.json
uv run python -m scripts.topic_data split        # 多标签迭代分层 80/10/10
uv run python -m scripts.topic_data augment      # 同义词/句式增强（只扩训练集）

# 训练 / 导出 / 评测
uv run python -m scripts.train_topic_classifier --download-base \
  [--base-dir PATH --output-dir PATH --epochs 8 --lr 2e-5 \
   --train-batch-size 32 --eval-batch-size 64 --max-length 128 \
   --weight-decay 0.01 --warmup-ratio 0.1 --patience 2 --seed 42 \
   --multi-replicate 2 --fp16/--no-fp16]
uv run python -m scripts.export_topic_classifier   # 导出 model.onnx/tokenizer/labels.json + 验证集阈值校准 + 一致性校验
uv run python -m scripts.evaluate_topic_classifier # 测试集 P/R/F1 + 混淆矩阵报告 + 错例清单
# 人工判错例并写 data/topic/eval/error_review_corrections.json 后：
uv run python -m scripts.apply_topic_review --errors
uv run python -m scripts.evaluate_topic_classifier # 刷新报告里的错例复核结论

# 推理服务在 :9103 运行时批量归类
uv run python -m scripts.classify_topics --all        # 全部未归类问题分批跑完
uv run python -m scripts.classify_topics --limit N [--service-url URL]  # 只跑一批
```

`TopicWorker` 由主应用 lifespan 按 `TOPICS_ENABLED` 自动启动（每 `TOPICS_POLL_INTERVAL_SECONDS=30s` 查一次，未归类 ≥ `TOPICS_BATCH_MIN_SIZE=10` 才跑一批 ≤ `TOPICS_BATCH_SIZE=64`）。实时聊天主链路不调用分类器。

## 8. 各章验收 / 评估脚本

```bash
uv run python -m eval.run_extraction_eval   # 提取准确率 ≥90%（真上游）
uv run python -m eval.run_prompt_probe      # Prompt 硬边界（真上游，需人复核）
uv run python -m eval.run_chat_eval         # 流式 + 多轮续接（真上游）
uv run python -m eval.run_tool_eval         # ch02 工具链（真上游 + 真库）
uv run python -m eval.run_rag_eval --case e2e | resume | all
uv run python -m eval.run_rag_bench --case retrieval | generation | negative | calibrate-rerank | full [--limit N] [--refresh-plans]
uv run python -m eval.run_ch05_eval         # 五条：检索/物流/投诉/闲聊/两步 ReAct
uv run python -m eval.run_ch06_eval --case intent | multi-turn | refund-coref | picker | refund-form | full
uv run python -m eval.run_ch07_eval --case budget | default-20 | sidebar-api | demo-cascade | summary-quality | nonblocking | full
uv run python -m eval.run_ch08_eval --case register | mcp-logistics | mcp-after-sales | mcp-refresh | ticket-confirm | ticket-cancel | timeout-read | timeout-write | full
uv run python -m eval.run_ch09_eval --case flywheel | trace | cost-by-intent | loop | feedback | eval-trend
uv run python -m eval.run_ch10_eval --case data | metrics | multi-label | batch | all
```

默认全部 case 的脚本：`run_ch06_eval` / `run_ch07_eval` / `run_ch08_eval` / `run_rag_eval` / `run_rag_bench` 默认 `full` 或 `all`；`run_ch09_eval` / `run_ch10_eval` 的 `--case` 必填。

**验收前置速查**

| 脚本 / case | 需要什么 |
|---|---|
| `run_ch05_eval`、`run_ch06_eval`、`run_chat_eval`、`run_tool_eval` | 主应用 :8000、MySQL、真上游 LLM、Ollama + Milvus（RAG/退款类） |
| `run_ch07_eval --case budget` | 零上游 |
| 其余 `run_ch07_eval` case | 主应用 :8000（部分真上游） |
| `run_ch08_eval --case register` / `timeout-*` | 零上游（部分需脚本模型）；其余需两个 MCP Server :9101/:9102 + `sql/05_schema.sql` + 真上游（售后/退款类还要 Ollama + Milvus） |
| `run_ch09_eval --case flywheel` | 真上游 LLM |
| `run_ch09_eval --case trace` | 主应用 :8000 + Langfuse 自部署 + `.env` 的 `LANGFUSE_*` |
| `run_ch09_eval --case cost-by-intent` | 主应用 :8000 + Langfuse |
| `run_ch09_eval --case loop` | 主应用 :8000 + `sql/06` + MySQL + Ollama + Milvus + 真上游 |
| `run_ch09_eval --case feedback` / `eval-trend` | 主应用 :8000 + MySQL + Langfuse/真上游（同脚本 docstring） |
| `run_ch10_eval --case data` / `metrics` | 零上游（读 `data/topic/` 与 `eval/results/`） |
| `run_ch10_eval --case multi-label` | 推理服务 :9103 |
| `run_ch10_eval --case batch` | 推理服务 :9103 + 主应用 :8000 + MySQL（`sql/07`） |

验收期临时关主应用后台 worker 的环境变量：`FLYWHEEL_ENABLED=false EVAL_SCHEDULE_ENABLED=false TOPICS_ENABLED=false`（改回正常值即可恢复）。Windows 下子进程输出可能混入非 UTF-8 字节，脚本里统一用 `encoding="utf-8", errors="replace"`。
