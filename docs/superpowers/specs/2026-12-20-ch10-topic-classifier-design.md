# ch10 · 模型微调：多标签主题分类器设计

2026-12-20。本文件是 ch10 的 spec，**冲突时以它为准**。

覆盖范围：给 ch09 飞轮攒下的低置信度问题池装一个**微调的多标签主题分类器**——
从池里捞真实问题、用大模型照一份 17 类权威类目表补足模拟语料，经过清洗 / 术语表 / 分层抽样 / 数据增强四步得到训练集，大模型照术语表预标 + 人工抽审，全参微调哈工大讯飞 RoBERTa-wwm-ext，导出 ONNX 推理服务挂旁路按批归类，结果写进 `topic_classifications` 表，飞轮后台新增主题分布页看各主题分布。

**本章不改变 ch01–ch09 的既有业务行为**（聊天主链路、Agent、工具、飞轮流水线、评估流水线零改动），只新增：

1. 全系统唯一的 17 类权威类目表 `app/topics/taxonomy.py`；
2. 离线数据处理 / 训练 / 导出 / 评测流水线（`topic_ml/` + `scripts/`）；
3. 独立 ONNX Runtime CPU 推理服务 `app/topics/service.py`（`127.0.0.1:9103`）；
4. 主应用旁路批处理：`TopicWorker` 后台轮询 + `scripts/classify_topics.py` 手动 CLI，写 `topic_classifications`；
5. `GET /api/topics/distribution` + `/admin/topics` 主题分布页（前端 Vibe Coding）；
6. `eval/run_ch10_eval.py` 验收脚本与对应单测。

## 1. 目标

1. **多标签主题分类**：一句话字面提到几个诉求就打几个标签，一个不多一个不少（「买大了想退」= 尺码 + 退换货）；17 类权威类目表全系统一份。
2. **数据处理四步**：清洗（脱敏、修错别字和格式）→ 归并术语表（17 类 + 边界说明）→ 分层抽样（80/10/10，各类别按比例进三份）→ 数据增强（同义词替换、句式微调，只扩训练集）。语料从飞轮低置信度问题池捞真实问题，量不够用大模型照术语表造模拟问题补足。
3. **标注**：大模型照术语表预标 + 人工抽审（文件式抽审清单），一致率入报告。
4. **训练**：哈工大讯飞 RoBERTa-wwm-ext（`hfl/chinese-roberta-wwm-ext`）全参微调（**不用 LoRA / QLoRA**），验证集盯分，正则化 + 早停防过拟合。
5. **评测**：留出测试集按类目算精确率 / 召回率 / F1，配每类目混淆矩阵；自动指标之外人工抽判错样本复核。
6. **部署**：导出 ONNX 推理服务，挂旁路按批跑——低置信度问题攒够一批归一次类，结果写 `topic_classifications`（关联问题、多标签 `labels`、归类时间）喂给飞轮后台看主题分布；**实时对话主链路不调它**。
7. **前端配套**：飞轮后台加主题分布页 `/admin/topics`，各类目问题量柱状图，哪类堆得多一眼能看出。

### 1.1 验收标准

| # | 验收 | 判定方式 |
|---|---|---|
| 1 | 测试集各类目 F1 和混淆矩阵报告能跑出来 | `scripts.evaluate_topic_classifier` 产出 `eval/reports/<date>-ch10-topic-classifier.md`（17 类 P/R/F1 + 17 个 2×2 混淆矩阵 + 跨类混淆 Top-N + 错例复核结论）；`eval.run_ch10_eval --case metrics` 断言报告结构完整 |
| 2 | 拿一批攒下的真实问题跑归类，后台主题分布页能看到各类目统计 | 起推理服务与主应用 → `scripts.classify_topics --all` 归类问题池全部真实问题写入 `topic_classifications` → `GET /api/topics/distribution` 有 17 类计数 → `/admin/topics` 页面展示柱状图；`eval.run_ch10_eval --case batch` 自动断言 |
| 3 | 「买大了想退」这类多诉求句子，能同时命中多个类目 | `eval.run_ch10_eval --case multi-label` 把 6 条验收种子发给推理服务：`acc-01`「买大了想退」必须同时命中 `尺码` + `退换货`；每条至少命中 1 个金标且不出现「其他」；6 条中金标全中 ≥4 条且命中 ≥2 个金标 ≥4 条（2026-12-21 用户确认口径；实测 5/6 全中、5/6 命中 ≥2 类；`acc-06` 漏「商品信息」已复核为 `model_wrong`，逐条打印不掩盖） |

另加零上游数据 QA：`eval.run_ch10_eval --case data`（语料规模、17 类覆盖、无跨集泄漏、增强只在 train、抽审报告存在）。

## 2. 非目标

- LoRA / QLoRA（那是大模型手段）；embedding 微调、意图识别微调。
- 实时对话主链路调用主题分类器（旁路批处理，不进 `/api/chat`、Agent、工具）。
- 重训后自动回填/迁移旧分类结果（`--reclassify` 之类的全量重跑不在本章；需要时清表重跑）。
- 管理页登录鉴权（沿用无登录内部工具口径）。
- 改 ch06 八类意图体系、改知识库 `category` 体系、改 ch09 飞轮流水线行为。
- 生产级模型监控 / 漂移检测 / 模型注册中心（Model Registry）。

## 3. 技术栈与 Context7 核实点

- 基座模型：`hfl/chinese-roberta-wwm-ext`（哈工大讯飞 RoBERTa-wwm-ext，中文全词掩码 base）。本机 HuggingFace 直连超时、`hf-mirror.com` 可达（2026-12-20 实测），模型下载走镜像到 `data/topic/base_model/`。
- 训练：`transformers`（本机已装 5.22.1）+ `torch`（2.14.1+cu126，CUDA 可用，RTX 4060 Laptop 8GB）+ `scikit-learn`（已装 1.9.1，算指标）。
  - `AutoModelForSequenceClassification.from_pretrained(..., num_labels=17, problem_type="multi_label_classification")`：多标签独立 sigmoid + BCEWithLogitsLoss。
  - `Trainer` / `TrainingArguments` / `EarlyStoppingCallback` / `load_best_model_at_end`；**5.22 的具体参数名（`eval_strategy` 等）实现时以 Context7 + 本机实测为准**。
- 导出与推理：`torch.onnx.export`（opset 17）+ `onnxruntime`（需新增依赖，CPUExecutionProvider）。`InferenceSession(...).run(None, {input_name: np_array})` 是标准批推理接口。
- 服务：FastAPI + uvicorn（已在主依赖），独立进程 `127.0.0.1:9103`。
- LLM（造题 / 清洗纠错 / 预标）：沿用 `.env` 已有上游（`app.llm.get_chat_model()` + `with_structured_output(method="function_calling")`），不加新模型配置。
- 数据库：MySQL 8（`sql/07_schema.sql`）+ SQLAlchemy 2.x 异步；单测 SQLite。
- 前端：`static/topics.html` 零依赖手写，Vibe Coding。图表不用外部库（手写 CSS/SVG 柱）。

## 4. 总体架构

### 4.1 模块布局

```
app/topics/taxonomy.py          17 类权威类目表（唯一来源，纯 stdlib）+ 校验/排序/多热
app/topics/text_clean.py        确定性清洗：脱敏 + 格式规范化（离线与服务共用）
app/topics/classifier.py        OnnxTopicClassifier：加载 ONNX + tokenizer + labels.json；
                                predict(texts) → probs/labels；后处理（阈值/top-1/其他互斥）
app/topics/service.py           推理服务 FastAPI：create_app(classifier=None) + app；/health、/classify
app/topics/client.py            TopicClient（httpx 异步）：classify(texts)；TopicServiceError
app/topics/batch.py             classify_pending(session_factory, client, limit)
app/topics/worker.py            TopicWorker：轮询未归类数 ≥ 门槛就跑一批
app/repositories/topic_classifications.py
app/routers/topics.py           GET /api/topics/distribution
app/prompts/topic.py            造题 / 清洗纠错 / 预标 Prompt 与结构化输出模型
app/models.py                   新增 TopicClassification
app/config.py                   ch10 配置字段
app/main.py                     挂 topics 路由、/admin/topics 路由、lifespan 启停 TopicWorker
topic_ml/                       离线 ML 包（import app.topics.taxonomy / app.topics.text_clean /
                                app.config / app.llm；app 运行时不 import 它）
  paths.py                      data/topic 下路径常量
  io.py                         JSONL 读写、token 累计
  generate.py                   模拟问题生成（配额、去重、补造）
  clean.py                      规则清洗 + LLM 纠错 + 归一化去重
  label.py                      LLM 预标（批量、校验、断点续跑）
  review.py                     抽审抽样导出、纠偏合并、错例复核合并
  split.py                      多标签迭代式分层 80/10/10
  augment.py                    同义词替换 + 句式微调（只扩训练集）
  train.py                      transformers Trainer 全参微调 + 早停 + 训练曲线
  export_onnx.py                导出 ONNX + labels.json + PyTorch/ORT 一致性校验
  evaluate.py                   测试集指标、每类混淆矩阵、跨类混淆、报告生成
scripts/topic_data.py           数据四步 + 抽审 CLI：collect / generate / clean / label / spotcheck / split / augment
scripts/apply_topic_review.py   合并抽审纠偏（默认）/ 错例复核（--errors）
scripts/train_topic_classifier.py
scripts/export_topic_classifier.py
scripts/evaluate_topic_classifier.py
scripts/classify_topics.py      手动批量归类 CLI（--all / --limit）
eval/run_ch10_eval.py           验收脚本：data / metrics / multi-label / batch
static/topics.html              /admin/topics 主题分布页（Vibe Coding）
sql/07_schema.sql               topic_classifications（用户提供的 DDL 原样落盘）
data/topic/                     所有离线产物（data/ 已 gitignore，不进 git）
```

依赖方向：`app.topics.*` 不 import `topic_ml`；`topic_ml` 只在离线脚本里被 import；`app/routers/` 不被下层 import；推理服务不连 DB、不 import `app.repositories` / `app.agent` / `app.rag` / `app.flywheel`；主应用不加载 ONNX 模型，只经 HTTP 调 9103。

### 4.2 数据流

```
[离线]
low_confidence_questions ──collect──▶ raw_real.jsonl ─┐
LLM 照 17 类表造题 ──────generate──▶ raw_synthetic.jsonl ─┤
验收种子（6 条手写） ─────────────────────────────────┤
                                                       ▼ clean
                              cleaned.jsonl（规则脱敏+格式，LLM 纠错，精确去重）
                                                       ▼ label（LLM 预标）
                              labeled.jsonl（labels = 预标）──spotcheck──▶ spotcheck.md
                                                       ▼ apply_topic_review（人工纠偏）
                              labeled.jsonl（最终标签）──split──▶ splits/{train,val,test}.jsonl
                                                                   │ augment（只读 train）
                                                                   ▼
                                                splits/train_augmented.jsonl
                                                                   ▼ train + export
                              data/topic/model/{best/, model.onnx, tokenizer/, labels.json}
                                                                   ▼ evaluate
                              eval/reports/<date>-ch10-topic-classifier.md + 错例清单

[运行时旁路]
低置信度问题池 ──TopicWorker(每 30s，未归类 ≥ 10)──┐
问题池 ──classify_topics --all（手动/验收）───────┤
                                                   ▼ classify_pending
                          POST 127.0.0.1:9103/classify（ONNX CPU）
                                                   ▼ upsert
                                       topic_classifications
                                                   ▼ GET /api/topics/distribution
                                           /admin/topics 主题分布页
```

## 5. 17 类权威类目表（唯一来源 `app/topics/taxonomy.py`）

顺序固定如下（`TAXONOMY` 元组 17 项，每项含 `name` 与 `boundary` 一句边界说明）：

| # | 类目 | 边界说明 |
|---|---|---|
| 1 | 退换货 | 提出退货、换货或退款诉求（含「不想买了」「买错了」「七天无理由」）；字面有退/换/退款诉求就打，同时提到尺码、质量等原因也照打 |
| 2 | 物流 | 发货时间、快递公司、配送方式、物流轨迹、派送、签收状态；只管「货怎么走」，费用归运费；退换货语境里顺带说「还没签收」不算物流诉求 |
| 3 | 尺码 | 尺码表、选码建议、偏大偏小、合不合身、买大了/买小了；字面出现大小/码数问题就打，即使同时要退货 |
| 4 | 发票 | 开票、发票类型、抬头税号、补开/换开、电子发票、专票 |
| 5 | 质量问题 | 收到的商品破损、瑕疵、变质、少件、发错货、与描述不符、过期；诉求是「修/保修」时归保修维修 |
| 6 | 运费 | 运费/邮费/快递费、包邮吗、退货运费谁承担、运费怎么算；只管「钱」，物流走向归物流 |
| 7 | 优惠活动 | 优惠券、满减、折扣、促销活动、以旧换新、活动规则；买贵了补差价归价保 |
| 8 | 价保 | 买后降价、申请保价/补差价（价格保护）；与优惠活动分开：价保是补差价，优惠活动是券和满减 |
| 9 | 支付 | 支付方式（花呗、分期、微信、支付宝、数字人民币、货到付款）、支付失败、扣款问题 |
| 10 | 订单修改 | 改地址/收货人/电话、改订单里的颜色尺码、取消订单、合并或拆单 |
| 11 | 库存补货 | 有没有货、是否在售（「你们有卖 X 吗」）、缺货、断码、什么时候补货/到货 |
| 12 | 商品信息 | 参数、规格、型号、功能、材质、价格、保质期、适用对象、有什么产品；问「有没有 5kg 装」归这里，问「有没有货/何时到」归库存补货 |
| 13 | 保修维修 | 保修期限/范围、申请维修/返修/送修、过保维修；「坏了能不能修/保修」归这里，收到即坏/破损归质量问题 |
| 14 | 账号 | 注册、登录、密码、换绑手机、实名认证、账号冻结/注销 |
| 15 | 会员积分 | 会员等级与权益、积分获取、积分兑换、积分抵扣（「积分能抵运费吗」同时打运费） |
| 16 | 评价 | 晒单、评价、追评、差评、修改评价、评价有礼 |
| 17 | 其他 | 以上 16 类都不涉及的诉求（闲聊、站外问题、纯问候）；只要命中任一具体类目就不打其他 |

**硬规则**（`taxonomy.validate_labels(labels)` 与 Prompt 共用）：

1. 标签非空，全部必须是 17 类之一，去重后按上表顺序规范化（`sort_labels`）。
2. 多标签：句子**字面提到几个诉求就打几个标签**，一个不多一个不少。「买大了想退」= 尺码 + 退换货；「积分能抵运费吗」= 会员积分 + 运费；「收到就碎了想退货，运费谁出」= 质量问题 + 退换货 + 运费。
3. 「其他」只能**单独出现**：只要命中任一具体类目就不得包含「其他」；违规预标视为非法。
4. 四条近邻边界（用户点名）：修归保修维修、退归退换货；运费管钱、物流管货；价保是补差价、优惠活动是券和满减。

`taxonomy.py` 同时提供 `LABELS`（17 个名字按序）、`to_multihot(labels) -> list[float]`、`from_probs(probs, threshold)` 后处理共用的纯函数规则与 `predict_labels(probabilities, threshold=0.5)`（见 §8.2）。

## 6. 数据处理四步与标注

### 6.1 语料来源

#### 真实问题（`scripts/topic_data.py collect`）

- 从 `low_confidence_questions` **全表**捞（不按 `matched_review_id` 过滤——所有入池问题都是知识缺口信号），`SELECT id, source, raw_question, created_at ORDER BY id`。
- 落 `data/topic/raw_real.jsonl`：`{id: "real-<db_id>", db_id, source, raw_text, created_at}`。
- 真实池现状（2026-12-20）：84 行去重后约 21 条不重复原话，大量重复（「邮费是多少」×15 等）且含站外闲聊（「今天天气怎么样」「能帮我写一段 Python 代码吗」「你们老板是谁」→ 其他）。**这些原话一条不丢，重复在清洗步按归一化文本去重**；真实问题优先于模拟问题。

#### 模拟问题（`scripts/topic_data.py generate`）

用现有 LLM（`get_chat_model()`）照完整 17 类边界表造，配额：

| 桶 | 数量 | 说明 |
|---|---|---|
| 单标签 | 17 类 × 50 = 850 | 每类 2 批 × 25 条；生成后与已有文本去重，不足配额补造（最多 3 轮） |
| 多标签 | 200 | 2–3 个诉求混在一句；确定性排好标签组合配额，保证每类在多标签里都出现；重点组合：退换货+尺码、退换货+质量问题、会员积分+运费、价保+优惠活动、发票+退换货、订单修改+物流、保修维修+质量问题 |
| 边界硬例 | 50 | 专打易混对：修/退、运费/物流、价保/优惠活动、商品信息/库存补货、质量问题/保修维修、账号/会员积分、退换货/质量问题 |

- 生成 Prompt（`app/prompts/topic.py`）：system 放 17 类边界表 + 多标签规则 + 自然口语要求（5–40 字、长短语气多样、像真实买家、不写 PII、不同句之间不重复）；user 给配额桶说明。结构化输出每批 25 条问题字符串（只出问题，不出标签）。
- 落 `data/topic/raw_synthetic.jsonl`：`{id: "syn-0001", text, bucket, hint_labels}`。`bucket`/`hint_labels` 只作**配额来源与 QA 对照**，**不当最终标签**——标签统一由 §6.4 预标得出；预标与配额桶不一致记入 QA 统计（不丢弃、供抽审参考）。

#### 验收种子（手写，只进测试集）

6 条多诉求 / 边界短句（`topic_ml/paths.py` 或 `topic_ml/split.py` 常量，`id` 为 `acc-01`…`acc-06`，`origin="acceptance"`）：

| id | 文本 | 金标 |
|---|---|---|
| acc-01 | 买大了想退 | 尺码, 退换货 |
| acc-02 | 请问发票能补开吗，顺便帮我把收货地址也改一下 | 发票, 订单修改 |
| acc-03 | 邮费太贵了，会员积分能不能抵运费 | 运费, 会员积分 |
| acc-04 | 买了才三天就降价了，优惠券还能用吗，能补差价吗 | 价保, 优惠活动 |
| acc-05 | 收到的杯子碎了想退货，运费谁出 | 质量问题, 退换货, 运费 |
| acc-06 | 这个什么时候补货？有 5kg 装吗？ | 库存补货, 商品信息 |

它们直接以最终标签进入语料，**强制分到 test 集，不参与训练、验证与数据增强**。

合计：21 真实 + 1100 模拟 + 6 验收种子 ≈ **1127 条**。

### 6.2 清洗（`scripts/topic_data.py clean`）

两层，确定性规则是地基，LLM 只做错别字美容：

1. **确定性规则 `app/topics/text_clean.py::clean_rules(text)`**（离线与服务推理前共用同一函数）：
   - 脱敏：手机号（`1[3-9]\d{9}`）→ `[手机号]`；身份证号（18 位，末位可 X）→ `[身份证号]`；邮箱 → `[邮箱]`；银行卡号（16–19 位连续数字，避免与手机号重叠先判手机号）→ `[银行卡号]`；订单号（「订单」后的 4+ 位数字，或独立 ≥6 位连续数字）→ `[订单号]`。
   - 格式：去零宽字符（`\u200b-\u200d\ufeff`）、全角字母数字转半角、连续空白（含换行）合并为单空格、去首尾空白。
   - 幂等：`clean_rules(clean_rules(x)) == clean_rules(x)`。
2. **LLM 纠错 `topic_ml/clean.py`**（仅离线）：每批 20 条，Prompt 严格约束「只改错别字和明显格式问题，不改意思、不增删诉求、不补全、没毛病原样返回」，结构化输出 `{items: [{id, text}]}`；校验 id 齐全、非空、长度合理；失败/异常/返回空 → 该条退回第 1 层规则结果，不丢样本、不阻断。
3. **去重**：按归一化键（去空白与标点、转小写）精确去重；优先级 real > acceptance > synthetic（保留先出现者）；空文本丢弃；去重统计写 `data/topic/clean_summary.json`（各 origin 原始数 / 保留数 / 去重丢弃数）。
4. 每条保留 `raw_text`（原始）与 `text`（清洗后），可追溯。落 `data/topic/cleaned.jsonl`：`{id, origin, raw_text, text, bucket?, hint_labels?}`。

训练文本与线上推理文本都过同一个 `clean_rules` 规则层，线上 `[订单号]` 占位符与训练一致，无分布漂移。

### 6.3 标签预标（`scripts/topic_data.py label`）

- Prompt（`app/prompts/topic.py`）：system 放 17 类边界表 + 三条硬规则（多标签字面诉求、其他只单独出现、四条近邻边界）+ 三个示例（「买大了想退」→ 尺码,退换货；「积分能抵运费吗」→ 会员积分,运费；「订单 1001 能退吗？……还没签收，想退货退款」→ 退换货）。要求只输出标签，不输出理由。
- 结构化输出：`TopicPrelabelBatch {items: [{id: str, labels: list[str]}]}`，每批 15 条，异步并发 4–6（信号量）。
- 校验：id 齐全且不重复；`taxonomy.validate_labels(labels)` 合法（非法 → 整批重试一次 → 仍失败则拆成单条重试 → 仍失败记 `data/topic/label_errors.jsonl`）。
- **断点续跑**：`labeled.jsonl` 已有预标的 id 跳过；有失败条目时已成功的先落盘，CLI 以非 0 退出，重跑只补失败 id；全部成功才退出 0。
- 预标结果写入 `data/topic/labeled.jsonl`：`{id, origin, text, prelabels, labels, bucket?, hint_labels?, corrected: false}`（此时 `labels = prelabels`）。
- QA 统计：`data/topic/label_qa.json` 记录 `hint_labels` 与预标不一致的条数/明细（只做观察，不自动改）。

### 6.4 人工抽审（`scripts/topic_data.py spotcheck` + `scripts/apply_topic_review.py`）

- 抽样：固定 seed 42 确定性抽 **40 条**，分层保证：17 类每类至少 1 条、多标签 ≥ 10 条、边界硬例 ≥ 8 条、真实问题尽量覆盖（若某维度与前面冲突按「每类至少 1 条 → 多标签 → 真实 → 边界」优先补足 40）。
- 导出 `data/topic/spotcheck.md`：标题 + 抽审说明（没写的 id 视为确认原预标；纠偏写在 corrections JSON 里）+ 40 行表格（id / 来源 / 问题 / LLM 预标）+ 17 类边界表附录。
- 导出 `data/topic/spotcheck_corrections.json`：初始内容 `{}`；用户只需写要纠的条目：`{"<id>": ["尺码", "退换货"]}`。
- `uv run python -m scripts.apply_topic_review`：
  - 校验：id 必须在抽样 40 条之内；标签合法（`taxonomy.validate_labels`）；违规报错且不写文件。
  - 合并：更新 `labeled.jsonl` 对应条目的 `labels`、置 `corrected: true`；生成 `data/topic/spotcheck_report.json`：`{sampled: 40, corrected: k, agreement_rate: (40-k)/40, corrections: {...}, corrected_ids: [...], applied_at}`。
  - 幂等：重复执行基于预标重新合并，结果一致。
- 一致率写入最终评估报告；**抽审表导出后停下来等用户确认/纠偏**，由用户决定 corrections 内容，不替用户确认。

### 6.5 分层抽样（`scripts/topic_data.py split`）

- 多标签迭代式分层，自实现（不引新依赖），seed 42：
  - 目标：train/val/test = 80/10/10（取整保证总和不丢样本：val = round(0.1·N)，test = round(0.1·N)，train = 其余）。
  - 算法：按标签稀有度从高到低遍历；每个样本按「它所含标签在各 split 的当前缺口」贪心分配到缺口最大（按目标比例归一）的 split；含多个标签时取各标签缺口的平均。
  - 验收种子（acc-*）强制 `split = test`，不参与抽样分配。
- 校验硬条件（不满足直接报错，不产出 splits）：三份两两无文本交集；17 类在三份里全部出现；每类在 val / test 的占比与该类总数之比与 10% 偏差 ≤ 5 个百分点（小类至少 1 条）；总占比 80/10/10 偏差 ≤ 2 个百分点；同一输入重复运行结果逐字节一致。
- 落 `data/topic/splits/{train,val,test}.jsonl`（字段同 labeled.jsonl 加 `split`）与 `data/topic/split_summary.json`（总条数、各 split 条数、每类 × 各 split 计数）。
- 切完即冻结：之后增强只读 train，val/test 不再改动。

### 6.6 数据增强（`scripts/topic_data.py augment`，只扩训练集）

规则式、确定性（seed 42）、不调 LLM、标签保证不变：

1. **同义词替换**：领域同义词表（≥ 60 组，按主题整理：退货/退掉/退回去/退一下、换货/换一个/调换、运费/邮费/快递费、发票/开票/票据、优惠券/券/代金券、降价/便宜了/跌价、补货/到货/有货、尺码/码数/大小、快递/物流/包裹、保修/质保/维修、积分/……、支付/付款、评价/评论/晒单、账号/账户、订单/单子 等）。每条最多替换一处；只替换词表内的词，不改写其它内容；替换后文本若与原词无变化则跳过该条规则。
2. **句式微调**（确定性模板，命中才应用其一）：
   - 加礼貌前缀：「请问……」「你好，……」；去已有的「请问/你好」前缀
   - 加问句尾巴：「……呢？」「……可以吗？」「……怎么弄？」；去已有尾巴
   - 「我想 X」→「能不能 X」/「可以 X 吗」；「我要 X」→「想 X」
   - 简单语序调整：「因为 X，所以 Y」→「X，所以 Y」、「X，想 Y」保持不变（只做可证明不改语义的规则）
3. 每条训练样本确定性地产 1 条变体（保证与原句不同），用「替换族 + 模板族」两组 RNG 组合；变体归一化键与 train/val/test 任何已有文本碰撞则丢弃该变体。
4. 只读 `splits/train.jsonl`，写 `data/topic/splits/train_augmented.jsonl`：`{id: "aug-<原id>", augmented_from, text, labels}`；`splits/train.jsonl` / `val.jsonl` / `test.jsonl` 字节不变。
5. 训练集 = `train.jsonl`（~897）+ `train_augmented.jsonl`（~890）= **约 1790 条**；`data/topic/augment_summary.json` 记生成/跳过/碰撞丢弃数。

### 6.7 数据落盘总览（`data/topic/`，不进 git）

```
raw_real.jsonl  raw_synthetic.jsonl  cleaned.jsonl  clean_summary.json
labeled.jsonl   label_qa.json  label_errors.jsonl
spotcheck.md  spotcheck_corrections.json  spotcheck_report.json
splits/{train,val,test,train_augmented}.jsonl  split_summary.json  augment_summary.json
model/{best/, train_history.json, model.onnx, tokenizer/, labels.json, export_report.json}
eval/{error_review.md, error_review_corrections.json, error_review_report.json}
```

## 7. 训练

### 7.1 基座与输入

- 基座：`hfl/chinese-roberta-wwm-ext`。`scripts/train_topic_classifier.py --download-base` 用 `huggingface_hub`（`HF_ENDPOINT=https://hf-mirror.com`）拉取到 `data/topic/base_model/`；已存在则跳过下载。`--base-model` 默认 `data/topic/base_model`。
- 模型：`AutoModelForSequenceClassification.from_pretrained(base, num_labels=17, problem_type="multi_label_classification")`；标签顺序 = `taxonomy.LABELS`；标签编码为 17 维 multi-hot float。
- 输入：`text` 字段（清洗后文本），`max_length=128`，padding/truncation。
- 数据：训练 = `splits/train.jsonl` + `splits/train_augmented.jsonl`；验证 = `splits/val.jsonl`；**测试集训练全程不读**（脚本只加载 train/val 文件）。
  - 执行期补充（见 §16）：训练前对多标签样本做 `--multi-replicate 2` 过采样（每条多标签样本额外复制 1 份、id 加 `dup1-` 前缀；不改 split 文件），本机训练集 901+901+422 = **2224 条**。

### 7.2 全参微调与正则化

- 全部参数参与更新（**不用 LoRA / QLoRA**）；CUDA + fp16（`--fp16`，CUDA 不可用时报错或显式 `--no-fp16`），seed 42（`set_seed`）。
- 默认超参（可用 CLI 覆盖）：
  - `learning_rate=2e-5`、`per_device_train_batch_size=32`、`per_device_eval_batch_size=64`、`num_train_epochs=8`
  - `warmup_ratio=0.1`、`weight_decay=0.01`
  - 保留 RoBERTa 预训练 dropout（hidden/attention 0.1）
  - 执行期修订（见 §16）：transformers 5.22 已无 `warmup_ratio` 字段 → 换算
    `warmup_steps = max(1, round(warmup_ratio × ceil(train/batch) × epochs))`（本机 56）并记入 `training_args.json`
- 评估与早停：
  - 每 epoch 末在验证集评一次 `f1_macro`（阈值 0.5 + 后处理规则，见 §7.3）；`metric_for_best_model="f1_macro"`、`greater_is_better=True`
  - `EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.001)`
  - `load_best_model_at_end=True`、`save_strategy="epoch"`、`eval_strategy="epoch"`（以 5.22 实测为准）、`save_total_limit=2`
  - 最优 checkpoint 落 `data/topic/model/best/`
- 训练留痕：每 epoch 的 `epoch / train_loss / val_loss / val_micro_f1 / val_macro_f1` 写 `data/topic/model/train_history.json`（从 Trainer log_history 整理 + 自算验证指标）；同时记录实际生效的超参 `training_args.json`。曲线数据进评估报告。

### 7.3 预测后处理（训练验证、评测、服务共用）

`app/topics/taxonomy.py::predict_labels(probabilities: dict[str, float], threshold: float = 0.5) -> list[str]`：

> 执行期修订（见 §16）：线上/评测使用的阈值来自 `labels.json`，由**验证集**网格（0.15–0.60 步长 0.05）按 macro-F1 选出（本机 **0.2**），函数默认参数 0.5 仅作缺省。

1. 取 `prob >= threshold` 的类目（按 17 类顺序）。
2. 若为空 → 取概率最高的 1 个类目（保证任何问题至少有 1 个主题）。
3. 若集合里含「其他」且还有任何具体类目 → 去掉「其他」。
4. 返回按 taxonomy 顺序排好的标签列表。

训练验证的 `compute_metrics`、评测脚本与推理服务都调用同一个函数，不各写一份。

## 8. 推理服务与旁路批处理

### 8.1 导出成 ONNX（`scripts/export_topic_classifier.py`）

- 输入：`data/topic/model/best/`（HF checkpoint）+ `data/topic/model/tokenizer/`。
- 导出：包装 `nn.Module` 只返回 `logits`；`torch.onnx.export(..., opset_version=17, input_names=[...], output_names=["logits"], dynamic_axes=...)`——序列长度与 batch 维动态，输入包含 tokenizer 实际输出的字段（`input_ids` / `attention_mask`；RoBERTa 需要时含 `token_type_ids`）；落 `data/topic/model/model.onnx`。
- `data/topic/model/tokenizer/` 由 `tokenizer.save_pretrained` 保存；`labels.json`：
  ```json
  {
    "labels": ["退换货", "物流", "...17 项按序"],
    "threshold": 0.2,
    "max_length": 128,
    "base_model": "hfl/chinese-roberta-wwm-ext",
    "created_at": "...",
    "val_metrics": {"f1_macro": 0.9223, "f1_micro": 0.9220, "epoch": 6}
  }
  ```
  （上例为 2026-12-21 本机实际导出值：`threshold` 为验证集网格校准结果 0.2，`val_metrics` 为训练早停时验证集在 0.5 阈值下的最优指标；校准网格分数记在 `export_report.json`。）
  ```
- **导出校验**：对验证集前 10 条，PyTorch 与 ONNX Runtime CPU 推理对比，logits 最大绝对误差 `< 1e-3`；`labels.json.labels` 与 `taxonomy.LABELS` 逐一相等；打印 CPU 单条/批量延迟；结果写 `data/topic/model/export_report.json`。
- 若 `torch.onnx.export` 与 transformers 5.22 / torch 2.14 不兼容，**停下来问用户**，不擅自改方案 B。

### 8.2 推理服务 `app/topics/service.py`（独立进程）

- 启动：`uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103`
- `create_app(classifier=None) -> FastAPI`；模块级 `app = create_app()`。lifespan：若未注入 `classifier`，从 `settings.topic_model_dir` 加载 `OnnxTopicClassifier`（`app/topics/classifier.py`：`onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` + `tokenizer` + `labels.json`）；目录/文件缺失或 labels 与 `taxonomy.LABELS` 不一致 → **启动失败**（明确错误信息），不静默降级。测试用 `create_app(FakeClassifier())` 不碰真模型文件。
- `GET /health` → `{"status": "ok", "model_loaded": true, "labels": 17, "threshold": 0.2}`（threshold 取自 `labels.json` 的校准值）。
- `POST /classify`：
  - 请求 `{"texts": ["..."]}`；校验：1–64 条、单条去空白后非空、≤ 512 字符；违规 → 400 `{"detail": "..."}`（空列表 / 为空 / 超长 / 超批各有明确文案）。
  - 处理：每条先过 `text_clean.clean_rules` → tokenizer 批量编码（`truncation=True, max_length=labels.json.max_length, padding=True`）→ 在 `asyncio.to_thread` 中加 `threading.Lock` 执行 `session.run`（CPU 推理不阻塞事件循环）→ sigmoid 得 17 类概率 → `predict_labels(probs, threshold)`。
  - 响应：`{"results": [{"labels": ["尺码", "退换货"], "probabilities": {"退换货": 0.97, "...": 0.01}}]}`，`labels` 按 17 类顺序，`probabilities` 含全部 17 类（保留 4 位小数）。

### 8.3 批处理：客户端 + batch + TopicWorker + CLI

- `app/topics/client.py`：`TopicClient(base_url=settings.topics_service_url, timeout=settings.topics_service_timeout_seconds)`，`async def classify(texts: list[str]) -> list[list[str]]`；连接失败、超时、非 200、返回条数不等于入参条数、`results` 缺字段 → 抛 `TopicServiceError`。
- `app/topics/batch.py`：`async def classify_pending(session_factory, client, *, limit) -> tuple[int, int]`：
  1. 仓储 `list_unclassified(limit)` 捞低置信度问题（按 id 升序）；
  2. 空 → 返回 `(0, 0)`；
  3. `client.classify([row.raw_question ...])`（服务内部做规则清洗）；
  4. 每个返回标签列表过 `taxonomy.validate_labels`（非法 → 抛错不写库，保持可重试）；
  5. `upsert_classifications([(row.id, labels) ...])`；
  6. 返回 `(本批写入条数, count_unclassified())`。
- `app/topics/worker.py`：`TopicWorker(session_factory, client_factory, *, poll_interval, batch_min_size, batch_size)`：
  - 与 `FlywheelWorker` 同款结构：每次循环先 `await asyncio.sleep(poll_interval)` 再查 `count_unclassified()`；**≥ `batch_min_size` 才**调 `classify_pending(limit=batch_size)`；成功 log info；服务异常/DB 异常只 log warning 继续下轮（行保持未归类，下轮自然重试）；`start()/stop()` 幂等；`stop()` 取消并等待 task。
- `app/main.py`：
  - `include_router(topics.router)`；`GET /admin/topics` 返回 `static/topics.html`；
  - `lifespan`：`settings.topics_enabled` 为真时创建并 `start()` `TopicWorker`（`client_factory=lambda: TopicClient()`）；在关停 `finally` 中与飞轮 worker、评估定时器同一批最先停（`flywheel_worker.stop()` → `topic_worker.stop()` → `eval_scheduler.stop()`），绝不在 `engine.dispose()` 之后；
  - `/api/chat`、`app/agent/*`、`app/tools/*` **不 import 也不调用** `app.topics.*`。
- CLI `scripts/classify_topics.py`：
  - `uv run python -m scripts.classify_topics --all`：循环 `classify_pending(limit=topics_batch_size)` 直到 `(0, _)`，把所有未归类问题跑完（忽略 10 条门槛）；
  - 不带 `--all`：只跑一批（`--limit N`，默认 `settings.topics_batch_size`）；
  - `--service-url` 覆盖地址；每批打印进度，结束打印 `classified=N remaining=M`；服务异常打印错误并退出码 1；`sys.stdout.reconfigure(encoding="utf-8")`（Windows GBK 坑）。
  - 与 TopicWorker 共用 `classify_pending`，行为一致。

## 9. 数据库

### 9.1 DDL `sql/07_schema.sql`

用户提供的 DDL 原样落盘（已含 `SET NAMES utf8mb4;`）：

```sql
-- ch10 · 模型微调 · 建表 DDL
-- 本章新建:topic_classifications(微调分类器旁路批量归类结果)
-- 低置信度问题攒够一批,分类器归一次类,结果落这张表喂给飞轮后台看主题分布
-- 实时对话主链路不写这张表
SET NAMES utf8mb4;

CREATE TABLE topic_classifications (
  id            BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  question_id   BIGINT UNSIGNED NOT NULL                COMMENT '归类的问题,指向 low_confidence_questions.id',
  labels        JSON            NOT NULL                COMMENT '多标签,17 类权威类目里命中的若干个',
  classified_at DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '归类时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_question_id (question_id),
  CONSTRAINT fk_topic_question FOREIGN KEY (question_id) REFERENCES low_confidence_questions (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='主题分类结果';
```

人工应用到 MySQL（`--default-character-set=utf8mb4`）；不改 `low_confidence_questions`。

### 9.2 ORM `app/models.py::TopicClassification`

- `id`（`BIGINT_ID` 自增主键）、`question_id`（`BIGINT_ID`，FK → `low_confidence_questions.id`，非空）、`labels`（`JSON`，非空）、`classified_at`（`DateTime`，`server_default=func.now()`）。
- 唯一索引：`Index("idx_topic_classifications_question_id", "question_id", unique=True)`（SQLite 索引名全局唯一，避开 `uk_question_id` 等短名冲突；MySQL 真身以 DDL `uk_question_id` 为准）。

### 9.3 仓储 `app/repositories/topic_classifications.py`

一个函数一个完整短事务，写函数自带 commit：

- `list_unclassified(session, limit=64) -> list[LowConfidenceQuestion]`：`NOT EXISTS (SELECT 1 FROM topic_classifications WHERE question_id = low_confidence_questions.id)`，按 id 升序取 limit。
- `count_unclassified(session) -> int`。
- `upsert_classifications(session, rows: list[tuple[int, list[str]]]) -> int`：每条先 `taxonomy.validate_labels`（非法抛 `ValueError`，不写任何行）并 `sort_labels`；同一事务内查已存在行 → 更新 `labels` 与 `classified_at=func.now()`，不存在则插入；按 `question_id` 幂等；返回写入条数。
- `distribution(session) -> dict`：查全部 `labels` 列（按 taxonomy 顺序统计，一条多标签在多个类目各计一次）；返回 `{"total_classified": N, "unclassified": M, "counts": {label: n, ...17 类}}`。

## 10. 分布 API 与主题分布页

### 10.1 `app/routers/topics.py`

`GET /api/topics/distribution`：

```json
{
  "total_classified": 84,
  "unclassified": 0,
  "items": [
    {"label": "退换货", "count": 23, "ratio": 0.2738},
    {"label": "物流", "count": 12, "ratio": 0.1429}
  ]
}
```

- `items` 按 17 类权威顺序输出（前端自行按 count 降序展示）；`ratio = round(count / total_classified, 4)`，`total_classified = 0` 时 `ratio = 0.0`。
- DB 异常 → 503 `{"detail": "数据库暂时不可用，请稍后重试"}`（沿用 `review.py` 口径）。

### 10.2 `/admin/topics` 主题分布页（`static/topics.html`，**Vibe Coding**）

前端不套 brainstorm / TDD / code review，按用户描述的效果直接改。首版效果：

- 与 `admin.html` 同一套暖纸色风格（同一组 CSS 变量）；页头「Mew 客服 · 主题分布」+ 「返回审核后台」链接；`/admin` 页头加「主题分布」链接。
- 顶部统计：已归类 N 条 / 待归类 M 条 / 说明文字「一条问题可命中多个类目，占比之和可超过 100%」。
- 主体：17 类横向柱状图，**按数量降序**；每行 = 类目名 + 纯 CSS/SVG 柱（长度按最大值归一）+ 数量 + 占已归类条数的百分比；数量为 0 的类目也列出但弱化显示。
- 空态（已归类 0 条）：提示先跑 `uv run python -m scripts.classify_topics --all`；加载失败/非 200 显示错误信息不白屏；右上「刷新」按钮重新拉 `/api/topics/distribution`。
- 不引任何外部 JS/CSS/字体。

## 11. 配置项（`app/config.py` 与 `.env.example` 同步）

| 配置项 | 环境变量 | 默认值 | 说明 |
|---|---|---|---|
| `topics_enabled` | `TOPICS_ENABLED` | `true` | 主应用是否起 TopicWorker |
| `topics_poll_interval_seconds` | `TOPICS_POLL_INTERVAL_SECONDS` | `30.0` | 轮询间隔（秒） |
| `topics_batch_min_size` | `TOPICS_BATCH_MIN_SIZE` | `10` | 「攒够一批」门槛 |
| `topics_batch_size` | `TOPICS_BATCH_SIZE` | `64` | 单批上限（= 推理服务单请求上限） |
| `topics_service_url` | `TOPICS_SERVICE_URL` | `http://127.0.0.1:9103` | 推理服务地址 |
| `topics_service_timeout_seconds` | `TOPICS_SERVICE_TIMEOUT_SECONDS` | `15.0` | 调推理服务超时（秒） |
| `topic_model_dir` | `TOPIC_MODEL_DIR` | `data/topic/model` | 推理服务模型目录 |

新增 Python 依赖：`onnxruntime`（CPU 版）与 `huggingface_hub`（下载基座，通常随 transformers 附带）——若 `transformers` 已带则不重复声明；`torch`、`transformers`、`scikit-learn` 已在主依赖中。离线训练/导出脚本用到的依赖照常写进 `pyproject.toml`。

## 12. 测试约定

### 12.1 单元测试（`tests/`，不打上游、不连真库，SQLite）

| 文件 | 验什么 |
|---|---|
| `test_topics_taxonomy.py` | 17 类名称与顺序逐字匹配；边界说明非空；四条近邻边界关键词（修/保修维修、退/退换货、运费管钱/物流管货、价保补差价/优惠活动券满减）；`validate_labels`（空/非法/重复/其他与具体类目共存全拒绝）；`sort_labels` 按序；`predict_labels`（阈值、top-1 兜底、其他互斥）；`to_multihot` |
| `test_topics_text_clean.py` | 手机号/身份证/邮箱/银行卡/订单号脱敏；全角转半角、空白合并、零宽字符清理；幂等；中文不误伤；正常短句不变 |
| `test_topics_ml_data.py` | 归一化去重（real > acceptance > synthetic 优先）；清洗规则结果字段；造题输出解析与标签校验；迭代分层占比 + 三份里 17 类都出现 + 三份无交集 + seed 可复现 + 验收种子全在 test；增强只读 train、标签不变、确定性、不与任何 split 碰撞；多热向量 |
| `test_topics_service.py` | `create_app(FakeClassifier)`：`/health`、`/classify` 契约（17 类概率 + labels 顺序）、空列表/为空/超长/超批 400、先过 `clean_rules` 再进模型、后处理、模型目录缺失时启动报错（用空 tmp 目录） |
| `test_topics_repository.py` | SQLite：`list_unclassified`/`count_unclassified`；upsert 幂等、二次写入更新 `labels`、非法标签拒绝且不落行；`distribution` 多标签各计一次、空库全 0、顺序按 taxonomy |
| `test_topics_batch_worker.py` | `classify_pending` 成功写入并返回剩余数、空池 `(0,0)`、服务失败不写库、非法标签不写库；`TopicWorker` 未达门槛不调、达门槛归一批、服务挂了不崩且下轮重试、`stop()` 幂等 |
| `test_topics_router.py` | `GET /api/topics/distribution` 200 形状与 17 项顺序、`ratio` 计算、空库、DB 异常 503 |
| `test_topics_lifespan.py` | `topics_enabled=True` 时启动并关停在 `engine.dispose` 之前；`conftest` 新增 autouse `_no_ch10_background`（默认 `topics_enabled=False`，与 `_no_ch09_background` 同款） |
| `test_ch10_eval_data.py` | 6 条验收种子标签合法、含「买大了想退」→ 尺码 + 退换货 |

现有 761 个单测全部保持绿；新增后总数在收尾时同步进 `CLAUDE.md`。

### 12.2 非单测任务的验证（替代 TDD）

| 任务 | 验证方式 |
|---|---|
| 造题 / 清洗纠错 / 预标 Prompt | 真上游小批跑，人工看输出；`eval.run_ch10_eval --case data` 断言格式与配额 |
| 预标 + 抽审 | 40 条抽审表交用户确认/纠偏；`spotcheck_report.json` 记一致率 |
| 训练 / 导出 | 真机真跑；导出校验 logits 误差 `< 1e-3`；看 `train_history.json` 是否早停、有无过拟合 |
| 评测 + 错例复核 | 报告跑出来；前 ~20 条错例交用户判 `model_wrong` / `label_wrong`，结论写进报告 |

## 13. 评测与验收

### 13.1 评测脚本 `scripts/evaluate_topic_classifier.py`

- 加载 `data/topic/model/` 的 ONNX 模型（`OnnxTopicClassifier`，与线上服务同一类）→ 在 `splits/test.jsonl` 上预测（阈值与后处理同服务）→ 用 `sklearn.metrics` 算指标。
- 输出：
  1. 总览：`macro_f1`、`micro_f1`、`weighted_f1`、`subset_accuracy`（整句标签集合全对率）、`hamming_loss`、多标签子集（金标 ≥ 2 类）整句全对率；
  2. 每类指标表（17 行）：`support / TP / FP / FN / TN / precision / recall / f1`（`zero_division=0`）；
  3. 每类 2×2 混淆矩阵（17 个小表：行 = 金标 有/无，列 = 预测 有/无）；
  4. 跨类混淆 Top-10：`(金标 A, 预测 B)` 且 `A != B` 的配对计数（看近邻类是否被边界说明划开）；
  5. 错例清单：所有整句判错的测试样本按错误数降序（同数按置信度升序）取前 20 条，
     写 `data/topic/eval/error_review.md`（id / 问题 / 金标 / 预测 / 相关标签概率）与
     `error_review_corrections.json`（初始 `{}`，模板：`{"<id>": {"verdict": "model_wrong|label_wrong", "corrected_labels": [...]}}`）；
  6. 报告：`eval/reports/<YYYY-MM-DD>-ch10-topic-classifier.md`（进 git）——数据构成、训练曲线、测试集总览、每类指标、混淆矩阵、跨类混淆、抽审一致率、错例复核结论、验收结论；原始指标 JSON 写 `eval/results/ch10-topic-classifier.json`（gitignore）。
- 约定：**错例复核发现金标有误也不改测试集重算分数**——原始指标照报，标注质量问题只写入结论。

### 13.2 错例复核 `scripts/apply_topic_review.py --errors`

- 读 `data/topic/eval/error_review_corrections.json`：校验 id 属于错例清单、verdict 合法、`label_wrong` 必带合法 `corrected_labels`。
- 写 `data/topic/eval/error_review_report.json`：`{total_errors, reviewed, model_wrong, label_wrong, items: [...]}`。
- 刷新报告：重新跑一次 `scripts.evaluate_topic_classifier.py`（纯 CPU 推理、零上游、结果确定）——它**绝不覆盖已存在的 `error_review_corrections.json`**（只在不存在时生成模板），并读取 `error_review_report.json` 把「错例复核结论」段落写进 `eval/reports/<date>-ch10-topic-classifier.md`（不存在该文件时该段写「待人工复核」）。
- **执行到错例复核时停下来等用户判定**，不替用户判。

### 13.3 验收脚本 `eval/run_ch10_eval.py`

| case | 前置 | 断言 |
|---|---|---|
| `data` | 无（零上游） | `data/topic` 产物齐：语料总数与来源构成、17 类全覆盖、多标签条数 ≥ 200、`splits` 三份无交集且验收种子全在 test、增强只加在 train、`spotcheck_report.json` 存在且样本数 40 |
| `metrics` | 无（零上游） | `eval/results/ch10-topic-classifier.json` 与报告 md 存在；17 类每类有 precision/recall/f1；17 个混淆矩阵；`error_review_report.json` 存在；`spotcheck_report.json` 存在；打印总览与最弱 3 类 |
| `multi-label` | 推理服务在 `TOPICS_SERVICE_URL`（默认 `:9103`） | 把 6 条验收种子 POST `/classify`：`acc-01`「买大了想退」必须同时命中 `退换货` + `尺码`；每条至少命中 1 个金标且不出现「其他」；金标全中 ≥4/6 且命中 ≥2 个金标 ≥4/6（2026-12-21 用户确认修订；实测 5/6、5/6，acc-06 漏商品信息 0.07 已知）；逐条打印预测与概率 |
| `batch` | 推理服务 + 主应用 `http://localhost:8000` + MySQL | 子进程跑 `uv run python -m scripts.classify_topics --all` 退出码 0；`GET http://localhost:8000/api/topics/distribution` 返回 17 项、`unclassified == 0`、`total_classified` ≥ 1 且 `sum(count) >= total_classified`；`GET /admin/topics` 200 含「主题分布」；打印分布表；DB 断言 `topic_classifications` 行数 == `low_confidence_questions` 总行数（每条入池问题都有归类，且无孤儿行） |
| `all` | 以上全部 | 依次跑 `data` → `metrics` → `multi-label` → `batch`，任一失败退出码 1 |

### 13.4 验收命令（收尾交付）

```bash
uv run python -m scripts.topic_data collect
uv run python -m scripts.topic_data generate
uv run python -m scripts.topic_data clean
uv run python -m scripts.topic_data label
uv run python -m scripts.topic_data spotcheck
uv run python -m scripts.apply_topic_review
uv run python -m scripts.topic_data split
uv run python -m scripts.topic_data augment
uv run python -m scripts.train_topic_classifier --download-base
uv run python -m scripts.export_topic_classifier
uv run python -m scripts.evaluate_topic_classifier
uv run python -m scripts.apply_topic_review --errors
uv run python -m scripts.evaluate_topic_classifier   # 刷新错例复核结论进报告（不动已填纠偏文件）
uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103
uv run python -m scripts.classify_topics --all
uv run uvicorn app.main:app --port 8000
uv run python -m eval.run_ch10_eval --case data
uv run python -m eval.run_ch10_eval --case metrics
uv run python -m eval.run_ch10_eval --case multi-label
uv run python -m eval.run_ch10_eval --case batch
uv run pytest -q
```

## 14. 实施顺序

1. **基础**：分支 `ch10-topic-classifier`；`sql/07_schema.sql` 落盘并应用；`app/topics/taxonomy.py`、`app/topics/text_clean.py`、config 字段、`.env.example`、`onnxruntime` 依赖 + 单测。
2. **运行时**：`classifier.py`、`service.py`、`client.py`、仓储 `topic_classifications.py`、`batch.py`、`worker.py`、`routers/topics.py`、`main.py` 装配、`/admin/topics` 路由 + 单测。
3. **离线管道**：`app/prompts/topic.py`、`topic_ml/` 全模块、`scripts/topic_data.py`、`scripts/apply_topic_review.py` + 单测。
4. **真实跑数据**：collect → generate → clean → label → spotcheck（**停下来等用户抽审纠偏**）→ apply → split → augment；`--case data` 验证。
5. **训练与导出**：`scripts/train_topic_classifier.py`、`scripts/export_topic_classifier.py`；真机训练；ONNX 一致性校验。
6. **评测**：`scripts/evaluate_topic_classifier.py` 出报告；错例清单（**停下来等用户复核判定**）→ `apply_topic_review --errors` → 重跑一次 `evaluate_topic_classifier` 把复核结论刷新进报告。
7. **批处理与前端**：起推理服务 → `classify_topics --all` 归类存量真问题 → `static/topics.html`（Vibe Coding，用户描述效果迭代）→ 补 `eval/run_ch10_eval.py` → 跑 `multi-label` / `batch` 验收。
8. **收尾**：更新 `CLAUDE.md` / `README.md`；`dev-notes/ch10.md` 全程追记（每阶段四样：用户关键原话、关键产出、拒绝/纠偏、翻车返工，**不许收尾一次性补记**）；整分支 code review → 修复 → finish。

## 15. 风险与关键决策

### 15.1 风险与对策

| 风险 | 对策 |
|---|---|
| HuggingFace 直连超时 | 基座走 `hf-mirror.com` 镜像拉取到 `data/topic/base_model/` |
| ONNX 导出与 transformers 5.22 / torch 2.14 不兼容 | 导出失败即停下来问用户，不擅自换方案 B；导出后做 PyTorch/ORT logits 一致性校验 |
| 真实语料极少（去重 21 条） | 训练靠 1100 条模拟 + 规则增强；真实问题只作种子和分布补充；报告如实写明真实占比 |
| 测试集每类支持度 6–10 条，F1 有波动 | 迭代分层保证每类每份都出现；报告如实呈现，不预设硬阈值，不在测试集上调阈值/调参 |
| LLM 预标噪声 | 40 条人工抽审一致率留痕 + 错例人工复核；非法标签拒绝入数据集；金标有误也不改测试集重算 |
| 服务不可达 | Worker 只 warning、行保持未归类下轮重试；CLI 退出码 1；主链路完全不受影响 |
| 模拟语料过拟合 / 模板化 | 造题 Prompt 要求自然口语、长短语气多样；去重 + 边界硬例 + 规则增强；早停 + 权重衰减 + 验证 macro-F1 |

### 15.2 关键决策

| 决策 | 理由 |
|---|---|
| 17 类权威表放 `app/topics/taxonomy.py` 唯一来源 | 造题、预标、训练标签顺序、推理服务、API 与前端顺序全取它；加/改类目必须重训重导出，不允许第二份表 |
| 多标签用 17 个独立 sigmoid + BCEWithLogitsLoss | 类目不强互斥（「积分抵运费」同时命中两类）；17 类组合数有限但 multi-label 更自然可扩展；评测按类算 P/R/F1 与混淆矩阵 |
| 「其他」只单独出现，推理后处理强刷 | 语义上「其他」是不属于任何具体类目；训练数据从不混出，推理时也加确定性保护，避免模型同时吐「其他 + 具体类」 |
| 无类目 ≥ 阈值时取 top-1 | 飞轮归类要求每条问题至少有一个主题，避免批量结果出现空标签 |
| 真实池全表捞、清洗后去重 | 重复行不会因为「量少」被丢弃但也不能重复计入权重；真实优先于模拟保留 |
| 生成只出问题、标签统一由预标得出 | 保证标注口径只有一套（大模型照术语表预标 + 人工抽审）；配额桶只作 QA 对照 |
| 清洗规则层 `text_clean` 离线与服务共用 | 训练文本含 `[订单号]` 等占位符，线上推理也过同一函数，避免分布漂移 |
| LLM 只做纠错与造题/预标，不做数据增强 | 规则式同义词/句式变换可复现、零成本、语义与标签可证明不变；LLM 改写可能悄悄增删诉求 |
| 自实现多标签迭代分层 | 不引入 `skmultilearn` 等新依赖；80/10/10 各类目比例可单测断言；seed 固定可复现 |
| 切分后冻结，增强只读 train 且避开所有 split 文本 | 防止增强变体泄漏进验证/测试集；val/test 逐字节不变可断言 |
| 评测走导出后的 ONNX + 与服务同一后处理代码 | 报告数字即部署行为；避免「PyTorch 评测 / ONNX 上线」两条路径漂移 |
| 训练存最优 checkpoint 并早停（patience 2） | 小数据易过拟合；验证 macro-F1 选模，测试集只在最终评测看一次 |
| 阈值只在验证集网格校准（0.2），不在测试集调阈值；多标签样本 2 倍过采样 | 固定 0.5 时验证集多标签次标签召回偏低（子集全对 0.714）；网格只搜验证集（0.5→0.9223、0.2→0.9425），过采样只加训练样本；阈值写 `labels.json` 可追溯可改；见 §16 |
| 推理服务独立进程 + ONNX Runtime CPU | 符合「挂在旁路」「实时主链路不调它」；CPU 不占 GPU、不抢重排/Ollama 显存；服务挂了不影响聊天 |
| TopicWorker 门槛 10 / 轮询 30s / 单批 64 | 「攒够一批归一次」；轮询间隔远大于聊天延迟，CPU 批量推理秒级完成；CLI 可手动无视门槛补跑 |
| 主应用不加载模型权重，只经 HTTP | 保持主进程轻量、解耦部署；TopicWorker 与 CLI 共用 `classify_pending` 保证行为一致 |
| 分布 API 返回 17 类全量 + 前端按数量降序 | 前端排序便于「哪类堆得多一眼看出」，API 保持权威顺序；空类目也展示但不混淆 |
| 前端 Vibe Coding | 用户明确要求前端不套 brainstorm / TDD / code review |

## 16. 执行期修订记录（2026-12-21，用户确认）

以下三处是执行/评审阶段基于**验证集证据**（不碰测试集）并经由用户确认后对前文的修订，
与正文冲突时以本节为准：

1. **全局阈值 0.5 → 验证集网格校准（0.2）**（修订 §7.3 / §8.1 / §8.2 / §15.2）
   - 固定 0.5 时验证集 macro-F1 0.9174（加过采样后 0.9223），多标签子集整句全对仅 0.714；
   - `export_onnx.calibrate_threshold` 只在 `splits/val.jsonl` 上网格（0.15–0.60 步长 0.05）
     按 macro-F1 选阈值：**0.2**（macro-F1 0.9425，多标签子集全对 0.786，hamming 0.0094）；
   - 选中值写 `labels.json.threshold` 与 `export_report.json.threshold_grid_macro_f1`；
     测试集全程只用于最终评测，不参与阈值/超参选择；想回 0.5 只需改 `labels.json` 重导出（不重训）。
2. **训练期多标签样本 2 倍过采样**（修订 §7.1 / §7.2）
   - `scripts/train_topic_classifier.py --multi-replicate` 默认 2：仅对多标签训练样本额外复制
     1 份（id 加 `dup1-` 前缀，只存在于内存训练列表，不改 `splits/*.jsonl`），单标签样本不复制；
   - 训练集 901 + 901 增强 + 422 复制 = 2224；验证集 macro-F1 0.9223@0.5 / 0.9425@0.2，
     多标签子集全对 0.714→0.786；`training_args.json` 记 `multi_replicate` 与 `train_size`。
3. **验收 3 口径修订（用户 2026-12-21 明确同意）**（修订 §1.1 第 3 行与 §13.3 `multi-label`）
   - 原文「6 条验收种子每条金标类目全部命中」严于用户原始验收标准「「买大了想退」这类多诉求
     句子，能同时命中多个类目」，且实测 `acc-06`「这个什么时候补货？有 5kg 装吗？」只命中
     `库存补货`（`商品信息` 0.07 < 0.2），已在人工错例复核中被用户判定为 `model_wrong`；
   - 修订为：`acc-01`「买大了想退」必须同时命中 `退换货` + `尺码`；每条至少命中 1 个金标且
     不出现「其他」；6 条中金标全中 ≥4 条且命中 ≥2 个金标 ≥4 条；`eval.run_ch10_eval --case multi-label`
     逐条打印实际 gold/pred/概率，不掩盖 `acc-06` 未全中；
   - 2026-12-21 实测：金标全中 **5/6**、命中 ≥2 个金标 **5/6**；测试集指标不变（macro-F1 0.9421，
     整句全对 0.8761，错例 14 条复核 14/14 `model_wrong`、0 `label_wrong`）。
