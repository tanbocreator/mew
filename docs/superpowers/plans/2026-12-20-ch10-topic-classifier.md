# ch10 · 多标签主题分类器实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给飞轮低置信度问题池装上多标签主题分类器：17 类权威类目表 + 四步数据管道 + LLM 预标与文件抽审 + RoBERTa-wwm-ext 全参微调 + ONNX CPU 推理服务 + 旁路批处理写 `topic_classifications` + `/admin/topics` 主题分布页。

**Architecture:** 离线 `topic_ml/` 读 MySQL 问题池与 LLM 模拟语料，清洗/预标/分层/增强后训练并导出 ONNX（`data/topic/model/`）；推理服务是独立 FastAPI 进程（`app/topics/service.py`，127.0.0.1:9103，ONNX Runtime CPU）；主应用只多一条旁路 `TopicWorker` 与手动 CLI，经 HTTP 调服务并 upsert `topic_classifications`；`GET /api/topics/distribution` 喂给 `/admin/topics` 柱状图。实时聊天链路零改动。

**Tech Stack:** Python 3.12、FastAPI、SQLAlchemy 2.x async（MySQL 生产 / SQLite 单测）、transformers 5.22.1 + torch 2.14.1+cu126（RTX 4060 8GB）、onnxruntime（CPUExecutionProvider）、scikit-learn、LangChain `with_structured_output`（造题/清洗/预标）、pytest/pytest-asyncio（STRICT）、零依赖手写前端。

**Spec:** `docs/superpowers/specs/2026-12-20-ch10-topic-classifier-design.md`（执行者必须同时读 spec 与本计划；冲突以 spec 为准）

## Global Constraints

- 技术栈定死：`hfl/chinese-roberta-wwm-ext` 全参微调（**不用 LoRA / QLoRA**）；推理服务 ONNX Runtime CPU 独立进程；**实时对话主链路不调用分类器**；embedding / 意图不微调。
- 17 类权威类目表唯一来源 `app/topics/taxonomy.py`；标签顺序、边界说明、`predict_labels` 后处理（阈值 0.5、top-1 兜底、「其他」只单独出现）训练/评测/服务共用，不许出现第二份。
- 脚本一律 `uv run python -m <module>`，禁止按路径运行；所有带输出的脚本末尾 `sys.stdout.reconfigure(encoding="utf-8")`（Windows GBK 坑）。
- 单测不打真上游、不连真库、不连真服务；`tests/conftest.py` 新增 autouse `_no_ch10_background` 默认 `topics_enabled=False`；`pytest-asyncio` STRICT，异步测试加 `@pytest.mark.asyncio`，异步 fixture 用 `@pytest_asyncio.fixture`。
- 不直接改 `main`（当前分支 `ch10-topic-classifier`）；`.env` 不进 git，改配置必须同步 `.env.example`；`data/` 已 gitignore，模型/语料/抽审文件不入库；`eval/results/` gitignore，`eval/reports/*.md` 入库。
- 涉及库/框架/API 用法先 Context7 查询再动手；`transformers` 5.22 的参数名以实测为准；**ONNX 导出若与 torch 2.14 / transformers 5.22 不兼容，停下问用户，不擅自换方案**。
- 基座下载走 `hf-mirror.com`（HuggingFace 直连超时），落 `data/topic/base_model/`。
- 人工闸口：抽审（Task 8）与错例复核（Task 11）必须停下来等用户确认/纠偏，**不替用户填 corrections**；错例复核发现金标错误也**不改测试集重算分数**。
- 前端 `static/topics.html` 与 `/admin` 链接用 **Vibe Coding**，不套 TDD / code review；其余任务照 TDD（纯 Prompt / 训练 / 评测任务用真实小批跑或真机验收替代 TDD，见各任务）。
- **每个任务结束**在 `dev-notes/ch10.md` 追加一段留痕（用户关键原话 / 关键产出 / 拒绝纠偏 / 翻车返工），与代码同一个 commit 或紧随其后的 docs commit，**不许收尾一次性补记**。

## Review Focus

1. **推理服务返回错/坏数据**：标签条数对不上、非法标签、服务超时/非 200 → `classify_pending` 不写任何一行、不抛穿 worker 循环，下轮自动重试（Task 4 测试）。
2. **清洗后为空或超限的输入**：只有零宽字符/空白/全角空格的文本、>512 字、>64 条 → 服务返 400 且不把空串喂给 tokenizer；正常文本过清洗后占位符一致（Task 3 测试）。
3. **抽审 corrections 文件写错**：未抽样 id、非法标签、「其他 + 具体类」共存、`corrected_labels` 缺失 → `apply_topic_review` 报错且**不修改** `labeled.jsonl` / 不写半截报告（Task 7 测试）。
4. **数据泄漏与类目缺失**：增强变体与 val/test 碰撞必须丢弃；分层后 17 类三份都出现；验收种子只能出现在 test；测试失败时不产出 splits（Task 7 测试）。
5. **后台任务生命周期**：worker 在服务挂掉/DB 异常时不退出循环；`TopicWorker.stop()` 幂等；lifespan 关停时在 `engine.dispose()` 之前停掉（Task 4 测试）。

---

## 文件结构

**新增**

```
sql/07_schema.sql                      topic_classifications DDL（原样落盘）
app/topics/__init__.py
app/topics/taxonomy.py                 17 类权威表 / validate_labels / sort_labels / predict_labels / to_multihot
app/topics/text_clean.py               mask_pii / normalize_format / clean_rules
app/topics/classifier.py               TopicModelError / ClassifierOutput / load_labels_metadata / OnnxTopicClassifier
app/topics/service.py                  create_app / app（/health、/classify）
app/topics/client.py                   TopicServiceError / TopicClient.classify
app/topics/batch.py                    classify_pending / classify_all_pending
app/topics/worker.py                   TopicWorker
app/repositories/topic_classifications.py
app/routers/topics.py                  GET /api/topics/distribution
app/prompts/topic.py                   造题/清洗/预标 Prompt + 结构化输出模型
topic_ml/__init__.py
topic_ml/paths.py                      data/topic 路径常量
topic_ml/io.py                         JSONL/JSON 读写
topic_ml/generate.py                   build_generation_buckets / generate_all
topic_ml/clean.py                      normalize_key / dedupe_records / clean_records
topic_ml/label.py                      prelabel_records
topic_ml/review.py                     抽审抽样/渲染/合并 + 错例复核合并/渲染
topic_ml/split.py                      ACCEPTANCE_SEEDS / stratified_split / validate_split / split_summary
topic_ml/augment.py                    SYNONYMS / augment_text / augment_training
topic_ml/metrics.py                    summary_scores / per_class_report / confusion_matrices / cross_confusions
topic_ml/train.py                      TopicDataset / compute_metrics / download_base_model / run_training
topic_ml/export_onnx.py                export_to_onnx / verify_parity
topic_ml/evaluate.py                   build_error_rows / render_* 报告渲染
scripts/topic_data.py                  collect / generate / clean / label / spotcheck / split / augment CLI
scripts/apply_topic_review.py          抽审纠偏合并（默认）/ 错例复核（--errors）
scripts/train_topic_classifier.py
scripts/export_topic_classifier.py
scripts/evaluate_topic_classifier.py
scripts/classify_topics.py
eval/run_ch10_eval.py
static/topics.html                     /admin/topics 主题分布页（Vibe Coding）
tests/test_topics_taxonomy.py
tests/test_topics_text_clean.py
tests/test_topics_repository.py
tests/test_topics_service.py
tests/test_topics_client.py
tests/test_topics_batch_worker.py
tests/test_topics_router.py
tests/test_topics_lifespan.py
tests/test_prompts_ch10.py
tests/test_topics_ml_data.py
tests/test_topics_ml_metrics.py
tests/test_topics_ml_evaluate.py
tests/test_ch10_eval_data.py
tests/test_frontend_topics.py
```

**修改**

```
pyproject.toml（uv add onnxruntime）
app/config.py
.env.example
app/models.py
app/main.py
app/repositories/__init__.py 不改
tests/conftest.py
tests/test_config.py
static/admin.html（页头加「主题分布」链接）
CLAUDE.md / README.md / dev-notes/ch10.md（收尾）
```

---

### Task 1: 基础——DDL、权威类目表、清洗规则、配置

**Files:**
- Create: `sql/07_schema.sql`、`app/topics/__init__.py`、`app/topics/taxonomy.py`、`app/topics/text_clean.py`
- Modify: `app/config.py`、`.env.example`、`tests/test_config.py`
- Test: `tests/test_topics_taxonomy.py`、`tests/test_topics_text_clean.py`

**Interfaces:**
- Consumes: 既有 `Settings`（pydantic-settings）、`tests/conftest.py` 的 `_isolate_dotenv`。
- Produces（后续任务依赖）：
  - `app.topics.taxonomy`: `TAXONOMY: tuple[TopicCategory, ...]`（`TopicCategory(name: str, boundary: str)`，顺序固定 17 类）、`LABELS: tuple[str, ...]`、`OTHER = "其他"`、`render_taxonomy() -> str`、`sort_labels(labels: Iterable[str]) -> list[str]`、`validate_labels(labels: Iterable[str]) -> list[str]`（去重/按序/非空/查非法/「其他」互斥；失败抛 `ValueError`）、`predict_labels(probabilities: Mapping[str, float], threshold: float = 0.5) -> list[str]`、`to_multihot(labels: Iterable[str]) -> list[float]`。
  - `app.topics.text_clean`: `mask_pii(text: str) -> str`、`normalize_format(text: str) -> str`、`clean_rules(text: str) -> str`。
  - `settings` 新字段：`topics_enabled: bool = True`、`topics_poll_interval_seconds: float = 30.0`、`topics_batch_min_size: int = 10`、`topics_batch_size: int = 64`、`topics_service_url: str = "http://127.0.0.1:9103"`、`topics_service_timeout_seconds: float = 15.0`、`topic_model_dir: str = "data/topic/model"`。

- [ ] **Step 1: 写失败测试 `tests/test_topics_taxonomy.py`**

断言：
```python
EXPECTED = ["退换货", "物流", "尺码", "发票", "质量问题", "运费", "优惠活动", "价保",
            "支付", "订单修改", "库存补货", "商品信息", "保修维修", "账号", "会员积分", "评价", "其他"]

def test_taxonomy_order_and_boundaries():
    assert list(LABELS) == EXPECTED
    assert all(c.boundary.strip() for c in TAXONOMY)

def test_near_neighbour_boundaries():
    b = {c.name: c.boundary for c in TAXONOMY}
    assert "修" in b["保修维修"] and "退" in b["退换货"]
    assert "钱" in b["运费"] and "货" in b["物流"]
    assert "补差价" in b["价保"] and "券" in b["优惠活动"] and "满减" in b["优惠活动"]

def test_validate_labels_normalizes_and_rejects():
    assert validate_labels(["尺码", "退换货", "尺码"]) == ["退换货", "尺码"]
    assert validate_labels(["其他"]) == ["其他"]
    for bad in ([], ["不存在"], ["退换货", "其他"]):
        with pytest.raises(ValueError):
            validate_labels(bad)

def test_predict_labels_rules():
    probs = {name: 0.1 for name in LABELS}
    probs["退换货"] = 0.9; probs["尺码"] = 0.8
    assert predict_labels(probs) == ["退换货", "尺码"]
    low = {name: 0.1 for name in LABELS}; low["物流"] = 0.4; low["评价"] = 0.35
    assert predict_labels(low) == ["物流"]                 # 全低于阈值取 top-1
    both = {name: 0.1 for name in LABELS}; both["其他"] = 0.9; both["运费"] = 0.8
    assert predict_labels(both) == ["运费"]                # 有具体类目去其他
    only_other = {name: 0.1 for name in LABELS}; only_other["其他"] = 0.9
    assert predict_labels(only_other) == ["其他"]
    with pytest.raises(ValueError):
        predict_labels({})

def test_to_multihot_and_render():
    assert to_multihot(["退换货", "其他"]) == [1.0] + [0.0] * 15 + [1.0]
    text = render_taxonomy()
    assert all(name in text for name in EXPECTED)
```

- [ ] **Step 2: 写失败测试 `tests/test_topics_text_clean.py`**

断言：
```python
def test_masks_pii():
    assert clean_rules("联系我 13800138000") == "联系我 [手机号]"
    out = clean_rules("邮箱 a.b@example.com，身份证 11010519491231002X，卡号 6222020200112233445")
    assert "[邮箱]" in out and "[身份证号]" in out and "[银行卡号]" in out
    assert clean_rules("订单 1001 能退吗") == "订单 [订单号] 能退吗"
    assert clean_rules("单号 12345678 帮我查下") == "单号 [订单号] 帮我查下"

def test_normalizes_format():
    assert clean_rules("ＡＢＣ１２３") == "ABC123"
    assert clean_rules("a\u200bb  c\n d") == "ab c d"
    assert clean_rules("  买大了想退  ") == "买大了想退"

def test_idempotent_and_no_false_positive():
    samples = ["买大了想退", "订单 1001 能退吗", "联系 13800138000", "发票抬头怎么填？"]
    for s in samples:
        once = clean_rules(s)
        assert clean_rules(once) == once
    assert clean_rules("买大了想退") == "买大了想退"
```

- [ ] **Step 3: 运行测试确认失败**：`uv run pytest tests/test_topics_taxonomy.py tests/test_topics_text_clean.py -q` → `ModuleNotFoundError: app.topics`。

- [ ] **Step 4: 实现**

1. `sql/07_schema.sql`：把 spec §9.1 的 DDL 原样写入（含 `SET NAMES utf8mb4;` 与注释）。
2. 应用 DDL 到 MySQL：`mysql -h 192.168.172.130 -u root -p --default-character-set=utf8mb4 < sql/07_schema.sql`（口令见本机 `.env`；若表已存在则 `SHOW TABLES` 确认后跳过）。
3. `app/topics/__init__.py`：仅模块 docstring。
4. `app/topics/taxonomy.py`：按 spec §5 表逐字写 17 项 `boundary`；`sort_labels` 按 `LABEL_INDEX` 去重排序（未知标签抛 `ValueError`）；`validate_labels` 在 `sort_labels` 之上检查非空与「其他」互斥；`predict_labels` 按 spec §7.3 四条规则（空字典抛 `ValueError`）；`to_multihot` 返回 17 个 float。
5. `app/topics/text_clean.py`：`normalize_format`（去零宽 `\u200b-\u200d\ufeff`、全角 `０-９Ａ-Ｚａ-ｚ` 转半角、空白折叠单空格、strip）；`mask_pii` 顺序：邮箱 → 18 位身份证 `(?<!\d)\d{17}[\dXx](?!\d)` → 手机号 `(?<!\d)1[3-9]\d{9}(?!\d)` → 银行卡 `(?<!\d)\d{16,19}(?!\d)` → 订单号 `(订单\s*[:：#]?\s*)\d{4,}` 保留前缀替换为 `\1[订单号]` → 独立 `(?<!\d)\d{6,}(?!\d)` 换 `[订单号]`；`clean_rules = mask_pii(normalize_format(text))` 再折叠一次空白。
6. `app/config.py` 末尾追加 ch10 配置块（7 个字段，含注释）；`.env.example` 追加 `# ── ch10 多标签主题分类器 ──` 段（7 项与 §11 一致）。
7. `tests/test_config.py` 追加 `test_topics_settings_defaults`（断言上面 7 个默认值）。

- [ ] **Step 5: 运行测试确认通过**：`uv run pytest tests/test_topics_taxonomy.py tests/test_topics_text_clean.py tests/test_config.py -q` → PASS。

- [ ] **Step 6: 追加 `dev-notes/ch10.md` 阶段记录并提交**

```bash
git add sql/07_schema.sql app/topics app/config.py .env.example tests/test_topics_taxonomy.py tests/test_topics_text_clean.py tests/test_config.py dev-notes/ch10.md
git commit -m "feat(ch10): 权威类目表、清洗规则、配置与 topic_classifications DDL"
```

---

### Task 2: ORM `TopicClassification` 与仓储

**Files:**
- Modify: `app/models.py`（`LowConfidenceQuestion` 类后追加 `TopicClassification`）
- Create: `app/repositories/topic_classifications.py`
- Test: `tests/test_topics_repository.py`

**Interfaces:**
- Consumes: `BIGINT_ID`、`Base`、`LowConfidenceQuestion`、`insert_low_confidence`、`sqlite_session_factory` fixture、`app.topics.taxonomy.LABELS/validate_labels`。
- Produces：
  - ORM `TopicClassification(id, question_id, labels: list, classified_at)`；唯一索引 `idx_topic_classifications_question_id`。
  - 仓储：
    - `list_unclassified(session, limit: int = 64) -> list[LowConfidenceQuestion]`
    - `count_unclassified(session) -> int`
    - `upsert_classifications(session, rows: Sequence[tuple[int, Sequence[str]]]) -> int`
    - `distribution(session) -> dict` 返回 `{"total_classified": int, "unclassified": int, "counts": dict[str, int]}`（`counts` 17 类按序）。

- [ ] **Step 1: 写失败测试 `tests/test_topics_repository.py`**

用例与断言：
```python
async def _seed(factory, n=3):
    ids = []
    async with factory() as s:
        for i in range(n):
            ids.append(await insert_low_confidence(
                s, conversation_id=None, raw_question=f"问题{i}", source="self_check", reason=None))
    return ids

@pytest.mark.asyncio
async def test_orm_roundtrip_and_unique(sqlite_session_factory):
    (qid,) = await _seed(sqlite_session_factory, 1)
    async with sqlite_session_factory() as s:
        s.add(TopicClassification(question_id=qid, labels=["退换货", "尺码"])); await s.commit()
    async with sqlite_session_factory() as s:
        row = await s.scalar(select(TopicClassification)); assert row.labels == ["退换货", "尺码"]
        assert row.classified_at is not None
        s.add(TopicClassification(question_id=qid, labels=["物流"]))
        with pytest.raises(IntegrityError): await s.commit()

@pytest.mark.asyncio
async def test_list_unclassified_and_count(sqlite_session_factory): ...
    # 3 条池内问题，归类第 1 条后 list_unclassified 返回 [id2, id3]，limit=1 只返 id2，count=2

@pytest.mark.asyncio
async def test_upsert_idempotent_and_distribution(sqlite_session_factory): ...
    # upsert([(q1, ["退换货","尺码"]), (q2, ["退换货"])]) == 2
    # 再 upsert([(q1, ["物流"])]) == 1，表仍 2 行且 q1 更新为 ["物流"]
    # distribution: total_classified=2, unclassified=1, counts 按 LABELS 顺序且逐类正确

@pytest.mark.asyncio
async def test_upsert_rejects_invalid_labels_without_writing(sqlite_session_factory): ...
    # upsert([(q1, ["不存在"])]) / [(q1, ["其他","退换货"])] raises ValueError；表 0 行
    # upsert([]) == 0
```

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_repository.py -q` → `ImportError`。

- [ ] **Step 3: 实现**

- `app/models.py`：`TopicClassification` 字段/索引按 spec §9.2；`__table_args__ = (Index("idx_topic_classifications_question_id", "question_id", unique=True),)`（SQLite 索引名全局唯一）。
- `app/repositories/topic_classifications.py`：模块 docstring 说明「一个函数一个短事务，写函数自带 commit」；`list_unclassified` / `count_unclassified` 用 `~exists(select(TopicClassification.id).where(TopicClassification.question_id == LowConfidenceQuestion.id))` + `order_by(LowConfidenceQuestion.id)`；`upsert_classifications` 先对所有行 `validate_labels` 准备，任一非法在写库前抛 `ValueError`；同事务内查已存在行 → 更新 `labels` 与 `classified_at = func.now()`，否则插入；一次 `commit()`；返回 `len(prepared)`。`distribution` 取全部 `labels` 计数（未知标签忽略），并调 `count_unclassified`。

- [ ] **Step 4: 运行确认通过**：`uv run pytest tests/test_topics_repository.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/models.py app/repositories/topic_classifications.py tests/test_topics_repository.py dev-notes/ch10.md
git commit -m "feat(ch10): TopicClassification ORM 与主题归类仓储"
```

---

### Task 3: ONNX 分类器与推理服务

**Files:**
- Modify: `pyproject.toml`（`uv add onnxruntime`）
- Create: `app/topics/classifier.py`、`app/topics/service.py`
- Test: `tests/test_topics_service.py`

**Interfaces:**
- Consumes: `app.topics.taxonomy.LABELS/predict_labels`、`app.topics.text_clean.clean_rules`、`settings.topic_model_dir`。
- Produces：
  - `TopicModelError(RuntimeError)`
  - `@dataclass(frozen=True) ClassifierOutput(labels: list[str], probabilities: dict[str, float])`
  - `load_labels_metadata(model_dir: str | Path) -> tuple[tuple[str, ...], float, int]`（labels.json → labels/threshold/max_length，校验 labels 与 `taxonomy.LABELS` 相等，缺失/非法抛 `TopicModelError`）
  - `OnnxTopicClassifier(model_dir: str | Path)`：属性 `labels: tuple[str, ...]`、`threshold: float`、`max_length: int`；同步 `predict(texts: list[str]) -> list[ClassifierOutput]`（内部 `threading.Lock`；tokenizer padding/truncation；ONNX Runtime `InferenceSession(..., providers=["CPUExecutionProvider"])`；sigmoid；每行组 17 类概率 dict 调 `predict_labels(probs, threshold)`）
  - `MAX_BATCH_SIZE = 64`、`MAX_TEXT_CHARS = 512`、`create_app(classifier=None) -> FastAPI`、`app = create_app()`
  - `GET /health` → `{"status":"ok","model_loaded":True,"labels":17,"threshold":0.5}`
  - `POST /classify`：`{"texts": [...]}` → `{"results":[{"labels":[...],"probabilities":{17 类: float 保留 4 位}}]}`（1–64 条、单条去空白非空、≤512 字符，否则 400；先 `clean_rules` 再送 classifier）

- [ ] **Step 1: 先查 Context7 / 本机核实 onnxruntime 安装与 API**（`onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`、`session.run(None, input_feed)`、`session.get_inputs()` 输入名），再执行 `uv add onnxruntime` 并确认 `pyproject.toml` + `uv.lock` 更新。

- [ ] **Step 2: 写失败测试 `tests/test_topics_service.py`**

```python
class FakeClassifier:
    labels = LABELS; threshold = 0.5; max_length = 128
    def __init__(self, outputs=None): self.calls = []; self.outputs = outputs
    def predict(self, texts):
        self.calls.append(list(texts))
        if self.outputs is not None: return self.outputs
        return [ClassifierOutput(labels=["退换货", "尺码"],
                                 probabilities={n: 0.25 for n in LABELS}) for _ in texts]
```
用例：
- `test_health`：`ASGITransport(app=create_app(FakeClassifier()))` GET `/health` → 200、`model_loaded True`、`labels 17`、`threshold 0.5`。
- `test_classify_contract`：POST `{"texts": ["买大了想退"]}` → 200；`results[0]["labels"] == ["退换货", "尺码"]`；`probabilities` 17 个键、值保留 4 位（如 0.12346 → 0.1235）；Fake 收到 `["买大了想退"]`。
- `test_service_cleans_before_model`：POST `["订单 100123 联系 13800138000 \uff21\uff22"]` → Fake 收到 `"订单 [订单号] 联系 [手机号] AB"`。
- `test_validation_400`：`texts=[]`、65 条、`"x"*513`、`"   "`、`"\u200b"` 各返回 400 且 Fake 未被调用。
- `test_load_labels_metadata`：空目录 → `TopicModelError`；labels.json 顺序错/少一类 → `TopicModelError`；合法 → 返回 `(LABELS, 0.5, 128)`。
- `test_startup_fails_without_model`：`monkeypatch.setattr(settings, "topic_model_dir", str(tmp_path))`；`service_app = create_app()`；`with pytest.raises(TopicModelError): async with service_app.router.lifespan_context(service_app): pass`（用真实空目录触发加载）。

- [ ] **Step 3: 运行确认失败**：`uv run pytest tests/test_topics_service.py -q` → ImportError。

- [ ] **Step 4: 实现**

- `app/topics/classifier.py`：`load_labels_metadata` 读 `model_dir/labels.json`（缺文件/坏 JSON/字段缺失/标签不等 → `TopicModelError` 带路径与原因）；`OnnxTopicClassifier.__init__` 清点 `model.onnx`、`tokenizer/`、`labels.json`，缺任一抛 `TopicModelError`；加载 `AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)`、`onnxruntime.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])`；`predict` 加锁：tokenize 整批→`{input.name: np.array(...) for input in session.get_inputs() if input.name in encoded}`→`session.run(None, feed)[0]`→sigmoid→`ClassifierOutput`（`labels` 调 `taxonomy.predict_labels`）。
- `app/topics/service.py`：`create_app(classifier=None)` 立即把传入的 classifier 存 `app.state.classifier`（测试无 lifespan 也能用）；lifespan 中若 `app.state.classifier is None` 则 `OnnxTopicClassifier(settings.topic_model_dir)`，异常直接抛出（启动失败）；handler 按 Interfaces 校验/清洗/`await asyncio.to_thread(classifier.predict, cleaned)`/序列化（`probabilities` 每项 `round(float(v), 4)`）；`app = create_app()`。

- [ ] **Step 5: 运行确认通过**：`uv run pytest tests/test_topics_service.py -q` → PASS。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add pyproject.toml uv.lock app/topics/classifier.py app/topics/service.py tests/test_topics_service.py dev-notes/ch10.md
git commit -m "feat(ch10): ONNX 分类器与独立推理服务（CPU :9103）"
```

---

### Task 4: HTTP 客户端、批处理、TopicWorker、分布 API 与 lifespan

**Files:**
- Create: `app/topics/client.py`、`app/topics/batch.py`、`app/topics/worker.py`、`app/routers/topics.py`
- Modify: `app/main.py`（import/挂路由/lifespan 启停 TopicWorker）、`tests/conftest.py`（新增 `_no_ch10_background`）
- Test: `tests/test_topics_client.py`、`tests/test_topics_batch_worker.py`、`tests/test_topics_router.py`、`tests/test_topics_lifespan.py`

**Interfaces:**
- Consumes: Task 2 仓储（`list_unclassified/count_unclassified/upsert_classifications/distribution`）、`settings` ch10 字段、`get_session`、`async_session_factory`、`sqlite_session_factory`。
- Produces：
  - `TopicServiceError(RuntimeError)`；`TopicClient(base_url: str | None = None, timeout: float | None = None, transport: httpx.AsyncBaseTransport | None = None)`；`async def classify(texts: list[str]) -> list[list[str]]`
  - `async def classify_pending(session_factory, client, *, limit: int) -> tuple[int, int]`（返回 `(written, remaining)`）
  - `TopicWorker(session_factory, client_factory, *, poll_interval: float = 30.0, batch_min_size: int = 10, batch_size: int = 64)`：`start() -> None`、`stop() -> None`、属性 `_task`
  - `app.routers.topics.router`：`GET /api/topics/distribution` → `{"total_classified": int, "unclassified": int, "items": [{"label", "count", "ratio"} ×17]}`，`ratio = round(count/total, 4)`（total=0 → 0.0），`SQLAlchemyError` → 503 `{"detail": "数据库暂时不可用，请稍后重试"}`
  - `app.main.app.state.topic_worker`（启用时）

- [ ] **Step 1: 写失败测试**

`tests/test_topics_client.py`（用 `httpx.MockTransport`）：
- 200 `{"results":[{"labels":["退换货"],"probabilities":{}}]}` → 返回 `[["退换货"]]`；请求体 `{"texts":[...]}`；`texts=[]` 直接返回 `[]` 不发请求。
- 500 → `TopicServiceError`；连接异常（handler 抛 `httpx.ConnectError`）→ `TopicServiceError`；`results` 条数 ≠ 入参条数 → `TopicServiceError`；`labels` 缺字段/非 list → `TopicServiceError`。

`tests/test_topics_batch_worker.py`：
- 预先 `insert_low_confidence` 3 条；`FakeClient` 返回固定标签；`classify_pending(factory, client, limit=2)` → `(2, 1)`、DB 2 行、Fake 收到前 2 条 `raw_question`；再调 → `(1, 0)`；空池 → `(0, 0)`。
- FakeClient 抛 `TopicServiceError` → 异常穿出且 DB 0 行（调用方负责接住）。
- FakeClient 返回 `[["不存在"]]` → `ValueError` 且 DB 0 行；返回条数不匹配 → `TopicServiceError` 且 DB 0 行（在 `classify_pending` 里校验 `len(label_lists) != len(rows)`）。
- Worker 门槛：2 条未归类 + `batch_min_size=3`，`poll_interval=0.01` 运行若干轮 → FakeClient 没被调过，`stop()` 后 `_task is None`、再 `stop()` 幂等。
- Worker 达门槛：3 条未归类 + `batch_min_size=3`，FakeClient 首次抛 `TopicServiceError`、后续成功 → worker 不崩，轮询后 DB 3 行全部写入；`await stop()`。

`tests/test_topics_router.py`（用 `client` fixture + `sqlite_session_factory`）：
- 空库：GET `/api/topics/distribution` → 200、`total_classified==0`、`unclassified==0`、`items` 17 项按 `LABELS` 顺序、所有 `ratio==0.0`。
- 种子：3 条池内问题，upsert `[(q1,["退换货","尺码"]),(q2,["退换货"])]` → 200、`total_classified==2`、`unclassified==1`、退换货 count 2 ratio 1.0、尺码 count 1 ratio 0.5、其余 0。
- 503：`monkeypatch.setattr("app.routers.topics.distribution", _boom)`（抛 `SQLAlchemyError`）→ GET → 503。

`tests/test_topics_lifespan.py`：
- `test_topic_worker_starts_and_stops_before_dispose`：`monkeypatch.setattr(settings, "topics_enabled", True)`；用 fake `TopicWorker`（`start` 记 `"topic_start"`、`stop` 记 `"topic_stop"`）、fake engine（`dispose` 记 `"dispose"`）、`app.main.async_session_factory` 指向 `sqlite_session_factory`；`async with app.router.lifespan_context(app): pass` → `"topic_start"`、`"topic_stop"` 都在 `"dispose"` 之前且 stop 在 start 之后。
- `test_topic_worker_disabled_by_default`：conftest 默认 `topics_enabled=False`，lifespan 后 `getattr(app.state, "topic_worker", None) is None`（lifespan 入口先把 `app.state.topic_worker = None`，避免上一次测试残留）。

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_client.py tests/test_topics_batch_worker.py tests/test_topics_router.py tests/test_topics_lifespan.py -q` → ImportError。

- [ ] **Step 3: 实现**

- `client.py`：`async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client: resp = await client.post(f"{self._base_url}/classify", json={"texts": list(texts)})`；`httpx.HTTPError` → `TopicServiceError`；非 200 → `TopicServiceError(f"推理服务返回 {status}: {text[:200]}")`；解析 `results` 每项 `labels` 必须是 `list[str]`，条数不等 → `TopicServiceError`。
- `batch.py`：`classify_pending` 按 spec §8.3 六步；`len(label_lists) != len(rows)` 抛 `TopicServiceError`；`validate_labels` 抛 `ValueError`；upsert 与 `count_unclassified` 同会话。
- `worker.py`：仿 `app/flywheel.py::FlywheelWorker`：`_run` while 循环先 `sleep` 再查 `count_unclassified`，`< batch_min_size` 继续；否则 `client_factory()` → `classify_pending(limit=batch_size)`；`except Exception` 只 `logger.warning("主题分类 worker 轮询异常：%s", exc)`；`stop()` 置 `_stopped`、取消 task、等结束，`_task = None`。
- `routers/topics.py`：按 Interfaces；`from app.topics.taxonomy import LABELS`。
- `app/main.py`：导入 `TopicClient`、`TopicWorker`、`topics` router；`include_router(topics.router)`；lifespan 入口先置 `app.state.topic_worker = None`，在 flywheel 之后 `if settings.topics_enabled:` 创建 `TopicWorker(async_session_factory, lambda: TopicClient(), poll_interval=settings.topics_poll_interval_seconds, batch_min_size=settings.topics_batch_min_size, batch_size=settings.topics_batch_size)`、`app.state.topic_worker = topic_worker`、`start()`；关停 `finally` 中 `flywheel_worker.stop()` 之后、`eval_scheduler.stop()` 之前（嵌套 try 确保异常也照停）执行 `topic_worker.stop()`。
- `tests/conftest.py`：新增 autouse fixture：
```python
@pytest.fixture(autouse=True)
def _no_ch10_background(monkeypatch):
    """单测不启动主题分类 worker；专门测启停的用例自行覆盖。"""
    monkeypatch.setattr(settings, "topics_enabled", False)
```

- [ ] **Step 4: 运行确认通过**：`uv run pytest tests/test_topics_client.py tests/test_topics_batch_worker.py tests/test_topics_router.py tests/test_topics_lifespan.py tests/test_lifespan.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add app/topics/client.py app/topics/batch.py app/topics/worker.py app/routers/topics.py app/main.py tests/conftest.py tests/test_topics_client.py tests/test_topics_batch_worker.py tests/test_topics_router.py tests/test_topics_lifespan.py dev-notes/ch10.md
git commit -m "feat(ch10): 推理客户端、批处理 worker、分布 API 与 lifespan 接线"
```

---

### Task 5: 造题 / 清洗 / 预标 Prompt 与 `topic_ml` 基础（纯 Prompt 任务，不用 TDD）

**Files:**
- Create: `app/prompts/topic.py`、`topic_ml/__init__.py`、`topic_ml/paths.py`、`topic_ml/io.py`
- Test: `tests/test_prompts_ch10.py`（结构/契约断言；质量由真上游 probe 验）

**Interfaces:**
- Consumes: `app.topics.taxonomy.render_taxonomy()`、`LABELS`。
- Produces：
  - `app.prompts.topic`：
    - `GeneratedQuestions(BaseModel)`: `questions: list[str]`
    - `CleanedItem(BaseModel)`: `id: str`, `text: str`；`CleanedBatch(BaseModel)`: `items: list[CleanedItem]`
    - `PrelabelItem(BaseModel)`: `id: str`, `labels: list[str]`；`PrelabelBatch(BaseModel)`: `items: list[PrelabelItem]`
    - `GENERATE_SYSTEM_PROMPT: str`、`CLEAN_SYSTEM_PROMPT: str`、`LABEL_SYSTEM_PROMPT: str`
    - `render_generate_input(bucket: str, hint_labels: Sequence[str], count: int) -> str`
    - `render_clean_input(items: Sequence[tuple[str, str]]) -> str`（id + 原文）
    - `render_label_input(items: Sequence[tuple[str, str]]) -> str`（id + 文本）
  - `topic_ml.paths`：`ROOT`、`DATA_DIR` 及 spec §6.7 全部路径常量（`RAW_REAL`、`RAW_SYNTHETIC`、`CLEANED`、`CLEAN_SUMMARY`、`LABELED`、`LABEL_QA`、`LABEL_ERRORS`、`SPOTCHECK_MD`、`SPOTCHECK_CORRECTIONS`、`SPOTCHECK_SAMPLE`、`SPOTCHECK_REPORT`、`SPLITS_DIR`、`TRAIN`、`VAL`、`TEST`、`TRAIN_AUGMENTED`、`SPLIT_SUMMARY`、`AUGMENT_SUMMARY`、`MODEL_DIR`、`ERROR_REVIEW_MD`、`ERROR_REVIEW_JSON`、`ERROR_REVIEW_CORRECTIONS`、`ERROR_REVIEW_REPORT`）。
  - `topic_ml.io`：`read_jsonl(path: Path) -> list[dict]`、`write_jsonl(path: Path, rows: Iterable[dict]) -> None`、`read_json(path: Path)`、`write_json(path: Path, data) -> None`（父目录自动建、`ensure_ascii=False`、UTF-8、幂等覆盖）。

- [ ] **Step 1: 写 Prompt 与模块**

- `GENERATE_SYSTEM_PROMPT`：嵌入 `render_taxonomy()` + 多标签规则（字面诉求、其他只单独出现）+ 四条近邻边界 + 自然口语要求（5–40 字、长短语气多样、像真实买家、不写手机号/姓名等 PII、句间不重复、只出问题不出标签、输出 JSON 走 `GeneratedQuestions`）。
- `CLEAN_SYSTEM_PROMPT`：嵌入 17 类名；只改错别字与明显格式问题、不改意思/不增删诉求/不补全；没毛病原样返回；输出 `CleanedBatch`。
- `LABEL_SYSTEM_PROMPT`：嵌入 `render_taxonomy()` + 三条硬规则（多标签字面诉求一个不多一个不少；其他只单独出现；四条近邻边界）+ 三个示例（「买大了想退」→ 退换货, 尺码；「积分能抵运费吗」→ 运费, 会员积分；「订单 1001 能退吗？……还没签收，想退货退款」→ 退换货）；只输出标签，走 `PrelabelBatch`；标签必须是 17 类中文原名。
- `tests/test_prompts_ch10.py`：三个 Prompt 都含 17 个类目名与至少关键边界词（修/退/钱/货/补差价/券/满减）；`LABEL_SYSTEM_PROMPT` 含「买大了想退」示例；`render_generate_input` 含桶名/标签/数量；`render_label_input` 含 id 与文本；三个 pydantic 模型能校验合法 JSON。

- [ ] **Step 2: 真上游 probe（替代 TDD）**

跑一段临时 `uv run python - <<'PY'`：用 `get_chat_model()` + `with_structured_output` 分别：
1) `GeneratedQuestions` 生成 `single:运费` 5 条，看是否自然、无重复；
2) `PrelabelBatch` 预标 3 条（含「买大了想退」「你们老板是谁」「邮费太贵了，会员积分能不能抵运费」），看输出是否 `[退换货, 尺码]`、`[其他]`、`[运费, 会员积分]`；
3) `CleanedBatch` 清洗 1 条带错别字文本，看是否只纠错不改意。
把实际输出摘要记进 `dev-notes/ch10.md`；若预标示例明显偏离，调整 Prompt 文案后再试一次（Prompt 迭代本身允许返工，记 dev-notes）。

- [ ] **Step 3: 运行测试**：`uv run pytest tests/test_prompts_ch10.py -q` → PASS。

- [ ] **Step 4: 追记 dev-notes 并提交**

```bash
git add app/prompts/topic.py topic_ml tests/test_prompts_ch10.py dev-notes/ch10.md
git commit -m "feat(ch10): 造题/清洗/预标 Prompt 与 topic_ml 基础模块"
```

---

### Task 6: 离线管道 A——模拟造题与清洗（`generate.py` / `clean.py` + CLI）

**Files:**
- Create: `topic_ml/generate.py`、`topic_ml/clean.py`、`scripts/topic_data.py`（先实现 `collect / generate / clean` 三个子命令与 argparse）
- Test: `tests/test_topics_ml_data.py`（本任务部分）

**Interfaces:**
- Consumes: Task 5 的 paths/io/prompts、`app.topics.text_clean.clean_rules`、`app.llm.get_chat_model`、`app.db.async_session_factory`、`app.models.LowConfidenceQuestion`。
- Produces：
  - `topic_ml.generate.build_generation_buckets() -> list[dict]`：每项 `{"bucket": str, "hint_labels": tuple[str, ...], "count": int}`；合计：单标签 17×50（桶 `single:<类>`）、多标签 200（桶 `multi:<标签+标签>`，每个组合 count 5，含 spec 点名的 7 个重点组合，每类在多标签出现 ≥ 5 次）、边界 50（桶 `boundary:<对>`，count 5，覆盖修/退、运费/物流、价保/优惠活动、商品信息/库存补货、质量问题/保修维修、账号/会员积分、退换货/质量问题 + 其余近邻对），总计 1100。
  - `topic_ml.generate.generate_all(buckets, generate_fn, existing_keys: set[str], *, start_seq: int = 1, max_rounds: int = 3) -> list[dict]`：`generate_fn(bucket: dict, count: int) -> Awaitable[list[str]]`；每次补足缺口，用 `normalize_key` 与 `existing_keys` 及已收文本去重，最多 `max_rounds` 轮；输出记录 `{"id": f"syn-{seq:04d}", "text": str, "bucket": str, "hint_labels": list[str]}`，id 连续唯一。
  - `topic_ml.clean.normalize_key(text: str) -> str`：`re.sub(r"[\W_]+", "", text).lower()`（去空白/标点、ASCII 小写）。
  - `topic_ml.clean.dedupe_records(records: Sequence[dict]) -> tuple[list[dict], list[dict]]`：按 `{"real": 0, "acceptance": 1, "synthetic": 2}` 优先级保留同 `normalize_key(text 或 raw_text)`（优先用清洗后的 `text`）首条，返回 `(kept, dropped)`，kept 保持输入原顺序。
  - `topic_ml.clean.clean_records(records: Sequence[dict], cleaner, *, batch_size: int = 20) -> tuple[list[dict], dict]`：`cleaner(items: list[tuple[str, str]]) -> Awaitable[dict[str, str]]`；每条先 `clean_rules(raw_text)` 得规则文本；分批调 `cleaner([(id, rule_text)])`；对返回映射逐条判定：id 存在、去空白后非空、长度 ≤512 字才采用 LLM 文本，否则（缺失/空/超长）回退该条规则文本并计入 fallback；`cleaner` 抛异常则整批回退并计入 fallback；输出 `{"id", "origin", "raw_text", "text", ...原记录透传 bucket/hint_labels}`；最终 `text` 为空才丢弃并计入 `dropped_empty`；summary `{"total_input": n, "llm_changed": k, "fallback": f, "dropped_empty": d}`。
  - `scripts/topic_data.py` 子命令：
    - `collect`：查 `LowConfidenceQuestion` 全表按 id → `RAW_REAL`，记录 `{"id": f"real-{row.id:04d}", "db_id": row.id, "source": row.source, "raw_text": row.raw_question, "created_at": row.created_at.isoformat() if ...}`；打印行数。
    - `generate`：读 `RAW_REAL`，`existing_keys = {normalize_key(clean_rules(r["raw_text"])) for r in raw_real} | {normalize_key(s["text"]) for s in ACCEPTANCE_SEEDS}`；`generate_fn` 调 `get_chat_model()` + `with_structured_output(GeneratedQuestions)` + 60s 超时；写 `RAW_SYNTHETIC`；按桶打印目标/实得/缺口。
    - `clean`：读 raw_real + raw_synthetic 拼 records（raw_real → origin `"real"`, raw_text；raw_synthetic → origin `"synthetic"`, `raw_text=rec["text"]`，透传 bucket/hint_labels）；构造 LLM cleaner（`CleanedBatch`，60s 超时，失败抛异常由 `clean_records` 回退）；`clean_records` → `dedupe_records` → 写 `CLEANED` 与 `CLEAN_SUMMARY`（含去重丢弃数）；打印各来源保留数。
    - 所有子命令 UTF-8 reconfigure；`if __name__ == "__main__": main()`。

- [ ] **Step 1: 写失败测试（`tests/test_topics_ml_data.py` 第一部分）**

```python
def test_bucket_plan():
    buckets = build_generation_buckets()
    assert sum(b["count"] for b in buckets) == 1100
    singles = [b for b in buckets if b["bucket"].startswith("single:")]
    assert len(singles) == 17 and all(b["count"] == 50 for b in singles)
    assert sum(b["count"] for b in buckets if b["bucket"].startswith("multi:")) == 200
    assert sum(b["count"] for b in buckets if b["bucket"].startswith("boundary:")) == 50
    multi_labels = [l for b in buckets if b["bucket"].startswith("multi:") for l in b["hint_labels"]]
    assert set(multi_labels) == set(LABELS)
    combos = {frozenset(b["hint_labels"]) for b in buckets if b["bucket"].startswith("multi:")}
    for pair in [{"退换货", "尺码"}, {"退换货", "质量问题"}, {"运费", "会员积分"}, {"优惠活动", "价保"}, {"发票", "退换货"}, {"物流", "订单修改"}, {"保修维修", "质量问题"}]:
        assert pair in combos

@pytest.mark.asyncio
async def test_generate_all_dedupes_and_tops_up():
    # fake generate_fn 第一轮返回重复/已有文本，后续轮补足；结果 count 达标、id syn-0001.. 连续、归一化键无重复

def test_normalize_key_and_dedupe_priority():
    assert normalize_key("买大了想退！") == normalize_key(" 买大了想退 ")
    kept, dropped = dedupe_records([
        {"id": "syn-1", "origin": "synthetic", "raw_text": "订单 1001 能退吗"},
        {"id": "real-1", "origin": "real", "raw_text": "订单-1001 能退吗"},
    ])
    assert [r["id"] for r in kept] == ["real-1"] and [r["id"] for r in dropped] == ["syn-1"]

@pytest.mark.asyncio
async def test_clean_records_llm_and_fallback():
    # fake cleaner 改一条/漏一条/抛异常批次 → 对应条目回退规则文本；summary llm_changed/fallback 正确；空文本丢弃
```

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_ml_data.py -q` → ImportError。

- [ ] **Step 3: 实现**：按 Interfaces 写 `topic_ml/generate.py`、`topic_ml/clean.py`、`scripts/topic_data.py` 前三个子命令（`ACCEPTANCE_SEEDS` 暂从 `topic_ml.split` import；Task 7 会创建该常量——本任务可先定义最小 `ACCEPTANCE_SEEDS` 于 `topic_ml/split.py` 或在 `generate` 的 existing_keys 里先 excluding acceptance；**为免顺序依赖：Task 6 就在 `topic_ml/split.py` 先写入 `ACCEPTANCE_SEEDS` 常量**（6 条：acc-01 买大了想退→[退换货, 尺码]；acc-02 发票+订单修改；acc-03 运费+会员积分；acc-04 优惠活动+价保；acc-05 退换货+质量问题+运费；acc-06 库存补货+商品信息），Task 7 再补 split 逻辑）。

- [ ] **Step 4: 运行确认通过**：`uv run pytest tests/test_topics_ml_data.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add topic_ml/generate.py topic_ml/clean.py topic_ml/split.py scripts/topic_data.py tests/test_topics_ml_data.py dev-notes/ch10.md
git commit -m "feat(ch10): 模拟造题与清洗管道（含验收种子定义）"
```

---

### Task 7: 离线管道 B——预标、抽审、分层、增强与纠偏脚本

**Files:**
- Create: `topic_ml/label.py`、`topic_ml/review.py`、`topic_ml/augment.py`（`topic_ml/split.py` 补分层逻辑）
- Modify: `scripts/topic_data.py`（补 `label / spotcheck / split / augment` 子命令）
- Create: `scripts/apply_topic_review.py`
- Test: `tests/test_topics_ml_data.py`（追加）、`tests/test_ch10_eval_data.py`

**Interfaces:**
- Consumes: Task 5/6 模块、`taxonomy.validate_labels/sort_labels`、`ACCEPTANCE_SEEDS`。
- Produces：
  - `topic_ml.label.prelabel_records(records, label_fn, *, batch_size: int = 15, concurrency: int = 4) -> tuple[list[dict], list[dict]]`：`label_fn(items: list[tuple[str, str]]) -> Awaitable[dict[str, list[str]]]`；`asyncio.Semaphore(concurrency)`；每批校验 id 齐全 + `validate_labels` 合法；批失败/非法 → 整批重试 1 次 → 仍失败拆单条重试 1 次；失败条目 `{"id", "error"}` 放 errors；成功记录 `{"id", "origin", "text", "prelabels": canonical, "labels": canonical, "corrected": False, ...透传 bucket/hint_labels}`（输入顺序）。
  - `topic_ml.split`：`ACCEPTANCE_SEEDS: tuple[dict, ...]`（每项 `{"id","text","labels"}`，labels 已按 taxonomy 顺序）、`SplitError(ValueError)`、`stratified_split(records, *, seed: int = 42) -> dict[str, list[dict]]`（`"train"/"val"/"test"`，每条复制并带 `"split"`）、`validate_split(splits) -> None`、`split_summary(splits) -> dict`（`{"total": n, "splits": {"train": n1, ...}, "per_label": {label: {"train": x, "val": y, "test": z}}}`）。
  - `topic_ml.review`：`select_spotcheck(records, *, n: int = 40, seed: int = 42) -> list[dict]`（排除 `origin == "acceptance"`；确定性；满足 spec §6.4：17 类每类 ≥1 条、多标签 ≥10、真实问题 ≥4 条（不足则全取）、边界桶 ≥8）；`render_spotcheck_md(sampled) -> str`；`apply_spotcheck_corrections(records, corrections: dict[str, list[str]], sampled_ids: set[str]) -> tuple[list[dict], dict]`（id 必须 ∈ sampled_ids 且存在；labels 过 `validate_labels`；更新 `labels` 并把 `corrected` 置为「新 labels != prelabels」；返回 `{sampled, corrected, agreement_rate, corrections, corrected_ids, applied_at}`）；错例复核 `apply_error_review_corrections(corrections: dict[str, dict], error_rows: Sequence[dict]) -> dict`（每条 `{"verdict": "model_wrong"|"label_wrong", "corrected_labels": [...]?}`；`label_wrong` 必带合法 `corrected_labels`；id 必须 ∈ error_rows；返回 `{total_errors, reviewed, model_wrong, label_wrong, items}`）；`render_error_review_section(report: dict | None) -> str`。
  - `topic_ml.augment`：`SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...]`（≥60 组，覆盖 spec §6.6 主题词）；`augment_text(text: str, rng: random.Random) -> str | None`；`augment_training(train_records, forbidden_keys: set[str], *, seed: int = 42) -> tuple[list[dict], dict]`（输出 `{"id": "aug-" + 原 id, "augmented_from": 原 id, "text": str, "labels": list(labels)}`；summary `{"input", "generated", "skipped_unchanged", "skipped_collision"}`；不修改入参）。
  - `scripts/topic_data.py` 追加：
    - `label`：读 `CLEANED` 与已有 `LABELED`（断点续跑：已有 id 跳过，保留其校正字段）；`label_fn` 用 `get_chat_model()` + `PrelabelBatch` + 60s 超时；合并后追加验收种子（origin `"acceptance"`，`text=clean_rules(seed text)`，`prelabels=labels=seed labels`，`corrected=False`，id 缺则补）；写 `LABELED`、`LABEL_QA`（`hint_labels` 与预标不一致明细）、`LABEL_ERRORS`（有错误才写）；有错误退出码 1。
    - `spotcheck`：读 `LABELED` → `select_spotcheck` → 写 `SPOTCHECK_SAMPLE`（`{"sampled_ids": [...], "sampled": [...]}`）与 `SPOTCHECK_MD`；`SPOTCHECK_CORRECTIONS` **不存在时**写 `{}`（已存在保留）；打印路径与操作说明。
    - `split`：读 `LABELED` → `stratified_split` → `validate_split`（失败不写文件）→ 写 `TRAIN/VAL/TEST` 与 `SPLIT_SUMMARY`。
    - `augment`：读 `TRAIN/VAL/TEST`（必须都在）→ `forbidden_keys` = 三份 `normalize_key(text)` 之并 → `augment_training(train_rows, forbidden_keys)` → 写 `TRAIN_AUGMENTED` 与 `AUGMENT_SUMMARY`（不改三份 splits）。
  - `scripts/apply_topic_review.py`：**本任务只做默认抽审模式**（读 `SPOTCHECK_SAMPLE` + `SPOTCHECK_CORRECTIONS` + `LABELED` → 校验 → `apply_spotcheck_corrections` → 写回 `LABELED` + `SPOTCHECK_REPORT`；打印一致率；校验失败打印原因退出码 1 且不写任何文件）；`--errors` 模式在 Task 11 补。

- [ ] **Step 1: 写失败测试（`tests/test_topics_ml_data.py` 追加 + `tests/test_ch10_eval_data.py`）**

必须覆盖：
- `prelabel_records`：假 `label_fn` 批次返回合法 → 全部 labeled、`labels` 按序、`corrected False`；批次抛错一次后成功 → 重试成功；批次持续抛错 → 拆单条重试；单条仍失败 → 该条入 errors，其余成功；批次返回非法标签（`["其他","退换货"]`）→ 视同失败走单条重试。
- `stratified_split`：构造 17 类各 ≥20 条（单标签 + 多标签 + 6 条 acceptance，seed 42）：`validate_split` 通过；三份无 id/文本交集；17 类三份都出现；每类 val/test 占比在 5%–15%（该类总数 ≥20）；验收种子全在 test；同输入两次结果完全相同；`validate_split` 对人为破坏（缺类、泄漏、seed 不在 test、比例越界）抛 `SplitError`。
- `select_spotcheck`：40 条、确定性（两次相等）、覆盖 17 类、多标签 ≥10、边界桶 ≥8、真实问题 ≥4、不含 acceptance。
- `apply_spotcheck_corrections`：合法纠偏更新 labels/corrected/报告一致率；未抽样 id、未知标签、其他+具体类 → `ValueError` 且原 records 不变；纠偏与预标相同不计 corrected。
- `apply_error_review_corrections`：合法 `model_wrong`/`label_wrong` 计数正确；未知 id/非法 verdict/label_wrong 缺 corrected_labels/非法标签 → `ValueError`。
- `augment_training`：只产 `aug-*` 记录、labels 不变、确定性、跳过碰撞 `forbidden_keys` 的变体、不修改入参；`augment_text` 同义词替换与句式微调至少各能产出与原句不同的文本、语义 token 未消失。
- `tests/test_ch10_eval_data.py`：`ACCEPTANCE_SEEDS` 共 6 条、id 唯一、labels 全部 `validate_labels` 通过且按序；`acc-01` 文本「买大了想退」→ `["退换货", "尺码"]`。

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_ml_data.py tests/test_ch10_eval_data.py -q` → ImportError。

- [ ] **Step 3: 实现**

按 Interfaces 写 `label.py`、`review.py`、补 `split.py`、`augment.py`、`scripts/topic_data.py` 余下子命令与 `scripts/apply_topic_review.py`。分层算法按 spec §6.5：`n_val = round(0.1 * N)`、`n_test = round(0.1 * N)`（验收种子先固定进 test，计入 n_test 上限使总数仍准确：先放 seeds，再按剩余名额分配）；按标签稀有度（含该标签的样本数升序）排序样本，同类内 seed 洗牌；对每条样本按其各标签在各 split 的「当前计数 / 目标数」缺口平均值取最大者分配（train/val/test 目标 `1 - frac_val - frac_test`、`frac_val`、`frac_test`）；`其他` 同样参与分配。若验证断言不过，调整贪心细节（例如先分配稀有标签样本）直到测试通过，保持确定性。

- [ ] **Step 4: 运行确认通过**：`uv run pytest tests/test_topics_ml_data.py tests/test_ch10_eval_data.py -q` → PASS。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add topic_ml scripts/topic_data.py scripts/apply_topic_review.py tests/test_topics_ml_data.py tests/test_ch10_eval_data.py dev-notes/ch10.md
git commit -m "feat(ch10): 预标、抽审、分层、增强与纠偏合并"
```

---

### Task 8: 真实数据流水线（真上游 + 人工抽审闸口）

**Files:**
- 无新代码（可能修 bug）；产物在 `data/topic/`（gitignored）；修改 `dev-notes/ch10.md`。

- [ ] **Step 1: 捞真实问题**
`uv run python -m scripts.topic_data collect` → 期望 84 行 `raw_real.jsonl`；打印前 3 条核对字段。

- [ ] **Step 2: LLM 造 1100 条模拟问题**
`uv run python -m scripts.topic_data generate` → 约 84 次批量调用（真上游、可能数分钟）；检查每个桶达到目标（不足会补造 3 轮）；随机抽查 10 条确认自然、无重复、口语化；记录耗时与任何重试到 dev-notes。

- [ ] **Step 3: 清洗**
`uv run python -m scripts.topic_data clean` → 查看 `clean_summary.json`（原始数/去重丢弃/fallback 数）；抽查 5 条清洗后文本确认脱敏与格式。检查去重后总数 ≈ 1121（不含验收种子）。

- [ ] **Step 4: LLM 预标**
`uv run python -m scripts.topic_data label` → 若退出码 1 重跑补失败 id；确认退出码 0、`labeled.jsonl` 含 6 条 acceptance（total ≈ 1127）；查看 `label_qa.json` 中 hint 与预标不一致条数并抽查几条，记录到 dev-notes。

- [ ] **Step 5: 导出抽审表并停下来等用户**
`uv run python -m scripts.topic_data spotcheck` → 产出 `data/topic/spotcheck.md`（40 条）与 `spotcheck_corrections.json`（`{}`）。把抽审表摘要（或让用户直接打开文件）呈现给用户：
> 「抽审表在 `data/topic/spotcheck.md`，共 40 条；没问题就回复确认，有要纠的请改 `data/topic/spotcheck_corrections.json`（格式 `{"<id>": ["标签1","标签2"]}`）。」
**停下等待用户回复**。用户确认无误 → corrections 保持 `{}`；用户给纠偏 → 用户改文件或按用户原话写入 corrections。把用户关键原话记 dev-notes。

- [ ] **Step 6: 合并纠偏 → 分层 → 增强**
```bash
uv run python -m scripts.apply_topic_review
uv run python -m scripts.topic_data split
uv run python -m scripts.topic_data augment
```
核对：`spotcheck_report.json` 有 `sampled=40`、一致率；`splits/` 三份条数 ≈ 80/10/10 且验收种子在 test；`augment_summary.json` 生成数；用一段 `uv run python - <<'PY'` 手查：三份 id/文本无交集、17 类都在、total 条数、train+augmented 条数。输出记 dev-notes。

- [ ] **Step 7: 追记 dev-notes 并提交（只提交 dev-notes；数据不入库）**

```bash
git add dev-notes/ch10.md
git commit -m "docs(ch10): 真实数据流水线与抽审一致率留痕"
```

---

### Task 9: 指标纯函数、训练模块与真实训练

**Files:**
- Create: `topic_ml/metrics.py`、`topic_ml/train.py`、`scripts/train_topic_classifier.py`
- Test: `tests/test_topics_ml_metrics.py`

**Interfaces:**
- Consumes: `taxonomy.LABELS/predict_labels/to_multihot`、Task 8 的 `splits/` 文件、`topic_ml.paths/io`。
- Produces：
  - `topic_ml.metrics`：`summary_scores(gold_labels: Sequence[Sequence[str]], pred_labels: Sequence[Sequence[str]]) -> dict`（`macro_f1/micro_f1/weighted_f1/subset_accuracy/hamming_loss/multilabel_subset_accuracy`）；`per_class_report(gold_labels, pred_labels) -> list[dict]`（每类 `{label, support, tp, fp, fn, tn, precision, recall, f1}` 按 `LABELS` 顺序）；`confusion_matrices(gold_labels, pred_labels) -> dict[str, dict[str, int]]`（每类 `{"tp","fp","fn","tn"}`）；`cross_confusions(gold_labels, pred_labels, top_n: int = 10) -> list[dict]`（`{"gold_label","pred_label","count"}`，只统计 A≠B，count 降序、同数按 LABELS 顺序）。
  - `topic_ml.train`：`TopicDataset(records, tokenizer, max_length=128)`（`torch.utils.data.Dataset`，返回 dict：`input_ids/attention_mask/(token_type_ids)/labels`，labels 为 `to_multihot` 的 float list）；`compute_metrics_from_probs(prob_matrix: Sequence[Sequence[float]], gold_labels: Sequence[Sequence[str]], threshold: float = 0.5) -> dict`（返回 `{"f1_macro", "f1_micro"}`，用 `predict_labels` + `summary_scores`）；`download_base_model(target_dir: Path, repo_id: str = "hfl/chinese-roberta-wwm-ext") -> None`（`HF_ENDPOINT` 默认 `https://hf-mirror.com`，`huggingface_hub.snapshot_download(repo_id=..., local_dir=str(target_dir))`；目标已有 `config.json` 则跳过；用前先核实 huggingface_hub 版本的 endpoint 参数/环境变量行为）；`run_training(train_records, val_records, *, base_dir: Path, output_dir: Path, download_base: bool = False, epochs: int = 8, lr: float = 2e-5, train_batch_size: int = 32, eval_batch_size: int = 64, max_length: int = 128, weight_decay: float = 0.01, warmup_ratio: float = 0.1, patience: int = 2, seed: int = 42, fp16: bool = True) -> dict`：返回 `{"history": [...], "best_metric": float, "best_checkpoint": str}`；`history` 每项归一化为 `{"epoch": int, "train_loss": float | None, "val_loss": float, "val_macro_f1": float, "val_micro_f1": float}`（从 Trainer `log_history` 整理）；写 `output_dir/train_history.json`、`output_dir/training_args.json`、`output_dir/best/`、`output_dir/tokenizer/`。
  - `scripts/train_topic_classifier.py`：CLI 参数对应 `run_training`（`--download-base`、`--epochs`、`--lr`、`--base-dir`、`--output-dir` 等）；读 `TRAIN + TRAIN_AUGMENTED` 与 `VAL`；打印每 epoch 指标与最终 best；缺 splits 报错退出 1。

- [ ] **Step 1: 先核实 transformers 5.22 API**：用 Context7 + 本机 `uv run python -c "import transformers; ..." `核对 `TrainingArguments` 字段名（`eval_strategy` / `evaluation_strategy`、`load_best_model_at_end`、`metric_for_best_model`、`save_total_limit`）、`EarlyStoppingCallback` 参数、`Trainer` 是否接受自定义 `torch.utils.data.Dataset`、`DataCollatorWithPadding`、`AutoModelForSequenceClassification(problem_type="multi_label_classification")` 的 BCE loss 行为。把结论记录到 dev-notes（若 5.22 接口大改导致按计划写法走不通，停下问用户）。

- [ ] **Step 2: 写失败测试 `tests/test_topics_ml_metrics.py`**

- 构造小例子验证 `summary_scores`：gold `[["退换货"], ["退换货","尺码"], ["其他"]]` vs pred `[["退换货"], ["退换货"], ["其他"]]` → 手算 micro/macro/weighted F1、subset_accuracy=2/3、hamming_loss。
- `per_class_report`：17 行按 `LABELS` 顺序；support/tp/fp/fn/tn 逐类正确；零支持类 precision/recall/f1 为 0（`zero_division=0`）。
- `confusion_matrices`：每类 2×2 四个整数且 `tp+fp+fn+tn == N`。
- `cross_confusions`：只出 A≠B 配对，排序正确，top_n 截断。
- `compute_metrics_from_probs`：概率矩阵 → 标签（阈值 + top-1 兜底 + 其他互斥）→ f1_macro/f1_micro 与手算一致。

- [ ] **Step 3: 运行确认失败**：`uv run pytest tests/test_topics_ml_metrics.py -q` → ImportError。

- [ ] **Step 4: 实现 `metrics.py` 与 `train.py`、`scripts/train_topic_classifier.py`**

- `train.py` 细节：
  - `set_seed(seed)`；`torch.cuda.is_available()` 为假且 `fp16=True` → 抛 `RuntimeError("需要 CUDA 才能 fp16 训练")`（允许 `--no-fp16` 在 CPU 调试，但正常验收走 CUDA）。
  - `TrainingArguments(output_dir=str(output_dir / "checkpoints"), eval_strategy="epoch", save_strategy="epoch", learning_rate=lr, per_device_train_batch_size=train_batch_size, per_device_eval_batch_size=eval_batch_size, num_train_epochs=epochs, warmup_ratio=warmup_ratio, weight_decay=weight_decay, load_best_model_at_end=True, metric_for_best_model="f1_macro", greater_is_better=True, save_total_limit=2, fp16=fp16, seed=seed, report_to=[], logging_steps=10)`（参数名以 Step 1 实测为准）。
  - `Trainer(model=model, args=args, train_dataset=TopicDataset(...), eval_dataset=TopicDataset(...), data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=patience, early_stopping_threshold=0.001)])`；`compute_metrics(eval_pred)`：`logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions`；`probs = 1/(1+exp(-logits))`；从 `eval_pred.label_ids` 反推 gold labels 列表（>0.5）调 `compute_metrics_from_probs`。
  - 训练后保存 `Trainer` 的 `state.log_history` 进 `train_history.json`，写 `training_args.json`（实际生效参数），保存 tokenizer 到 `output_dir/tokenizer`（`tokenizer.save_pretrained`），最优模型由 `load_best_model_at_end` 保存于 `output_dir/checkpoints`；把最优 checkpoint 复制/保存为 `output_dir/best/`（`model.save_pretrained(output_dir / "best")`，确保是 best 而非最后一步）。
- 打印训练信息：`num_labels`、可训练参数数量（确认全参，`model.num_parameters(only_trainable=True)` 与总参数一致）、每 epoch 指标。

- [ ] **Step 5: 运行单测通过**：`uv run pytest tests/test_topics_ml_metrics.py -q` → PASS。

- [ ] **Step 6: 真实训练（非单测任务验证）**
```bash
uv run python -m scripts.train_topic_classifier --download-base
```
观察：基座从 hf-mirror 下载成功；GPU 显存足够（RTX 4060 8GB）；8 epoch 内是否触发早停；`train_history.json` 中 val macro-F1 是否随 epoch 收敛、是否过拟合（train loss 降而 val 不动时应被早停选中）。记录训练耗时、各 epoch 指标、最优 epoch、是否早停到 dev-notes。若 val macro-F1 明显异常低（如 < 0.5）或某类大面积漏检，检查数据/标签映射/Prompt，修复后重训并把返工记入 dev-notes（**不碰测试集**）。

- [ ] **Step 7: 追记 dev-notes 并提交**

```bash
git add topic_ml/metrics.py topic_ml/train.py scripts/train_topic_classifier.py tests/test_topics_ml_metrics.py dev-notes/ch10.md
git commit -m "feat(ch10): 指标纯函数、训练模块与真实训练"
```

---

### Task 10: ONNX 导出与一致性校验

**Files:**
- Create: `topic_ml/export_onnx.py`、`scripts/export_topic_classifier.py`
- Test: `tests/test_topics_export_metadata.py`（labels.json 构造/校验纯函数）

**Interfaces:**
- Consumes: Task 9 输出 `data/topic/model/best/`、`data/topic/model/tokenizer/`、`splits/val.jsonl`、`taxonomy.LABELS`。
- Produces：
  - `topic_ml.export_onnx.build_labels_metadata(val_metrics: dict, *, threshold: float = 0.5, max_length: int = 128, base_model: str = "hfl/chinese-roberta-wwm-ext", created_at: str | None = None) -> dict`（含 `labels` 清单 = `LABELS` 按序）。
  - `topic_ml.export_onnx.verify_parity(torch_model, tokenizer, onnx_path: Path, texts: Sequence[str], *, max_length: int = 128) -> dict`：同一批文本对比 PyTorch 与 ONNX Runtime CPU 的 logits，返回 `{"max_abs_diff": float, "cpu_ms_per_item": float, "verified_samples": int}`；`max_abs_diff >= 1e-3` 抛 `RuntimeError`。
  - `export_to_onnx(checkpoint_dir: Path, tokenizer_dir: Path, output_dir: Path, *, val_records: Sequence[dict] | None = None, threshold: float = 0.5, max_length: int = 128, opset: int = 17) -> dict`：加载 checkpoint 模型 + tokenizer；`torch.nn.Module` 包装只返回 `logits`；`torch.onnx.export(...)` 输出 `output_dir/model.onnx`（输入名取 tokenizer 实际字段：`input_ids`、`attention_mask`、需要时 `token_type_ids`；序列与 batch 维动态）；保存 tokenizer 到 `output_dir/tokenizer/`；写 `output_dir/labels.json`（`build_labels_metadata`）；若给 `val_records`（取 `text` 字段前 10 条）调 `verify_parity`，把 `{"max_abs_diff", "onnx_size_mb", "cpu_ms_per_item", "verified_samples"}` 写 `output_dir/export_report.json` 并返回该 report。
  - `scripts/export_topic_classifier.py`：读 `VAL`、调用 `export_to_onnx`，打印 report（max diff、大小、延迟），失败退出码 1；`sys.stdout.reconfigure(encoding="utf-8")`。
  - 测试 `test_topics_export_metadata.py`：`build_labels_metadata` 含 17 类按序、threshold/max_length/base_model/created_at；`validate_labels_json`（若有需要）对错序/缺类/labels 数 ≠17 抛 `ValueError`。

- [ ] **Step 1: 写测试与实现**（先写 metadata 测试并跑红，再实现 `export_onnx.py` 并通过；`torch.onnx.export` 调用先用 Context7 核实 opset/dynamic_axes 参数形态与本机 torch 2.14 行为）。

- [ ] **Step 2: 真实导出（非单测验证）**
```bash
uv run python -m scripts.export_topic_classifier
```
期望：`data/topic/model/model.onnx`、`tokenizer/`、`labels.json`、`export_report.json` 生成；`max_abs_diff < 1e-3`；打印 CPU 延迟；`uv run python - <<'PY'` 用 `OnnxTopicClassifier(settings.topic_model_dir)` 对「买大了想退」「今天天气怎么样」做一次真实预测，确认输出标签合理（如 `退换货+尺码`、`其他`）。若 `torch.onnx.export` 与 transformers 5.22 冲突 → **停下问用户**，不擅自改方案 B；把情况记 dev-notes。

- [ ] **Step 3: 运行测试通过**：`uv run pytest tests/test_topics_export_metadata.py tests/test_topics_service.py -q` → PASS。

- [ ] **Step 4: 追记 dev-notes 并提交**

```bash
git add topic_ml/export_onnx.py scripts/export_topic_classifier.py tests/test_topics_export_metadata.py dev-notes/ch10.md
git commit -m "feat(ch10): 导出 ONNX 模型并校验 PyTorch/ORT logits 一致"
```

---

### Task 11: 评测报告、错例复核与人工判定闸口

**Files:**
- Create: `topic_ml/evaluate.py`、`scripts/evaluate_topic_classifier.py`
- Modify: `scripts/apply_topic_review.py`（本任务补 `--errors` 分支：读 `ERROR_REVIEW_JSON["rows"]` + `ERROR_REVIEW_CORRECTIONS` → `apply_error_review_corrections` → 写 `ERROR_REVIEW_REPORT`；校验失败退出 1 不落盘）
- Test: `tests/test_topics_ml_evaluate.py`

**Interfaces:**
- Consumes: `topic_ml.metrics`、`app.topics.classifier.OnnxTopicClassifier`、`app.topics.text_clean.clean_rules`、`topic_ml.review`（错例渲染/合并）、`topic_ml.paths`、`settings.topic_model_dir`。
- Produces：
  - `topic_ml.evaluate.build_error_rows(gold_labels, pred_labels, prob_rows, texts, ids, *, top_n: int = 20) -> list[dict]`：整句标签集合不完全相等即错；每条 `{"id", "text", "gold": [...], "pred": [...], "error_count": int, "avg_pred_prob": float, "probs": {label: prob}}`；按 `(-error_count, avg_pred_prob)` 升序排序取前 `top_n`。
  - `topic_ml.evaluate.render_error_review_md(rows) -> str`（人看的表格：id / 问题 / 金标 / 预测 / 概率）；`render_report_md(payload: dict, *, error_review_report: dict | None) -> str`（spec §13.1 六段：数据构成、训练曲线、测试集总览、每类指标表、17 个混淆矩阵、跨类混淆、抽审一致率、错例复核结论、验收结论）。
  - `scripts/evaluate_topic_classifier.py`：读 `data/topic/model/` 的 ONNX 模型 + `TEST` split；预测（`clean_rules` 后送 `OnnxTopicClassifier.predict`）；算 `summary_scores / per_class_report / confusion_matrices / cross_confusions`；写 `eval/results/ch10-topic-classifier.json`（含 summary、per_class、confusions、cross_confusions、counts、model_dir 时间戳）、`data/topic/eval/error_review.md`、`data/topic/eval/error_review.json`（`{"rows": [...], "total": n}`）；**不覆盖已存在的 `error_review_corrections.json`**（不存在才写 `{}`）；读 `error_review_report.json`（若有）渲染报告到 `eval/reports/{date.today().isoformat()}-ch10-topic-classifier.md`；打印总览与最弱 3 类；`sys.stdout.reconfigure(encoding="utf-8")`。
  - `scripts/apply_topic_review.py --errors`：读 `error_review.json["rows"]` 与 corrections，调 `apply_error_review_corrections`，写 `error_review_report.json`，打印 `reviewed / model_wrong / label_wrong`；校验错误退出 1 不落盘。

- [ ] **Step 1: 写失败测试 `tests/test_topics_ml_evaluate.py`**
- `build_error_rows`：整句全对的不入列；计算 error_count（对称差大小）与 avg_pred_prob；排序正确、top_n 截断。
- `render_error_review_md` 含 id/文本/金标/预测；`render_report_md` 在 `error_review_report=None` 时含「待人工复核」，传入 report 时含 model_wrong/label_wrong 计数与明细；含 17 类指标行与 17 个混淆矩阵标题。
- `apply_error_review_corrections`（Task 7 实现的）在这里补充端到端断言：用 `build_error_rows` 造 rows → 合法 corrections 写 report；非法 corrections 抛错且不产生报告文件（脚本层测试可选，函数层已测则测函数）。

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_ml_evaluate.py -q` → ImportError。

- [ ] **Step 3: 实现** 上述模块与脚本。

- [ ] **Step 4: 运行测试通过**：`uv run pytest tests/test_topics_ml_evaluate.py -q` → PASS。

- [ ] **Step 5: 真实评测**
```bash
uv run python -m scripts.evaluate_topic_classifier
```
检查 `eval/reports/<date>-ch10-topic-classifier.md` 生成、`eval/results/ch10-topic-classifier.json` 生成、`data/topic/eval/error_review.md` 前 20 条错例；记录总览指标与最弱类到 dev-notes。

- [ ] **Step 6: 人工错例复核（停下来等用户）**
把 `data/topic/eval/error_review.md` 的错例清单呈现给用户（每条 id / 问题 / 金标 / 预测 / 概率），说明判定方式：
> 「请逐条判 `model_wrong` 或 `label_wrong`（后者请附正确标签）；可以改 `data/topic/eval/error_review_corrections.json`（格式 `{"<id>": {"verdict": "label_wrong", "corrected_labels": [...]}}`），或直接告诉我就行。」
**停下等待用户回复/改文件**。收到后写入 corrections（按用户原话），运行：
```bash
uv run python -m scripts.apply_topic_review --errors
uv run python -m scripts.evaluate_topic_classifier   # 刷新报告里的错例复核结论
```
核对报告 md 含 `error_review_report.json` 的结论；把用户判定原话与统计记入 dev-notes（**不改测试集重算分数**）。

- [ ] **Step 7: 追记 dev-notes 并提交（报告 md 入库、results 忽略）**

```bash
git add topic_ml/evaluate.py scripts/evaluate_topic_classifier.py scripts/apply_topic_review.py tests/test_topics_ml_evaluate.py eval/reports/*-ch10-topic-classifier.md dev-notes/ch10.md
git commit -m "feat(ch10): 测试集评测报告与错例复核流程"
```

---

### Task 12: 手动归类 CLI、主题分布页（Vibe Coding）与路由

**Files:**
- Create: `scripts/classify_topics.py`、`static/topics.html`
- Modify: `app/topics/batch.py`（加 `classify_all_pending`）、`app/main.py`（加 `/admin/topics` 路由）、`static/admin.html`（页头加链接）
- Test: `tests/test_topics_batch_worker.py`（追加 `classify_all_pending` 测试）、`tests/test_frontend_topics.py`

**Interfaces:**
- Consumes: `classify_pending`、`TopicClient`、`async_session_factory/engine`、`settings.topics_batch_size/topics_service_url`、Task 4 的 `GET /api/topics/distribution`。
- Produces：
  - `app.topics.batch.classify_all_pending(session_factory, client, *, batch_size: int = 64) -> tuple[int, int]`：循环 `classify_pending` 直到 `written == 0`，累加 `written` 返回 `(total_written, remaining)`。
  - `scripts/classify_topics.py`：`--all`（用 `classify_all_pending`，忽略 10 条门槛）、`--limit N`（只跑一批，默认 `settings.topics_batch_size`）、`--service-url`；打印每批进度与最终 `classified=N remaining=M`；`TopicServiceError` 打印错误退出码 1；关闭前 `await engine.dispose()`；UTF-8。
  - `static/topics.html`：按 spec §10.2 的 Vibe Coding 首版效果（同 admin 暖纸风格、标题「Mew 客服 · 主题分布」、返回审核后台链接、已归类/待归类/多标签说明、17 类按 count 降序横向柱状图（纯 CSS/SVG）、零条类目弱化、空态提示 `uv run python -m scripts.classify_topics --all`、刷新按钮、非 200 显示错误）；`app.main` 增加 `GET /admin/topics` 返回该文件；`static/admin.html` 页头加「主题分布」链接到 `/admin/topics`。

- [ ] **Step 1: 写失败测试**

`tests/test_topics_batch_worker.py` 追加：
```python
async def test_classify_all_pending_loops_batches(sqlite_session_factory):
    # 5 条未归类 + FakeClient：batch_size=2 → 返回 (5, 0)，FakeClient 被调 3 次（2,2,1）
```
`tests/test_frontend_topics.py`：
```python
async def test_admin_topics_route_serves_page():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        resp = await c.get("/admin/topics")
    assert resp.status_code == 200
    assert "主题分布" in resp.text and "/api/topics/distribution" in resp.text

async def test_admin_page_links_to_topics():
    # GET /admin -> 200 且包含 /admin/topics
```

- [ ] **Step 2: 运行确认失败**：`uv run pytest tests/test_topics_batch_worker.py tests/test_frontend_topics.py -q` → FAIL/ImportError。

- [ ] **Step 3: 实现** `classify_all_pending`、`scripts/classify_topics.py`、`static/topics.html`、`main.py` 路由、`admin.html` 链接。

- [ ] **Step 4: 运行测试**：`uv run pytest tests/test_topics_batch_worker.py tests/test_frontend_topics.py -q` → PASS。

- [ ] **Step 5: 前端效果自检（Vibe Coding，不套 TDD/code review）**
用 `uv run uvicorn app.main:app --port 8000`（或后面 Task 13 起服务后）在浏览器/截图看 `/admin/topics` 效果；如有用户描述的效果调整，按用户反馈直接改 `static/topics.html`；空数据态与有数据态都确认。把用户对前端的关键原话/反馈记 dev-notes。

- [ ] **Step 6: 追记 dev-notes 并提交**

```bash
git add app/topics/batch.py scripts/classify_topics.py static/topics.html static/admin.html app/main.py tests/test_topics_batch_worker.py tests/test_frontend_topics.py dev-notes/ch10.md
git commit -m "feat(ch10): 手动归类 CLI、/admin/topics 主题分布页与路由"
```

---

### Task 13: 验收脚本 `eval/run_ch10_eval.py` 与真实验收

**Files:**
- Create: `eval/run_ch10_eval.py`
- 无新单测（验收脚本本身是真实验证；`tests/test_ch10_eval_data.py` 已在 Task 7）

**Interfaces:**
- Consumes: Task 8 数据产物、Task 11 评测报告、Task 12 服务与页面、`ACCEPTANCE_SEEDS`、`taxonomy.LABELS`、`TOPICS_SERVICE_URL`、`http://localhost:8000`、MySQL。
- Produces：
  - CLI `uv run python -m eval.run_ch10_eval --case {data,metrics,multi-label,batch,all}`（`--case` 必填）。
  - `data`：读 `data/topic` 文件断言 spec §13.3：
    - `labeled.jsonl`：`origin=="synthetic"` ≥ 1100（允许补造后略多，断言 ≥1100 且 singles+multi+boundary 配额均达标：单标签 850、多标签 200、边界 50 可由 bucket 统计）；`origin=="real"` ≥ 1；`origin=="acceptance"` == 6；17 类标签全覆盖；多标签（len(labels)≥2）条数 ≥ 200；所有 labels 过 `validate_labels`。
    - `splits/{train,val,test}.jsonl`：id 集合两两无交集、归一化文本两两无交集；17 类三份都出现；6 条验收种子全在 test；`train_augmented.jsonl` 的 id 全是 `aug-*`、`augmented_from` 属于 train、变体归一化键不在 val/test 且不在 train 原文。
    - `spotcheck_report.json`：`sampled == 40`、`0 <= agreement_rate <= 1`。
    - 打印各来源条数、split 条数、多标签条数、一致率。
  - `metrics`：读 `eval/results/ch10-topic-classifier.json` 断言 `summary` 有 6 个键、`per_class` 17 行每行有 `label/precision/recall/f1/support/tp/fp/fn/tn`、`confusion_matrices` 17 项、`cross_confusions` 是 list；`eval/reports/` 下存在 `*-ch10-topic-classifier.md` 且含 17 个类目名与「错例复核」；`spotcheck_report.json` 存在；`error_review_report.json` 存在且 `reviewed == total_errors`（若 `total_errors > 0` 则 `reviewed > 0`；无错例时 allowed `reviewed == 0`）；打印总结与 F1 最低 3 类。
  - `multi-label`：`httpx.AsyncClient` POST `{settings.topics_service_url}/classify` `{"texts": [6 条验收种子文本]}`；断言每条 `set(gold) ⊆ set(pred)` 且 `"其他" not in pred`；`acc-01` 同时含 `退换货` 与 `尺码`；打印每条 gold/pred/gold 概率；任一失败退出 1。
  - `batch`：`subprocess.run([sys.executable, "-m", "scripts.classify_topics", "--all"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")` 退出码 0（打印尾部）；GET `http://localhost:8000/api/topics/distribution`：200、`len(items)==17`、`[i["label"] for i in items] == list(LABELS)`、`unclassified == 0`、`total_classified >= 1`、`sum(i["count"] for i in items) >= total_classified`；GET `http://localhost:8000/admin/topics`：200 且含「主题分布」；DB 查 `low_confidence_questions` 总数与 `topic_classifications` 行数相等且无孤儿 `question_id`；打印按 count 降序分布表。
  - `all`：依次 `data → metrics → multi-label → batch`，任一失败最终退出 1；全程 `sys.stdout.reconfigure(encoding="utf-8")`。

- [ ] **Step 1: 实现 `eval/run_ch10_eval.py`**（参照 `eval/run_ch09_eval.py` 的 argparse/UTF-8/subprocess 结构）。

- [ ] **Step 2: 零上游验收**：`uv run python -m eval.run_ch10_eval --case data` → 退出码 0；`uv run python -m eval.run_ch10_eval --case metrics` → 退出码 0（此时 Task 8/11 已完成并含人工结论）。

- [ ] **Step 3: 起服务做验收 2/3**
先起推理服务（后台）：`uv run uvicorn app.topics.service:app --host 127.0.0.1 --port 9103`；再起主应用（后台）：`uv run uvicorn app.main:app --port 8000`（如担心飞轮/评估定时器在验收期间动库，可临时设 `FLYWHEEL_ENABLED=false EVAL_SCHEDULE_ENABLED=false`，验收完恢复正常说明写入 dev-notes）。
```bash
uv run python -m eval.run_ch10_eval --case multi-label
uv run python -m scripts.classify_topics --all
uv run python -m eval.run_ch10_eval --case batch
```
记录验收 3 输出（「买大了想退」预测标签与概率）与验收 2 分布表到 dev-notes；人工打开 `/admin/topics` 确认柱状图展示正常（截图或描述）。若某条验收种子未命中金标：分析原因（阈值/数据/训练），按规矩修复并重训重评，把返工记 dev-notes（不擅自放宽验收断言）。

- [ ] **Step 4: 全量单测**：`uv run pytest -q` → 全绿，记录测试总数。

- [ ] **Step 5: 追记 dev-notes 并提交**

```bash
git add eval/run_ch10_eval.py dev-notes/ch10.md
git commit -m "test(ch10): 验收脚本（data/metrics/multi-label/batch）与真实验收结果"
```

---

### Task 14: 文档、全量验证、code review 与 finish

**Files:**
- Modify: `CLAUDE.md`（章节状态表 ch10 行标记已完成；分支现状；权威文档表加 ch10 spec/plan；常用命令加 ch10 数据/训练/导出/评测/服务/批处理/验收命令；布局图加 `app/topics/`、`topic_ml/`、`static/topics.html`、`sql/07_schema.sql`；功能地图新增 ch10 节；坑列表补充 ch10 实测坑；测试计数更新；设计决策表补 ch10 关键决策）
- Modify: `README.md`（面向人：ch10 做了什么、快速开始、验收结果、关键取舍）
- Modify: `dev-notes/ch10.md`（finish 留痕）

- [ ] **Step 1: 文档更新**（以实际实现与实测结果为准，不写未验证内容；测试总数用 `uv run pytest -q` 实际输出）。

- [ ] **Step 2: 全量验证并记录证据**
```bash
uv run pytest -q
uv run python -m eval.run_ch10_eval --case data
uv run python -m eval.run_ch10_eval --case metrics
# 推理服务与主应用仍在跑时：
uv run python -m eval.run_ch10_eval --case multi-label
uv run python -m eval.run_ch10_eval --case batch
```
把命令与实际输出摘要记入 dev-notes 与交付说明（功能演示命令、测试结果、dev-notes 路径）。

- [ ] **Step 3: 提交文档**

```bash
git add CLAUDE.md README.md dev-notes/ch10.md
git commit -m "docs(ch10): 同步 ch10 现状、命令、坑与交付留痕"
```

- [ ] **Step 4: 整分支 code review（Superpowers：superpowers:requesting-code-review / code-review）**
按流程请求评审（fresh reviewer，给出 spec 与分支 diff，不带结论）；收到意见后按 `superpowers:receiving-code-review` 逐条核实、修复/反驳；修复后重跑全量测试与相关验收；把评审结论、修复项与 deferred 项记入 `dev-notes/ch10.md` 并提交。

- [ ] **Step 5: finish（Superpowers：superpowers:finishing-a-development-branch）**
按流程把 `ch10-topic-classifier` 本地合并回 `main`（按项目惯例可推送 `origin`，推送前确认）；在 `dev-notes/ch10.md` 追加 finish 段（合并 commit、验收结论、遗留事项）；确保 `git status` 只剩不入库的 `.claude/`、`create-db-template.sql` 等既有未跟踪项；最终向用户交付：功能演示命令、测试结果、dev-notes 路径。
