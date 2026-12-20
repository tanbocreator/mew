import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def _isolate_dotenv(monkeypatch):
    """配置默认值测试不能受本机 `.env` 影响。

    `_env_file=None` 只关掉 dotenv 文件源，**关不掉环境变量**；而
    `langsmith` 的 pytest 插件会在启动时把 `.env` 灌进 `os.environ`。
    本机一旦在 `.env` 里配了 `RERANK_MODEL_PATH`，默认值断言就会红。
    这里把所有配置字段对应的环境变量清掉，再让 `_env_file=None` 生效。
    """
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_settings_reads_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    s = Settings(_env_file=None)

    assert s.llm_base_url == "http://example.test/v1"
    assert s.llm_api_key == "sk-test"
    assert s.llm_model == "test-model"


def test_settings_context_defaults():
    """_env_file=None 让本测试与实际 .env 隔离，否则 Task 2 建出 .env 后会串味。"""
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")

    assert s.llm_temperature == 0.3
    assert s.model_context_window == 131072
    assert s.context_keep_turns == 60


def test_settings_session_caps_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.max_sessions == 1000
    assert s.session_ttl_seconds == 3600


def test_rag_settings_defaults():
    s = Settings(
        _env_file=None,
        llm_base_url="http://x",
        llm_api_key="k",
        llm_model="m",
    )
    expected = {
        "embed_batch_size": 16,
        "embed_timeout_seconds": 30,
        "embed_warmup": True,
        "embed_warmup_timeout_seconds": 60,
        "milvus_uri": "http://192.168.172.130:19530",
        "milvus_token": "",
        "milvus_collection": "knowledge",
        "milvus_consistency_level": "Strong",
        "rag_top_k": 3,
        "rag_score_threshold": 0.4,
        "rag_dense_top_k": 50,
        "rag_sparse_top_k": 50,
        "rag_fusion_top_k": 50,
        "rag_rerank_top_n": 10,
        "rag_rrf_k": 60,
        "rag_rerank_min_score": 0.0,
        "rag_rewrite_timeout_seconds": 3,
        "rag_self_check_timeout_seconds": 3,
        "rag_pool_timeout_seconds": 2,
        "rag_tool_timeout_seconds": 15,
        "rerank_model_path": "",
        "rerank_device": "cuda",
        "rerank_max_length": 512,
        "rerank_batch_size": 16,
        "rerank_warmup": True,
        "rerank_warmup_timeout_seconds": 60,
        "knowledge_dir": "knowledge",
        "chunk_max_chars": 500,
        "chunk_overlap_chars": 80,
        "qa_dedup_threshold": 0.95,
        "qa_mining_batch_size": 8,
        "qa_mining_conversation_limit": 200,
        "qa_transcript_max_chars": 4000,
    }
    for name, value in expected.items():
        assert getattr(s, name) == value, name


def test_judge_settings_are_gone():
    """灰色区间判定已退役，配置项必须一起消失，不能留半截。"""
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    for name in (
        "rag_judge_accept_score",
        "rag_judge_reject_score",
        "rag_judge_timeout_seconds",
    ):
        assert not hasattr(s, name)


def test_ch06_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.coreference_history_messages == 10
    assert s.coreference_timeout_seconds == 6.0
    assert s.intent_model == ""
    assert s.intent_escalation_model == ""
    assert s.intent_escalation_threshold == 0.6
    assert s.intent_escalation_timeout_seconds == 5.0
    assert s.query_expansion_timeout_seconds == 3.0
    assert s.query_expansion_max_queries == 4
    assert s.refund_retrieval_timeout_seconds == 20.0
    assert s.order_picker_limit == 3


def test_ch07_context_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")

    expected = {
        "model_context_window": 131072,
        "max_output_tokens": 2000,
        "max_user_input_tokens": 2000,
        "tool_result_max_tokens": 1200,
        "rerank_top_k": 0,
        "context_keep_turns": 60,
        "context_turn_tokens": 1000,
        "context_system_reserve_tokens": 2640,
        "context_evidence_tokens_per_chunk": 200,
        "context_summary_reserve_tokens": 400,
        "context_safety_margin_tokens": 256,
        "context_min_raw_turns": 2,
        "context_assistant_prefix_chars": 40,
        "summary_timeout_seconds": 20.0,
        "summary_max_output_tokens": 300,
        "summary_max_chars": 400,
        "write_barrier_timeout_seconds": 2.0,
        "log_file": "log/app.log",
        "conversation_list_limit": 50,
        "conversation_history_limit": 500,
    }
    for name, value in expected.items():
        assert getattr(s, name) == value, name


def test_ch09_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.evidence_confidence_threshold == 0.41
    assert s.low_confidence_snapshot_top_n == 5
    assert s.flywheel_enabled is True
    assert s.flywheel_poll_interval_seconds == 3.0
    assert s.flywheel_batch_size == 5
    assert s.flywheel_llm_timeout_seconds == 15.0
    assert s.flywheel_dedupe_candidate_limit == 100
    assert s.eval_schedule_enabled is True
    assert s.eval_schedule_interval_hours == 24.0
    assert s.langfuse_base_url == ""
    assert s.langfuse_public_key == ""
    assert s.langfuse_secret_key == ""


def test_topics_settings_defaults():
    s = Settings(_env_file=None, llm_base_url="x", llm_api_key="y", llm_model="z")
    assert s.topics_enabled is True
    assert s.topics_poll_interval_seconds == 30.0
    assert s.topics_batch_min_size == 10
    assert s.topics_batch_size == 64
    assert s.topics_service_url == "http://127.0.0.1:9103"
    assert s.topics_service_timeout_seconds == 15.0
    assert s.topic_model_dir == "data/topic/model"
