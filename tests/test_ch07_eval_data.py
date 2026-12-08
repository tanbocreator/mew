"""ch07 评估数据/配置的自检（不打上游）。"""

import json

from app.config import settings
from app.context.budget import compute_budget
from eval.run_ch07_eval import (
    CASES,
    DEFAULT_CONFIG,
    DEFAULT_SCRIPT,
    DEMO_CONFIG,
    DEMO_SCRIPT,
    SUMMARY_SAMPLES,
)


def test_default_script_has_at_least_20_turns():
    assert len(DEFAULT_SCRIPT) >= 20


def test_demo_config_matches_spec():
    assert DEMO_CONFIG == {
        "model_context_window": 18000,
        "max_output_tokens": 2000,
        "max_user_input_tokens": 2000,
        "agent_max_steps": 3,
        "tool_result_max_tokens": 1200,
        "rerank_top_k": 5,
    }


def test_demo_script_is_long_enough_to_trigger_cascade():
    assert len(DEMO_SCRIPT) >= 20
    assert any("1001" in message for message in DEMO_SCRIPT)


def test_case_names_include_required():
    assert {
        "budget",
        "default-20",
        "sidebar-api",
        "demo-cascade",
        "summary-quality",
        "nonblocking",
        "full",
    }.issubset(set(CASES))


def test_summary_samples_have_required_fields():
    rows = [
        json.loads(line)
        for line in SUMMARY_SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 3
    for row in rows:
        assert row["id"]
        assert row["messages"]
        assert row["must_include"]


def test_default_config_layer1_fits_20_turns():
    old = {key: getattr(settings, key) for key in DEFAULT_CONFIG}
    try:
        for key, value in DEFAULT_CONFIG.items():
            setattr(settings, key, value)
        budget = compute_budget()
    finally:
        for key, value in old.items():
            setattr(settings, key, value)

    assert budget.history_budget == 60000
    assert budget.layer1_budget == 42000
