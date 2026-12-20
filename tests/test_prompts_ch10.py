"""ch10 Prompt 结构/契约断言（质量由真上游 probe 与抽审验证）。"""

from app.prompts.topic import (
    CLEAN_SYSTEM_PROMPT,
    GENERATE_SYSTEM_PROMPT,
    LABEL_SYSTEM_PROMPT,
    CleanedBatch,
    GeneratedQuestions,
    PrelabelBatch,
    render_clean_input,
    render_generate_input,
    render_label_input,
)
from app.topics.taxonomy import LABELS

KEY_BOUNDARY_WORDS = ["修", "退", "钱", "货", "补差价", "券", "满减"]


def test_all_prompts_embed_taxonomy_and_boundaries():
    for prompt in (GENERATE_SYSTEM_PROMPT, CLEAN_SYSTEM_PROMPT, LABEL_SYSTEM_PROMPT):
        assert all(label in prompt for label in LABELS)
        assert all(word in prompt for word in KEY_BOUNDARY_WORDS)


def test_label_prompt_has_examples():
    assert "买大了想退" in LABEL_SYSTEM_PROMPT
    assert "会员积分" in LABEL_SYSTEM_PROMPT
    assert "还没签收" in LABEL_SYSTEM_PROMPT


def test_renderers_include_ids_and_fields():
    gen = render_generate_input("single:运费", ["运费"], 5)
    assert "single:运费" in gen and "运费" in gen and "5" in gen

    clean = render_clean_input([("real-0001", "退获怎么弄")])
    assert "real-0001" in clean and "退获怎么弄" in clean

    label = render_label_input([("syn-0001", "邮费是多少")])
    assert "syn-0001" in label and "邮费是多少" in label


def test_structured_models_validate():
    assert GeneratedQuestions.model_validate(
        {"questions": ["邮费怎么算"]}
    ).questions == ["邮费怎么算"]
    cleaned = CleanedBatch.model_validate(
        {"items": [{"id": "real-0001", "text": "退货怎么弄"}]}
    )
    assert cleaned.items[0].id == "real-0001"
    labeled = PrelabelBatch.model_validate(
        {"items": [{"id": "real-0001", "labels": ["退换货", "尺码"]}]}
    )
    assert labeled.items[0].labels == ["退换货", "尺码"]
