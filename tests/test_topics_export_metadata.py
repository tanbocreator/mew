"""ch10 ONNX 导出 metadata：labels.json 构造与校验。"""

import pytest

from app.topics.taxonomy import LABELS
from topic_ml.export_onnx import build_labels_metadata, validate_labels_metadata


def test_build_labels_metadata():
    meta = build_labels_metadata(
        {"f1_macro": 0.9, "f1_micro": 0.91},
        created_at="2026-12-21T00:00:00+00:00",
    )
    assert meta["labels"] == list(LABELS)
    assert len(meta["labels"]) == 17
    assert meta["threshold"] == 0.5
    assert meta["max_length"] == 128
    assert meta["base_model"] == "hfl/chinese-roberta-wwm-ext"
    assert meta["created_at"] == "2026-12-21T00:00:00+00:00"
    assert meta["val_metrics"] == {"f1_macro": 0.9, "f1_micro": 0.91}


def test_build_labels_metadata_defaults_created_at():
    meta = build_labels_metadata({})
    assert isinstance(meta["created_at"], str) and len(meta["created_at"]) > 10
    validate_labels_metadata(meta)


def test_validate_labels_metadata_rejects_bad_shapes():
    valid = build_labels_metadata({})
    validate_labels_metadata(valid)
    for bad in (
        {**valid, "labels": list(reversed(LABELS))},
        {**valid, "labels": list(LABELS)[:-1]},
        {key: value for key, value in valid.items() if key != "labels"},
    ):
        with pytest.raises(ValueError):
            validate_labels_metadata(bad)


def test_calibrate_threshold_picks_best_on_val():
    from topic_ml.export_onnx import calibrate_threshold

    gold = [["退换货", "尺码"]] * 3
    base = {name: 0.05 for name in LABELS}
    base["退换货"] = 0.9
    base["尺码"] = 0.4
    probabilities = [dict(base) for _ in range(3)]
    threshold, scores = calibrate_threshold(
        probabilities, gold, grid=(0.3, 0.5, 0.7)
    )
    assert threshold == 0.3
    assert scores[0.3] > scores[0.5]
    assert set(scores) == {0.3, 0.5, 0.7}
