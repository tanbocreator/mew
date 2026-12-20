"""ch10 验收种子数据契约。"""

from app.topics.taxonomy import validate_labels
from topic_ml.split import ACCEPTANCE_SEEDS


def test_acceptance_seeds_valid_and_canonical():
    assert len(ACCEPTANCE_SEEDS) == 6
    assert len({seed["id"] for seed in ACCEPTANCE_SEEDS}) == 6
    for seed in ACCEPTANCE_SEEDS:
        assert seed["labels"] == validate_labels(seed["labels"])
    by_id = {seed["id"]: seed for seed in ACCEPTANCE_SEEDS}
    assert by_id["acc-01"]["text"] == "买大了想退"
    assert by_id["acc-01"]["labels"] == ["退换货", "尺码"]
