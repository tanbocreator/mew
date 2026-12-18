"""阈值选择纯逻辑：Youden J 最大、并列取低 FPR、再并列取高阈值。"""

from scripts.calibrate_evidence_confidence import select_threshold


def test_select_threshold_max_youden_and_tie_breaks():
    scores = [0.9, 0.8, 0.7, 0.3, 0.2]
    labels = [True, True, True, False, False]
    choice = select_threshold(scores, labels, step=0.1)
    assert choice.threshold == 0.7
    assert choice.tpr == 1.0 and choice.fpr == 0.0 and choice.youden_j == 1.0


def test_tie_prefers_lower_fpr_then_higher_threshold():
    # 正负分数相同：任何阈值都不能把两者分开，J 恒为 0。
    # 并列时先取 FPR 更低（阈值 > 0.5），再取更高阈值（0.1 步长下为 1.0）。
    choice = select_threshold([0.5, 0.5], [True, False], step=0.1)
    assert choice.youden_j == 0.0
    assert choice.fpr == 0.0 and choice.tpr == 0.0
    assert choice.threshold == 1.0
