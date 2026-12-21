"""`data/topic/` 下所有离线产物的路径常量（data/ 已 gitignore，不进库）。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "topic"

RAW_REAL = DATA_DIR / "raw_real.jsonl"
RAW_SYNTHETIC = DATA_DIR / "raw_synthetic.jsonl"
CLEANED = DATA_DIR / "cleaned.jsonl"
CLEAN_SUMMARY = DATA_DIR / "clean_summary.json"
LABELED = DATA_DIR / "labeled.jsonl"
LABEL_QA = DATA_DIR / "label_qa.json"
LABEL_ERRORS = DATA_DIR / "label_errors.jsonl"
SPOTCHECK_MD = DATA_DIR / "spotcheck.md"
SPOTCHECK_CORRECTIONS = DATA_DIR / "spotcheck_corrections.json"
SPOTCHECK_SAMPLE = DATA_DIR / "spotcheck_sample.json"
SPOTCHECK_REPORT = DATA_DIR / "spotcheck_report.json"

SPLITS_DIR = DATA_DIR / "splits"
TRAIN = SPLITS_DIR / "train.jsonl"
VAL = SPLITS_DIR / "val.jsonl"
TEST = SPLITS_DIR / "test.jsonl"
TRAIN_AUGMENTED = SPLITS_DIR / "train_augmented.jsonl"
SPLIT_SUMMARY = DATA_DIR / "split_summary.json"
AUGMENT_SUMMARY = DATA_DIR / "augment_summary.json"

MODEL_DIR = DATA_DIR / "model"
BASE_MODEL_DIR = DATA_DIR / "base_model"

EVAL_DIR = DATA_DIR / "eval"
ERROR_REVIEW_MD = EVAL_DIR / "error_review.md"
ERROR_REVIEW_JSON = EVAL_DIR / "error_review.json"
ERROR_REVIEW_CORRECTIONS = EVAL_DIR / "error_review_corrections.json"
ERROR_REVIEW_REPORT = EVAL_DIR / "error_review_report.json"
