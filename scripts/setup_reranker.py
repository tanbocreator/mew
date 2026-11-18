"""把 bge-reranker-v2-m3 下载到固定的 D 盘目录（spec §8.2）。

目录刻意固定、显眼，不跟项目放在一起：

    D:\\MewHelp-Reranker\\
        models\\bge-reranker-v2-m3\\   ← 模型文件
        hf-cache\\                     ← HuggingFace 缓存

下载完成后只打印 `RERANK_MODEL_PATH=...`，**不自动改 `.env`**——
配置是用户的，脚本不替人做决定。

国内网络可加镜像：

    uv run python -m scripts.setup_reranker --hf-endpoint https://hf-mirror.com

用法（必须在仓库根目录）：
    uv run python -m scripts.setup_reranker
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(r"D:\MewHelp-Reranker")
MODEL_DIR = ROOT / "models" / "bge-reranker-v2-m3"
CACHE_DIR = ROOT / "hf-cache"
REQUIRED_FILES = ("config.json",)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="下载本地重排模型")
    parser.add_argument(
        "--hf-endpoint",
        default="",
        help="HuggingFace 端点，例如 https://hf-mirror.com；留空用官方",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使模型已存在也重新下载",
    )
    args = parser.parse_args()

    # HF_HOME 必须在 import huggingface_hub 之前设置，否则缓存目录已经定死。
    os.environ.setdefault("HF_HOME", str(CACHE_DIR))
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    ROOT.mkdir(parents=True, exist_ok=True)
    print(f"模型根目录：{ROOT}")
    print(f"缓存目录：{os.environ['HF_HOME']}")

    missing = [name for name in REQUIRED_FILES if not (MODEL_DIR / name).exists()]
    if not missing and not args.force:
        print(f"模型已存在，跳过下载：{MODEL_DIR}")
    else:
        from huggingface_hub import snapshot_download

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"下载 BAAI/bge-reranker-v2-m3 → {MODEL_DIR}（首次约 2GB）")
        snapshot_download(
            repo_id="BAAI/bge-reranker-v2-m3",
            local_dir=str(MODEL_DIR),
        )

    missing = [name for name in REQUIRED_FILES if not (MODEL_DIR / name).exists()]
    if missing:
        print(f"下载后仍缺少文件：{missing}", file=sys.stderr)
        return 1

    print("\n下载完成。把下面这行写进本地 .env（不要提交）：")
    print(f"RERANK_MODEL_PATH={MODEL_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
