"""连通性冒烟：真打上游一次，验证 base_url / model / key / 结构化输出 method。

这是一个**人跑的脚本**，不是单元测试——它花钱、要网络、结果不确定。
它回答的是 spec §12 的待实测项：上游到底认哪个模型名、
with_structured_output 到底走哪个 method、流式 chunk 有没有 .text。

结论会写进 dev-notes，后续任务照结论实现。
"""

import sys

from pydantic import BaseModel

from app.llm import get_chat_model


class Probe(BaseModel):
    """冒烟用临时 schema。刻意选两个不同类型的字段，能看出类型是否被正确解析。"""

    city: str
    population: int


def main() -> None:
    model = get_chat_model()
    print(f"[config]    base_url={model.openai_api_base} model={model.model_name}")

    # ── 纯文本 ──
    text = model.invoke("用一句话介绍杭州").content
    print(f"[plain]     {text[:80]}")

    # ── 流式：chunk.text 是否可用（Task 6 的 SSE 依赖它）──
    chunks = list(model.stream("数到三"))
    texts = [c.text for c in chunks]
    print(f"[stream]    {len(chunks)} chunks, .text 可用 → {''.join(texts)[:40]!r}")

    # ── 结构化输出：哪个 method 通（Task 7 照此实现）──
    for method in ("function_calling", "json_schema", "json_mode"):
        try:
            out = model.with_structured_output(Probe, method=method).invoke(
                "杭州有多少人口？只要数字，不用解释。"
            )
        except Exception as exc:  # noqa: BLE001 — 冒烟就是要看见任何失败
            print(f"[structured/{method}] 失败：{type(exc).__name__}: {exc}")
            continue
        print(f"[structured/{method}] {out!r}")
        print(f"\n>>> 结论：with_structured_output 走 {method}")
        return

    raise SystemExit("三种 method 都不通，停下上报")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
