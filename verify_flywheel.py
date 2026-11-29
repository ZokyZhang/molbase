# -*- coding: utf-8 -*-
"""
飞轮入口修复的端到端验收：整改前（备份库） vs 整改后（现库）。

与 _diag_ab_quant.py 的区别：那个脚本用裸 BM25 在内存里比，只能证明「料」有增益；
这里走**完整编排器**（BM25 + 图一跳 + 语义腿 + 置信度闸门），
才能回答用户真正关心的两件事：
    1. 该召回的东西召回了吗（top5 命中率）
    2. 召回后没有被弃答闸门误杀（弃答率）

用法：
    python verify_flywheel.py [备份库路径]
备份库默认取 data/molbase.db.bak-20261125-231619。
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from molbase.config import DB_PATH
from molbase.orchestrator import Orchestrator

# 查询 + 客观判据：命中条目的「标题+正文」必须包含全部关键词才算真命中。
# 判据刻意选「概念词」而非「句子」，避免同义表述被判成没命中。
CASES = [
    ("知识库四层结构是什么", ["四层"]),
    ("弃答率怎么降低", ["弃答"]),
    ("飞轮为什么转不起来", ["飞轮"]),
    ("token 节省怎么统计", ["token", "节省"]),
    ("向量预计算表怎么设计", ["vector_index"]),
    ("置信度阈值怎么标定", ["CONF_"]),
    ("chunk 切分粒度怎么定", ["chunk"]),
    ("RRF 融合怎么实现", ["RRF"]),
    ("topic_tree 是做什么的", ["topic_tree"]),
    ("为什么弃答闸门会被打穿", ["弃答", "闸门"]),
]

DEFAULT_BAK = "data/molbase.db.bak-20261125-231619"


def judge(hits, kws) -> tuple[bool, int | None]:
    """
    判命中：把 top_k 条结果的内容合并成一个上下文再判（贴近真实用法）。

    为什么用「合并」而不是「单条」：检索返回的 5 条是整体交给大模型的最小上下文，
    答案常分布在相邻两条切片里（比如「弃答」在 §2、「闸门」在 §3）。
    按单条判会把这种「拼起来就完整」的情况误记成未命中。
    同时保留单条名次，用于判断是不是一条就能答。
    """
    merged = "\n".join(((r.title or "") + (r.content or "")).lower() for r in hits)
    ok = all(k.lower() in merged for k in kws)
    pos = None
    for i, r in enumerate(hits, 1):
        blob = ((r.title or "") + (r.content or "")).lower()
        if all(k.lower() in blob for k in kws):
            pos = i
            break
    return ok, pos


def run(db: Path, label: str) -> dict:
    orc = Orchestrator(db_path=db)
    hit = abstain = 0
    rows = []
    try:
        for q, kws in CASES:
            resp = orc.query(q, top_k=5)
            ok, pos = judge(resp.results, kws)
            hit += ok
            abstain += bool(resp.abstain)
            rows.append((q, ok, pos, resp.abstain, resp.confidence,
                         (resp.results[0].title or "")[:34] if resp.results else "-"))
    finally:
        orc.close()

    print(f"\n{'=' * 78}\n## {label}   (条目 {len(orc.store.all_entries()) if False else '?'})\n{'=' * 78}")
    for q, ok, pos, ab, conf, t1 in rows:
        flag = "命中" if ok else "未中"
        print(f"  {'✓' if ok else '✗'} {flag} 名次={str(pos or '无'):<3} "
              f"conf={conf:.2f} {'弃答' if ab else '     '}  {q:<22} top1={t1}")
    print(f"\n  top5 命中率 {hit}/{len(CASES)} = {100 * hit / len(CASES):.0f}%   "
          f"弃答 {abstain}/{len(CASES)} = {100 * abstain / len(CASES):.0f}%")
    return {"hit": hit, "abstain": abstain, "n": len(CASES)}


def main() -> None:
    bak = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BAK)
    if not bak.exists():
        print(f"[err] 找不到基线库 {bak}")
        return
    tmp = Path(tempfile.mkdtemp(prefix="molbase_verify_")) / "base.db"
    shutil.copy2(bak, tmp)

    before = run(tmp, f"整改前（{bak.name}）")
    after = run(Path(DB_PATH), "整改后（现库：清空壳+洗NUL+reports回流+切分）")

    print(f"\n{'=' * 78}\n## 增益\n{'=' * 78}")
    print(f"  top5 命中：{before['hit']}/{before['n']} → {after['hit']}/{after['n']}  "
          f"（{100 * (after['hit'] - before['hit']) / before['n']:+.0f} pt）")
    print(f"  弃答条数：{before['abstain']} → {after['abstain']}  "
          f"（{after['abstain'] - before['abstain']:+d}）")


if __name__ == "__main__":
    main()
