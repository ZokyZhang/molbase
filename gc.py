# -*- coding: utf-8 -*-
"""
历史脏数据清理（可重复运行，默认只读）。

解决的问题（飞轮入口修复的配套动作）：
1. **空壳条目**：自动化测试造出的「P0黑盒测试专用知识点」等 14 字条目，
   在库里占 32/53 条 kb:: 名额，却携带零信息，会挤掉真实的 top_k 位置。
2. **NUL 污染条目**：UTF-16LE 残留使每个字符后跟 \\x00。SQLite 的 length()
   在首个 NUL 处截断（18 万字正文 SQL 侧只看见 3 个字符），
   造成「治理脚本查不到、检索侧全噪声」的口径分裂。清洗是幂等的。

用法：
    python gc.py                 # 只体检，打印将要处理的内容（不写库）
    python gc.py --apply         # 实际执行：删空壳 + 清洗 NUL 条目
    python gc.py --apply --stubs-only     # 只删空壳
    python gc.py --apply --nul-only       # 只清洗 NUL
"""
from __future__ import annotations

import re
import sys

from molbase.config import DB_PATH, INGEST_MIN_CONTENT_CHARS
from molbase.orchestrator import sanitize_text
from molbase.store import Store

# 空壳判定的「垃圾标记」：只删同时满足「短 + 带测试痕迹」的条目。
# 不做「只按长度删」——「虚拟机 IP 是 10.0.0.200」只有 27 字却是真知识，
# 按长度硬删会误杀这类高价值的环境信息。
JUNK_MARKERS = ("黑盒测试", "补数测试", "埋点", "测试专用", "test-metrics")

# 单元测试残留的 entry_id 命名空间。
# 为什么单列：测试用例直接 new Orchestrator() 时默认连的是生产库
# （Orchestrator(db_path=DB_PATH)），于是 evo_a / tg_ops / led_a 这类
# 5~21 字的假条目就住进了知识库。它们的标题往往就是查询词本身
# （title="数据库索引"，content="数据库索引"），BM25 标题权重 3.0
# 会把它们顶到 top1 —— 这是「召回看起来有结果、实际全是空话」的隐形杀手。
TEST_ID_RE = re.compile(r"^(evo_|rw_|tg_|led_|tk_|rej_|demo::|draft::|qg_|ws_|mt_)")

# 测试用临时文件名误入生产库的条目（test_ingest_knowledge_dir 造的文件名）。
# 内容与 kb::虚拟机环境与访问 重复，删掉不损失信息。
TEST_FILE_IDS = ("kb::部署-虚拟机",)


def is_stub(entry, min_chars: int) -> bool:
    """短正文且带测试痕迹 —— 两者同时成立才判为空壳。"""
    body = (entry.content or "").strip()
    if len(body) >= min_chars:
        return False
    if entry.entry_id in TEST_FILE_IDS or TEST_ID_RE.match(entry.entry_id):
        return True
    blob = f"{entry.entry_id} {entry.title or ''}"
    return any(m in blob for m in JUNK_MARKERS)



def has_nul(text: str) -> bool:
    return bool(text) and ("\x00" in text or "\ufeff" in text)


def main() -> None:
    apply = "--apply" in sys.argv
    stubs_only = "--stubs-only" in sys.argv
    nul_only = "--nul-only" in sys.argv
    do_stubs = not nul_only
    do_nul = not stubs_only

    store = Store(DB_PATH)
    entries = store.all_entries()
    print(f"[scan] 总条目 {len(entries)}")

    stubs = [e for e in entries if is_stub(e, INGEST_MIN_CONTENT_CHARS)]
    nulled = [e for e in entries if has_nul(e.content or "")]

    print(f"\n[1] 空壳条目（<{INGEST_MIN_CONTENT_CHARS} 字且带测试痕迹）：{len(stubs)} 条")
    for e in stubs:
        print(f"    - {e.entry_id:48s} {len((e.content or '').strip()):>6} 字  {e.title or ''}")

    print(f"\n[2] NUL/BOM 污染条目：{len(nulled)} 条")
    for e in nulled:
        raw = e.content or ""
        clean = sanitize_text(raw)
        print(f"    - {e.entry_id:48s} 原 {len(raw):>7} 字 -> 清洗后 {len(clean):>7} 字")

    short_keep = [
        e for e in entries
        if len((e.content or '').strip()) < INGEST_MIN_CONTENT_CHARS and not is_stub(e, INGEST_MIN_CONTENT_CHARS)
    ]
    if short_keep:
        print(f"\n[i] 短但保留（未带测试痕迹，可能是真环境信息）：{len(short_keep)} 条")
        for e in short_keep:
            print(f"    - {e.entry_id:48s} {len((e.content or '').strip()):>6} 字  {e.title or ''}")

    if not apply:
        print("\n[dry-run] 未写库。确认无误后加 --apply 执行。")
        store.close()
        return

    removed = 0
    if do_stubs:
        for e in stubs:
            # purge 而不是 delete：条目本体 / 原文层切块 / 向量三处一起清，
            # 否则 chunks 与 vector_index 会留下悬挂行继续占位。
            if store.purge_entry(e.entry_id):
                removed += 1
    cleaned_ids: list[str] = []
    if do_nul:
        for e in nulled:
            e.content = sanitize_text(e.content or "")
            e.title = (e.title or "").replace("\x00", "").strip()
            store.upsert(e)
            cleaned_ids.append(e.entry_id)
    store.close()
    print(f"\n[apply] 已删除空壳 {removed} 条，已清洗 NUL 条目 {len(cleaned_ids)} 条")

    # 悬挂数据清理：历史 delete() 只删 entries 表，chunks/向量 会留下来。
    orph = Store(DB_PATH).purge_orphans()
    print(f"[apply] 清理悬挂数据：chunks={orph['chunks']} "
          f"entry向量={orph['entry_vectors']} chunk向量={orph['chunk_vectors']}")

    # 正文变了，原文层块与块向量必须跟着重算，否则会出现「新正文配旧块向量」的错位。
    # 只重建受影响的条目，不做全库扫描。
    if cleaned_ids:
        from molbase.config import CHUNK_INDEX_ENABLED, CHUNK_VECTOR_ENABLED
        from molbase.kb_layers import index_entry_chunks
        from molbase.orchestrator import Orchestrator

        orc = Orchestrator()
        if CHUNK_INDEX_ENABLED:
            for eid in cleaned_ids:
                obj = orc.store.get(eid)
                if obj is not None:
                    index_entry_chunks(orc.store, orc.embedder, obj,
                                       with_vectors=CHUNK_VECTOR_ENABLED)
        orc._rebuild()  # BM25 索引同样要跟着正文变化重建
        orc.close()
        print(f"[apply] 已重建 {len(cleaned_ids)} 条清洗条目的原文层与索引")
    print("[next] 请执行 `python ingest.py` 摄入 reports/ 并补齐切块")


if __name__ == "__main__":
    main()
