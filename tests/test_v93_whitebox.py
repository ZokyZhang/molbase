# -*- coding: utf-8 -*-
"""
v9.3 飞轮入口修复 · 白盒测试

覆盖范围（只测本次新增/修改的单元，不重复既有 76 条用例）：
    sanitize_text()           编码清洗：NUL / BOM / 控制字符 / 幂等
    split_long_text()         超长切分：上限、内容完整性、碎片合并
    Store.list_entry_ids()    只查 id 列 + LIKE 通配符转义
    Store.purge_entry()       条目 / 切块 / 向量三处一起删
    Store.purge_orphans()     悬挂数据回收
    ingest_knowledge()        空内容拒收 + 编码清洗
    ingest_knowledge_dir()    切分入库 / 幂等 / 陈旧切片清理 / 空壳过滤

设计约定：
- 每个用例连**临时库**，绝不碰 data/molbase.db（历史教训：测试直连生产库，
  往真库里写了 63 条 5~27 字假条目，标题就是查询词本身，霸占 BM25 top1）。
- 向量后端固定 hash，Ollama 单条近 1s，会让单测从秒级变分钟级。

运行：
    python -m unittest tests.test_v93_whitebox -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from molbase.config import INGEST_MIN_CONTENT_CHARS, INGEST_SPLIT_CHARS
from molbase.orchestrator import Orchestrator, sanitize_text, split_long_text
from molbase.store import Entry, Store


def temp_orc(case, **kwargs) -> Orchestrator:
    """连临时库的编排器（hash 后端），供会写数据的用例使用。"""
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)          # LIFO：先 close 再删目录
    orc = Orchestrator(db_path=Path(tmp.name) / "t.db",
                       embedding_backend="hash", **kwargs)
    case.addCleanup(orc.close)
    return orc


class TestSanitizeText(unittest.TestCase):
    """编码清洗：解决「SQL 侧看不见、检索侧全噪声」的 NUL 污染。"""

    def test_empty_and_whitespace(self):
        """空串与纯空白应返回空串，不抛异常。"""
        self.assertEqual(sanitize_text(""), "")
        self.assertEqual(sanitize_text("   \n\t ").strip(), "")

    def test_strip_nul_bytes(self):
        """UTF-16LE 残留的 \\x00 必须全部清掉（否则 SQLite length() 会截断）。"""
        out = sanitize_text("知\x00识\x00库\x00")
        self.assertNotIn("\x00", out)
        self.assertEqual(out, "知识库")

    def test_strip_bom_head_and_middle(self):
        """BOM 在开头是编码标记，在中间是零宽字符，两处都要去掉。"""
        self.assertEqual(sanitize_text("\ufeff标题"), "标题")
        self.assertEqual(sanitize_text("前\ufeff后"), "前后")

    def test_keep_newline_and_tab_drop_other_controls(self):
        """\\n \\t 要保留（结构信息），其余 C0 控制字符要去掉。"""
        out = sanitize_text("a\x07b\tc\nd\x1be")
        self.assertEqual(out, "ab\tc\nde")

    def test_collapse_blank_lines(self):
        """连续 3 个以上换行压成 2 个（markdown 段落间隔）。"""
        self.assertEqual(sanitize_text("a\n\n\n\n\nb"), "a\n\nb")

    def test_idempotent(self):
        """幂等：清洗两次与一次结果相同（脏数据可能被反复清洗）。"""
        raw = "\ufeffa\x00b\x07c\n\n\n\nd"
        once = sanitize_text(raw)
        self.assertEqual(sanitize_text(once), once)

    def test_clean_text_unchanged(self):
        """已干净的文本不应被改动。"""
        clean = "## 标题\n\n正文一句。\n\n- 列表项"
        self.assertEqual(sanitize_text(clean), clean)


class TestSplitLongText(unittest.TestCase):
    """超长切分：为什么要切——BM25 按文档长度归一化，7 万字文档的词频会被稀释。"""

    def test_short_text_untouched(self):
        """未超阈值时原样返回一条，内容一字不改。"""
        text = "短文。"
        out = split_long_text(text, "标题", 3000)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0], ("标题", text))

    def test_each_piece_within_soft_limit(self):
        """每条不超过 1.1 倍上限（软限：避免硬切尾巴变成无信息碎片）。"""
        text = "## 大节\n" + ("很长的一段。" * 600)
        for max_chars in (200, 500, 1000):
            out = split_long_text(text, "T", max_chars)
            self.assertGreater(len(out), 1, f"max_chars={max_chars} 应切分")
            for _, body in out:
                self.assertLessEqual(len(body), int(max_chars * 1.1),
                                     f"max_chars={max_chars} 出现超限块")

    def test_no_content_lost(self):
        """内容完整：所有切片拼接后的非空白字符序列必须与原文一致。"""
        text = "## 一\n" + ("甲乙丙丁。" * 300) + "\n\n## 二\n" + ("戊己庚辛。" * 300)
        out = split_long_text(text, "T", 500)
        joined = "".join(b for _, b in out)
        strip = lambda s: "".join(s.split())  # noqa: E731
        self.assertEqual(strip(joined), strip(text),
                         "切分丢失或复制了正文内容")

    def test_heading_fragment_not_a_piece(self):
        """首段标题行（几十字）不应独立成条，应并入下一节。"""
        text = "# 只有标题\n\n## 节A\n" + ("内容甲。" * 100) + "\n\n## 节B\n" + ("内容乙。" * 100)
        out = split_long_text(text, "T", 400)
        for _, body in out:
            self.assertGreaterEqual(len(body.strip()), 50,
                                    "出现 <50 字的碎片条目")

    def test_real_report_granularity(self):
        """真实报告切分粒度：4 份报告应切成个位数条目，不碎成几十条。"""
        reports = Path(__file__).resolve().parent.parent / "reports"
        for md in sorted(reports.glob("*.md")):
            text = md.read_text(encoding="utf-8")
            out = split_long_text(text, md.stem, INGEST_SPLIT_CHARS)
            self.assertLess(len(out), 10, f"{md.name} 切得太碎：{len(out)} 条")
            self.assertEqual(len(out[0]), 2)


class TestStoreEntryIds(unittest.TestCase):
    """list_entry_ids：只查 id 列，供入库幂等清理使用。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "s.db")
        self.addCleanup(self.store.close)
        for eid in ("kb::A", "kb::A#1", "kb::A#2", "kb::B", "wb::C"):
            self.store.upsert(Entry(entry_type="knowledge", entry_id=eid,
                                    title=eid, content="内容" * 40))

    def test_all_ids(self):
        """不带前缀应返回全部 id。"""
        self.assertEqual(len(self.store.list_entry_ids()), 5)

    def test_prefix_filter(self):
        """前缀过滤应只多不少（调用方用正则再精确收窄）。"""
        ids = set(self.store.list_entry_ids("kb::A"))
        self.assertEqual(ids, {"kb::A", "kb::A#1", "kb::A#2"})
        self.assertNotIn("kb::B", ids)

    def test_like_wildcards_escaped(self):
        """id 里的 _ 与 % 必须转义，否则 LIKE 会当成通配符误匹配。"""
        self.store.upsert(Entry(entry_type="knowledge", entry_id="a_b",
                                title="a_b", content="内容" * 40))
        self.store.upsert(Entry(entry_type="knowledge", entry_id="axb",
                                title="axb", content="内容" * 40))
        ids = self.store.list_entry_ids("a_")
        self.assertIn("a_b", ids)
        self.assertNotIn("axb", ids, "_ 被当成通配符，误匹配了 axb")


class TestStorePurge(unittest.TestCase):
    """purge_entry / purge_orphans：删条目必须连切块与向量一起删。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(Path(self.tmp.name) / "p.db")
        self.addCleanup(self.store.close)
        self.store.upsert(Entry(entry_type="knowledge", entry_id="e1",
                                title="e1", content="正文" * 100))
        self.store.save_chunks("e1", [
            {"chunk_id": "chunk::1", "ordinal": 0, "body": "块一", "text_len": 2},
        ])
        self.store.upsert_vector("e1", "entry", "fp", [0.1, 0.2])
        self.store.upsert_vector("chunk::1", "chunk", "fp", [0.3, 0.4])

    def test_purge_entry_clears_all_three_tables(self):
        """purge 后条目、切块、向量都不应残留。"""
        self.assertTrue(self.store.purge_entry("e1"))
        self.assertIsNone(self.store.get("e1"))
        orph = self.store.purge_orphans()
        self.assertEqual(orph["chunks"], 0, "purge 后不应留下悬挂切块")
        self.assertEqual(orph["entry_vectors"], 0)
        self.assertEqual(orph["chunk_vectors"], 0)

    def test_purge_missing_returns_false(self):
        """删不存在的条目应返回 False，不抛异常。"""
        self.assertFalse(self.store.purge_entry("不存在"))

    def test_purge_orphans_counts(self):
        """直接用 delete 只删 entries 表，purge_orphans 应把残留收干净。"""
        self.store.delete("e1")  # 模拟历史脏路径：只删 entries
        orph = self.store.purge_orphans()
        self.assertGreaterEqual(orph["chunks"], 1)
        self.assertGreaterEqual(orph["entry_vectors"], 1)
        self.assertGreaterEqual(orph["chunk_vectors"], 0)
        # 再跑一次应为全 0（幂等）
        again = self.store.purge_orphans()
        self.assertEqual(sum(again.values()), 0)


class TestIngestGate(unittest.TestCase):
    """ingest_knowledge 输入闸门：编码清洗 + 空内容拒收。"""

    def test_empty_content_rejected(self):
        """空正文应被拒收（进库只会占 top_k 名额）。"""
        orc = temp_orc(self)
        r = orc.ingest_knowledge("g_empty", "空条目", "   \n\t  ")
        self.assertEqual(r.state, "rejected")
        self.assertIsNone(orc.store.get("g_empty"))

    def test_nul_only_content_rejected(self):
        """只有 NUL 的正文清洗后为空，同样拒收。"""
        orc = temp_orc(self)
        r = orc.ingest_knowledge("g_nul", "NUL", "\x00\x00\x00")
        self.assertEqual(r.state, "rejected")

    def test_nul_content_cleaned_on_ingest(self):
        """含 NUL 的正常正文应清洗后入库，库里不得残留 NUL。"""
        orc = temp_orc(self)
        r = orc.ingest_knowledge("g_ok", "清洗", "知\x00识\x00库\x00内容")
        self.assertEqual(r.state, "new")
        saved = orc.store.get("g_ok")
        self.assertNotIn("\x00", saved.content)
        self.assertEqual(saved.content, "知识库内容")

    def test_normal_ingest_unchanged(self):
        """干净正文正常入库，行为与改动前一致。"""
        orc = temp_orc(self)
        r = orc.ingest_knowledge("g_norm", "正常", "云计算的基础是虚拟化技术")
        self.assertEqual(r.state, "new")
        self.assertEqual(orc.store.get("g_norm").content, "云计算的基础是虚拟化技术")


class TestIngestDirSplit(unittest.TestCase):
    """ingest_knowledge_dir：切分 / 幂等 / 陈旧切片 / 空壳过滤。"""

    def _write(self, root: Path, name: str, text: str) -> Path:
        p = root / name
        p.write_text(text, encoding="utf-8", errors="replace")
        return p

    def test_split_produces_numbered_ids(self):
        """超长文档切成 #1..#n，标题带文件名与序号（供 BM25 标题权重命中）。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "长文.md", "# 长文\n\n" + ("段落内容。" * 400))
            n = orc.ingest_knowledge_dir(tmp, split_chars=1000)
            self.assertGreater(n, 1)
            ids = [i for i in orc.store.list_entry_ids("kb::长文") if i != "kb::长文"]
            self.assertTrue(all("#" in i for i in ids))
            self.assertIsNone(orc.store.get("kb::长文"), "切分模式下不应保留整篇条目")
            first = orc.store.get("kb::长文#1")
            self.assertIn("长文", first.title)
            self.assertIn("§1", first.title)

    def test_idempotent_rerun(self):
        """重复摄入同一目录，条目数不应增长（upsert 稳定 id）。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "文档.md", "# 文档\n\n" + ("内容。" * 300))
            n1 = orc.ingest_knowledge_dir(tmp, split_chars=500)
            total1 = len(orc.store.all_entries())
            n2 = orc.ingest_knowledge_dir(tmp, split_chars=500)
            total2 = len(orc.store.all_entries())
            self.assertEqual(n1, n2)
            self.assertEqual(total1, total2, "重复摄入产生了重复条目")

    def test_stale_slices_reclaimed(self):
        """切分粒度变化后，旧的 #n 切片必须回收，不能让整篇与切片并存。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "文档.md", "# 文档\n\n" + ("内容。" * 300))
            orc.ingest_knowledge_dir(tmp, split_chars=300)   # 切成多条
            self.assertGreater(len(orc.store.list_entry_ids("kb::文档")), 1)
            orc.ingest_knowledge_dir(tmp, split_chars=100000)  # 改回不切分
            ids = orc.store.list_entry_ids("kb::文档")
            self.assertEqual(ids, ["kb::文档"], f"陈旧切片未回收：{ids}")

    def test_short_file_skipped(self):
        """min_chars 生效时，过短文件应跳过且不出现在库里。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "空壳.md", "测试入库埋点是否生效")
            n = orc.ingest_knowledge_dir(tmp, min_chars=INGEST_MIN_CONTENT_CHARS)
            self.assertEqual(n, 0)
            self.assertIsNone(orc.store.get("kb::空壳"))

    def test_short_file_kept_when_no_gate(self):
        """不传 min_chars 时保持宽松（既有用例与 API 语义不变）。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "短.md", "# 短\n虚拟机 IP 是 10.0.0.200")
            self.assertEqual(orc.ingest_knowledge_dir(tmp), 1)
            self.assertIsNotNone(orc.store.get("kb::短"))

    def test_nul_in_file_cleaned(self):
        """文件里带 NUL 时，入库正文必须干净（防止 SQLite length 截断）。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "脏.md"
            p.write_bytes("# 脏\n\n知\x00识\x00库\x00正文".encode("utf-8"))
            orc.ingest_knowledge_dir(tmp)
            saved = orc.store.get("kb::脏")
            self.assertIsNotNone(saved)
            self.assertNotIn("\x00", saved.content)
            self.assertIn("知识库正文", saved.content)

    def test_chunks_created_for_new_entries(self):
        """入库后应自动生成原文层切块（v9.3 修的 bug：以前这里从不产生块）。"""
        orc = temp_orc(self)
        with tempfile.TemporaryDirectory() as tmp:
            self._write(Path(tmp), "切块.md", "# 切块\n\n## 一\n" + ("段落内容。" * 100))
            orc.ingest_knowledge_dir(tmp)
            n = orc.store._conn.execute(
                "SELECT count(*) FROM chunks WHERE entry_id LIKE 'kb::切块%'"
            ).fetchone()[0]
            self.assertGreater(n, 0, "入库后没有生成任何切块")


if __name__ == "__main__":
    unittest.main(verbosity=2)
