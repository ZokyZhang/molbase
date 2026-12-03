"""
飞轮监测埋点单元测试 (test_telemetry.py)。
覆盖：埋点记录（查询/飞轮）、「可区分」（飞轮条目 vs 种子条目）、飞轮复用率、趋势序列。
全部 mock，不依赖真实 Ollama / MolBase。
"""

import unittest
import os
import sys
import tempfile
import shutil

# 路径引导：让本测试可 import gateway 下的 telemetry
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gateway"))

from telemetry import Telemetry


class TestTelemetry(unittest.TestCase):
    """飞轮监测埋点核心能力测试。"""

    def setUp(self):
        self._dir = tempfile.mkdtemp()
        self.db = os.path.join(self._dir, "t.db")
        self.t = Telemetry(self.db)

    def tearDown(self):
        shutil.rmtree(self._dir, ignore_errors=True)

    def test_record_query_and_finalize(self):
        """查询事件埋点 + 补记置信度/拦截/耗时。"""
        rowid = self.t.record_query("三层结构", "三层结构", "rag", ["e1", "e2"], 762, 52231)
        self.t.finalize_query(rowid, 0.9, False, 5000.0)
        # 直接读库验证补记字段
        import sqlite3
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM query_events WHERE id=?", (rowid,)).fetchone()
        conn.close()
        self.assertEqual(row["pipeline"], "rag")
        self.assertEqual(row["hits"], 2)
        self.assertEqual(row["actual_tokens"], 762)
        self.assertEqual(row["baseline_tokens"], 52231)
        self.assertAlmostEqual(row["saved_ratio"], 1 - 762 / 52231, places=4)
        self.assertAlmostEqual(row["confidence"], 0.9)
        self.assertEqual(row["blocked"], 0)
        self.assertAlmostEqual(row["duration_ms"], 5000.0)

    def test_distinguish_flywheel_vs_seed(self):
        """可区分：命中条目中飞轮条目与种子条目应被正确计数。"""
        # 先沉淀一条飞轮条目
        self.t.record_flywheel("s1", "harvested", None, "fw_1", "标题", "候选", ["a"], 100.0)
        # 查询命中 1 个飞轮条目 + 2 个种子条目
        rowid = self.t.record_query("q", "q", "rag", ["fw_1", "kb::seed1", "kb::seed2"], 100, 1000)
        import sqlite3
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM query_events WHERE id=?", (rowid,)).fetchone()
        conn.close()
        self.assertEqual(row["hit_flywheel_count"], 1)
        self.assertEqual(row["hit_seed_count"], 2)
        self.assertEqual(row["hits"], 3)

    def test_flywheel_reuse_rate(self):
        """复用率：被复用飞轮条目数 / 沉淀条目数。"""
        # 沉淀 2 条飞轮条目
        self.t.record_flywheel("s1", "harvested", None, "fw_a", "A", "候选A", [], 100)
        self.t.record_flywheel("s2", "harvested", None, "fw_b", "B", "候选B", [], 100)
        # 只有 fw_a 被查询命中复用
        self.t.record_query("q1", "q1", "rag", ["fw_a"], 10, 100)
        self.t.record_query("q2", "q2", "rag", ["kb::seed"], 10, 100)  # 命中种子，不算复用
        stats = self.t.stats()
        self.assertEqual(stats["flywheel_harvested"], 2)
        self.assertEqual(stats["flywheel_reused_entries"], 1)
        self.assertEqual(stats["flywheel_reuse_hits"], 1)
        self.assertEqual(stats["flywheel_reuse_rate"], 0.5)

    def test_flywheel_events_all_status(self):
        """飞轮事件：harvested / discarded / ingest_failed 三种状态均应记录。"""
        self.t.record_flywheel("s1", "harvested", None, "e1", "t", "c", [], 100)
        self.t.record_flywheel("s2", "discarded", "no_value", None, "", "c", [], 80)
        self.t.record_flywheel("s3", "ingest_failed", None, "e2", "t", "c", [], 90)
        stats = self.t.stats()
        self.assertEqual(stats["flywheel_harvested"], 1)
        self.assertEqual(stats["flywheel_discarded"], 1)
        self.assertEqual(stats["flywheel_failed"], 1)

    def test_reuse_rate_zero_when_no_harvest(self):
        """无沉淀时复用率应为 0，而非除零异常。"""
        stats = self.t.stats()
        self.assertEqual(stats["flywheel_harvested"], 0)
        self.assertEqual(stats["flywheel_reuse_rate"], 0.0)

    def test_series_trend(self):
        """趋势序列：按时间桶聚合查询数/均命中/均节省率/均置信度。"""
        self.t.record_flywheel("s1", "harvested", None, "fw_1", "t", "c", [], 100)
        r1 = self.t.record_query("q1", "q1", "rag", ["fw_1"], 100, 1000)
        self.t.finalize_query(r1, 0.8, False, 1000)
        r2 = self.t.record_query("q2", "q2", "rag", ["kb::s"], 200, 2000)
        self.t.finalize_query(r2, 0.7, False, 2000)
        series = self.t.series(bucket_seconds=3600)
        self.assertEqual(len(series), 1)  # 同一小时内聚合为一个桶
        self.assertEqual(series[0]["queries"], 2)

    def test_restart_reloads_flywheel_entries(self):
        """重启后从库中恢复飞轮条目缓存，保证「可区分」跨进程生效。"""
        self.t.record_flywheel("s1", "harvested", None, "fw_persist", "t", "c", [], 100)
        # 模拟重启：新实例指向同一 db
        t2 = Telemetry(self.db)
        rowid = t2.record_query("q", "q", "rag", ["fw_persist", "kb::s"], 10, 100)
        import sqlite3
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM query_events WHERE id=?", (rowid,)).fetchone()
        conn.close()
        self.assertEqual(row["hit_flywheel_count"], 1)  # 重启后仍能识别飞轮条目


if __name__ == "__main__":
    unittest.main()
