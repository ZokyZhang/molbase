# -*- coding: utf-8 -*-
"""
飞轮闭环专项测试（重点场景）。
单元层：完整三层链路（9B 提炼 → 27B 评价 → ingest 回写）全分支覆盖，
       并模拟闭环（ingest 后 query 可命中回写条目）。
真实联调见 tests/test_flywheel_integration.py（依赖真实 Ollama + MolBase）。
"""

import unittest
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from testutils import MockInference, MockMolBase

from flywheel import Flywheel


class TestFlywheelThreeLayerFlow(unittest.TestCase):
    """飞轮三层完整链路：提炼→评价→回写/丢弃。"""

    def test_full_three_layer_happy_path(self):
        mb = MockMolBase()
        exec_inf = MockInference()
        exec_inf.replies = ["提炼出的候选新知识"]     # 第一层：9B 提炼
        review_inf = MockInference()
        review_inf.replies = ["有价值\n三层结构定稿\n中间层,协议层,知识底座"]  # 第二层：27B 评价
        fw = Flywheel(exec_inf, review_inf, mb)

        res = fw.on_session_end("sess-closure-1", "用户问三层结构，助手答中间层+协议+知识底座")

        self.assertEqual(res["status"], "harvested")
        # 三层调用顺序：先 exec 提炼，再 review 评价，最后 ingest
        self.assertEqual(len(exec_inf.calls), 1)
        self.assertEqual(len(review_inf.calls), 1)
        self.assertEqual(len(mb.ingest_calls), 1)
        entry_id, title, content, tags = mb.ingest_calls[0]
        self.assertTrue(entry_id.startswith("sess-closure-1_"))
        self.assertEqual(title, "三层结构定稿")
        self.assertEqual(content, "提炼出的候选新知识")
        self.assertEqual(tags, ["中间层", "协议层", "知识底座"])

    def test_layer1_no_candidate_short_circuits(self):
        mb = MockMolBase()
        fw = Flywheel(MockInference("无"), MockInference("有价值"), mb)
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")
        self.assertEqual(res["reason"], "no_candidate")
        self.assertEqual(len(mb.ingest_calls), 0)  # 未进入评价/回写

    def test_layer2_no_value_short_circuits(self):
        mb = MockMolBase()
        fw = Flywheel(MockInference("候选"), MockInference("无价值"), mb)
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")
        self.assertEqual(res["reason"], "no_value")
        self.assertEqual(len(mb.ingest_calls), 0)


class TestFlywheelClosedLoop(unittest.TestCase):
    """闭环模拟：ingest 后，用同一 mock 的 query 回读能命中回写条目。"""

    def test_ingested_entry_queryable(self):
        # 用带状态的 mock 模拟"回写后检索命中"
        store = {}

        class StatefulMB(MockMolBase):
            def ingest(self, entry_id, title, content, tags, meta=None):
                self.ingest_calls.append((entry_id, title, content, tags))
                store[entry_id] = {"entry_id": entry_id, "title": title, "content": content, "score": 0.9}

            def query(self, text, top_k=5):
                # 模拟：命中刚回写的条目
                return {"results": list(store.values())}

        mb = StatefulMB()
        fw = Flywheel(MockInference("闭环知识X"), MockInference("有价值\n闭环标题\n闭环标签"), mb)
        res = fw.on_session_end("loop-sess", "转录")
        self.assertEqual(res["status"], "harvested")
        entry_id = res["entry_id"]

        # 断点 C：回写后检索能命中
        q = mb.query("闭环知识X")
        self.assertTrue(any(r["entry_id"] == entry_id for r in q["results"]))


class TestFlywheelEntryId(unittest.TestCase):
    def test_entry_id_uses_millisecond_timestamp(self):
        mb = MockMolBase()
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), mb)
        before = int(time.time() * 1000)
        res = fw.on_session_end("sid", "转录")
        after = int(time.time() * 1000)
        eid = res["entry_id"]
        self.assertTrue(eid.startswith("sid_"))
        ts = int(eid.split("_", 1)[1].split("_")[0])
        self.assertTrue(before <= ts <= after)

    def test_two_harvests_distinct_ids(self):
        mb = MockMolBase()
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), mb)
        r1 = fw.on_session_end("same-sess", "转录1")
        r2 = fw.on_session_end("same-sess", "转录2")
        self.assertNotEqual(r1["entry_id"], r2["entry_id"])  # 毫秒级时间戳避免同秒碰撞


class TestFlywheelIngestFailure(unittest.TestCase):
    def test_ingest_failure_reported(self):
        mb = MockMolBase()
        # 模拟 MolBase 回写失败（如网络超时），飞轮应如实上报而非谎报 harvested
        mb.ingest = lambda *a, **k: {"error": "URL Error: timeout"}
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), mb)
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "ingest_failed")
        self.assertEqual(res["error"], "URL Error: timeout")

    def test_ingest_success_still_harvested(self):
        mb = MockMolBase()
        mb.ingest = lambda *a, **k: {"ok": True, "entry_id": "x"}
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), mb)
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "harvested")


class TestFlywheelIdleTimeout(unittest.TestCase):
    def test_idle_triggers_harvest(self):
        mb = MockMolBase()
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), mb)
        fw._last_active = 0
        res = fw.check_idle_timeout("idle-sess", "转录")
        self.assertEqual(res["status"], "harvested")

    def test_not_idle_returns_active(self):
        fw = Flywheel(MockInference("x"), MockInference("y"), MockMolBase())
        fw._last_active = time.time()
        res = fw.check_idle_timeout("s1", "转录")
        self.assertEqual(res["status"], "active")


class TestFlywheelTranscriptTrim(unittest.TestCase):
    def test_long_transcript_keeps_tail(self):
        fw = Flywheel(MockInference("候选"), MockInference("有价值\n标题\n标签"), MockMolBase())
        big = "前" * 10000 + "【关键尾部】" + "后" * 1000
        fw.on_session_end("s1", big)
        prompt = fw.exec_inference.calls[0][1]
        self.assertIn("关键尾部", prompt)      # 尾部关键内容保留
        self.assertNotIn("前" * 10000, prompt)  # 头部被裁剪


if __name__ == "__main__":
    unittest.main(verbosity=2)
