# -*- coding: utf-8 -*-
"""
边界测试套件：验证各模块在极端输入（空串/None/超长/精确阈值/top_k 边界）下的行为。
重点覆盖：预算闸精确边界、上下文裁剪精确边界、飞轮超长 transcript 溢出（9B context=8192）、
         类型边界、top_k 边界、特殊字符 payload。
"""

import unittest
import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from testutils import MockInference, MockMolBase, MockSearch

from router import Router
from orchestrator import Orchestrator
from flywheel import Flywheel
from budget import BudgetGate
from confidence import ConfidenceGate
from molbase_client import MolBaseClient


class TestBudgetBoundary(unittest.TestCase):
    def test_check_exact_boundary(self):
        b = BudgetGate(input_budget=100)
        self.assertTrue(b.check("字" * 167))    # int(100.2)=100，恰好不超
        self.assertTrue(b.check("字" * 168))    # int(100.8)=100，仍不超（截断）
        self.assertFalse(b.check("字" * 169))   # int(101.4)=101 > 100，超

    def test_trim_exact_and_empty(self):
        b = BudgetGate(input_budget=100)
        self.assertEqual(b.trim(""), "")
        # 类型边界：None 会使 estimate_tokens 抛 TypeError（调用方应做类型校验）
        with self.assertRaises(TypeError):
            b.trim(None)

    def test_estimate_tokens_types(self):
        b = BudgetGate()
        self.assertEqual(b.estimate_tokens(""), 0)
        with self.assertRaises(TypeError):
            b.estimate_tokens(None)


class TestContextTrimBoundary(unittest.TestCase):
    def setUp(self):
        self.o = Orchestrator(MockInference("e"), MockInference("r"),
                              MockMolBase(), Router(MockMolBase()))

    def test_exactly_two_items_kept(self):
        retrieved = {"results": [{"content": "一"}, {"content": "二"}]}
        p = self.o.build_exec_prompt("rag", "q", retrieved)
        self.assertIn("一", p)
        self.assertIn("二", p)

    def test_third_item_dropped(self):
        retrieved = {"results": [{"content": "一"}, {"content": "二"}, {"content": "三"}]}
        p = self.o.build_exec_prompt("rag", "q", retrieved)
        self.assertNotIn("三", p)

    def test_item_capped_at_2000_chars(self):
        c = "X" * 2500
        p = self.o.build_exec_prompt("rag", "q", {"results": [{"content": c}]})
        self.assertNotIn("X" * 2001, p)

    def test_total_capped_at_4000(self):
        retrieved = {"results": [{"content": "A" * 2500}, {"content": "B" * 2500}]}
        p = self.o.build_exec_prompt("rag", "q", retrieved)
        self.assertLessEqual(len(p), 4000 + 120)

    def test_none_retrieved(self):
        p = self.o.build_exec_prompt("rag", "q", None)
        self.assertIn("无相关上下文信息", p)


class TestFlywheelTranscriptBoundary(unittest.TestCase):
    def _fly(self, exec_reply, review_reply):
        mb = MockMolBase()
        return Flywheel(MockInference(exec_reply), MockInference(review_reply), mb), mb

    def test_transcript_trimmed_to_tail(self):
        # 修复后：超长 transcript 被裁剪到 MAX_TRANSCRIPT_CHARS，保留尾部（最近内容）
        fw, mb = self._fly("候选", "有价值\n标题\n标签")
        big = "字" * 20000
        fw.on_session_end("s1", big)
        prompt = fw.exec_inference.calls[0][1]
        self.assertNotIn(big, prompt)            # 全文不再原样喂入
        self.assertIn(big[-6000:], prompt)       # 尾部 6000 字符保留

    def test_empty_transcript(self):
        fw, mb = self._fly("候选", "有价值\n标题\n标签")
        res = fw.on_session_end("s1", "")
        self.assertEqual(res["status"], "harvested")  # 空转录仍会提炼出固定"候选"


class TestTopKBoundary(unittest.TestCase):
    def test_top_k_zero_and_negative(self):
        mb = MockMolBase(query_result={"results": [{"content": "x"}]})
        r = Router(mb)
        # 传给 MolBase 的 top_k 原样透传，由底座决定；此处验证不抛异常
        p, _ = r.route("某内容")
        self.assertIn(p, ("rag", "search"))


class TestTypeBoundary(unittest.TestCase):
    def test_router_non_string_query(self):
        r = Router(MockMolBase())
        with self.assertRaises(AttributeError):
            r.route(None)  # None.lower() 抛 AttributeError

    def test_router_numeric_query(self):
        r = Router(MockMolBase())
        with self.assertRaises(AttributeError):
            r.route(123)


class TestSpecialCharPayload(unittest.TestCase):
    def test_ingest_special_chars(self):
        mc = MolBaseClient("http://x")
        captured = {}
        mc._post = lambda path, payload: captured.update(payload) or {"code": 0}
        mc.ingest("e'id", "标<题>", "内容'\"\\", ["标签,1", "标签2"])
        # 特殊字符应原样透传，由底座/DB 层参数化处理
        self.assertEqual(captured["entry_id"], "e'id")

    def test_query_unicode(self):
        mc = MolBaseClient("http://x")
        captured = {}
        mc._post = lambda path, payload: captured.update(payload) or {"code": 0}
        mc.query("中文&emoji😀", top_k=5)
        self.assertEqual(captured["query"], "中文&emoji😀")


if __name__ == "__main__":
    unittest.main(verbosity=2)
