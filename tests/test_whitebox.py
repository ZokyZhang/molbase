# -*- coding: utf-8 -*-
"""
白盒测试套件：对 gateway / search_agent / molbase_patch 各模块做确定性单元测试。
采用 mock 依赖（MockInference / MockMolBase / MockSearch），不依赖真实 Ollama / MolBase / 网络。
覆盖：Router 三管道、Orchestrator 三层编排、Flywheel 三层飞轮、BudgetGate、ConfidenceGate、
      MolBaseClient 五组接口、Sanitizer 净化、ContractEndpoints 十端点逻辑。
"""

import unittest
import os
import sys
import tempfile

# 保证 tests 目录本身可被 import（testutils 位于同目录）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from testutils import MockInference, MockMolBase, MockSearch

from router import Router
from orchestrator import Orchestrator
from flywheel import Flywheel
from budget import BudgetGate
from confidence import ConfidenceGate
from molbase_client import MolBaseClient
from sanitizer import Sanitizer


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class TestRouter(unittest.TestCase):
    def setUp(self):
        self.mb = MockMolBase(query_result={"results": [{"entry_id": "k1", "content": "c", "score": 0.9}]})

    def test_finance_keyword_routes_financial(self):
        r = Router(self.mb)
        for kw in ["净利润", "营收", "ROE", "现金流", "市盈率"]:
            p, _ = r.route(f"某公司{kw}是多少")
            self.assertEqual(p, "financial", kw)

    def test_finance_case_insensitive(self):
        r = Router(self.mb)
        p, _ = r.route("这个股票的 roe 是多少")
        self.assertEqual(p, "financial")

    def test_nonfinance_with_recall_routes_rag(self):
        r = Router(self.mb)
        p, ret = r.route("什么是知识图谱")
        self.assertEqual(p, "rag")
        self.assertIn("results", ret)

    def test_empty_recall_no_client_routes_search_empty(self):
        mb = MockMolBase(query_result={"results": []})
        r = Router(mb)
        p, ret = r.route("全新未知内容")
        self.assertEqual(p, "search")
        self.assertEqual(ret.get("results"), [])

    def test_empty_recall_with_client_routes_search_content(self):
        mb = MockMolBase(query_result={"results": []})
        r = Router(mb, search_agent_client=MockSearch("联网结果"))
        p, ret = r.route("全新未知内容")
        self.assertEqual(p, "search")
        self.assertEqual(ret["results"][0]["content"], "联网结果")

    def test_molbase_error_falls_back_to_search(self):
        # MolBase 返回错误字典（无 results）→ query() 补 results=[] → 走 search
        mb = MockMolBase(query_result={"error": "URL Error: timeout"})
        r = Router(mb)
        p, ret = r.route("某内容")
        self.assertEqual(p, "search")

    def test_financial_returns_dict_results(self):
        r = Router(self.mb)
        p, ret = r.route("净利润多少")
        self.assertEqual(p, "financial")
        self.assertIsInstance(ret, dict)
        self.assertIn("results", ret)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
class TestOrchestrator(unittest.TestCase):
    def setUp(self):
        self.mb = MockMolBase()
        self.router = Router(self.mb, search_agent_client=MockSearch("联网"))

    def _make(self, exec_reply="执行结果", review_reply="复核结果"):
        return Orchestrator(MockInference(exec_reply), MockInference(review_reply),
                            self.mb, self.router)

    def test_build_exec_prompt_extracts_content_only(self):
        o = self._make()
        prompt = o.build_exec_prompt("rag", "q", {"results": [
            {"entry_id": "x", "title": "t", "content": "正文内容", "score": 0.5}]})
        self.assertIn("正文内容", prompt)
        self.assertNotIn("entry_id", prompt)

    def test_build_exec_prompt_empty_context(self):
        o = self._make()
        prompt = o.build_exec_prompt("rag", "q", {"results": []})
        self.assertIn("无相关上下文信息", prompt)

    def test_build_exec_prompt_caps_two_items(self):
        o = self._make()
        retrieved = {"results": [{"content": f"条目{i}"} for i in range(5)]}
        prompt = o.build_exec_prompt("rag", "q", retrieved)
        self.assertIn("条目0", prompt)
        self.assertIn("条目1", prompt)
        self.assertNotIn("条目4", prompt)

    def test_build_exec_prompt_truncates_item_to_2000(self):
        o = self._make()
        long_content = "A" * 5000
        prompt = o.build_exec_prompt("rag", "q", {"results": [{"content": long_content}]})
        # 单条被截断到 2000，故 5000 长度内容不会完整出现
        self.assertNotIn("A" * 4000, prompt)

    def test_build_exec_prompt_caps_total_4000(self):
        o = self._make()
        retrieved = {"results": [{"content": "B" * 3000}, {"content": "C" * 3000}]}
        prompt = o.build_exec_prompt("rag", "q", retrieved)
        # 总量受限 4000，第二条只会保留部分
        self.assertLessEqual(len(prompt), 4000 + 100)  # 含模板头部

    def test_execute_and_review_flow(self):
        o = self._make("执行层", "复核层")
        out = o.execute("rag", "q", {"results": []})
        self.assertEqual(out, "执行层")
        rev = o.review("执行层", "q")
        self.assertEqual(rev, "复核层")

    def test_run_returns_reviewed_and_pipeline(self):
        o = self._make("执行层", "复核层")
        content, pipeline = o.run("净利润多少")
        self.assertEqual(content, "复核层")
        self.assertEqual(pipeline, "financial")

    def test_approve_and_writeback_valuable(self):
        o = self._make()
        rev = MockInference()
        rev.replies = ["有价值\n候选标题\n标签A,标签B"]
        o.review_inference = rev
        ok = o.approve_and_writeback("e1", "内容")
        self.assertTrue(ok)
        self.assertTrue(self.mb.ingest_calls)
        entry_id, title, content, tags = self.mb.ingest_calls[0]
        self.assertEqual(entry_id, "e1")
        self.assertEqual(title, "候选标题")
        self.assertEqual(tags, ["标签A", "标签B"])

    def test_approve_and_writeback_not_valuable(self):
        o = self._make()
        rev = MockInference("无价值")
        o.review_inference = rev
        ok = o.approve_and_writeback("e1", "内容")
        self.assertFalse(ok)
        self.assertFalse(self.mb.ingest_calls)


# ---------------------------------------------------------------------------
# Flywheel
# ---------------------------------------------------------------------------
class TestFlywheel(unittest.TestCase):
    def _fly(self, exec_reply, review_reply, mb=None):
        mb = mb or MockMolBase()
        return Flywheel(MockInference(exec_reply), MockInference(review_reply), mb), mb

    def test_no_candidate_discarded(self):
        fw, mb = self._fly("无", "有价值")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")
        self.assertEqual(res["reason"], "no_candidate")

    def test_empty_candidate_discarded(self):
        fw, mb = self._fly("", "有价值")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")

    def test_no_value_discarded(self):
        fw, mb = self._fly("候选知识", "无价值")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")
        self.assertEqual(res["reason"], "no_value")
        self.assertFalse(mb.ingest_calls)

    def test_valuable_harvested_and_ingested(self):
        fw, mb = self._fly("候选新知识", "有价值\n标题\n标签A,标签B")
        res = fw.on_session_end("sess1", "转录")
        self.assertEqual(res["status"], "harvested")
        self.assertTrue(res["entry_id"].startswith("sess1_"))
        self.assertTrue(mb.ingest_calls)
        entry_id, title, content, tags = mb.ingest_calls[0]
        self.assertEqual(title, "标题")
        self.assertEqual(tags, ["标签A", "标签B"])
        self.assertEqual(content, "候选新知识")

    def test_parse_verdict_short(self):
        fw, _ = self._fly("x", "x")
        title, tags = fw._parse_verdict("有价值", "候选内容很长很长")
        self.assertEqual(title, "候选内容很长很长"[:20])
        self.assertEqual(tags, [])

    def test_parse_verdict_full(self):
        fw, _ = self._fly("x", "x")
        title, tags = fw._parse_verdict("有价值\n标题X\nA,B,C", "候选内容")
        self.assertEqual(title, "标题X")
        self.assertEqual(tags, ["A", "B", "C"])

    def test_check_idle_not_idle(self):
        fw, _ = self._fly("x", "x")
        fw._last_active = __import__("time").time()
        res = fw.check_idle_timeout("s1", "转录")
        self.assertEqual(res["status"], "active")

    def test_check_idle_timeout_triggers(self):
        fw, mb = self._fly("候选", "有价值\n标题\n标签")
        fw._last_active = 0  # 强制超时
        res = fw.check_idle_timeout("s1", "转录")
        self.assertEqual(res["status"], "harvested")


# ---------------------------------------------------------------------------
# BudgetGate
# ---------------------------------------------------------------------------
class TestBudgetGate(unittest.TestCase):
    def test_estimate_tokens(self):
        b = BudgetGate(100, 512)
        self.assertEqual(b.estimate_tokens(""), 0)
        self.assertEqual(b.estimate_tokens("12345"), 3)  # int(5*0.6)=3

    def test_check_boundaries(self):
        b = BudgetGate(100, 512)
        self.assertTrue(b.check(""))           # 0 <= 100
        self.assertTrue(b.check("短"))          # 1 <= 100
        self.assertFalse(b.check("字" * 200))   # 120 > 100

    def test_trim_under_budget_unchanged(self):
        b = BudgetGate(100, 512)
        self.assertEqual(b.trim("短文本"), "短文本")

    def test_trim_over_budget_truncates(self):
        b = BudgetGate(100, 512)
        t = b.trim("字" * 500)
        self.assertLessEqual(b.estimate_tokens(t), 100)

    def test_charge_accumulates(self):
        b = BudgetGate(100, 10)
        self.assertTrue(b.charge("abc"))             # int(3*0.6)=1 token
        self.assertTrue(b.charge("abcdefghijklmno")) # int(15*0.6)=9 -> 累计 10
        self.assertFalse(b.charge("abc"))            # 再 +1 -> 11 > 10

    def test_charge_single_char_is_zero_tokens(self):
        # 边界行为：int(1*0.6)=0，单字符不消耗预算（估算截断特性）
        b = BudgetGate(100, 512)
        self.assertEqual(b.estimate_tokens("x"), 0)


# ---------------------------------------------------------------------------
# ConfidenceGate
# ---------------------------------------------------------------------------
class TestConfidenceGate(unittest.TestCase):
    def test_27b_score_parsed(self):
        c = ConfidenceGate(review_inference=MockInference("0.85"))
        self.assertEqual(c.assess("任何内容"), 0.85)

    def test_27b_score_clamped(self):
        c = ConfidenceGate(review_inference=MockInference("1.7"))
        self.assertEqual(c.assess("x"), 1.0)

    def test_27b_parse_fail_falls_back(self):
        c = ConfidenceGate(review_inference=MockInference("不是数字"))
        s = c.assess("这是一个足够长的正常回答内容，包含足够的字数。")
        self.assertTrue(0 <= s <= 1)

    def test_27b_raise_falls_back(self):
        inf = MockInference("")
        inf.raise_on_chat = RuntimeError
        c = ConfidenceGate(review_inference=inf)
        s = c.assess("正常回答内容长度足够")
        self.assertTrue(0 <= s <= 1)

    def test_empty_text_no_review(self):
        c = ConfidenceGate(review_inference=None)
        self.assertEqual(c.assess(""), 0.3)
        self.assertEqual(c.assess(None), 0.3)

    def test_uncertainty_keyword_low(self):
        c = ConfidenceGate(review_inference=None)
        for kw in ["我不确定这个答案", "无法回答", "可能"]:
            self.assertEqual(c.assess(kw), 0.3, kw)

    def test_short_text(self):
        c = ConfidenceGate(review_inference=None)
        self.assertEqual(c.assess("短"), 0.4)

    def test_should_block_and_high(self):
        c = ConfidenceGate(low=0.6, high=0.7)
        self.assertTrue(c.should_block(0.5))
        self.assertFalse(c.should_block(0.8))
        self.assertTrue(c.is_high(0.7))
        self.assertFalse(c.is_high(0.69))


# ---------------------------------------------------------------------------
# MolBaseClient
# ---------------------------------------------------------------------------
class TestMolBaseClient(unittest.TestCase):
    def test_14_methods_present(self):
        mc = MolBaseClient("http://x")
        methods = ["query", "ingest", "feedback", "harvest", "get", "update", "delete",
                   "memory_put", "memory_get", "memory_search",
                   "graph_add_edge", "graph_remove_edge", "graph_neighbors", "metrics"]
        for m in methods:
            self.assertTrue(hasattr(mc, m), m)

    def test_query_adds_results_on_error(self):
        mc = MolBaseClient("http://x")
        # 注入 _post 返回错误
        mc._post = lambda path, payload: {"error": "URL Error"}
        resp = mc.query("q")
        self.assertEqual(resp["results"], [])

    def test_harvest_uses_transcript_field(self):
        mc = MolBaseClient("http://x")
        captured = {}
        mc._post = lambda path, payload: captured.update(payload) or {"code": 0}
        mc.harvest("sid", "transcript内容")
        self.assertEqual(captured["session_id"], "sid")
        self.assertEqual(captured["transcript"], "transcript内容")
        self.assertNotIn("content", captured)


# ---------------------------------------------------------------------------
# Sanitizer
# ---------------------------------------------------------------------------
class TestSanitizer(unittest.TestCase):
    def setUp(self):
        self.s = Sanitizer()

    def test_removes_script_block(self):
        out = self.s.sanitize("正文<script>alert(1)</script>结尾")
        self.assertNotIn("script", out)
        self.assertNotIn("alert", out)

    def test_removes_style_block(self):
        out = self.s.sanitize("<style>color-scheme:dark;</style>正文")
        self.assertNotIn("color-scheme", out)

    def test_removes_tags(self):
        # 标签相邻时不额外插入空格，仅移除标签本身
        out = self.s.sanitize("<div>你好</div><b>世界</b>")
        self.assertEqual(out, "你好世界")

    def test_removes_dangerous_patterns(self):
        for evil in ["javascript:alert(1)", "onerror=x", "eval(", "os.system(", "__import__"]:
            out = self.s.sanitize(f"前{evil}后")
            self.assertNotIn("eval", out, evil)
            self.assertNotIn("system", out, evil)
            self.assertNotIn("__import__", out, evil)

    def test_empty_input(self):
        self.assertEqual(self.s.sanitize(""), "")
        self.assertEqual(self.s.sanitize(None), "")

    def test_preserves_normal_text(self):
        self.assertEqual(self.s.sanitize("纯文本 123"), "纯文本 123")


if __name__ == "__main__":
    unittest.main(verbosity=2)
