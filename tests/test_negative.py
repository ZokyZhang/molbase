# -*- coding: utf-8 -*-
"""
反向测试套件（负向）：验证系统在异常/非法/恶意输入下的稳健性与降级行为。
覆盖：空输入、非法 JSON、不存在的资源（404）、重复资源（409）、模型返回垃圾/无价值、
     MolBase 不可达、审批判定误判（"有价值"子串）、类型混淆。
"""

import unittest
import os
import sys
import json
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from testutils import MockInference, MockMolBase, MockSearch

from router import Router
from orchestrator import Orchestrator
from flywheel import Flywheel
from confidence import ConfidenceGate
from molbase_client import MolBaseClient

# 契约端点（sidecar 逻辑，零依赖 SQLite）
import contract_endpoints as ce_mod
from contract_endpoints import ContractEndpoints


class TestRouterNegative(unittest.TestCase):
    def test_empty_query(self):
        r = Router(MockMolBase(query_result={"results": []}))
        p, _ = r.route("")
        self.assertEqual(p, "search")  # 空查询无财务关键词、无召回 -> search

    def test_none_query_raises(self):
        r = Router(MockMolBase())
        with self.assertRaises(AttributeError):
            r.route(None)


class TestOrchestratorNegative(unittest.TestCase):
    def test_none_retrieved(self):
        o = Orchestrator(MockInference("e"), MockInference("r"),
                         MockMolBase(), Router(MockMolBase()))
        p = o.build_exec_prompt("rag", "q", None)
        self.assertIn("无相关上下文信息", p)

    def test_exec_returns_empty(self):
        o = Orchestrator(MockInference(""), MockInference("r"),
                         MockMolBase(), Router(MockMolBase()))
        content, pipeline = o.run("q")
        self.assertEqual(content, "r")  # review 仍返回固定值


class TestFlywheelNegative(unittest.TestCase):
    def _fly(self, exec_reply, review_reply, mb=None):
        mb = mb or MockMolBase()
        return Flywheel(MockInference(exec_reply), MockInference(review_reply), mb), mb

    def test_verdict_garbage_discarded(self):
        fw, mb = self._fly("候选", "乱七八糟的返回")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")

    def test_verdict_valuable_substring_false_positive(self):
        # 反向：修复前用 "有价值" in verdict 做子串匹配，遇到"这不是有价值"会误判为有价值
        # 修复后精确判定首行，应正确丢弃
        fw, mb = self._fly("候选", "这不是有价值的内容")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")

    def test_exec_returns_only_no_whitespace(self):
        fw, mb = self._fly("  无  ", "有价值")
        res = fw.on_session_end("s1", "转录")
        # "  无  ".strip() == "无"，应丢弃；但当前只 strip 判断
        self.assertEqual(res["status"], "discarded")

    def test_exec_returns_none(self):
        fw, mb = self._fly(None, "有价值")
        res = fw.on_session_end("s1", "转录")
        self.assertEqual(res["status"], "discarded")


class TestConfidenceNegative(unittest.TestCase):
    def test_garbage_27b_output_falls_back(self):
        c = ConfidenceGate(review_inference=MockInference("0.7 分，我觉得"))
        s = c.assess("一个正常长度的回答内容")
        # float("0.7 分...") 解析失败 -> 规则兜底
        self.assertTrue(0 <= s <= 1)

    def test_extreme_27b_negative(self):
        c = ConfidenceGate(review_inference=MockInference("-5"))
        self.assertEqual(c.assess("x"), 0.0)  # clamp 到 0


class TestMolBaseClientNegative(unittest.TestCase):
    def test_http_error_returns_error_dict(self):
        mc = MolBaseClient("http://x")
        mc._post = lambda path, payload: {"error": "HTTP Error: 500"}
        resp = mc.get("e1")
        self.assertIn("error", resp)

    def test_query_error_adds_empty_results(self):
        mc = MolBaseClient("http://x")
        mc._post = lambda path, payload: {"error": "URL Error: refused"}
        resp = mc.query("q")
        self.assertEqual(resp["results"], [])


class TestContractEndpointsNegative(unittest.TestCase):
    """契约端点 sidecar 的负向逻辑（真实 SQLite，临时目录隔离）。"""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_db = ce_mod.DB_PATH
        ce_mod.DB_PATH = os.path.join(self._tmpdir.name, "neg.db")
        self.ce = ContractEndpoints()

    def tearDown(self):
        self._tmpdir.cleanup()
        ce_mod.DB_PATH = self._old_db

    def test_get_missing_404(self):
        r = self.ce.get("不存在")
        self.assertEqual(r["code"], 404)

    def test_delete_missing_404(self):
        r = self.ce.delete("不存在")
        self.assertEqual(r["code"], 404)

    def test_update_missing_404(self):
        r = self.ce.update("不存在", {"title": "x"})
        self.assertEqual(r["code"], 404)

    def test_memory_get_missing_404(self):
        r = self.ce.memory_get("mem_不存在")
        self.assertEqual(r["code"], 404)

    def test_memory_search_empty_query_400(self):
        r = self.ce.memory_search("")
        self.assertEqual(r["code"], 400)

    def test_memory_search_recency_tiebreak(self):
        # 同分（单词查询）时新记忆应排在旧记忆前，避免新写入条目被 top_k 截断
        r1 = self.ce.memory_put("episodic", "s1", "探针内容", {})
        time.sleep(0.01)  # 确保 created_at 严格递增
        r2 = self.ce.memory_put("episodic", "s1", "探针内容", {})
        mid1, mid2 = r1["data"]["mem_id"], r2["data"]["mem_id"]
        sr = self.ce.memory_search("探针内容", "episodic", top_k=5)
        ids = [x["mem_id"] for x in sr["data"]["results"]]
        self.assertIn(mid1, ids)
        self.assertIn(mid2, ids)
        self.assertLess(ids.index(mid2), ids.index(mid1), "新记忆应排在旧记忆前")

    def test_graph_duplicate_edge_409(self):
        self.ce.graph_add_edge("a", "b", "rel")
        r = self.ce.graph_add_edge("a", "b", "rel")
        self.assertEqual(r["code"], 409)

    def test_graph_remove_nonexistent_returns_zero(self):
        r = self.ce.graph_remove_edge("x", "y")
        self.assertEqual(r["data"]["removed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
