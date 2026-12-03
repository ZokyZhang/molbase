# -*- coding: utf-8 -*-
"""
黑盒测试套件：通过真实 HTTP 接口验证网关 / 搜索代理 / 契约端点的端到端行为。
依赖服务已启动：
  - 网关         http://127.0.0.1:8081
  - 契约端点     http://127.0.0.1:8083
  - 搜索代理     http://127.0.0.1:8092 （8082 被本机 node/nginx 占用，故测试用 8092）
每个测试类在 setUpClass 探活，服务未启动则自动 skip。
模型调用（/query /skill /code /session/end）含冷启动，单请求超时给足 300s。
"""

import unittest
import json
import urllib.request
import urllib.error

GATEWAY = "http://127.0.0.1:8081"
SEARCH_AGENT = "http://127.0.0.1:8092"
CONTRACT = "http://127.0.0.1:8083"


def _post(url, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as e:
        return e.code, {"_http_error": e.code}
    except Exception as e:
        return 0, {"_error": str(e)}


def _get(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return 0, {"_error": str(e)}


def _alive(url, path="/health"):
    code, _ = _get(url + path, timeout=5)
    return code == 200


class TestGatewayBlackbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.available = _alive(GATEWAY)

    def _require(self):
        if not self.available:
            self.skipTest("gateway 未启动")

    def test_health(self):
        self._require()
        code, body = _get(GATEWAY + "/health")
        self.assertEqual(code, 200)
        self.assertEqual(body.get("status"), "alive")

    def test_query_financial_pipeline(self):
        self._require()
        code, body = _post(GATEWAY + "/query", {"query": "某公司净利润是多少"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body.get("pipeline"), "financial")

    def test_query_rag_pipeline(self):
        self._require()
        code, body = _post(GATEWAY + "/query", {"query": "知识网关的三层结构是什么"})
        self.assertEqual(code, 200, body)
        self.assertIn(body.get("pipeline"), ("rag", "search"))
        self.assertIn("confidence", body)

    def test_skill_endpoint(self):
        self._require()
        code, body = _post(GATEWAY + "/skill", {"skill": "检索", "input": "查知识网关架构"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body.get("type"), "skill")
        self.assertIsInstance(body.get("content"), str)

    def test_code_endpoint(self):
        self._require()
        code, body = _post(GATEWAY + "/code", {"task": "写一个 Python 函数计算斐波那契数列"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body.get("type"), "code")
        self.assertIsInstance(body.get("content"), str)

    def test_session_end_flywheel(self):
        self._require()
        code, body = _post(GATEWAY + "/session/end", {
            "session_id": "黑盒测试-飞轮-001",
            "transcript": "用户问知识网关三层结构，助手答：中间层负责判断生成编排，协议层固化接口契约，知识底座只做索引与存储。"})
        self.assertEqual(code, 200, body)
        self.assertIn(body.get("status"), ("harvested", "discarded"))

    def test_query_empty_rejected(self):
        self._require()
        code, body = _post(GATEWAY + "/query", {"query": ""})
        self.assertEqual(code, 400, body)

    def test_query_non_string_rejected(self):
        self._require()
        code, body = _post(GATEWAY + "/query", {"query": 12345})
        self.assertEqual(code, 400, body)

    def test_invalid_json_rejected(self):
        self._require()
        req = urllib.request.Request(GATEWAY + "/query", data=b"{bad json", headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 400)
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 400)


class TestSearchAgentBlackbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.available = _alive(SEARCH_AGENT, path="/")

    def test_health(self):
        if not self.available:
            self.skipTest("search_agent(8092) 未启动")
        code, body = _get(SEARCH_AGENT + "/")
        self.assertEqual(code, 200)
        self.assertEqual(body.get("status"), "alive")

    def test_sanitize_removes_script(self):
        if not self.available:
            self.skipTest("search_agent(8092) 未启动")
        # 用本地可控 URL（file 被禁，用 http 指向一个会返回 HTML 的地址不可控），此处验证净化逻辑经 HTTP 层
        code, body = _post(SEARCH_AGENT + "/", {"query": "测试", "urls": ["https://example.com"]}, timeout=30)
        self.assertEqual(code, 200, body)
        text = body.get("text", "")
        self.assertNotIn("<script", text.lower())
        self.assertNotIn("<style", text.lower())


class TestContractEndpointsBlackbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.available = _alive(CONTRACT)

    def _require(self):
        if not self.available:
            self.skipTest("contract_endpoints(8083) 未启动")

    def test_memory_roundtrip(self):
        self._require()
        code, body = _post(CONTRACT + "/memory/put", {"mem_type": "episodic", "session_id": "bt1", "content": "知识网关三层结构", "meta": {"k": 1}})
        self.assertEqual(code, 200, body)
        mem_id = body["data"]["mem_id"]
        code, got = _post(CONTRACT + "/memory/get", {"mem_id": mem_id})
        self.assertEqual(got["data"]["content"], "知识网关三层结构")
        self.assertEqual(got["data"]["meta"], {"k": 1})
        code, srch = _post(CONTRACT + "/memory/search", {"query": "知识网关", "mem_type": "episodic", "top_k": 5})
        self.assertTrue(any(r["mem_id"] == mem_id for r in srch["data"]["results"]))

    def test_graph_edge_lifecycle(self):
        self._require()
        _post(CONTRACT + "/graph/add_edge", {"from_id": "a", "to_id": "b", "relation": "related", "weight": 1.0})
        code, nb = _post(CONTRACT + "/graph/neighbors", {"node_id": "a"})
        self.assertTrue(any(n["node_id"] == "b" for n in nb["data"]["neighbors"]))
        code, dup = _post(CONTRACT + "/graph/add_edge", {"from_id": "a", "to_id": "b", "relation": "related"})
        self.assertEqual(dup["code"], 409)
        _post(CONTRACT + "/graph/remove_edge", {"from_id": "a", "to_id": "b"})

    def test_get_missing_404(self):
        self._require()
        code, body = _post(CONTRACT + "/get", {"entry_id": "不存在"})
        self.assertEqual(body["code"], 404)

    def test_metrics_five_fields(self):
        self._require()
        code, body = _post(CONTRACT + "/metrics", {})
        d = body["data"]
        for k in ("entries", "memories", "graph_edges", "query_count", "uptime_seconds"):
            self.assertIn(k, d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
