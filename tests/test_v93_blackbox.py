# -*- coding: utf-8 -*-
"""
v9.3 飞轮入口修复 · 黑盒测试

只从 HTTP 接口进出，不看内部实现。目的：确认修复在「真实服务进程」下同样成立，
而不是只在单元测试的函数调用里成立。

隔离措施：
- `MOLBASE_DB_PATH` 指向临时库，绝不碰 data/molbase.db
- `MOLBASE_EMBEDDING_BACKEND=hash`（Ollama 在弱 CPU 上单条近 1s，会让用例超时）
- 独立端口 8798，与既有 test_p0_blackbox.py（8799）互不干扰

覆盖的接口：
    GET  /health  /stats
    POST /query                    正常 / 缺参 / 空白
    POST /ingest/knowledge         正常 / 缺参 / NUL-only（新闸门）/ NUL 正文（清洗）
    POST /feedback                 正常
    未注册路径                     404
    畸形 JSON                      400 且服务不崩

运行：
    python -m unittest tests.test_v93_blackbox -v
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8798"


class TestV93BlackBoxHTTP(unittest.TestCase):
    """v9.3 改动的接口级黑盒验证。"""

    proc = None
    tmpdir = None

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        env = dict(os.environ)
        env["MOLBASE_DB_PATH"] = str(Path(cls.tmpdir.name) / "bb.db")
        env["MOLBASE_EMBEDDING_BACKEND"] = "hash"
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "molbase.server",
             "--host", "127.0.0.1", "--port", "8798"],
            cwd=str(PROJECT_ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(60):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
        cls.tearDownClass()
        raise RuntimeError("服务启动超时（60×0.5s）")

    @classmethod
    def tearDownClass(cls):
        if cls.proc:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        if cls.tmpdir:
            cls.tmpdir.cleanup()

    # ---- HTTP 辅助：返回 (status, body) ----
    def _request(self, method: str, path: str, payload=None, raw: bytes | None = None):
        data = raw if raw is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None
        )
        req = urllib.request.Request(
            f"{BASE_URL}{path}", data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            body = e.read()
            try:
                return e.code, json.loads(body or b"{}")
            except json.JSONDecodeError:
                return e.code, {"raw": body.decode("utf-8", "replace")}

    def get(self, path):
        return self._request("GET", path)

    def post(self, path, payload):
        return self._request("POST", path, payload)

    # ---------------- 健康与统计 ----------------
    def test_health(self):
        """/health 应返回 status=ok 并带统计。"""
        code, body = self.get("/health")
        self.assertEqual(code, 200)
        self.assertEqual(body["status"], "ok")
        self.assertIn("stats", body)

    def test_stats_shape(self):
        """/stats 应返回条目统计字典。"""
        code, body = self.get("/stats")
        self.assertEqual(code, 200)
        self.assertIn("stats", body)
        self.assertIsInstance(body["stats"], dict)

    # ---------------- 查询接口 ----------------
    def test_query_normal(self):
        """/query 正常调用应返回结果列表与置信度。"""
        self.post("/ingest/knowledge", {
            "entry_id": "bb_q1", "title": "数据库索引",
            "content": "数据库索引能加速查询，靠 B+ 树减少磁盘随机读。",
        })
        code, body = self.post("/query", {"query": "数据库索引怎么加速查询", "top_k": 5})
        self.assertEqual(code, 200)
        self.assertIn("results", body)
        self.assertIsInstance(body["results"], list)
        self.assertIn("confidence", body)
        self.assertIn("abstain", body)

    def test_query_missing_param(self):
        """缺 query 字段应 400，而不是 500 或空结果。"""
        code, body = self.post("/query", {"top_k": 5})
        self.assertEqual(code, 400)
        self.assertIn("query", json.dumps(body, ensure_ascii=False))

    def test_query_blank_param(self):
        """query 全是空白也应 400（strip 后为空）。"""
        code, _ = self.post("/query", {"query": "    "})
        self.assertEqual(code, 400)

    # ---------------- 入库接口：新闸门 ----------------
    def test_ingest_normal(self):
        """正常入库应返回 state=new。"""
        code, body = self.post("/ingest/knowledge", {
            "entry_id": "bb_ok", "title": "缓存穿透",
            "content": "缓存穿透指查询不存在的数据，可用布隆过滤器拦截。",
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "new")

    def test_ingest_missing_fields(self):
        """缺 title 应 400。"""
        code, _ = self.post("/ingest/knowledge", {
            "entry_id": "bb_x", "content": "只有正文没有标题",
        })
        self.assertEqual(code, 400)

    def test_ingest_nul_only_rejected(self):
        """正文只有 NUL：清洗后为空，应被新闸门拒收（state=rejected）。"""
        code, body = self.post("/ingest/knowledge", {
            "entry_id": "bb_nul_only", "title": "NUL 空壳",
            "content": "\x00\x00\x00\x00",
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "rejected")
        self.assertIn("空", body["reason"])

    def test_ingest_nul_content_cleaned_and_queryable(self):
        """带 NUL 的正文应清洗后入库，且能被检索回、内容里没有 NUL。

        这是 v9.3 的核心黑盒断言：以前 NUL 正文会让条目在 SQLite 里
        「看起来只有几个字」，检索时是一团噪声；清洗后必须可正常命中。
        """
        code, body = self.post("/ingest/knowledge", {
            "entry_id": "bb_nul_ok", "title": "分库分表",
            "content": "分\x00库\x00分\x00表\x00能\x00缓\x00解\x00单\x00库\x00压\x00力",
        })
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "new")

        code, qres = self.post("/query", {"query": "分库分表 缓解单库压力", "top_k": 5})
        self.assertEqual(code, 200)
        hit = [r for r in qres["results"] if r.get("entry_id") == "bb_nul_ok"]
        self.assertTrue(hit, "清洗后的 NUL 条目应能被检索命中")
        self.assertNotIn("\x00", hit[0]["content"])
        self.assertIn("分库分表", hit[0]["content"])

    # ---------------- 反馈接口 ----------------
    def test_feedback_normal(self):
        """/feedback 对已入库条目回写信号应成功。"""
        self.post("/ingest/knowledge", {
            "entry_id": "bb_fb", "title": "消息队列",
            "content": "消息队列用于削峰填谷与异步解耦。",
        })
        code, body = self.post("/feedback", {"entry_id": "bb_fb", "action": "adopt"})
        self.assertEqual(code, 200)
        self.assertTrue(body.get("ok", True))

    # ---------------- 异常与容错 ----------------
    def test_unknown_path_404(self):
        """未注册路径应 404。"""
        code, _ = self.post("/no/such/api", {"x": 1})
        self.assertEqual(code, 404)

    def test_malformed_json_400_and_alive(self):
        """畸形 JSON 应 400，且服务仍然存活（不能把进程打挂）。"""
        code, _ = self._request("POST", "/query", raw=b"{not json")
        self.assertEqual(code, 400)
        code2, body2 = self.get("/health")
        self.assertEqual(code2, 200)
        self.assertEqual(body2["status"], "ok")


if __name__ == "__main__":
    unittest.main(verbosity=2)
