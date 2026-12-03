# -*- coding: utf-8 -*-
"""逻辑冒烟测试：用 mock 依赖验证三层核心逻辑，不依赖真实 Ollama/MolBase。"""
import sys

# 切换到 gateway 目录以便 import
sys.path.insert(0, "gateway")

from router import Router
from orchestrator import Orchestrator
from flywheel import Flywheel
from budget import BudgetGate
from confidence import ConfidenceGate
from molbase_client import MolBaseClient

passed = 0
failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name}")


class MockMolBase:
    def query(self, text, top_k=5):
        return {"results": [{"entry_id": "k1", "title": "t", "content": "已知知识内容", "score": 0.9}]}
    def ingest(self, entry_id, title, content, tags):
        self.last_ingest = (entry_id, title, content, tags)
        return {"code": 0}
    def harvest(self, session_id, content):
        return {"code": 0}


class MockInference:
    def __init__(self, reply=""):
        self.reply = reply
        self.calls = []
    def chat(self, system, user, num_predict=512):
        self.calls.append((system, user, num_predict))
        return self.reply


print("== 1. Router 三管道路由 ==")
mb = MockMolBase()
r = Router(mb)  # 无 search_agent_client
p, ret = r.route("某公司净利润是多少")
check("财务关键词命中 -> financial", p == "financial")
check("financial 返回 dict(results)", isinstance(ret, dict) and "results" in ret)

p, ret = r.route("什么是知识图谱")
check("非财务有召回 -> rag", p == "rag")

# mock search_agent_client 返回纯文本
class MockSearch:
    def search(self, query, urls=None):
        return "联网搜索结果纯文本"

# 空知识库 + 无 search_agent_client -> search fallback 返回空 results dict
mb_empty_noclient = MockMolBase()
mb_empty_noclient.query = lambda text, top_k=5: {"results": []}
r2 = Router(mb_empty_noclient)
p, ret = r2.route("一个知识库没有的内容")
check("无 search_agent_client 时 search 返回空 results dict", p == "search" and isinstance(ret, dict) and ret.get("results") == [])

# 空知识库 + 有 search_agent_client -> search 联网返回 content
mb_empty = MockMolBase()
mb_empty.query = lambda text, top_k=5: {"results": []}
r4 = Router(mb_empty, search_agent_client=MockSearch())
p, ret = r4.route("全新未知内容")
check("search 管道命中 -> search", p == "search")
check("search 返回 dict 且含 content", isinstance(ret, dict) and "results" in ret and "content" in ret["results"][0])

print("== 2. Orchestrator 三层编排 ==")
exec_inf = MockInference(reply="执行层初步回答")
rev_inf = MockInference(reply="复核层最终回答")
o = Orchestrator(exec_inf, rev_inf, mb, r4)
content, pipeline = o.run("净利润是多少", session_id="s1")
check("run 返回复核层内容", content == "复核层最终回答")
check("run 只调 execute+review（2 次 chat）", len(exec_inf.calls) == 1 and len(rev_inf.calls) == 1)

# build_exec_prompt 提取 content
prompt = o.build_exec_prompt("rag", "q", {"results": [{"entry_id": "x", "title": "t", "content": "正文内容", "score": 0.5}]})
check("build_exec_prompt 提取 content 字段", "正文内容" in prompt and "entry_id" not in prompt)

print("== 3. Flywheel 三层飞轮 ==")
fw_exec = MockInference(reply="提炼出的候选新知识")
fw_rev = MockInference(reply="有价值\n候选知识标题\n标签A,标签B")
fw = Flywheel(fw_exec, fw_rev, mb, idle_timeout=300)
res = fw.on_session_end("sess1", "一段会话转录")
check("飞轮有价值 -> harvested", res.get("status") == "harvested")
check("飞轮 ingest 被调用且含 entry_id", hasattr(mb, "last_ingest") and mb.last_ingest[0].startswith("sess1_"))

fw_rev_novalue = MockInference(reply="无价值")
fw2 = Flywheel(fw_exec, fw_rev_novalue, MockMolBase(), idle_timeout=300)
res2 = fw2.on_session_end("sess2", "转录")
check("飞轮无价值 -> discarded", res2.get("status") == "discarded")

fw_exec_none = MockInference(reply="无")
fw3 = Flywheel(fw_exec_none, fw_rev, MockMolBase())
res3 = fw3.on_session_end("sess3", "转录")
check("飞轮无候选 -> discarded", res3.get("status") == "discarded")

print("== 4. BudgetGate 滑动窗口 ==")
b = BudgetGate(input_budget=100, output_budget=512)
long_text = "字" * 500  # 500 字 * 0.6 = 300 token > 100
check("check 超预算返回 False", b.check(long_text) is False)
trimmed = b.trim(long_text)
check("trim 截断到预算内", len(trimmed) <= int(100 / 0.6))
check("trim 未超预算原样返回", b.trim("短文本") == "短文本")

print("== 5. ConfidenceGate ==")
c = ConfidenceGate(low=0.6, high=0.7)
score = c.assess("这是一个足够长的正常回答内容，包含足够的字数来通过规则打分。")
check("规则兜底打分在 0~1", 0 <= score <= 1)
check("不确定关键词 -> 低分", c.assess("我不确定这个答案") == 0.3)

c27 = ConfidenceGate(low=0.6, high=0.7, review_inference=MockInference(reply="0.85"))
check("27B 打分解析", c27.assess("任何内容") == 0.85)
c27bad = ConfidenceGate(low=0.6, high=0.7, review_inference=MockInference(reply="不是数字"))
check("27B 解析失败回退规则", 0 <= c27bad.assess("一个正常回答内容") <= 1)

print("== 6. MolBaseClient 五组接口方法存在 ==")
mc = MolBaseClient("http://x")
methods = ["query", "ingest", "feedback", "harvest", "get", "update", "delete",
           "memory_put", "memory_get", "memory_search",
           "graph_add_edge", "graph_remove_edge", "graph_neighbors", "metrics"]
missing = [m for m in methods if not hasattr(mc, m)]
check("14 个接口方法齐全", not missing)

print(f"\n== 结果：{passed} 通过 / {failed} 失败 ==")
sys.exit(1 if failed else 0)
