# -*- coding: utf-8 -*-
"""
全量测试指南验收脚本（对应 docs/03-全量测试指南.md 第 5 节「通过标准」7 项）。
逐项执行指南中的 curl 等价调用，产出通过/失败验收表。

用法：python tests/run_full_guide.py
"""

import json
import time
import urllib.request
import urllib.error

GATEWAY = "http://127.0.0.1:8081"
SEARCH_AGENT = "http://127.0.0.1:8092"
CONTRACT = "http://127.0.0.1:8083"
MOLBASE = "http://molbase.lan"

PASS = []
FAIL = []


def _post(url, payload, timeout=300):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {"_http": e.code}
    except Exception as e:
        return 0, {"_err": str(e)}


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  [PASS] {name}  {detail}")
    else:
        FAIL.append(name)
        print(f"  [FAIL] {name}  {detail}")


def main():
    print("=" * 60)
    print("知识网关全量测试指南 · 验收执行")
    print("=" * 60)

    # ---- 1. /query 三层（RAG） ----
    print("\n[1] /query 三层编排（RAG 管道）")
    code, body = _post(GATEWAY + "/query", {"query": "知识网关的三层结构是什么"})
    conf = body.get("confidence")
    check("pipeline 为 rag 或 search", body.get("pipeline") in ("rag", "search"), f"pipeline={body.get('pipeline')}")
    # confidence 为 0~1 浮点（27B 打分，注入已在单元层验证；规则兜底上限亦为 0.9，无法按值区分）
    check("confidence 为 0~1 浮点", isinstance(conf, (int, float)) and 0 <= conf <= 1, f"confidence={conf}")
    check("content 非空", bool(body.get("content")), f"len={len(body.get('content') or '')}")
    check("无 blocked 字段", "blocked" not in body)
    if body.get("content"):
        print(f"    content 摘要: {body['content'][:80]}...")

    # ---- 1.2 /skill ----
    print("\n[2] /skill 三层")
    code, body = _post(GATEWAY + "/skill", {"skill": "检索", "input": "查知识网关架构"})
    check("type=skill 且 content 非空", body.get("type") == "skill" and bool(body.get("content")),
          f"type={body.get('type')}")

    # ---- 1.3 /code ----
    print("\n[3] /code 三层")
    code, body = _post(GATEWAY + "/code", {"task": "写一个 Python 函数计算斐波那契数列"})
    check("type=code 且 content 非空", body.get("type") == "code" and bool(body.get("content")),
          f"type={body.get('type')}")

    # ---- 1.4 财务路由 ----
    print("\n[4] 财务管道路由")
    code, body = _post(GATEWAY + "/query", {"query": "某公司净利润是多少"})
    check("pipeline=financial", body.get("pipeline") == "financial", f"pipeline={body.get('pipeline')}")

    # ---- 2. 飞轮闭环 ----
    print("\n[5] 飞轮闭环（/session/end → ingest → 检索命中）")
    # 用独特技术概念（非噪声标记），确保 9B 提炼后条目内容可被确定性检索命中
    concept = f"级联复核流水线-{int(time.time())}"
    sid = f"全量测试-{int(time.time())}"
    code, body = _post(GATEWAY + "/session/end", {
        "session_id": sid,
        "transcript": f"知识网关采用{concept}：以 9B 执行、27B 复核、外部模型审批三阶串联，用冷启动延迟换取 token 节省与性能提升。"})
    check("飞轮有状态（harvested/discarded）", body.get("status") in ("harvested", "discarded"),
          f"status={body.get('status')}, entry_id={body.get('entry_id', '')}")
    if body.get("status") == "harvested":
        eid = body["entry_id"]
        hit = False
        # 断点 C：回写后检索命中（用独特概念检索，含少量重试容忍排名抖动）
        for _ in range(3):
            q = _post(MOLBASE + "/query", {"query": concept + " 9B 27B 审批 三阶", "top_k": 8})
            results = q[1].get("results", []) if isinstance(q[1], dict) else []
            hit = any(r.get("entry_id") == eid for r in results)
            if hit:
                break
            time.sleep(3)
        check("回写知识可检索命中（断点 C）", hit, f"entry_id={eid} 命中={hit}")

    # ---- 3. 搜索代理净化 ----
    print("\n[6] 搜索代理净化（外网隔离红线）")
    code, body = _post(SEARCH_AGENT + "/", {"query": "测试", "urls": ["https://example.com"]}, timeout=30)
    text = body.get("text", "")
    clean = "<script" not in text.lower() and "<style" not in text.lower()
    check("纯文本，无 script/style 泄漏", clean, f"status={body.get('status')} len={len(text)}")

    # ---- 4. P3 契约端点 ----
    print("\n[7] P3 契约端点（10 端点 + 统一信封 + 404/409 + meta roundtrip + metrics 五字段）")
    # 用唯一探针内容，避免与历史累积条目同分竞争导致 top_k 截断（确定性验证 memory/search）
    probe = f"记忆检索探针-{int(time.time())}"
    code, body = _post(CONTRACT + "/memory/put", {"mem_type": "episodic", "session_id": "guide", "content": probe, "meta": {"k": 1}}, timeout=30)
    check("memory/put 统一信封", body.get("code") == 0 and body.get("data") and body.get("error") is None)
    mem_id = body.get("data", {}).get("mem_id")
    code, got = _post(CONTRACT + "/memory/get", {"mem_id": mem_id}, timeout=30)
    check("memory/get meta roundtrip", got.get("data", {}).get("meta") == {"k": 1})
    code, srch = _post(CONTRACT + "/memory/search", {"query": probe, "mem_type": "episodic"}, timeout=30)
    check("memory/search 命中", any(r["mem_id"] == mem_id for r in srch.get("data", {}).get("results", [])))
    code, e404 = _post(CONTRACT + "/get", {"entry_id": "不存在"}, timeout=30)
    check("/get 不存在 -> 404", e404.get("code") == 404)
    _post(CONTRACT + "/graph/add_edge", {"from_id": "g1", "to_id": "g2", "relation": "r"}, timeout=30)
    code, dup = _post(CONTRACT + "/graph/add_edge", {"from_id": "g1", "to_id": "g2", "relation": "r"}, timeout=30)
    check("重复加边 -> 409", dup.get("code") == 409)
    code, m = _post(CONTRACT + "/metrics", {}, timeout=30)
    d = m.get("data", {})
    check("metrics 五字段", all(k in d for k in ("entries", "memories", "graph_edges", "query_count", "uptime_seconds")))

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    print(f"验收结果：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：")
        for f in FAIL:
            print(f"  - {f}")
    print("=" * 60)
    return 1 if FAIL else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
