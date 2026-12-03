# -*- coding: utf-8 -*-
"""
飞轮闭环真实联调（重点场景，依赖真实 Ollama + MolBase）。
链路：/session/end（9B 提炼 → 27B 评价 → ingest 回写）→ /query 检索命中。
验证三个断点：
  A 会话结束触发      on_session_end 被调用并走完三层
  B 评价→回写         有价值则 ingest 写入 MolBase
  C 回写→检索命中      回写的 entry_id 能被 /query 检索命中

用法：python tests/test_flywheel_integration.py
"""

import os
import sys
import time
import json

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "gateway"))

from config import MOLBASE_URL, OLLAMA_URL, EXEC_MODEL, REVIEW_MODEL
from inference import Inference
from molbase_client import MolBaseClient
from flywheel import Flywheel


def main():
    session_id = f"飞轮闭环联调-{int(time.time())}"
    marker = f"CLOSURE_MARKER_{int(time.time())}"
    transcript = (
        f"用户询问知识网关的架构分层。助手回答：整体由中间层、协议层、知识底座三层构成。"
        f"中间层负责判断、生成与编排；协议层固化标准接口契约；知识底座只做索引、记忆与知识存储三件事。"
        f"本次联调唯一标记：{marker}。"
    )

    print(f"== 飞轮闭环联调 ==")
    print(f"session_id = {session_id}")
    print(f"marker     = {marker}")
    print(f"MolBase    = {MOLBASE_URL}")
    print(f"Ollama     = {OLLAMA_URL} (exec={EXEC_MODEL}, review={REVIEW_MODEL})")

    mb = MolBaseClient(MOLBASE_URL)
    exec_inf = Inference(OLLAMA_URL, EXEC_MODEL)
    review_inf = Inference(OLLAMA_URL, REVIEW_MODEL)
    fw = Flywheel(exec_inf, review_inf, mb)

    print("\n[断点A] 触发 on_session_end（9B 提炼 + 27B 评价）...")
    t0 = time.time()
    res = fw.on_session_end(session_id, transcript)
    elapsed = time.time() - t0
    print(f"  结果: {json.dumps(res, ensure_ascii=False)}  耗时 {elapsed:.1f}s")

    status = res.get("status")
    if status != "harvested":
        print("\n[结果] 飞轮判定为丢弃（status=%s），闭环未完成回写，联调结束。" % status)
        print("  -> 说明：真实模型可能判定转录无沉淀价值；需人工确认提炼与评价提示词效果。")
        return 1

    entry_id = res["entry_id"]
    print(f"\n[断点B] 已 ingest 回写，entry_id = {entry_id}")
    # 断点 C：9B 提炼会把 marker 当噪声丢弃，故用「有意义的内容词」检索验证回写条目可命中
    print("[断点C] 用有意义内容词检索 MolBase，验证回写知识可命中...")
    q = mb.query("中间层 协议层 知识底座 三层结构 索引 记忆 存储", top_k=8)
    results = q.get("results", []) if isinstance(q, dict) else []
    hit = any(r.get("entry_id") == entry_id for r in results)
    print(f"  检索命中数: {len(results)}，本回写条目命中: {hit}")
    for r in results[:8]:
        mark = "  <-- 本次回写" if r.get("entry_id") == entry_id else ""
        print(f"    - {r.get('entry_id')} | score {r.get('score')} | {(r.get('title') or '')[:40]}{mark}")

    if hit:
        print("\n[结论] 飞轮闭环成立：会话结束→9B提炼→27B评价→ingest回写→检索命中，全链路贯通。")
        return 0
    else:
        print("\n[结论] 回写成功但检索未命中本条目（可能向量索引未即时刷新），需进一步排查。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
