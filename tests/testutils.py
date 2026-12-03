# -*- coding: utf-8 -*-
"""
测试公共工具模块。
职责：
1. 将 gateway / search_agent / molbase_patch 三个源码目录加入 sys.path，保证各测试文件可统一 import。
2. 提供可编程的 MockInference / MockMolBase / MockSearch，隔离真实 Ollama 与 MolBase，实现确定性单元测试。
约束：仅依赖 Python 标准库，零第三方依赖。
"""

import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for _sub in ("gateway", "search_agent", "molbase_patch"):
    _p = os.path.join(BASE, _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


class MockInference:
    """可编程推理 mock：按队列返回或固定返回，并记录每次 chat 调用。"""

    def __init__(self, reply=""):
        self.reply = reply          # 固定返回（队列耗尽后的默认）
        self.replies = []           # 可选返回队列，优先消费
        self.calls = []             # 记录 (system, user, num_predict)
        self.raise_on_chat = None   # 若设置异常类，则 chat 时抛出

    def chat(self, system, user, num_predict=512):
        self.calls.append((system, user, num_predict))
        if self.raise_on_chat is not None:
            raise self.raise_on_chat("injected failure")
        if self.replies:
            return self.replies.pop(0)
        return self.reply


class MockMolBase:
    """记录调用并支持注入 query 响应的 MolBase mock，覆盖五组接口关键方法。"""

    def __init__(self, query_result=None):
        self.query_result = query_result if query_result is not None else {"results": []}
        self.query_calls = []
        self.ingest_calls = []
        self.last_ingest = None
        self.feedback_calls = []
        self.harvest_calls = []

    def query(self, text, top_k=5):
        self.query_calls.append((text, top_k))
        return self.query_result

    def ingest(self, entry_id, title, content, tags, meta=None):
        # 接受 meta 参数以兼容真实 MolBaseClient.ingest 签名，但存储保持 4 元组（不破坏既有断言）
        self.last_ingest = (entry_id, title, content, tags)
        self.ingest_calls.append((entry_id, title, content, tags))
        return {"code": 0}

    def feedback(self, entry_id, action):
        self.feedback_calls.append((entry_id, action))
        return {"code": 0}

    def harvest(self, session_id, transcript):
        self.harvest_calls.append((session_id, transcript))
        return {"code": 0}


class MockSearch:
    """搜索代理 mock，返回固定纯文本。"""

    def __init__(self, text="联网搜索结果纯文本"):
        self.text = text
        self.calls = []

    def search(self, query, urls=None):
        self.calls.append((query, urls))
        return self.text
