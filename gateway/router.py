"""
知识网关路由模块 (router.py)
功能：实现三管道路由逻辑，根据查询内容分发至财务、RAG 或通用搜索管道。
依赖：仅使用 Python 标准库。
"""

from typing import List, Tuple, Any

try:
    from search_agent_client import SearchAgentClient
except ImportError:
    class SearchAgentClient:
        def search(self, query: str) -> str:
            return ""

class Router:
    FINANCE_KEYWORDS: List[str] = [
        "营收", "收入", "利润", "净利润", "毛利", "毛利率",
        "成本", "现金流", "资产负债", "ROE", "市盈率",
        "市值", "财报", "净利率", "周转率"
    ]

    def __init__(self, molbase_client: Any, search_agent_client: Any = None):
        """
        初始化路由器。
        :param molbase_client: 知识底座客户端。
        :param search_agent_client: 搜索代理客户端，默认为 None 以兼容旧版本。
        """
        self.molbase_client = molbase_client
        self.search_agent_client = search_agent_client

    def is_finance(self, query: str) -> bool:
        """
        判断查询是否包含财务强标签关键词。
        :param query: 用户查询字符串。
        :return: 如果包含关键词返回 True，否则返回 False。
        """
        query_lower = query.lower()
        for keyword in self.FINANCE_KEYWORDS:
            # 关键词同样做小写化，避免大写标签（如 "ROE"）永远匹配不到小写后的查询
            if keyword.lower() in query_lower:
                return True
        return False

    def route(self, query: str) -> Tuple[str, List[Any]]:
        """
        根据查询内容路由至对应的处理管道。
        :param query: 用户查询字符串。
        :return: 包含管道类型和检索结果的元组。
        """
        if self.is_finance(query):
            retrieved = self.molbase_client.query(query, top_k=5)
            return ("financial", retrieved)
        
        retrieved = self.molbase_client.query(query, top_k=5)
        # 仅当召回结果非空时走 rag，否则走 search（results 为空列表也视为无召回）
        if isinstance(retrieved, dict) and retrieved.get("results"):
            return ("rag", retrieved)
        
        # search 管道逻辑：返回 dict 结构（含 results），与 financial/rag 管道一致，便于 orchestrator 提取 content 字段
        if self.search_agent_client is not None:
            text = self.search_agent_client.search(query)
            return ("search", {"results": [{"content": text, "title": "网络搜索", "score": 0.0}]})
        else:
            return ("search", {"results": []})