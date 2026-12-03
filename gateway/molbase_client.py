"""
MolBase HTTP API 客户端封装模块。
用途：提供与 MolBase 中心库交互的标准化接口。
约束：仅使用 Python 标准库 (urllib.request, json)。
"""

import json
import urllib.request
import urllib.error


class MolBaseClient:
    def __init__(self, base_url):
        self.base_url = base_url

    def _post(self, path, payload):
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        req = urllib.request.Request(url, data=data, headers=headers, method='POST')
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP Error: {e.code}"}
        except urllib.error.URLError as e:
            return {"error": f"URL Error: {e.reason}"}
        except Exception as e:
            return {"error": str(e)}

    def query(self, text, top_k=5):
        """
        知识索引查询接口。
        :param text: 查询文本
        :param top_k: 返回结果数量上限
        :return: 包含 results 键的字典，或错误信息字典
        """
        payload = {"query": text, "top_k": top_k}
        response = self._post("/query", payload)
        if "results" not in response:
            response["results"] = []
        return response

    def ingest(self, entry_id, title, content, tags, meta=None):
        """
        知识存储接口：新增知识条目。
        :param entry_id: 条目唯一标识
        :param title: 条目标题
        :param content: 条目内容
        :param tags: 条目标签列表
        :param meta: 附加元数据字典（如 source="flywheel"），会合并进 payload.meta，用于区分条目来源
        :return: 操作结果字典
        """
        payload = {
            "entry_id": entry_id,
            "title": title,
            "content": content,
            "meta": {"tags": tags}
        }
        # 合并额外 meta 字段（如 source="flywheel"），支撑「可区分」飞轮条目与种子条目
        if meta:
            payload["meta"].update(meta)
        return self._post("/ingest/knowledge", payload)

    def feedback(self, entry_id, action):
        """
        观测接口：提供对知识条目的反馈。
        :param entry_id: 条目唯一标识
        :param action: 反馈动作类型
        :return: 操作结果字典
        """
        payload = {"entry_id": entry_id, "action": action}
        return self._post("/feedback", payload)

    def harvest(self, session_id, transcript):
        """
        观测接口：采集会话内容。
        :param session_id: 会话 ID
        :param transcript: 会话转录文本（MolBase /harvest 要求 transcript 字段，非 content）
        :return: 操作结果字典
        """
        payload = {"session_id": session_id, "transcript": transcript}
        return self._post("/harvest", payload)

    def get(self, entry_id):
        """
        知识存储接口：获取指定条目。
        :param entry_id: 条目唯一标识
        :return: 条目数据字典，或错误信息字典
        """
        payload = {"entry_id": entry_id}
        return self._post("/get", payload)

    def update(self, entry_id, fields):
        """
        知识存储接口：更新指定条目的字段。
        :param entry_id: 条目唯一标识
        :param fields: 需要更新的字段字典
        :return: 操作结果字典
        """
        payload = {"entry_id": entry_id, "fields": fields}
        return self._post("/update", payload)

    def delete(self, entry_id):
        """
        知识存储接口：删除指定条目。
        :param entry_id: 条目唯一标识
        :return: 操作结果字典
        """
        payload = {"entry_id": entry_id}
        return self._post("/delete", payload)

    def memory_put(self, mem_type, session_id, content, meta=None):
        """
        记忆存储接口：写入记忆数据。
        :param mem_type: 记忆类型
        :param session_id: 会话 ID
        :param content: 记忆内容
        :param meta: 附加元数据，默认为空字典
        :return: 操作结果字典
        """
        payload = {
            "mem_type": mem_type,
            "session_id": session_id,
            "content": content,
            "meta": meta if meta is not None else {}
        }
        return self._post("/memory/put", payload)

    def memory_get(self, mem_id):
        """
        记忆存储接口：获取指定记忆数据。
        :param mem_id: 记忆 ID
        :return: 记忆数据字典，或错误信息字典
        """
        payload = {"mem_id": mem_id}
        return self._post("/memory/get", payload)

    def memory_search(self, query, mem_type=None, top_k=5):
        """
        记忆存储接口：搜索记忆数据。
        :param query: 搜索查询文本
        :param mem_type: 记忆类型过滤，可选
        :param top_k: 返回结果数量上限，默认 5
        :return: 搜索结果字典，或错误信息字典
        """
        payload = {
            "query": query,
            "mem_type": mem_type,
            "top_k": top_k
        }
        return self._post("/memory/search", payload)

    def graph_add_edge(self, from_id, to_id, relation="related", weight=1.0):
        """
        树网结构接口：添加图边。
        :param from_id: 源节点 ID
        :param to_id: 目标节点 ID
        :param relation: 关系类型，默认 "related"
        :param weight: 边权重，默认 1.0
        :return: 操作结果字典
        """
        payload = {
            "from_id": from_id,
            "to_id": to_id,
            "relation": relation,
            "weight": weight
        }
        return self._post("/graph/add_edge", payload)

    def graph_remove_edge(self, from_id, to_id):
        """
        树网结构接口：移除图边。
        :param from_id: 源节点 ID
        :param to_id: 目标节点 ID
        :return: 操作结果字典
        """
        payload = {
            "from_id": from_id,
            "to_id": to_id
        }
        return self._post("/graph/remove_edge", payload)

    def graph_neighbors(self, node_id, relation=None):
        """
        树网结构接口：获取节点邻居。
        :param node_id: 节点 ID
        :param relation: 关系类型过滤，可选
        :return: 邻居节点列表或字典，或错误信息字典
        """
        payload = {
            "node_id": node_id,
            "relation": relation
        }
        return self._post("/graph/neighbors", payload)

    def metrics(self):
        """
        观测接口：获取系统指标。
        :return: 指标数据字典，或错误信息字典
        """
        payload = {}
        return self._post("/metrics", payload)