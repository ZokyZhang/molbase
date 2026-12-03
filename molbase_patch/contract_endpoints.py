
import sqlite3
import json
import http.server
import threading
import time
import urllib.parse
import os
from typing import Any, Dict, List, Optional

DB_PATH = "molbase_contract.db"
PORT = 8083
START_TIME = time.time()
QUERY_COUNT = 0
QUERY_LOCK = threading.Lock()
_MEM_SEQ = 0
_MEM_LOCK = threading.Lock()

def _next_mem_id():
    """生成稳定唯一的记忆 ID（时间戳 + 进程内自增，避免 hash() 跨进程不稳定）。"""
    global _MEM_SEQ
    with _MEM_LOCK:
        _MEM_SEQ += 1
        return f"mem_{int(time.time() * 1000)}_{_MEM_SEQ}"

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS entries (
            entry_id TEXT PRIMARY KEY,
            title TEXT,
            content TEXT,
            tags TEXT,
            created_at REAL,
            updated_at REAL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS memories (
            mem_id TEXT PRIMARY KEY,
            mem_type TEXT,
            session_id TEXT,
            content TEXT,
            meta TEXT,
            created_at REAL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS graph_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            from_id TEXT,
            to_id TEXT,
            relation TEXT,
            weight REAL,
            UNIQUE(from_id, to_id, relation)
        )
    ''')
    conn.commit()
    conn.close()

class ContractEndpoints:
    def __init__(self):
        init_db()

    def _envelope_success(self, data: Any) -> Dict:
        return {"code": 0, "data": data, "error": None}

    def _envelope_error(self, code: int, msg: str) -> Dict:
        return {"code": code, "data": None, "error": msg}

    def get(self, entry_id: str) -> Dict:
        global QUERY_COUNT
        with QUERY_LOCK:
            QUERY_COUNT += 1
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM entries WHERE entry_id = ?", (entry_id,))
        row = c.fetchone()
        conn.close()
        if not row:
            return self._envelope_error(404, "Entry not found")
        data = dict(row)
        data["tags"] = data["tags"].split(",") if data["tags"] else []
        return self._envelope_success(data)

    def update(self, entry_id: str, fields: Dict) -> Dict:
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM entries WHERE entry_id = ?", (entry_id,))
        if not c.fetchone():
            conn.close()
            return self._envelope_error(404, "Entry not found")
        now = time.time()
        updates = []
        vals = []
        if "title" in fields:
            updates.append("title = ?")
            vals.append(fields["title"])
        if "content" in fields:
            updates.append("content = ?")
            vals.append(fields["content"])
        if "tags" in fields:
            updates.append("tags = ?")
            tag_val = fields["tags"]
            if isinstance(tag_val, list):
                tag_val = ",".join(str(t) for t in tag_val)
            vals.append(tag_val)
        if updates:
            vals.append(entry_id)
            vals.append(now)
            updates.append("updated_at = ?")
            c.execute(f"UPDATE entries SET {', '.join(updates)} WHERE entry_id = ?", vals)
            conn.commit()
        else:
            c.execute("UPDATE entries SET updated_at = ? WHERE entry_id = ?", (now, entry_id))
            conn.commit()
        conn.close()
        return self._envelope_success({"updated": entry_id})

    def delete(self, entry_id: str) -> Dict:
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM entries WHERE entry_id = ?", (entry_id,))
        if not c.fetchone():
            conn.close()
            return self._envelope_error(404, "Entry not found")
        c.execute("DELETE FROM entries WHERE entry_id = ?", (entry_id,))
        conn.commit()
        conn.close()
        return self._envelope_success({"deleted": entry_id})

    def memory_put(self, mem_type: str, session_id: str, content: str, meta: Optional[Dict] = None) -> Dict:
        now = time.time()
        mem_id = _next_mem_id()
        meta_str = json.dumps(meta) if meta else None
        conn = get_db()
        c = conn.cursor()
        c.execute("INSERT INTO memories (mem_id, mem_type, session_id, content, meta, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                  (mem_id, mem_type, session_id, content, meta_str, now))
        conn.commit()
        conn.close()
        return self._envelope_success({"mem_id": mem_id, "mem_type": mem_type, "session_id": session_id, "created_at": now})

    def memory_get(self, mem_id: str) -> Dict:
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM memories WHERE mem_id = ?", (mem_id,))
        row = c.fetchone()
        conn.close()
        if not row:
            return self._envelope_error(404, "Memory not found")
        data = dict(row)
        data["meta"] = json.loads(data["meta"]) if data["meta"] else None
        return self._envelope_success(data)

    def memory_search(self, query: str, mem_type: Optional[str] = None, top_k: int = 5) -> Dict:
        global QUERY_COUNT
        with QUERY_LOCK:
            QUERY_COUNT += 1
        words = [w for w in query.split() if w]
        if not words:
            return self._envelope_error(400, "Empty query")
        conn = get_db()
        try:
            c = conn.cursor()
            # 每个词一个 LIKE 占位符（AND 连接），修复多词查询绑定参数数量不匹配的 Bug
            conditions = ["content LIKE ?" for _ in words]
            params = [f"%{word}%" for word in words]
            if mem_type:
                conditions.append("mem_type = ?")
                params.append(mem_type)
            sql = f"SELECT * FROM memories WHERE {' AND '.join(conditions)}"
            c.execute(sql, params)
            rows = c.fetchall()
            results = []
            for row in rows:
                data = dict(row)
                score = len(words)
                results.append({
                    "mem_id": data["mem_id"],
                    "mem_type": data["mem_type"],
                    "session_id": data["session_id"],
                    "content": data["content"],
                    "created_at": data["created_at"],
                    "score": score
                })
            # 分数降序；同分按 created_at 降序（新记忆优先），
            # 避免单词语法下所有命中同分、FIFO 排序导致新写入条目被 top_k 截断在阈值外
            results.sort(key=lambda x: (x["score"], x["created_at"]), reverse=True)
            results = results[:top_k]
            return self._envelope_success({"results": results})
        finally:
            conn.close()

    def graph_add_edge(self, from_id: str, to_id: str, relation: str = "related", weight: float = 1.0) -> Dict:
        conn = get_db()
        c = conn.cursor()
        try:
            c.execute("INSERT INTO graph_edges (from_id, to_id, relation, weight) VALUES (?, ?, ?, ?)",
                      (from_id, to_id, relation, weight))
            conn.commit()
            conn.close()
            return self._envelope_success({"from_id": from_id, "to_id": to_id, "relation": relation, "weight": weight})
        except sqlite3.IntegrityError:
            conn.close()
            return self._envelope_error(409, "Edge already exists")

    def graph_remove_edge(self, from_id: str, to_id: str, relation: Optional[str] = None) -> Dict:
        conn = get_db()
        c = conn.cursor()
        if relation is None:
            c.execute("DELETE FROM graph_edges WHERE from_id = ? AND to_id = ?", (from_id, to_id))
        else:
            c.execute("DELETE FROM graph_edges WHERE from_id = ? AND to_id = ? AND relation = ?",
                      (from_id, to_id, relation))
        count = c.rowcount
        conn.commit()
        conn.close()
        return self._envelope_success({"removed": count})

    def graph_neighbors(self, node_id: str, relation: Optional[str] = None) -> Dict:
        conn = get_db()
        c = conn.cursor()
        if relation is None:
            c.execute("SELECT to_id, relation, weight FROM graph_edges WHERE from_id = ?", (node_id,))
        else:
            c.execute("SELECT to_id, relation, weight FROM graph_edges WHERE from_id = ? AND relation = ?",
                      (node_id, relation))
        rows = c.fetchall()
        neighbors = [{"node_id": r["to_id"], "relation": r["relation"], "weight": r["weight"]} for r in rows]
        conn.close()
        return self._envelope_success({"neighbors": neighbors})

    def metrics(self) -> Dict:
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM entries")
        entries = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM memories")
        memories = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM graph_edges")
        edges = c.fetchone()[0]
        uptime = time.time() - START_TIME
        conn.close()
        return self._envelope_success({
            "entries": entries,
            "memories": memories,
            "graph_edges": edges,
            "query_count": QUERY_COUNT,
            "uptime_seconds": uptime
        })

class MolBaseHandler(http.server.BaseHTTPRequestHandler):
    endpoints = ContractEndpoints()

    def log_message(self, format, *args):
        pass

    def send_json(self, data: Dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "alive"})
        elif self.path == "/metrics":
            self.send_json(self.endpoints.metrics())
        else:
            self.send_json({"code": 404, "data": None, "error": "Not found"}, 404)

    def do_POST(self):
        path = self.path
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self.send_json({"code": 400, "data": None, "error": "Invalid JSON"}, 400)
            return

        if path == "/get":
            entry_id = data.get("entry_id")
            if not entry_id:
                self.send_json({"code": 400, "data": None, "error": "Missing entry_id"}, 400)
                return
            self.send_json(self.endpoints.get(entry_id))

        elif path == "/update":
            entry_id = data.get("entry_id")
            fields = data.get("fields", {})
            if not entry_id:
                self.send_json({"code": 400, "data": None, "error": "Missing entry_id"}, 400)
                return
            self.send_json(self.endpoints.update(entry_id, fields))

        elif path == "/delete":
            entry_id = data.get("entry_id")
            if not entry_id:
                self.send_json({"code": 400, "data": None, "error": "Missing entry_id"}, 400)
                return
            self.send_json(self.endpoints.delete(entry_id))

        elif path == "/memory/put":
            mem_type = data.get("mem_type")
            session_id = data.get("session_id")
            content = data.get("content")
            meta = data.get("meta")
            if not all([mem_type, session_id, content]):
                self.send_json({"code": 400, "data": None, "error": "Missing required fields"}, 400)
                return
            self.send_json(self.endpoints.memory_put(mem_type, session_id, content, meta))

        elif path == "/memory/get":
            mem_id = data.get("mem_id")
            if not mem_id:
                self.send_json({"code": 400, "data": None, "error": "Missing mem_id"}, 400)
                return
            self.send_json(self.endpoints.memory_get(mem_id))

        elif path == "/memory/search":
            query = data.get("query")
            mem_type = data.get("mem_type")
            top_k = data.get("top_k", 5)
            if not query:
                self.send_json({"code": 400, "data": None, "error": "Missing query"}, 400)
                return
            self.send_json(self.endpoints.memory_search(query, mem_type, top_k))

        elif path == "/graph/add_edge":
            from_id = data.get("from_id")
            to_id = data.get("to_id")
            relation = data.get("relation", "related")
            weight = data.get("weight", 1.0)
            if not all([from_id, to_id]):
                self.send_json({"code": 400, "data": None, "error": "Missing from_id or to_id"}, 400)
                return
            self.send_json(self.endpoints.graph_add_edge(from_id, to_id, relation, weight))

        elif path == "/graph/remove_edge":
            from_id = data.get("from_id")
            to_id = data.get("to_id")
            relation = data.get("relation")
            if not all([from_id, to_id]):
                self.send_json({"code": 400, "data": None, "error": "Missing from_id or to_id"}, 400)
                return
            self.send_json(self.endpoints.graph_remove_edge(from_id, to_id, relation))

        elif path == "/graph/neighbors":
            node_id = data.get("node_id")
            relation = data.get("relation")
            if not node_id:
                self.send_json({"code": 400, "data": None, "error": "Missing node_id"}, 400)
                return
            self.send_json(self.endpoints.graph_neighbors(node_id, relation))

        elif path == "/metrics":
            self.send_json(self.endpoints.metrics())

        else:
            self.send_json({"code": 404, "data": None, "error": "Not found"}, 404)

if __name__ == "__main__":
    # 绑定 127.0.0.1（回环）而非 0.0.0.0，避免无认证端点暴露到全网卡
    server = http.server.HTTPServer(("127.0.0.1", PORT), MolBaseHandler)
    print(f"MolBase Contract Endpoints running on 127.0.0.1:{PORT}")
    server.serve_forever()
