import json
import time
import http.server
import socketserver
from config import GATEWAY_PORT, MOLBASE_URL, OLLAMA_URL, EXEC_MODEL, REVIEW_MODEL, TOKEN_BUDGET_INPUT, TOKEN_BUDGET_OUTPUT, CONFIDENCE_LOW, CONFIDENCE_HIGH, IDLE_TIMEOUT
from molbase_client import MolBaseClient
from router import Router
from orchestrator import Orchestrator
from inference import Inference
from budget import BudgetGate
from confidence import ConfidenceGate
from flywheel import Flywheel
from search_agent_client import SearchAgentClient
from telemetry import Telemetry

G = {}

class GatewayHandler(http.server.BaseHTTPRequestHandler):
    """网关请求处理器，处理健康检查、查询、技能调用及代码生成请求。"""

    def _send_json(self, obj, code=200):
        """发送 JSON 响应。"""
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        """处理 GET 请求，目前仅支持健康检查。"""
        if self.path == "/health":
            self._send_json({"status": "alive"})
        else:
            self._send_json({"error": "Not Found"}, 404)

    def do_POST(self):
        """处理 POST 请求，路由至 /query, /skill, /code, /session/end。"""
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, 400)
            return

        if self.path == "/query":
            query = data.get("query", "")
            if not isinstance(query, str) or not query.strip():
                self._send_json({"error": "Query must be a non-empty string"}, 400)
                return
            if not G["budget"].check(query):
                self._send_json({"error": "超预算"}, 402)
                return
            t0 = time.time()
            try:
                content, pipeline = G["orchestrator"].run(query)
            except Exception as e:
                # 编排异常降级为 500，避免裸 500 与连接悬挂
                self._send_json({"error": f"Internal error: {type(e).__name__}"}, 500)
                return
            score = G["confidence"].assess(content)
            blocked = G["confidence"].should_block(score)
            # 埋点补记置信度/拦截状态/耗时
            tele = G.get("telemetry")
            if tele is not None and G["orchestrator"].last_query_rowid is not None:
                tele.finalize_query(G["orchestrator"].last_query_rowid, score, blocked, (time.time() - t0) * 1000)
            if blocked:
                self._send_json({"blocked": True, "hint": "请补充信息", "content": content})
            else:
                self._send_json({"content": content, "pipeline": pipeline, "confidence": score})

        elif self.path == "/skill":
            skill = data.get("skill", "")
            skill_input = data.get("input", "")
            if not skill:
                self._send_json({"error": "skill is empty"}, 400)
                return
            query = f"技能调用：{skill}\n输入：{skill_input}"
            content = G["orchestrator"].execute("skill", query, [])
            reviewed = G["orchestrator"].review(content, query)
            self._send_json({"type": "skill", "content": reviewed})

        elif self.path == "/code":
            task = data.get("task", "")
            if not task:
                self._send_json({"error": "task is empty"}, 400)
                return
            query = f"代码实现：{task}"
            content = G["orchestrator"].execute("code", query, [])
            reviewed = G["orchestrator"].review(content, query)
            self._send_json({"type": "code", "content": reviewed})

        elif self.path == "/session/end":
            session_id = data.get("session_id", "default")
            transcript = data.get("transcript", "")
            if not isinstance(session_id, str) or not session_id:
                session_id = "default"
            if not isinstance(transcript, str):
                transcript = ""
            result = G["flywheel"].on_session_end(session_id, transcript)
            self._send_json(result)

        else:
            self._send_json({"error": "Not Found"}, 404)

    def log_message(self, *args):
        """禁用默认日志输出。"""
        pass

def run():
    """初始化全局组件并启动 HTTP 服务器。"""
    molbase_client = MolBaseClient(MOLBASE_URL)
    exec_inf = Inference(OLLAMA_URL, EXEC_MODEL)
    review_inf = Inference(OLLAMA_URL, REVIEW_MODEL)
    search_agent = SearchAgentClient()
    router = Router(molbase_client, search_agent)
    budget_gate = BudgetGate(TOKEN_BUDGET_INPUT, TOKEN_BUDGET_OUTPUT)
    telemetry = Telemetry()  # 飞轮监测埋点库（零依赖 SQLite）
    orchestrator = Orchestrator(exec_inf, review_inf, molbase_client, router, budget_gate, telemetry)
    confidence_gate = ConfidenceGate(CONFIDENCE_LOW, CONFIDENCE_HIGH, review_inf)
    flywheel = Flywheel(exec_inf, review_inf, molbase_client, IDLE_TIMEOUT, telemetry)
    G["molbase"] = molbase_client
    G["exec_inf"] = exec_inf
    G["review_inf"] = review_inf
    G["search_agent"] = search_agent
    G["router"] = router
    G["orchestrator"] = orchestrator
    G["budget"] = budget_gate
    G["confidence"] = confidence_gate
    G["flywheel"] = flywheel
    G["telemetry"] = telemetry
    server = socketserver.TCPServer(("127.0.0.1", GATEWAY_PORT), GatewayHandler)
    print(f"Gateway started on 127.0.0.1:{GATEWAY_PORT}")
    server.serve_forever()

if __name__ == "__main__":
    run()