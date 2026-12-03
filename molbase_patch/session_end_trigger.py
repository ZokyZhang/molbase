"""
MolBase 会话结束触发器补丁
解决飞轮断点 A：harvest=0 责任真空问题。
提供显式结束和 idle 超时兜底机制，确保会话数据被萃取。
技术栈：Python 3.13 标准库，零依赖。
"""

import time
import json
import urllib.request
import urllib.error

class SessionEndTrigger:
    def __init__(self, molbase_url="http://molbase.lan", idle_timeout=300):
        """
        初始化触发器。
        :param molbase_url: MolBase 服务地址。默认本地兜底 8787，生产环境请改为 molbase.lan。
        :param idle_timeout: 空闲超时时间（秒），超过此时间未活动的会话将自动触发萃取。
        """
        self.molbase_url = molbase_url
        self.idle_timeout = idle_timeout
        # 维护会话状态字典：session_id -> {"last_active": 时间戳，"transcript": 会话文本}
        self.sessions = {}

    def _now(self):
        """返回当前时间戳"""
        return time.time()

    def _post(self, path, payload):
        """
        向 MolBase 服务发送 POST 请求。
        :param path: 请求路径，例如 "/harvest"。
        :param payload: 请求体字典。
        :return: 返回的 JSON 字典结果。
        """
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            f"{self.molbase_url}{path}",
            data=data,
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.URLError as e:
            # 记录错误日志（实际部署中应接入 logging 模块）
            print(f"[SessionEndTrigger] POST request failed: {e}")
            return {"status": "error", "message": str(e)}

    def on_activity(self, session_id, text):
        """
        记录用户活动。
        更新会话文本并刷新最后活动时间戳。
        :param session_id: 会话 ID。
        :param text: 用户输入或系统生成的文本。
        """
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "last_active": self._now(),
                "transcript": ""
            }
        
        # 追加文本到 transcript
        self.sessions[session_id]["transcript"] += text + "\n"
        # 更新活跃时间
        self.sessions[session_id]["last_active"] = self._now()

    def on_explicit_end(self, session_id):
        """
        显式结束会话（断点 A 的显式 end）。
        获取会话 transcript 并调用 /harvest 接口触发回写。
        :param session_id: 会话 ID。
        :return: 接口返回结果字典。
        """
        if session_id not in self.sessions:
            return {"status": "error", "message": "Session not found"}
        
        transcript = self.sessions[session_id]["transcript"]
        
        # 触发 harvest
        payload = {
            "session_id": session_id,
            "transcript": transcript
        }
        result = self._post("/harvest", payload)
        
        # 成功后从内存中删除该会话
        if result.get("status") == "success":
            del self.sessions[session_id]
        
        return result

    def check_idle(self):
        """
        idle 超时兜底（断点 A 的 idle 兜底）。
        遍历所有会话，对 last_active 超过 idle_timeout 的会话自动调用 on_explicit_end。
        :return: 本次兜底触发的会话数量。
        """
        count = 0
        current_time = self._now()
        expired_sessions = []
        
        for sid, data in self.sessions.items():
            if current_time - data["last_active"] > self.idle_timeout:
                expired_sessions.append(sid)
        
        for sid in expired_sessions:
            print(f"[SessionEndTrigger] Idle timeout detected for session: {sid}")
            result = self.on_explicit_end(sid)
            if result.get("status") == "success":
                count += 1
        
        return count

    def run_forever(self):
        """
        主循环。
        每 30 秒执行一次 idle 检查。
        可被 cron 或 systemd 定时调用替代，也可独立运行。
        """
        print("[SessionEndTrigger] Starting run_forever loop...")
        while True:
            self.check_idle()
            time.sleep(30)
