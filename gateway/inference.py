import urllib.request
import urllib.error
import json
import time
import sys

# 模型加载超时时间（秒）
MODEL_LOAD_TIMEOUT = 30

class Inference:
    """
    本地 Ollama 模型调用封装类。
    负责与 Ollama 服务通信，执行推理任务。
    """
    def __init__(self, ollama_url, model):
        """
        初始化 Inference 实例。
        :param ollama_url: Ollama 服务地址 (例如 http://localhost:11434)
        :param model: 要调用的模型名称
        """
        self.ollama_url = ollama_url.rstrip('/')
        self.model = model

    def _build_payload(self, system, user, num_predict):
        """构建符合 Ollama 规范的请求体。"""
        # 注意：think:false 必须，否则思考过程会消耗大量 token 且无法被简单截断
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "num_predict": num_predict
            }
        }
        return json.dumps(payload).encode('utf-8')

    def chat(self, system, user, num_predict=512):
        """
        执行对话推理。
        :param system: 系统提示词
        :param user: 用户输入
        :param num_predict: 预测最大 token 数
        :return: 模型回复的 content 字符串，若失败返回空字符串
        """
        url = f"{self.ollama_url}/api/chat"
        try:
            data = self._build_payload(system, user, num_predict)
            req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=600) as response:
                if response.status == 200:
                    result = json.loads(response.read().decode('utf-8'))
                    return result.get("message", {}).get("content", "")
                else:
                    print(f"[inference] 非200状态: {response.status}", file=sys.stderr)
                    return ""
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode('utf-8', 'replace')[:300]
            except Exception:
                pass
            print(f"[inference] HTTP {e.code}: {err_body}", file=sys.stderr)
            return ""
        except urllib.error.URLError as e:
            print(f"[inference] URLError: {e.reason}", file=sys.stderr)
            return ""
        except Exception as e:
            print(f"[inference] {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            return ""

    def load_model(self):
        """
        预热模型，发送空请求确认模型可加载。
        :return: True 表示加载成功或已存在，False 表示失败
        """
        # 发送一个空消息来触发模型加载
        try:
            data = self._build_payload("System: 测试", "User: 测试", 1)
            req = urllib.request.Request(f"{self.ollama_url}/api/chat", data=data, headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=MODEL_LOAD_TIMEOUT) as response:
                if response.status == 200:
                    return True
        except Exception:
            pass
        return False
