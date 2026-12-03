import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from fetcher import fetch
from sanitizer import Sanitizer

class SearchHandler(BaseHTTPRequestHandler):
    """
    搜索代理 HTTP 处理器。
    独立进程隔离，只负责接收查询、调用抓取器、净化数据并回传纯文本。
    原始 HTML 不落盘、不落库。
    """
    
    # 实例化净化器
    sanitizer = Sanitizer()

    def _send_json(self, obj, code=200):
        """
        辅助方法：发送 JSON 响应。
        设置 Content-Type 为 application/json，编码 UTF-8。
        """
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', len(json.dumps(obj).encode('utf-8')))
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode('utf-8'))

    def do_GET(self):
        """
        处理 GET 请求。
        用于健康检查，返回存活状态。
        """
        self._send_json({"status": "alive"})

    def do_POST(self):
        """
        处理 POST 请求。
        1. 读取 JSON 体 {"query": "...", "urls": ["..."]}。
        2. 遍历 urls 列表，逐个调用 fetch 抓取。
        3. 对每个抓取结果调用 sanitizer.sanitize 净化。
        4. 拼接纯文本结果。
        5. 返回 {"status": "ok", "text": 纯文本结果}。
        """
        try:
            # 读取请求体
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length)
            
            # 解析 JSON
            data = json.loads(body.decode('utf-8'))
            query = data.get('query', '')
            urls = data.get('urls', [])
            
            if not urls:
                self._send_json({"status": "ok", "text": ""})
                return

            # 处理每个 URL
            results = []
            for url in urls:
                # 调用 fetch 抓取
                status, raw_html = fetch(url)
                # 调用 sanitizer 净化
                clean_text = self.sanitizer.sanitize(raw_html)
                results.append(clean_text)
            
            # 拼接纯文本结果
            final_text = "\n\n".join(results)
            
            # 返回结果
            self._send_json({"status": "ok", "text": final_text})
            
        except Exception as e:
            # 记录错误（不返回给客户端，避免信息泄露）
            self._send_json({"status": "error", "text": ""}, 500)

    def log_message(self, format, *args):
        """
        重写日志方法，减少不必要的日志输出，保持安静。
        """
        pass

def run(port=8092):
    """
    模块级启动函数。
    启动 HTTPServer 监听 127.0.0.1:8092。
    搜索代理端口 8092（8082 被本机 node/nginx 占用，故改用 8092），独立进程隔离运行。
    """
    server_address = ('127.0.0.1', port)
    httpd = HTTPServer(server_address, SearchHandler)
    print(f"Search Agent listening on {server_address[0]}:{server_address[1]}")
    httpd.serve_forever()

if __name__ == '__main__':
    run()
