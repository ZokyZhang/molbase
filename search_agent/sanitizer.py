import re
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

class Sanitizer:
    """
    纯文本净化器。
    安全红线：只保留纯文本，去除所有脚本、标签、注入风险及多余空白。
    """
    # 定义危险模式列表，用于正则匹配和过滤
    # 包含脚本标签、事件注入、命令执行、动态导入等高风险特征
    DANGEROUS_PATTERNS = [
        r"<script",      # 去除脚本块起始
        r"</script>",    # 去除脚本块结束
        r"javascript:",  # 去除 JS 协议
        r"onerror\s*=",  # 去除错误事件注入
        r"onload\s*=",   # 去除加载事件注入
        r"document\.",   # 去除 DOM 操作
        r"eval\s*\(",    # 去除 eval 执行
        r"exec\s*\(",    # 去除 exec 执行
        r"system\s*\(",  # 去除系统命令执行
        r"os\.system",   # 去除 os.system 调用
        r"subprocess",   # 去除 subprocess 模块
        r"__import__",   # 去除动态导入
        r"base64,",      # 去除 base64 编码数据
        r"data:text/html" # 去除数据 URI 注入
    ]

    def sanitize(self, html_text):
        """
        将 HTML 文本转换为纯文本。
        步骤：
        1. 移除 <script>...</script> 整块内容。
        2. 移除所有 HTML 标签。
        3. 移除 DANGEROUS_PATTERNS 中匹配的危险片段。
        4. 压缩连续空白字符为单个空格。
        5. 去除多余换行。
        返回清洗后的纯文本字符串。
        """
        if not html_text:
            return ""

        text = html_text

        # 1. 移除 script 块
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
        # 1.1 移除 style 块（CSS 属无关内容，清洗时一并去除）
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.IGNORECASE | re.DOTALL)
        # 2. 移除所有 HTML 标签
        text = re.sub(r'<[^>]+>', '', text)
        # 3. 移除危险模式片段
        for pattern in self.DANGEROUS_PATTERNS:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        # 4. 压缩空白：将任意空白字符序列替换为单个空格
        text = re.sub(r'\s+', ' ', text)
        # 5. 去除首尾空白
        text = text.strip()

        return text
