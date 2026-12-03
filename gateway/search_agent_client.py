import json
import urllib.request
import urllib.error
import urllib.parse

# 搜索代理端口 8092（8082 被本机 node/nginx 占用，故改用 8092）
SEARCH_AGENT_URL = "http://127.0.0.1:8092"
# 默认搜索源模板（百度占位，正式需替换为 Bing/SerpAPI 等可编程搜索源）
SEARCH_SOURCE = "https://www.baidu.com/s?wd={query}"


class SearchAgentClient:
    """
    中间层调用搜索代理（唯一出网点）的标准化客户端。
    负责将查询请求转发至独立进程 search_agent，获取纯文本结果。
    """

    def __init__(self, base_url=SEARCH_AGENT_URL, search_source=SEARCH_SOURCE):
        """
        初始化搜索代理客户端。
        :param base_url: 搜索代理服务的 HTTP 地址，默认为 http://127.0.0.1:8092
        :param search_source: 默认搜索源 URL 模板，占位符 {query} 将被替换
        """
        self.base_url = base_url
        self.search_source = search_source

    def search(self, query, urls=None):
        """
        执行搜索请求并返回纯文本结果。
        若 urls 为 None，则使用默认搜索源模板生成目标 URL。
        发起 POST 请求至代理，解析返回 JSON 中的 text 字段。
        发生任何异常时返回空字符串。
        :param query: 搜索关键词
        :param urls: 可选的自定义 URL 列表，若为 None 则使用默认模板
        :return: 纯文本字符串，失败时返回空字符串
        """
        try:
            if urls is None:
                target = self.search_source.replace("{query}", urllib.parse.quote(query))
                urls = [target]

            payload = {"query": query, "urls": urls}
            data = json.dumps(payload).encode('utf-8')

            req = urllib.request.Request(
                self.base_url,
                data=data,
                headers={'Content-Type': 'application/json'},
                method='POST'
            )

            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result.get("text", "")
        except Exception:
            return ""