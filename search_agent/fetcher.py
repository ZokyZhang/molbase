import urllib.request
import json
import ssl
import os
import ipaddress
import socket
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
from urllib.parse import urlparse

# 可信 CA 证书 bundle（Mozilla 维护，随项目作为数据文件分发，零第三方 Python 依赖）。
# 搜索代理是安全红线组件，必须校验 HTTPS 证书，禁用验证会引入中间人攻击面。
CA_BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cacert.pem")

# SSRF 防护：仅允许 http/https 协议，拒绝 file://、ftp://、gopher://、data: 等
ALLOWED_SCHEMES = ("http", "https")

# 明确禁止访问的本机/元数据主机名（小写）
_BLOCKED_HOSTNAMES = {"localhost", "127.0.0.1", "0.0.0.0", "169.254.169.254"}


def _ssl_context():
    """创建带可信 CA 的 SSL 上下文，用于 HTTPS 证书校验。"""
    if os.path.exists(CA_BUNDLE):
        return ssl.create_default_context(cafile=CA_BUNDLE)
    # 兜底：使用系统默认证书（若存在）
    return ssl.create_default_context()


def _is_blocked_host(hostname):
    """
    SSRF 防护：判断目标主机是否属于内网/回环/链路本地/保留网段。
    直接 IP 用 ipaddress 判断；域名则解析后逐 IP 判断（防 DNS 重绑定指向内网）。
    解析失败一律视为不安全并拒绝。
    """
    if not hostname:
        return True
    h = hostname.lower().rstrip(".")
    if h in _BLOCKED_HOSTNAMES:
        return True
    # 直接是 IP 字面量
    try:
        ip = ipaddress.ip_address(h)
        return (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified)
    except ValueError:
        pass
    # 域名：解析并逐 IP 判断
    try:
        infos = socket.getaddrinfo(h, None)
    except OSError:
        return True
    for info in infos:
        addr = info[4][0].split('%')[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return True
    return False


def fetch(url, timeout=15):
    """
    联网抓取函数。
    作为搜索代理的唯一出网点，必须严格控制超时并伪装浏览器。
    安全红线：仅允许 http/https 协议，且拒绝访问内网/回环/元数据地址（SSRF 防护）。
    返回格式：(status_code, body_text)
    异常情况下返回：(0, "")
    """
    try:
        # SSRF 防护第一步：协议白名单
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ALLOWED_SCHEMES:
            return (0, "")
        # SSRF 防护第二步：内网/回环/元数据网段黑名单
        if _is_blocked_host(parsed.hostname):
            return (0, "")

        # 构造请求头，伪装成通用浏览器 UA
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Connection': 'keep-alive'
        }

        req = Request(url, headers=headers)

        # 发起 GET 请求，设置超时控制，并强制 HTTPS 证书校验
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as response:
            status = response.getcode()
            # 读取响应体并解码为 UTF-8 文本
            body_bytes = response.read()
            body_text = body_bytes.decode('utf-8', errors='ignore')

            return (status, body_text)

    except (URLError, HTTPError, TimeoutError, OSError, ValueError, Exception) as e:
        # 捕获所有网络异常，返回安全默认值
        return (0, "")
