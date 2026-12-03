"""
知识网关硬编码配置模块。
用途：定义网关运行所需的固定参数，无需外部依赖。
约束：全部硬编码，不使用环境变量占位符。
"""

# OLLAMA_URL = "http://127.0.0.1:11434"  # 本地 Ollama 原生接口
OLLAMA_URL = "http://127.0.0.1:11434"

# MOLBASE_URL = "http://molbase.lan"  # MolBase 局域网中心库
MOLBASE_URL = "http://molbase.lan"

# EXEC_MODEL = "qwen3.5-9b"  # 执行模型（9B）
EXEC_MODEL = "qwen3.5-9b"

# REVIEW_MODEL = "qwen3.6-27b-q3"  # 复核模型（27B）
REVIEW_MODEL = "qwen3.6-27b-q3"

# EMBED_MODEL = "bge-m3"  # 向量模型
EMBED_MODEL = "bge-m3"

# CONFIDENCE_LOW = 0.6  # 低置信度阈值（低于此拦截并提示补充）
CONFIDENCE_LOW = 0.6

# CONFIDENCE_HIGH = 0.7  # 高置信度阈值
CONFIDENCE_HIGH = 0.7

# EXEC_CONTEXT_TOKENS = 8192  # 9B 执行模型 context 窗口（实测 qwen3.5-9b 为 8192，非 16K）
EXEC_CONTEXT_TOKENS = 8192

# TOKEN_BUDGET_INPUT = 4000  # 输入滑动窗口 token 数（约占 8192 一半，留出输出空间）
TOKEN_BUDGET_INPUT = 4000

# TOKEN_BUDGET_OUTPUT = 512  # 单次输出 token 预算
TOKEN_BUDGET_OUTPUT = 512

# MODEL_LOAD_TIMEOUT = 120  # 模型冷启动超时（秒）
MODEL_LOAD_TIMEOUT = 120

# IDLE_TIMEOUT = 300  # 会话 idle 超时兜底（秒）
IDLE_TIMEOUT = 300

# GATEWAY_PORT = 8081  # 网关 HTTP 端口
GATEWAY_PORT = 8081

# SEARCH_AGENT_URL = "http://127.0.0.1:8092"  # 搜索代理（唯一出网点）地址；8092 因 8082 被 node/nginx 占用
SEARCH_AGENT_URL = "http://127.0.0.1:8092"

# SEARCH_AGENT_PORT = 8092  # 搜索代理端口
SEARCH_AGENT_PORT = 8092
