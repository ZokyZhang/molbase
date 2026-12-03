# MolBase 底座补丁部署说明（P3 + 断点 A）

本目录包含两个补丁，均部署到虚拟机 `molbase.lan` 的 MolBase 权威代码目录 `/home/zoky/molbase/`：

| 补丁文件 | 作用 | 对应工作 |
|---|---|---|
| `session_end_trigger.py` | 会话结束触发器（断点 A，对治 harvest=0） | 已交付，见下文第 1 节 |
| `contract_endpoints.py` | 契约端点参考实现（补齐 10 个缺失接口） | 本次新增，见下文第 2 节 |

---

## 1. session_end_trigger.py（断点 A 触发器）

### 部署位置
```
/home/zoky/molbase/session_end_trigger.py
```

### 触发方式（两种）
1. **显式结束触发**：网关检测到会话结束时调用 MolBase `/harvest`，载荷为 `{"session_id": ..., "transcript": ...}`（注意：字段是 `transcript`，不是 `content`，本次已统一契约）。
2. **Idle 超时兜底**：`run_forever` 每 30 秒扫描内存会话列表，超过 `idle_timeout`（默认 300 秒）自动萃取。

### 回滚
独立脚本，无侵入。停止进程即回滚：`pkill -f session_end_trigger.py`。

---

## 2. contract_endpoints.py（P3 底座补 10 端点）

### 背景
协议契约定义了 14 接口，MolBase 底座当前只实现 5 个（`/query /ingest/knowledge /feedback /harvest /tooltrace`），另 10 个 404：
`/get /update /delete /memory/put /memory/get /memory/search /graph/add_edge /graph/remove_edge /graph/neighbors /metrics`。

本补丁补齐这 10 个，零依赖（仅 Python 标准库 sqlite3/json/http.server）。

### 部署方式 A：独立 sidecar（快速验证，SSH 未通时本地可测）
```bash
# 在虚拟机（或本地）直接运行，监听 8083
python contract_endpoints.py
# 建表会写到同目录 molbase_contract.db
```

### 部署方式 B：合并进 MolBase（最终方案，推荐）
把 `ContractEndpoints` 类与 10 个路由挂到 MolBase 现有 server 的路由表里，使 MolBase 一个服务提供完整 14 端点。合并要点：
1. 把 `contract_endpoints.py` 放到 `/home/zoky/molbase/` 下；
2. 在 MolBase 的 HTTP 路由处 `from contract_endpoints import ContractEndpoints`；
3. 把 `MolBaseHandler.do_POST` 里的 10 个 `if/elif` 路由（`/get` `/update` `/delete` `/memory/*` `/graph/*` `/metrics`）合并进现有 server 的 `do_POST`，复用统一信封 `{code, data, error}`；
4. `init_db()` 建三张表：`entries` / `memories` / `graph_edges`（SQLite）。

> 注意：`entries` 表是本补丁自带的独立表。若要与 MolBase 现有知识存储（query/ingest 写入的数据）打通，需把 MolBase 的 ingest 也指向这张 `entries` 表（或把两张表合一）。SSH 打通后按 MolBase 实际表结构对齐即可。

### gateway 对接
- gateway 的 `molbase_client.py` 已含 14 个方法，其中 10 个新方法调 `MOLBASE_URL + path`。
- **方案 B 合并后**：gateway 的 `MOLBASE_URL = "http://molbase.lan"` 不用改，直接调这 10 端点。
- **方案 A sidecar**：gateway 需临时把 10 个新方法指向 8083（或单独 curl 测 8083 服务，见测试指南）。

### 回滚
独立补丁，删文件 + 停进程即回滚；不影响 MolBase 现有 query/ingest/feedback/harvest/tooltrace。

---

## 3. 本次同步修复的契约对齐（gateway 侧）
- `gateway/molbase_client.py` 的 `harvest()` 载荷字段已从 `content` 改为 `transcript`，与 MolBase `/harvest` 对齐。
- `gateway/config.py` 新增 `EXEC_CONTEXT_TOKENS = 8192`（实测 qwen3.5-9b 上下文窗口）。
- `gateway/orchestrator.py` 已集成 `BudgetGate.trim()` 做 token 级最终兜底，`server.py` 已注入 budget。
