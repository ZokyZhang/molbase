# 猫贝（MolBase）迭代版本说明

> 项目定位：一个能「聪明、省心、还能省钱」的贴心 AI 助手 —— 本地 AI 知识网关中间件，统一承接「知识获取 / 技能调用 / 代码实现」三类产出，通过「执行 9B → 复核 27B → 审批 外部模型」的统一三层结构，实现精准、省 token、安全隔离、自进化飞轮。

---

## 版本语义

- **大版本（X.0.0）**：架构级调整（1 代 → 2 代 → 3 代）。例如：三层架构重构。
- **小版本（X.Y.Z）**：修复漏洞 / bug、安全加固、性能优化等**非架构级**改动。

> 规则：修 bug / 漏洞一律走小版本，不得升大版本；只有架构级调整才升大版本。

---

## v2.0.0（2026-12-04）—— 三层架构重构 + 飞轮监测 + 全量测试 + 缺陷修复 + 安全加固

### 一、本次迭代主体内容

1. **建立全量测试体系（9 个套件，147 项断言）**
   - 白盒（单元/mock）47 项：Router / Orchestrator / Flywheel / Budget / Confidence / MolBaseClient / Sanitizer 全覆盖
   - 边界 15 项：预算精确边界、上下文裁剪、超长转录、top_k、类型边界
   - 反向（负向）20 项：空输入、非法 JSON、404/409、模型垃圾返回、MolBase 不可达、误判、记忆检索同分排序
   - 安全 15 项：SSRF、SQL 注入、XSS 净化、绑定范围、类型混淆
   - 飞轮单元 11 项：三层链路、闭环模拟、entry_id、idle、转录裁剪、ingest 失败
   - 飞轮监测埋点 7 项：埋点记录、可区分（飞轮 vs 种子）、复用率、趋势序列、跨进程恢复
   - 黑盒 HTTP 15 项：网关 / 搜索代理 / 契约端点端到端
   - 飞轮真实联调 1 项：真实 Ollama + MolBase 闭环
   - 全量指南验收 16 项：对应 `docs/03-全量测试指南.md` 第 5 节 7 项标准

2. **验证飞轮闭环成立（重点场景）**
   - 断点 A（会话结束触发）→ B（27B 评价 → ingest 回写）→ C（/query 检索命中）真实联调全链路贯通
   - 确认 MolBase `ingest` 后**立即可检索**（无索引延迟）；宽泛词召回受相关性阈值限制属召回特性，非闭环断裂

3. **修复 11 个缺陷（含 1 个高危安全漏洞）** —— 详见第三节

4. **建立飞轮监测体系（埋点 + 复用率，验证 smart 而非代工）**
   - 新增 `gateway/telemetry.py`：SQLite 埋点（query_events + flywheel_events 两表，零依赖）
   - 新增 `gateway/monitor_report.py`：飞轮健康度分析（复用率 / 时间趋势 / 判定结论）
   - 核心指标「飞轮复用率」= 被后续查询命中的飞轮条目数 / 飞轮沉淀条目数，区分「smart（真实沉淀）」与「代工（回写即弃）」

### 二、架构调整

| 调整项 | 说明 |
|---|---|
| **三层结构收敛** | 明确「中间层（判断/生成/编排）+ 协议层（接口契约）+ 知识底座（索引/记忆/存储）」三层解耦；MolBase 职责收敛为三件事——知识索引、记忆存储、知识存储，零判断 |
| **P3 契约端点 sidecar** | 新增 `molbase_patch/contract_endpoints.py`（10 端点，端口 8083），零依赖 SQLite 独立验证协议契约；待 SSH 打通后合并进 molbase.lan 权威代码 |
| **端口调整** | 搜索代理端口 8082 → **8092**（8082 被本机 node/nginx 占用），`gateway/config.py` 集中 `SEARCH_AGENT_URL` / `SEARCH_AGENT_PORT` 常量 |
| **安全边界强化** | 搜索代理（唯一出网点）新增 SSRF 防护（协议白名单 http/https + 内网网段黑名单）；契约端点改绑 `127.0.0.1`（原 0.0.0.0 全网卡暴露） |
| **配置集中化** | `gateway/config.py` 硬编码配置扩展至 14 常量（新增搜索代理地址/端口），不引入环境变量占位符 |

### 三、缺陷修复清单（11 项）

| # | 缺陷 | 级别 | 位置 | 修复 |
|---|---|---|---|---|
| 1 | SSRF：`file:///` 可读本机任意文件、内网/云元数据可探测 | 🔴 高危 | search_agent/fetcher.py | 协议白名单（仅 http/https）+ ipaddress/socket 内网网段黑名单（防 DNS 重绑定） |
| 2 | `memory_search` 多词查询绑定参数数量不匹配 + 异常连接泄漏 | 🟠 高 | molbase_patch/contract_endpoints.py | 每词一 LIKE 占位符 + try/finally 关连接 |
| 3 | 契约端点绑定 `0.0.0.0` 无认证暴露 | 🟠 高 | contract_endpoints.py | 改绑 `127.0.0.1` |
| 4 | 网关 `/query` 非字符串输入触发 500 | 🟡 中 | gateway/server.py | 类型校验 + 编排 try/except 降级 |
| 5 | 飞轮超长 transcript 未裁剪，超 9B context(8192) 静默丢弃 | 🟡 中 | gateway/flywheel.py | 裁剪保留尾部 6000 字符 |
| 6 | 飞轮 ingest 结果未校验，回写失败仍谎报 harvested（假闭环） | 🟡 中 | gateway/flywheel.py | 校验 result.error，失败上报 `ingest_failed` |
| 7 | 复核层输出「复核报告」元评论致置信度误拦截 | 🟡 中 | gateway/orchestrator.py | 提示词强制输出干净正文 |
| 8 | `Router.is_finance` 大写关键词（"ROE"）永远匹配不到 | 🟢 低 | gateway/router.py | 关键词同样 `.lower()` |
| 9 | 飞轮 `"有价值" in verdict` 子串误判 | 🟢 低 | gateway/flywheel.py | 首行精确判定 `startswith("有价值")` |
| 10 | 飞轮 entry_id 同毫秒碰撞 | 🟢 低 | gateway/flywheel.py | 毫秒时间戳 + 进程内自增序号 |
| 11 | `memory_search` 单词查询下所有命中同分、FIFO 排序，新写入条目被 top_k 截断在阈值外（重测发现） | 🟡 中 | molbase_patch/contract_endpoints.py | 同分按 created_at 降序（新记忆优先），并补 recency 单元测试 |

### 四、测试结果（全绿）

| 套件 | 结果 |
|---|---|
| 单元（白盒/边界/反向/安全/飞轮/监测） | ✅ 115/115 |
| 黑盒 HTTP 联调 | ✅ 15/15 |
| 全量测试指南 7 项验收 | ✅ 16/16 |

### 五、遗留事项

1. **P3 契约端点合并**：10 端点当前 sidecar(8083) 独立验证，待 SSH 打通合并进 molbase.lan 权威代码。
2. **搜索源占位**：默认百度模板，正式需换 Bing/SerpAPI 等可编程搜索源。
3. **检索召回密度**：库中相似知识成簇时新条目宽泛查询召回率下降，建议后续评估「去重合并」或「弱匹配兜底」。
4. **测试条目清理**：MolBase 主库暂无 /delete，测试回写条目待 P3 /delete 合并后清理。

---

## v1.0.0（2026-12-02）—— 初版交付

- 确立「中间层 + 协议 + 知识底座」三层架构与五组接口契约（v1.0.0）
- 交付网关主服务（三层编排 + 三管道路由 + 预算闸 + 置信度 + 飞轮）、搜索代理（外网隔离红线）、MolBase 会话结束触发器
- 技术栈：Python 3.13 标准库零依赖 + 本地 Ollama（qwen3.5-9b 执行 / qwen3.6-27b-q3 复核 / bge-m3 向量）
