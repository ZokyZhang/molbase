# 知识网关（Knowledge Gateway）— 设计与实现交付

> 版本 v1.1.0 ｜ 更新 2026-12-04 ｜ 分工：zoky（规划）+ 本地 qwen3.5-9b（产出）+ qwen3.6-27b-q3（监工复核）

> 迭代说明见 [CHANGELOG.md](CHANGELOG.md)；完整测试报告见 [docs/04-测试报告.md](docs/04-测试报告.md)

本地 AI 知识网关中间件，统一承接三类产出（知识获取 / 技能调用 / 代码实现），通过「执行 9B → 复核 27B → 审批 外部模型」的统一三层结构，实现精准、省 token、安全隔离、自进化飞轮。

## 技术栈（零依赖）

- 语言：Python 3.13 标准库（http.server / urllib.request / json / re / time），无第三方依赖
- 本地模型：Ollama `qwen3.5-9b`（执行）、`qwen3.6-27b-q3`（复核）、`bge-m3`（向量）
- 知识底座：MolBase（HTTP API，局域网 `molbase.lan`）
- 模型调度：全冷启动（不常驻、按需加载、用完卸载、串行独占）

## 交付物清单

```
docs/
  00-详细设计总纲.md          规划层总纲（架构/模块/接口/AC）
  01-设计框架-中间层协议知识底座.md  三层结构设计框架（12 章）
  协议契约.md                 v1.0.0 标准接口契约（五组接口 schema + 信封 + 错误码）
  知识网关完整设计方案.md      方案正文（11 章，27b 监工 PASS）
  知识网关三层架构图.html      三层结构可视化架构图
  知识网关框架图.html          可视化框架图（7 区块，可直接打开）

gateway/                       网关主服务（三层编排 + 三管道路由）
  config.py                    硬编码配置（12 常量）
  molbase_client.py            协议契约客户端（14 接口：知识存储/索引/记忆/树网/观测）
  inference.py                 本地 Ollama 调用封装（think:false）
  budget.py                    预算闸（含滑动窗口裁剪 trim）
  confidence.py                置信度拦截（27B 把关 + 规则兜底）
  router.py                    三管道路由（财务/非财务RAG/外网）
  orchestrator.py              三层编排（同步两段 + 异步审批回写）
  flywheel.py                  飞轮（三层：9B 提炼→27B 评价→ingest/丢弃）
  search_agent_client.py       搜索代理客户端（唯一出网点）
  server.py                    HTTP 入口（/query /skill /code /session/end）

smoke_test.py                  逻辑冒烟测试（mock 依赖，21 项断言）

tests/                         全量测试体系（8 套件，140 项断言）
  testutils.py                 公共 mock + 路径引导
  test_whitebox.py             白盒（47 用例）
  test_boundary.py             边界（15 用例）
  test_negative.py             反向（20 用例）
  test_security.py             安全（15 用例）
  test_flywheel.py             飞轮单元（11 用例）
  test_blackbox.py             黑盒 HTTP（15 用例）
  test_flywheel_integration.py 飞轮真实联调
  run_full_guide.py            全量指南验收（16 项）

search_agent/                  搜索代理（外网隔离红线）
  sanitizer.py                 纯文本净化（去脚本/注入/HTML）
  fetcher.py                   联网抓取（唯一出网点，SSRF 防护 + UA + 超时）
  server.py                    独立 HTTP 服务（端口 8092）
  cacert.pem                   Mozilla CA 证书（HTTPS 校验）

molbase_patch/                 MolBase 契约层补丁
  session_end_trigger.py       会话结束触发器（显式 end + idle 兜底）
  contract_endpoints.py        P3 契约 10 端点 sidecar（端口 8083，待并入权威代码）
  DEPLOY.md                    部署到虚拟机 molbase 的说明
```

## 启动方式

```bash
# 0. 逻辑冒烟测试（mock 依赖，无需真实模型/库，21 项断言）
python smoke_test.py

# 1. 网关主服务（端口 8081）
cd gateway && python server.py

# 2. 搜索代理（端口 8092，唯一出网进程）
cd search_agent && python server.py

# 3. MolBase 触发器（会话结束飞轮，部署到虚拟机）
cd molbase_patch && python session_end_trigger.py
```

## 测试方式

```bash
# 单元测试（mock 依赖，无需真实模型/库，107 项）
python -m unittest discover -s tests -p "test_whitebox.py"
python -m unittest discover -s tests -p "test_boundary.py"
python -m unittest discover -s tests -p "test_negative.py"
python -m unittest discover -s tests -p "test_security.py"
python -m unittest discover -s tests -p "test_flywheel.py"

# 黑盒 + 全量指南验收（需先启动网关/搜索代理/契约端点三服务）
python tests/run_full_guide.py
```

## 核心机制速览

| 机制 | 要点 |
|---|---|
| 统一三层结构 | 执行 9B → 复核 27B（同步两段）→ 审批外部模型（异步一段），贯穿知识/技能/代码三类产出 |
| 三管道路由 | 财务走强标签、非财务走语义向量+rerank、外网走搜索代理，返回必经 9B 提炼 + 27B 复核两道门槛 |
| 外网隔离 | 搜索代理唯一触网点 → 纯文本净化 → 9B 提炼 → 27B 复核通过才 ingest，原始数据不落盘不落库 |
| 飞轮闭环 | 7 环，补 3 断点（A 触发器 / B 候选来源 / C 命中），对治 MolBase harvest=0 责任真空 |
| 显存调度 | 全冷启动、串行独占，在线路径两次串行冷启动，延迟换 token 与质量（已拍板） |
| 降级策略 | L0~L4 五级，显式开关、不隐式静默降级 |

## 版本历史

| 版本 | 日期 | 说明 |
|---|---|---|
| v1.1.0 | 2026-12-04 | 全量测试体系（8 套件 140 项）+ 修复 11 缺陷（含 SSRF 高危）+ 安全加固 + 端口调整，详见 [CHANGELOG.md](CHANGELOG.md) |
| v1.0.0 | 2026-12-02 | 初版交付：三层架构 + 五组接口契约 + 网关/搜索代理/触发器 |
