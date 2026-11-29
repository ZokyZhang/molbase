# 迭代记录（CHANGELOG）

> 每版写清「为什么改、改了什么、实测结果、否决了什么」。
> 深度报告在 `reports/`（.gitignore 内，本地保留），此处保留可在 git 里追溯的结论。

---

## v9.4（2026-11-29）飞轮全链路打通：自动回写 + 反馈桥接 + 会话可见

### 为什么改

v9.3 修好了飞轮入口（产出回流），但飞轮后半圈依然断成三截，实测数据坐实：

| 环节 | 症状 | 证据 |
|---|---|---|
| 进化 → 回写 | **断**：接口完整但零调用 | `harvest=0`；全库 grep `harvest_session` 仅 3 处（定义/handler/路由），无任何自动触发边 |
| 命中 → 反馈 | **半通**：反馈只是事件打点 | feedback=163 中 84% 是 `hit` 打点，`adopt` 仅 4 次；强反馈没有转化成知识状态 |
| 反馈 → 进化 | **弱**：进化空转 | 35 步里 23 步空转（65.7%），`auto_skills` 仅 2；evolve 只做图谱数学维护，缺输入物料 |

根因定性：**这是架构责任问题，不是 Bug**。`POST /harvest` 被定位成「无状态中间层·谁用谁喂」的软约定，触发责任外包给上游而上游没有强制 hook——约定不是契约，没人兜底就永远不会发生。前半圈（查、用、记）在转，后半圈（学、进化、回写）根本没接上电源。

### 根因再定位（SSH 核实线上代码后修正旧诊断）

专家「没桥接器」的判断基于旧快照。线上 v7/v8 **已经有**：正反馈加热度、5 次正反馈触发 evolve、持久化计数（重启不丢）、reject 隔离、tooltrace 达标生成 skill。真实缺口收敛为两个，因此没有重复造已有机制：

1. **harvest 无自动触发边**（接口完整但零调用）；
2. **adopt/cite 强反馈只加了热度，没把条目标记为「确认资产」**——反馈停留在事件打点，没变成知识状态。

### 改动

| 模块 | 内容 |
|---|---|
| `autoharvest.py`（新） | `SessionLedger` 会话台账（持有 store、每次现取 `threading.local` 连接，适配多线程）+ `build_transcript`（从 metrics/feedback_log/tooltraces/abstain_log 按 session_id 参数化反查组装，空数据返回空串）+ `harvest_one`（三层幂等、异常吞掉不影响主流程）+ `harvest_loop`（daemon 后台扫描，空闲 1800s 自动 harvest，总开关控制） |
| `flywheel_bridge.py`（新） | `feedback_bridge` 薄接入；强反馈（adopt/cite 累计 ≥2 次）用 `update_meta` 打 `confirmed` 标记 + 时间戳；**刻意不调用 evolve**（线上已有触发，避免翻倍） |
| `server.py`（7 处小接入） | 两个 import、`create_server` 注入 ledger、`do_POST` 活跃打点、新增 `/session/end` 立即收口路由、feedback handler 桥接调用、`main` 启动 daemon 线程 |
| `store/__init__.py`（2 处） | `session_summary` / `session_participation` 的会话集合增补 `entries.meta` 中的 `session_id` 来源——此前 ingest 通道的会话在监控屏完全不可见 |
| `dashboard.html`（2 处） | 修复三个空指标：`refresh()` 补 `window.state=state`（IIFE 局部 state 未挂载到全局）+ summary 对象不再显示 `[object Object]`（改为 `k: v` 展开） |

两个大文件（`orchestrator.py` 137KB / `store` 97KB）本体逻辑一行未动，只做最小接入，降低风险。

### 实测（端到端，非纸面）

- 造测试会话 `query` + `feedback adopt×2` + `session/end` → 会话四步齐全 `missing=[]`，harvest 落库 `session::<id>`，再次 `/session/end` 返回 `skipped:already`（幂等生效）；
- 库里 meta 真实写入 `confirmed:true` + `confirmed_at`（注意：`/api/detail` 经 sanitize 不暴露该字段，初判「失败」是误判，直连库验证为成功）；
- 主进程线程数 3（主线程 + snapshot daemon + harvest daemon），后台扫描线程确认在跑；台账表 schema 正确；`/health` ok；
- 清理 11 行测试数据，知识条目回到 942。

### 踩坑与修正（部署门禁）

1. `touch` 用 `INSERT OR REPLACE` 会把已 harvested 状态回退成 active → 改 SELECT + 条件 INSERT/UPDATE；
2. `build_transcript` 恒定标题行导致空判断失效 → 无数据时返回空串；
3. `mark` 传了不存在的 `reason` 参数 → TypeError，移除；
4. `SessionLedger` 缓存 conn 会跨线程共用主线程连接（store 是 `threading.local`）→ 改为持有 store、每次现取；
5. 删 `import sqlite3` 后类型注解 `sqlite3.Connection` 触发 NameError → **导入冒烟门禁在重启前抓到**，避免线上事故。部署门禁固化为「上传 → 导入冒烟 → py_compile → 才重启」。
6. 27b 监工曾误判 FAIL：按过期 AC6 要求用 `count_positive_feedback_since_evolve` 判定 confirmed，但该方法**无 entry_id 参数、统计全库**，语义是「是否触发进化」，用于单条目确认是张冠李戴。修正评审输入后重评 PASS。教训：**详细设计与 AC 必须同步**。

### 遗留

`confirmed` 状态目前只能直连库查看，`/api/detail` 与 overview 未暴露 `confirmed_assets` 计数。因不改 137KB `orchestrator.py` 避免风险，留作后续小改。

### 否决

- 走「上游强制契约」（改 WorkBuddy/qwen 协议要求会话结束必须调 harvest）：问题本身就是「把关键动作交给软约定」，再走这条路等于同一个错误犯第二次——故不采用，改为中间层兜底。
- 重复造 evolve 触发：线上已有持久化计数触发，桥接层再调一次会让进化翻倍。

---

## v9.3（2026-11-25）飞轮入口修复：产出回流 + 料清洗 + 库纯净

### 为什么改

定位到「飞轮转不起来」的真实断点**不在模型，在入口**：

1. **产出目录与入库源是两套目录**。`reports/`（本系统自己写的报告）从未被
   `ingest.py` 收录，入库源只有 `knowledge_repo/`。结果系统写出的结论下次提问检索不到，
   等于飞轮没有入口。实测：同一套代码/分词/BM25 参数，仅把 `reports/` 4 份文档并入入库源，
   top5 命中率 50%→90%。
2. **空壳条目占名额**。748 条里 63 条是 5~27 字的假条目（`evo_a` / `tg_ops` / `led_a` /
   `kb::p0-blackbox-test-*`），标题往往就是查询词本身（title="数据库索引"，content="数据库索引"），
   BM25 标题权重 3.0 直接把它们顶到 top1。来源是**单元测试直连生产库**。
3. **NUL 污染造成口径分裂**。16 条 UTF-16LE 残留条目每字符后跟 `\x00`，SQLite 的
   `length()` 在首个 NUL 处截断（18 万字正文 SQL 侧只看见 3 字符），治理脚本查不到、
   检索侧全是噪声。

### 改动

| 模块 | 内容 |
|---|---|
| `config.py` | 新增 `REPORTS_DIR`（第二入库源）、`INGEST_SPLIT_CHARS=3000`、`INGEST_MIN_CONTENT_CHARS=60` |
| `orchestrator.py` | 新增 `sanitize_text()`（去 NUL/BOM/控制字符，幂等）与 `split_long_text()`（标题切节→分段装箱→句末硬切，首段碎片合并）；`ingest_knowledge_dir` 增 `id_prefix`/`split_chars`/`min_chars` 三参数、`errors="replace"` 解码、切片幂等清理（整篇版与旧切片自动回收）、入库后补切块与块向量；`ingest_knowledge` 入口做编码清洗 + 空内容拒收 |
| `store/__init__.py` | 新增 `list_entry_ids(prefix)`（只查 id 列，供幂等清理）、`purge_entry(eid)`（条目+切块+向量三处一起删）、`purge_orphans()`（悬挂数据清理） |
| `kb_layers.py` | **修既有 bug**：`CHUNK_VECTOR_MIN_CHARS` 未导入，`index_entry_chunks` 一直抛 `NameError` 被上层 `except` 吞掉——新条目入库时块向量从未生成过，只有离线 `rebuild_layers` 才补 |
| `ingest.py` | 摄入顺序改为 knowledge_repo → **reports** → skills → code，并把切分/空壳参数接线 |
| `gc.py`（新） | 历史脏数据清理：空壳判定（短 **且** 带测试痕迹，不按长度硬删）、NUL 清洗、悬挂数据回收；默认 dry-run，`--apply` 才落库 |
| `verify_flywheel.py`（新） | 端到端验收：备份库 vs 现库，走完整编排器，输出 top5 命中率与弃答率 |
| `tests/test_molbase.py` | 新增 `temp_orc()` 助手，13 处 `Orchestrator()` 全部改为连临时库（**根因修复**：测试数据不再写进生产库） |

### 实测（10 条查询，完整编排器，跨条合并判据）

| 指标 | 整改前 | 整改后 |
|---|---|---|
| top5 命中率 | **50%** | **70%** |
| 弃答条数 | 8/10 | **4/10** |
| 条目总数 | 748（含 63 空壳 + 16 NUL） | 695（0 空壳 / 0 NUL / 0 悬挂） |
| kb:: 条目 | 53（中位 14 字，仅 21 条有实质正文） | 31（全部有正文） |

### 未解决（已定位，属下一批）

剩余 3 条未中（`向量预计算表` / `置信度阈值` / `topic_tree`）在**裸 BM25 下全部排第 1**，
是被语义腿重排挤出去的：语义腿只用 `SEMANTIC_SIM_CONTENT_CHARS=300` 的正文窗口，
长文档答案常在 300 字之后，于是「词法对、语义假低分」被压下去。
改法是 P1-1「语义腿改 entry 最佳块余弦」——必须**同批重标定 `CONF_MID`/`CONF_SLOPE`**，
否则弃答率会崩到个位数，因此单独成批，不与本次混做。

### 否决

- 按长度硬删短条目：会误杀「虚拟机 IP 是 10.0.0.200」这类 27 字真环境信息，改为「短 **且** 带测试痕迹」双条件。
- 把 reports 切成「一节一条」：一篇 6000 字报告有 20 小节，会变成 20 个 300~600 字碎片，
  一次检索返回 5 条全是同一文档的不同片段，白烧 token。改为按 3000 字装箱。

---

## v9.2（2026-11-24）降弃答 + 知识库四层升级

### 目标
弃答率 52% → <20%；置信度从「普遍 0.2x」抬到可用；树/网/标签/原文四层从空表变成真结构。

### 改动
| 模块 | 内容 |
|---|---|
| `config.py` | logistic 校准（`CONF_MID` 按后端标定、`CONF_SLOPE` 分后端）；`ABSTAIN_CONFIDENCE` 0.55→0.50→**0.43**；新增 `LEX_COV_*`、`CHUNK_*`、`LAYER_BOOTSTRAP_ON_START` |
| `orchestrator.py` | `_compute_confidence` 重写（logistic 主项 + 乘性加成 + 词法覆盖率下限）；`_judge_abstain` 两阶段闸门，子因按中点派生；`_lexical_coverage`；`_rerank_ranked` 走预计算向量；`_apply_chunk_boost`（默认关）；`_collect_refs`；ingest 增量补向量/切块 |
| `store/__init__.py` | 新增 `vector_index` / `chunks` / `tag_vocab` 表；`upsert_vectors` 批量提交；`delete_vectors` 禁止无条件全表删；`_unpack_vec` 长度校验；`rebuild_topic_tree` / `tree_children` / `tree_path`；`cooccur_pmi_pairs` |
| `retrieval/__init__.py` | `rerank` 支持 `content_limit` 与 `semantic_text` 统一口径；修非批量后端把字符串当向量算余弦的 bug；新增 `rerank_with_vectors`（显式归一化 + 与 `rerank` 同窗口） |
| `vectorize.py`（新） | 条目向量预计算（`semantic_text` / `model_fingerprint` / `ensure_entry_vectors` 增量） |
| `chunking.py`（新） | Markdown 切块：标题栈路径快照 + 代码围栏识别 + 段落贪心装箱 + 超长硬切 overlap |
| `kb_layers.py`（新） | 四层加工：切块入库、块向量、受控标签词表、两层主题树、`rebuild_layers` |
| `server.py` | `/query` 响应补 `refs`（原文定位） |
| `deploy-lan/` | `backfill_vectors.py`（离线回填，后端显式对齐 systemd）；`update_vm.py` 停服→回填→启服，文件清单补 3 个新模块 |
| `bench_abstain.py`（新） | 弃答率回放台，同一批查询做前后对照 |

### 实测
| 指标 | 旧 | 新 |
|---|---|---|
| 弃答率（100 条历史查询回放） | **52.0%** | **13.0%** |
| conf 均值 / 上限 | 0.526 / **0.786（公式封顶）** | 0.652 / 0.921 |
| 回放耗时 | 147s | 51s |
| 单测 + 黑盒 | — | 135/135 OK |
| 反向测试 | — | 34/34 PASS |
| bandit | — | High 0 / Medium 12（历史 SQL 拼接 + 固定 urlopen） |

四层规模（VM）：`chunks` 15269 / 905 条目（均值 16.9 块）、`topic_tree` 1462 节点 / 93 根、`tag_vocab` 92 标签。

### 被实测否决的改法
1. 语义窗口 300 → 1500 字：策略类问题 top1 从第 4 掉到第 8，已回退。
2. 长文档块级相似度补强：5 条金标 conf 全线下滑、1 条由放行变弃答，`CHUNK_BOOST_ENABLED=False`。
3. BM25 原始分作词法下限：「给我讲个冷笑话」5.63 > 「MolBase 架构」4.89，跨查询不可比 → 改 idf 归一化覆盖率。
4. 启动时同步建四层：堵住端口致 `RemoteDisconnected`；改后台线程又长期占用 SQLite 连接致测试 `WinError 32` → 最终改离线回填 + 显式开关。


### 第二轮评审修复（同版本内追加）
| 修复 | 证据 |
|---|---|
| `semantic_text` 摘要不参与截断 | 1 条条目 summary 3135 字 → 实际返回 3181 字（预算 300 的 10.6 倍），成了吸附点；修后全库最长 = 300 |
| 后端故障静默全放行 | `rerank` 异常分支用 BM25 原始分（>1）clamp 成 1.0 → conf≈0.98 放行噪音；改为 0.0 显式弃答 |
| v9.x 参数 env 回滚失效 | 常量写在 `_apply_overrides` 之后，`MOLBASE_VECTOR_PRECOMPUTE_ENABLED=false` 无效；模块末尾幂等再应用 |
| 共现网 PMI 恒返回空 | 用 `tag_df`（标签名）当边际，但端点是 entry_id → 823 条边全丢；改度数归一，`learn()` 真正消费，保留 543/823 |
| 引用定位偏移 | `_collect_refs` 固定取 chunks[0]，长文档答案在后段；改按查询词命中数选块 |
| 树静默丢 52% 节点 | `max_children=200` 把 1462 砍成 705；默认不截断 |
| 微块污染块向量 | 标题行也算了向量；加 `CHUNK_VECTOR_MIN_CHARS=120` |
| 标签归一化两套口径 | store 侧不 lower → df 被拆散；统一 |
| 围栏混用提前闭合 | 单一布尔；改为按标记闭合 |
| `CONF_MID_CURRENT` 死变量 | 全仓无引用，且是"按 env 缓存中点"事故源；删除 |
| chunk boost 死代码 | 改的是置信度输入 `sim_norm`；改成 `raise`，默认关的布尔值防护为零 |

修复后复测：135/135 单测黑盒、34/34 反向测试、bandit High 0、弃答率回放 **16.0%**。

未做（已写明原因）：`CONF_MID` 按 `model_fp` 标定（需 ≥200 条标注集）；块向量加 `path`（需与 bge 回填一起做）。

### 已知局限
- 噪音泄漏 4/12（关键词撞词面），hash 词袋无法区分「词面像」与「真相关」，需 bge-m3。
- 块向量已算齐但未参与打分，仅用于 `refs` 溯源。
- conf 口径变更，历史 metrics 需按 `embedding_backend` / `confidence_threshold` 分段对比。

---

## v8.0（历史）飞轮传动修复
接上传动轴（feedback 触发进化）、刹车生效（阈值拦截）、反馈自锁解除。详见 `reports/MolBase-v8.0飞轮传动修复-验收报告.md`。

## v7.2（历史）三方向资产落地
场景锚定三表灌数、技能隐式复用、弃答补数草稿闭环。

## v7.0 / v7.1（历史）自进化闭环
自动正反馈、反馈触发进化、轨迹归因；测试契约对齐 V2 → 当前设计。

## v6（历史）全量明细监控 + 批量 embed 降延迟
22 维明细监控、9 维分组对比、批量推理。
