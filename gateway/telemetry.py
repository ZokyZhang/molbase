"""
飞轮监测埋点模块 (telemetry.py)。
用途：在网关侧记录「查询事件」与「飞轮回写事件」，用真实、可区分、有时间序列的数据，
      验证飞轮是否闭环、是否越用越精准（smart 而非代工）。
约束：仅使用 Python 标准库 (sqlite3 / json / time / threading / os)。

「可区分」的核心设计：
  - 飞轮回写成功时，entry_id 被记入 flywheel_events 表并在内存缓存为「飞轮条目集合」。
  - 查询埋点时，对命中的每条 entry_id 判断是否属于飞轮条目，统计 hit_flywheel_count / hit_seed_count。
  - 由此算出「飞轮复用率」= 被后续查询命中过的飞轮条目数 / 飞轮沉淀条目总数。
    复用率 > 0 且随使用上升 → 飞轮在真实转（smart 成长）；复用率恒 0 → 飞轮空转（纯代工）。
"""

import sqlite3
import json
import time
import threading
import os


class Telemetry:
    """飞轮监测埋点库。线程安全，零依赖。"""

    # 数据库文件名（放在 gateway 运行目录，随 .gitignore 排除）
    DEFAULT_DB = "flywheel_telemetry.db"

    def __init__(self, db_path: str = None):
        """
        初始化埋点库。
        :param db_path: SQLite 文件路径，默认 None 时使用 DEFAULT_DB。
        """
        self.db_path = db_path or self.DEFAULT_DB
        self._lock = threading.Lock()           # 写库串行化，避免并发写损坏
        self._flywheel_entries = set()          # 飞轮条目 entry_id 缓存（O(1) 判断）
        self._init_db()
        self._load_flywheel_entries()

    # ---- 内部：数据库连接与初始化 ----

    def _connect(self) -> sqlite3.Connection:
        """建立数据库连接，行访问方式设为 Row。"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """建表：query_events（查询事件）、flywheel_events（飞轮回写事件）。"""
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,                    -- 查询开始时间戳
                    query TEXT,                 -- 原始查询文本
                    rewritten TEXT,             -- MolBase 改写后的查询
                    pipeline TEXT,              -- financial / rag / search
                    hits INTEGER,               -- 命中条数（top_k 返回数）
                    hit_entry_ids TEXT,         -- 命中的 entry_id 列表（JSON 数组）
                    hit_flywheel_count INTEGER, -- 命中的「飞轮条目」数（可区分关键字段）
                    hit_seed_count INTEGER,     -- 命中的「种子/人工条目」数
                    actual_tokens INTEGER,      -- 实际消耗 token（MolBase token_estimate）
                    baseline_tokens INTEGER,    -- 基线 token（未做精准检索时）
                    saved_ratio REAL,           -- 节省率 = 1 - actual/baseline
                    confidence REAL,            -- 置信度（27B 打分，finalize 补记）
                    blocked INTEGER,            -- 是否被置信度拦截（finalize 补记）
                    duration_ms REAL            -- 端到端耗时（finalize 补记）
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS flywheel_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,                    -- 回写开始时间戳
                    session_id TEXT,            -- 会话 ID
                    status TEXT,                -- harvested / discarded / ingest_failed
                    reason TEXT,                -- no_candidate / no_value / None
                    entry_id TEXT,              -- 回写成功的条目 ID（discarded 时为 None）
                    title TEXT,                 -- 提炼出的标题
                    candidate TEXT,             -- 9B 提炼的候选知识
                    tags TEXT,                  -- 标签列表（JSON 数组）
                    duration_ms REAL            -- 飞轮三段耗时
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _load_flywheel_entries(self):
        """启动时从库中加载已沉淀的飞轮条目 entry_id 到内存缓存。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT DISTINCT entry_id FROM flywheel_events "
                "WHERE status='harvested' AND entry_id IS NOT NULL"
            ).fetchall()
            self._flywheel_entries = {r["entry_id"] for r in rows}
        finally:
            conn.close()

    # ---- 埋点：查询事件 ----

    def record_query(self, query: str, rewritten: str, pipeline: str,
                     hit_entry_ids: list, actual_tokens: int = 0,
                     baseline_tokens: int = 0, ts: float = None) -> int:
        """
        记录一次查询事件，返回该事件的 rowid（供 finalize_query 补记置信度/耗时）。
        :param query: 原始查询文本
        :param rewritten: MolBase 改写后的查询文本
        :param pipeline: 路由管道（financial/rag/search）
        :param hit_entry_ids: 命中条目的 entry_id 列表
        :param actual_tokens: 实际 token（MolBase token_estimate）
        :param baseline_tokens: 基线 token（MolBase baseline_tokens）
        :param ts: 查询开始时间戳，默认 None 时取当前时间
        :return: 插入行的 rowid
        """
        if ts is None:
            ts = time.time()
        hits = len(hit_entry_ids) if hit_entry_ids else 0
        # 可区分：逐条判断命中条目是否属于飞轮沉淀的知识
        hit_flywheel_count = sum(1 for eid in hit_entry_ids if eid in self._flywheel_entries)
        hit_seed_count = hits - hit_flywheel_count
        saved_ratio = round(1 - actual_tokens / baseline_tokens, 4) if baseline_tokens else 0.0

        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO query_events
                        (ts, query, rewritten, pipeline, hits, hit_entry_ids,
                         hit_flywheel_count, hit_seed_count, actual_tokens, baseline_tokens, saved_ratio)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (ts, query, rewritten, pipeline, hits,
                     json.dumps(hit_entry_ids or [], ensure_ascii=False),
                     hit_flywheel_count, hit_seed_count, actual_tokens, baseline_tokens, saved_ratio),
                )
                conn.commit()
                return cur.lastrowid
            finally:
                conn.close()

    def finalize_query(self, rowid: int, confidence: float, blocked: bool, duration_ms: float):
        """
        补记一次查询的置信度、拦截状态与耗时（在 27B 置信度评估之后调用）。
        :param rowid: record_query 返回的行 id
        :param confidence: 置信度打分
        :param blocked: 是否被拦截
        :param duration_ms: 端到端耗时（毫秒）
        """
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE query_events SET confidence=?, blocked=?, duration_ms=? WHERE id=?",
                    (confidence, 1 if blocked else 0, duration_ms, rowid),
                )
                conn.commit()
            finally:
                conn.close()

    # ---- 埋点：飞轮回写事件 ----

    def record_flywheel(self, session_id: str, status: str, reason: str,
                        entry_id: str, title: str, candidate: str,
                        tags: list, duration_ms: float = 0.0, ts: float = None):
        """
        记录一次飞轮回写事件（harvested / discarded / ingest_failed）。
        回写成功时把 entry_id 加入飞轮条目缓存，供后续查询埋点做「可区分」判断。
        """
        if ts is None:
            ts = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO flywheel_events
                        (ts, session_id, status, reason, entry_id, title, candidate, tags, duration_ms)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    (ts, session_id, status, reason, entry_id, title, candidate,
                     json.dumps(tags or [], ensure_ascii=False), duration_ms),
                )
                conn.commit()
            finally:
                conn.close()
        if status == "harvested" and entry_id:
            self._flywheel_entries.add(entry_id)

    # ---- 分析：飞轮健康度 ----

    def stats(self) -> dict:
        """
        计算飞轮健康度核心指标，回答「飞轮到底转没转」。
        返回：flywheel_harvested（沉淀数）、flywheel_discarded（丢弃数）、
              flywheel_failed（回写失败数）、flywheel_reused_entries（被复用条目数）、
              flywheel_reuse_hits（复用总次数）、flywheel_reuse_rate（复用率）、
              query_total（查询总数）。
        """
        with self._lock:
            conn = self._connect()
            try:
                harvested = conn.execute(
                    "SELECT COUNT(*) FROM flywheel_events WHERE status='harvested'"
                ).fetchone()[0]
                discarded = conn.execute(
                    "SELECT COUNT(*) FROM flywheel_events WHERE status='discarded'"
                ).fetchone()[0]
                failed = conn.execute(
                    "SELECT COUNT(*) FROM flywheel_events WHERE status='ingest_failed'"
                ).fetchone()[0]
                query_total = conn.execute(
                    "SELECT COUNT(*) FROM query_events"
                ).fetchone()[0]

                # 复用统计：遍历所有查询命中过的 entry_id，去重后与飞轮条目集合求交
                rows = conn.execute(
                    "SELECT hit_entry_ids FROM query_events WHERE hit_flywheel_count > 0"
                ).fetchall()
                reused = set()
                reuse_hits = 0
                for r in rows:
                    for eid in json.loads(r["hit_entry_ids"] or "[]"):
                        if eid in self._flywheel_entries:
                            reused.add(eid)
                            reuse_hits += 1

                return {
                    "flywheel_harvested": harvested,
                    "flywheel_discarded": discarded,
                    "flywheel_failed": failed,
                    "flywheel_reused_entries": len(reused),
                    "flywheel_reuse_hits": reuse_hits,
                    "flywheel_reuse_rate": round(len(reused) / harvested, 4) if harvested else 0.0,
                    "query_total": query_total,
                }
            finally:
                conn.close()

    def series(self, bucket_seconds: int = 3600) -> list:
        """
        按时间桶输出趋势序列，用于绘制「越用越精准」曲线。
        每个桶返回：ts（桶起点）、queries（查询数）、avg_hits、avg_saved_ratio、
                    avg_confidence、flywheel_reuse_hits（桶内飞轮复用次数）。
        :param bucket_seconds: 时间桶宽度（秒），默认 1 小时。
        """
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT
                        CAST(ts / ? AS INTEGER) AS bucket,
                        COUNT(*) AS queries,
                        AVG(hits) AS avg_hits,
                        AVG(saved_ratio) AS avg_saved_ratio,
                        AVG(confidence) AS avg_confidence,
                        SUM(hit_flywheel_count) AS flywheel_reuse_hits
                    FROM query_events
                    GROUP BY bucket
                    ORDER BY bucket
                    """,
                    (bucket_seconds,),
                ).fetchall()
                return [
                    {
                        "ts": r["bucket"] * bucket_seconds,
                        "queries": r["queries"],
                        "avg_hits": round(r["avg_hits"], 2) if r["avg_hits"] is not None else 0,
                        "avg_saved_ratio": round(r["avg_saved_ratio"], 4) if r["avg_saved_ratio"] is not None else 0,
                        "avg_confidence": round(r["avg_confidence"], 4) if r["avg_confidence"] is not None else 0,
                        "flywheel_reuse_hits": r["flywheel_reuse_hits"] or 0,
                    }
                    for r in rows
                ]
            finally:
                conn.close()
