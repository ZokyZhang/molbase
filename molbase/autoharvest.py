# -*- coding: utf-8 -*-
"""
MolBase 自动会话回写模块 (autoharvest)

本模块旨在解决 MolBase 飞轮后半圈的责任真空问题。
通过监听会话空闲超时，自动从观测表组装 transcript 并调用 orc.harvest_session 落库。
不修改核心大文件，仅通过独立模块与 server.py 的微小接入点实现强制触发边。
"""

import sqlite3
import time
import threading
from typing import Optional, Dict, Any, List

# P0 自动回写常量（硬编码）
AUTO_HARVEST_ENABLED = True
AUTO_HARVEST_IDLE_SEC = 1800
AUTO_HARVEST_SCAN_SEC = 60
AUTO_HARVEST_BATCH = 20


class SessionLedger:
    """
    会话台账管理器。
    负责会话状态的记录、空闲会话的筛选、以及处理过程中的 CAS 抢占。
    持有 store 对象，每次方法调用现取当前线程的 _conn（threading.local），
    适配 ThreadingHTTPServer 多线程环境，避免连接对象共享导致的写锁竞态。
    """

    def __init__(self, store: Any):
        """
        初始化台账，确保 session_ledger 表存在。
        :param store: Store 对象，提供当前线程的独立 SQLite 连接 (_conn)
        """
        self.store = store
        self._create_table()

    def _create_table(self):
        """
        幂等建表。
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS session_ledger (
                session_id    TEXT PRIMARY KEY,
                first_seen    REAL NOT NULL,
                last_active   REAL NOT NULL,
                status        TEXT DEFAULT 'active',
                scanned_at    REAL DEFAULT 0,
                entry_id      TEXT DEFAULT ''
            )
        """)
        self.store._conn.commit()

    def touch(self, session_id: str) -> None:
        """
        更新会话活跃时间。
        空 session_id 直接返回。
        仅更新 status='active' 的会话，已 harvested/skipped 的会话不回退。
        :param session_id: 会话 ID
        """
        if not session_id:
            return

        cursor = self.store._conn.cursor()
        # 步骤 1: 检查是否存在
        cursor.execute("SELECT status FROM session_ledger WHERE session_id = ?", (session_id,))
        row = cursor.fetchone()

        if row is None:
            # 步骤 2: 不存在则插入
            cursor.execute("""
                INSERT INTO session_ledger (session_id, first_seen, last_active, status)
                VALUES (?, ?, ?, 'active')
            """, (session_id, time.time(), time.time()))
        elif row[0] == 'active':
            # 步骤 3: 存在且为 active，更新 last_active
            cursor.execute("""
                UPDATE session_ledger
                SET last_active = ?
                WHERE session_id = ? AND status = 'active'
            """, (time.time(), session_id))
        # 如果存在且 status != 'active'，则什么都不做

        self.store._conn.commit()

    def list_idle(self, now: float, idle_sec: int, limit: int) -> List[str]:
        """
        获取空闲会话列表。
        筛选 status='active' 且 last_active <= now - idle_sec 的会话。
        按 last_active 升序排列，限制返回数量。
        :param now: 当前时间戳
        :param idle_sec: 空闲判定秒数
        :param limit: 最大返回数量
        :return: 会话 ID 列表
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            SELECT session_id
            FROM session_ledger
            WHERE status = 'active'
            AND last_active <= ?
            ORDER BY last_active ASC
            LIMIT ?
        """, (now - idle_sec, limit))
        return [row[0] for row in cursor.fetchall()]

    def claim(self, session_id: str, now: float) -> bool:
        """
        CAS 抢占会话。
        将 status 从 'active' 改为 'scanned'，并记录 scanned_at。
        返回是否成功抢占。
        :param session_id: 会话 ID
        :param now: 当前时间戳
        :return: bool
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            UPDATE session_ledger
            SET status = 'scanned', scanned_at = ?
            WHERE session_id = ? AND status = 'active'
        """, (now, session_id))
        self.store._conn.commit()
        return cursor.rowcount > 0

    def mark(self, session_id: str, status: str, entry_id: str = "") -> None:
        """
        标记会话状态。
        :param session_id: 会话 ID
        :param status: 新状态 (e.g., 'harvested', 'skipped')
        :param entry_id: 关联的 entry_id
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            UPDATE session_ledger
            SET status = ?, entry_id = ?
            WHERE session_id = ?
        """, (status, entry_id, session_id))
        self.store._conn.commit()

    def release(self, session_id: str) -> None:
        """
        异常释放：将状态回退为 'active'，以便下次重试。
        :param session_id: 会话 ID
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            UPDATE session_ledger
            SET status = 'active'
            WHERE session_id = ?
        """, (session_id,))
        self.store._conn.commit()

    def already_harvested(self, session_id: str) -> bool:
        """
        检查会话是否已回写。
        通过 entries 表查询是否存在 entry_id = 'session::'+session_id。
        :param session_id: 会话 ID
        :return: bool
        """
        cursor = self.store._conn.cursor()
        cursor.execute("""
            SELECT 1 FROM entries
            WHERE entry_id = 'session::' || ?
        """, (session_id,))
        return cursor.fetchone() is not None


def build_transcript(conn: sqlite3.Connection, session_id: str) -> str:
    """
    从四张观测表反查并组装会话 transcript。
    包含：用户查询、知识反馈、工具调用、弃答。
    全部使用参数化查询，无数据时返回空串。
    :param conn: sqlite3.Connection
    :param session_id: 会话 ID
    :return: 组装后的文本字符串
    """
    data_lines = []

    # 1. [用户查询] - metrics 表 (去重，最多 30 条)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT DISTINCT query
        FROM metrics
        WHERE session_id = ?
        ORDER BY ts DESC
        LIMIT 30
    """, (session_id,))
    queries = [row[0] for row in cursor.fetchall()]
    if queries:
        data_lines.append("[用户查询]")
        for q in queries:
            data_lines.append(f"- {q}")

    # 2. [知识反馈] - feedback_log 表 (最多 30 条)
    cursor.execute("""
        SELECT action, entry_id
        FROM feedback_log
        WHERE session_id = ?
        ORDER BY ts DESC
        LIMIT 30
    """, (session_id,))
    feedbacks = cursor.fetchall()
    if feedbacks:
        data_lines.append("[知识反馈]")
        for action, entry_id in feedbacks:
            data_lines.append(f"- {action} {entry_id}")

    # 3. [工具调用] - tooltraces 表 (最多 20 条)
    cursor.execute("""
        SELECT intent, fingerprint, tool_calls
        FROM tooltraces
        WHERE session_id = ?
        ORDER BY ts DESC
        LIMIT 20
    """, (session_id,))
    traces = cursor.fetchall()
    if traces:
        data_lines.append("[工具调用]")
        for intent, fingerprint, tool_calls in traces:
            data_lines.append(f"- {intent} | {fingerprint}")

    # 4. [弃答] - abstain_log 表 (最多 20 条)
    cursor.execute("""
        SELECT query, reason, subreason
        FROM abstain_log
        WHERE session_id = ?
        ORDER BY ts DESC
        LIMIT 20
    """, (session_id,))
    abstains = cursor.fetchall()
    if abstains:
        data_lines.append("[弃答]")
        for query, reason, subreason in abstains:
            data_lines.append(f"- {query} ({reason})")

    if not data_lines:
        return ""

    return "会话活动记录（{session_id}）:\n".format(session_id=session_id) + "\n".join(data_lines)


def harvest_one(orc: Any, ledger: SessionLedger, session_id: str, source: str = "auto_harvest") -> Dict[str, Any]:
    """
    处理单个会话的回写逻辑。
    复用 orc.harvest_session，不重写提炼逻辑。
    包含三层幂等检查与异常捕获。
    :param orc: Orchestrator 实例
    :param ledger: SessionLedger 实例
    :param session_id: 会话 ID
    :param source: 来源标识
    :return: 结果字典 {'ok': bool, 'reason': str, 'entry_id': str, ...}
    """
    if not session_id:
        return {"ok": False, "reason": "empty_session_id"}

    # 观测埋点：每次进入回写处理都计数（无论后续 already/success/fail），用独立 api 名不污染历史口径
    try:
        orc.record_api_call("harvest_run")
    except Exception:
        pass

    # 幂等检查 1: 是否已 harvested
    if ledger.already_harvested(session_id):
        ledger.mark(session_id, "harvested")
        return {"ok": True, "skipped": "already"}

    # 构建 transcript
    transcript = build_transcript(orc.store._conn, session_id)
    if not transcript:
        ledger.mark(session_id, "skipped")
        return {"ok": False, "reason": "empty_transcript"}

    # 执行回写
    try:
        result = orc.harvest_session(session_id, transcript, source=source, meta={"auto": True})
        
        # 根据结果状态落台账
        if result.state != "empty":
            ledger.mark(session_id, "harvested", entry_id=result.entry_id)
            return {"ok": True, "entry_id": result.entry_id, "state": result.state}
        else:
            ledger.mark(session_id, "skipped")
            return {"ok": False, "reason": "ingest_empty"}
    except Exception as e:
        # 异常捕获：释放状态，记录日志，返回失败
        ledger.release(session_id)
        print(f"[autoharvest] 失败：{e}")
        return {"ok": False, "reason": "error"}


def harvest_loop(orc: Any, ledger: SessionLedger, interval: int, idle_sec: int, batch: int) -> None:
    """
    后台扫描循环。
    永不退出，负责定期扫描空闲会话并触发回写。
    :param orc: Orchestrator 实例
    :param ledger: SessionLedger 实例
    :param interval: 扫描间隔 (秒)
    :param idle_sec: 空闲判定秒数
    :param batch: 每批处理数量
    """
    while True:
        try:
            now = time.time()
            idle_sessions = ledger.list_idle(now, idle_sec, batch)
            for sid in idle_sessions:
                if ledger.claim(sid, now):
                    harvest_one(orc, ledger, sid)
        except Exception as e:
            # 外层 try 包住整个循环体，异常不杀死线程
            print(f"[autoharvest] 扫描异常：{e}")
        time.sleep(interval)