# -*- coding: utf-8 -*-
"""
MolBase 飞轮反馈桥接模块 (flywheel_bridge.py)

功能说明：
本模块作为“薄接入”层，在反馈事件处理完成后，将强反馈（adopt/cite）转化为
“确认资产”（confirmed）的状态标记。它不重复触发进化逻辑，而是填补反馈→知识状态
转化的断点，使监控与召回能区分高价值已确认条目。

依赖：
- 仅使用 Python 标准库。
- 依赖外部模块：orchestrator (orc), store。
"""

import json
import time

# 常量定义
FEEDBACK_EVOLVE_THRESHOLD = 5
STRONG_ACTIONS = ("adopt", "cite")
ADOPT_VERIFY_MIN = 2


def is_strong_feedback(action: str) -> bool:
    """
    判断反馈动作是否为强反馈。

    Args:
        action: 反馈动作字符串。

    Returns:
        bool: 如果是 adopt 或 cite 返回 True，否则 False。
    """
    return action in STRONG_ACTIONS


def count_strong_for_entry(store, entry_id: str) -> int:
    """
    统计指定条目的强反馈次数。

    逻辑：
    - 查询 feedback_log 表中 entry_id 匹配且 action 为 adopt 或 cite 的记录数。
    - 使用参数化查询防止 SQL 注入。

    Args:
        store: 数据访问对象，需支持 execute 方法。
        entry_id: 条目唯一标识符。

    Returns:
        int: 强反馈累计次数。
    """
    cursor = store._conn.cursor()
    try:
        query = "SELECT COUNT(*) FROM feedback_log WHERE entry_id=? AND action IN ('adopt', 'cite')"
        cursor.execute(query, (entry_id,))
        result = cursor.fetchone()
        return result[0] if result else 0
    finally:
        cursor.close()


def promote_to_confirmed(store, entry_id: str) -> dict:
    """
    将条目升级为“确认资产”。

    逻辑：
    - 获取条目详情，若不存在则返回失败。
    - 检查 meta 是否已标记 confirmed，若是则跳过。
    - 调用 store.update_meta 更新 confirmed 标记及时间戳。

    Args:
        store: 数据访问对象。
        entry_id: 条目唯一标识符。

    Returns:
        dict: 包含 ok, confirmed, skipped (可选) 键的结果字典。
    """
    try:
        entry = store.get(entry_id)
        if entry is None:
            return {"ok": False, "reason": "not_found"}

        meta = dict(entry.meta or {})
        if meta.get("confirmed") is True:
            return {"ok": True, "skipped": "already"}

        patch = {"confirmed": True, "confirmed_at": time.time()}
        store.update_meta(entry_id, patch)
        return {"ok": True, "confirmed": True}
    except Exception:
        # 内部异常不抛出，确保不影响调用方
        return {"ok": False, "reason": "update_failed"}


def feedback_bridge(orc, entry_id, action, session_id, source) -> dict:
    """
    反馈事件桥接函数。

    逻辑：
    - 仅在强反馈（adopt/cite）且累计次数达到阈值时，调用 promote_to_confirmed。
    - 全程 try/except 包裹，确保异常不影响主反馈流程。
    - 不调用 evolve，依赖 orchestrator 内部的持久化计数机制。

    Args:
        orc: Orchestrator 实例。
        entry_id: 条目 ID。
        action: 反馈动作。
        session_id: 会话 ID。
        source: 来源标识。

    Returns:
        dict: 桥接结果状态。
    """
    try:
        if not is_strong_feedback(action):
            return {"ok": True, "bridged": False}

        strong_count = count_strong_for_entry(orc.store, entry_id)
        if strong_count >= ADOPT_VERIFY_MIN:
            result = promote_to_confirmed(orc.store, entry_id)
            return {"ok": True, "bridged": True, **result}

        return {"ok": True, "bridged": False}
    except Exception:
        return {"ok": True, "bridged": False}


def count_confirmed_assets(store) -> int:
    """统计被强反馈确认为资产的条目数（confirmed 标记为真）。"""
    try:
        cur = store._conn.cursor()
        cur.execute("SELECT meta FROM entries WHERE meta LIKE '%confirmed%'")
        count = 0
        for row in cur.fetchall():
            try:
                meta = json.loads(row[0])
                if isinstance(meta, dict) and meta.get("confirmed") is True:
                    count += 1
            except (ValueError, TypeError):
                continue
        return count
    except Exception:
        return 0
