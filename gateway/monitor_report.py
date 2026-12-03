"""
飞轮监测分析脚本 (monitor_report.py)。
用途：读取 telemetry 埋点库，输出「飞轮健康度」报告，用真实、可区分的数据回答：
      1) 飞轮到底转没转（复用率 > 0 才算转）；
      2) 是否越用越精准（置信度 / 节省率 / 复用次数随时间的趋势）。
约束：仅使用 Python 标准库。

用法：
    python monitor_report.py [db_path]
    # db_path 可选，默认同目录 flywheel_telemetry.db
"""

import sys
import os
import time

# 允许直接运行与作为模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from telemetry import Telemetry


def _fmt_ts(ts: float) -> str:
    """把时间戳格式化为可读的月-日 时:分。"""
    return time.strftime("%m-%d %H:%M", time.localtime(ts))


def _verdict(stats: dict) -> str:
    """根据健康度指标判定飞轮状态，返回结论文本。"""
    harvested = stats["flywheel_harvested"]
    reuse_rate = stats["flywheel_reuse_rate"]
    reused = stats["flywheel_reused_entries"]

    if harvested == 0:
        return "飞轮尚未产生任何沉淀（harvested=0）。当前无法证明价值，需等待真实会话结束触发回写后再观测。"
    if reused == 0:
        return "飞轮空转：已回写 %d 条知识，但没有任何一条被后续查询命中复用（复用率 0%%）。这等于纯代工，知识没有真实沉淀，需排查召回/去重/相关性。" % harvested
    if reuse_rate < 0.1:
        return "飞轮弱转：复用率 %.1f%%，回写的知识仅有少量被复用。有价值但未形成「越用越顺手」的正循环。" % (reuse_rate * 100)
    return "飞轮在转：复用率 %.1f%%，回写的知识被真实复用。若该值随使用持续上升，则证明「越用越精准」成立。" % (reuse_rate * 100)


def main() -> int:
    """读取埋点库并打印飞轮健康度报告。"""
    db_path = sys.argv[1] if len(sys.argv) > 1 else Telemetry.DEFAULT_DB
    if not os.path.exists(db_path):
        print("埋点库不存在：%s\n请先启动网关并跑若干次 /query 与 /session/end。" % db_path)
        return 1

    tele = Telemetry(db_path)
    stats = tele.stats()
    series = tele.series()

    print("=" * 64)
    print("猫贝（MolBase）飞轮健康度报告")
    print("数据来源：%s" % os.path.abspath(db_path))
    print("=" * 64)

    # 一、飞轮闭环指标
    print("\n【一】飞轮闭环指标（可区分：飞轮条目 vs 种子条目）")
    print("  飞轮沉淀数（harvested）: %d" % stats["flywheel_harvested"])
    print("  飞轮丢弃数（discarded）: %d" % stats["flywheel_discarded"])
    print("  飞轮回写失败（ingest_failed）: %d" % stats["flywheel_failed"])
    print("  被复用飞轮条目数（去重）: %d" % stats["flywheel_reused_entries"])
    print("  飞轮复用总次数: %d" % stats["flywheel_reuse_hits"])
    print("  >>> 飞轮复用率: %.1f%%" % (stats["flywheel_reuse_rate"] * 100))
    print("  查询总数: %d" % stats["query_total"])

    # 二、判定结论
    print("\n【二】判定结论")
    print("  " + _verdict(stats))

    # 三、时间趋势（越用越精准曲线）
    if series:
        print("\n【三】时间趋势（越用越精准曲线）")
        print("  %-14s %8s %8s %10s %10s %10s" % (
            "时间", "查询数", "均命中", "均节省率", "均置信度", "飞轮复用次"))
        for b in series:
            print("  %-14s %8d %8.2f %9.1f%% %10.3f %10d" % (
                _fmt_ts(b["ts"]), b["queries"], b["avg_hits"],
                b["avg_saved_ratio"] * 100, b["avg_confidence"], b["flywheel_reuse_hits"]))
        # 趋势判定：置信度是否上升
        confs = [b["avg_confidence"] for b in series if b["avg_confidence"] > 0]
        if len(confs) >= 2 and confs[-1] > confs[0]:
            print("  >>> 平均置信度随时间上升（%.3f → %.3f）：知识库在变精准的迹象。" % (confs[0], confs[-1]))
        elif len(confs) >= 2:
            print("  >>> 平均置信度尚未上升（%.3f → %.3f）：越用越精准的趋势暂未显现，需更多数据。" % (confs[0], confs[-1]))
    else:
        print("\n【三】时间趋势：暂无查询事件，趋势曲线待积累数据后生成。")

    print("\n" + "=" * 64)
    print("备注：复用率 = 被后续查询命中过的飞轮条目数 / 飞轮沉淀条目数。")
    print("      这是区分「smart（真实沉淀）」与「代工（回写即弃）」的核心指标。")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
