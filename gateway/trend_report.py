"""
猫贝（MolBase）飞轮趋势报告生成脚本 (trend_report.py)。
用途：定时任务入口。读取 telemetry 埋点数据 + 采样 MolBase 库级指标，用【本地 27b 模型】
      (qwen3.6-27b-q3) 生成「飞轮是否在转 / 越用越精准趋势 / 下一步建议」三行结论，
      连同数据落盘为趋势报告（历史 JSONL + 最新 Markdown）。

硬约束：
  - 解读一律用本地 Ollama 27b（think:false），不调用任何外部/云端模型，不浪费外部 token。
  - 仅使用 Python 标准库（sqlite3 / json / urllib / time / os）。
  - 报告产物写入 ../monitor/ 目录（已在 .gitignore，历史数据含查询原文，不入库）。

用法：
    python trend_report.py [db_path]
    # db_path 可选，默认同目录 flywheel_telemetry.db
"""

import sys
import os
import time
import json
import urllib.request

# 允许直接运行与作为模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from telemetry import Telemetry
from inference import Inference
from config import OLLAMA_URL, REVIEW_MODEL, MOLBASE_URL
from dashboard import render as render_dashboard

# ---- 落盘路径（相对脚本上级目录的 monitor/）----
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "monitor"))
HISTORY_FILE = os.path.join(OUT_DIR, "trend_history.jsonl")
LATEST_FILE = os.path.join(OUT_DIR, "trend_latest.md")
DASHBOARD_FILE = os.path.join(OUT_DIR, "dashboard.html")

# 默认埋点库：网关运行目录（gateway/）下的 flywheel_telemetry.db（绝对路径，避免 cwd 相对路径找不到）
_DEFAULT_DB = os.path.join(_SCRIPT_DIR, "flywheel_telemetry.db")

# 27b 解读：只输出三行结论，prompt 精简、num_predict 收紧，省 token
SYSTEM_PROMPT = (
    "你是猫贝(MolBase)飞轮监测分析员。根据输入的数据摘要，只输出3行中文结论，"
    "每行一句、不要序号、不要重复数据、不要解释过程："
    "第1行判断飞轮是否在转；第2行判断越用越精准的趋势；第3行给出下一步建议。"
)
NUM_PREDICT = 256  # 三行结论足够，控制本地算力消耗

# 趋势桶最多喂给 27b 的数量，避免摘要过长
MAX_SERIES_BUCKETS = 12


def _fmt_ts(ts: float) -> str:
    """时间戳 → 月-日 时:分。"""
    return time.strftime("%m-%d %H:%M", time.localtime(ts))


def _sample_molbase():
    """采样 MolBase 库级指标（辅助，失败静默返回 None）。"""
    try:
        req = urllib.request.Request(MOLBASE_URL + "/metrics")
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        agg = data.get("aggregate", {}) or {}
        # 兼容多种字段名，缺失则记 None
        queries = agg.get("queries", agg.get("query_count", agg.get("total")))
        saved = agg.get("saved_ratio", agg.get("avg_saved_ratio"))
        return {"queries": queries, "saved_ratio": saved}
    except Exception:
        return None


def _build_summary(stats: dict, series: list, molbase) -> str:
    """把监测数据压成一段精简文本，喂给 27b 做解读。"""
    lines = []
    lines.append(
        "飞轮沉淀=%d 丢弃=%d 失败=%d 被复用条目=%d 复用率=%.1f%% 查询总数=%d" % (
            stats["flywheel_harvested"], stats["flywheel_discarded"],
            stats["flywheel_failed"], stats["flywheel_reused_entries"],
            stats["flywheel_reuse_rate"] * 100, stats["query_total"],
        )
    )
    if molbase and molbase.get("queries") is not None:
        saved = molbase.get("saved_ratio")
        saved_s = ("%.1f%%" % (saved * 100)) if isinstance(saved, (int, float)) else "未知"
        lines.append("库级指标 查询=%s 省token=%s" % (molbase["queries"], saved_s))
    if series:
        lines.append("时间趋势(桶):")
        for b in series[-MAX_SERIES_BUCKETS:]:
            lines.append(
                "%s 查询%d 均命中%.1f 省%.0f%% 置信%.2f 复用%d" % (
                    _fmt_ts(b["ts"]), b["queries"], b["avg_hits"],
                    b["avg_saved_ratio"] * 100, b["avg_confidence"],
                    b["flywheel_reuse_hits"],
                )
            )
    else:
        lines.append("时间趋势:暂无查询事件")
    return "\n".join(lines)


def _gen_insight(inf: Inference, summary: str) -> str:
    """用本地 27b 生成三行解读；失败时返回 None 由规则文案兜底。"""
    if inf is None:
        return None
    try:
        text = inf.chat(SYSTEM_PROMPT, summary, num_predict=NUM_PREDICT)
        text = (text or "").strip()
        return text or None
    except Exception as e:
        print("[trend_report] 27b 解读失败: %s" % e, file=sys.stderr)
        return None


def _rule_fallback(stats: dict) -> str:
    """27b 不可用时的规则兜底结论，明确标注来源。"""
    rate = stats["flywheel_reuse_rate"]
    harvested = stats["flywheel_harvested"]
    if harvested == 0:
        s1 = "飞轮尚未产生沉淀，暂无法证明价值"
    elif rate <= 0:
        s1 = "飞轮空转：有回写但无复用，等于纯代工"
    elif rate < 0.1:
        s1 = "飞轮弱转：复用率偏低"
    else:
        s1 = "飞轮在转：知识被真实复用"
    return "%s\n趋势待更多数据\n下一步建议：持续积累观测数据" % s1


def _rule_verdict(stats: dict) -> str:
    """复用 monitor_report 的判定口径，作为 27b 解读之外的确定性判定。"""
    harvested = stats["flywheel_harvested"]
    reused = stats["flywheel_reused_entries"]
    rate = stats["flywheel_reuse_rate"]
    if harvested == 0:
        return "飞轮尚未产生沉淀，无法证明价值"
    if reused == 0:
        return "飞轮空转：回写 %d 条但零复用，等于纯代工" % harvested
    return "飞轮在转：复用率 %.1f%%" % (rate * 100)


def _append_history(record: dict):
    """把本次记录追加到历史 JSONL。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_latest(record: dict):
    """把本次记录写成最新人读 Markdown。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    s = record["stats"]
    lines = []
    lines.append("# 猫贝（MolBase）飞轮趋势报告")
    lines.append("")
    lines.append("- 生成时间：%s" % _fmt_ts(record["ts"]))
    lines.append("- 解读来源：%s" % ("本地 27b（%s）" % REVIEW_MODEL if record["insight_source"] == "27b" else "规则兜底（27b 不可用）"))
    lines.append("")
    lines.append("## 一、飞轮闭环指标")
    lines.append("")
    lines.append("- 沉淀数：%d　丢弃数：%d　回写失败：%d" % (
        s["flywheel_harvested"], s["flywheel_discarded"], s["flywheel_failed"]))
    lines.append("- 被复用条目数：%d　复用总次数：%d" % (
        s["flywheel_reused_entries"], s["flywheel_reuse_hits"]))
    lines.append("- **飞轮复用率：%.1f%%**（查询总数 %d）" % (
        s["flywheel_reuse_rate"] * 100, s["query_total"]))
    lines.append("")
    lines.append("## 二、确定性判定")
    lines.append("")
    lines.append(_rule_verdict(s))
    lines.append("")
    lines.append("## 三、27b 解读")
    lines.append("")
    for ln in record["insight"].split("\n"):
        lines.append(ln if ln.strip() else "")
    lines.append("")
    lines.append("## 四、时间趋势")
    lines.append("")
    if record["series"]:
        lines.append("| 时间 | 查询数 | 均命中 | 均节省率 | 均置信度 | 飞轮复用次 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for b in record["series"]:
            lines.append("| %s | %d | %.2f | %.1f%% | %.3f | %d |" % (
                _fmt_ts(b["ts"]), b["queries"], b["avg_hits"],
                b["avg_saved_ratio"] * 100, b["avg_confidence"], b["flywheel_reuse_hits"]))
    else:
        lines.append("暂无查询事件，趋势待积累。")
    lines.append("")
    with open(LATEST_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    """采集 → 27b 解读 → 落盘 → 打印，返回 0/1。"""
    db_path = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_DB
    if not os.path.exists(db_path):
        print("[trend_report] 埋点库不存在：%s（数据积累中，跳过本次采样）" % db_path)
        return 1

    tele = Telemetry(db_path)
    stats = tele.stats()
    series = tele.series()
    molbase = _sample_molbase()
    summary = _build_summary(stats, series, molbase)

    # 用本地 27b 生成解读（不调用外部模型，不浪费外部 token）
    inf = Inference(OLLAMA_URL, REVIEW_MODEL)
    insight = _gen_insight(inf, summary)
    if insight:
        insight_source = "27b"
    else:
        insight = _rule_fallback(stats)
        insight_source = "rule"

    record = {
        "ts": time.time(),
        "stats": stats,
        "series": series,
        "molbase": molbase,
        "insight": insight,
        "insight_source": insight_source,
    }
    _append_history(record)
    _write_latest(record)
    # 生成趋势监控大屏（自包含 HTML，打开即看，无需联网）
    with open(DASHBOARD_FILE, "w", encoding="utf-8") as f:
        f.write(render_dashboard(record))

    print("[trend_report] 采样完成（%s）" % _fmt_ts(record["ts"]))
    print("  复用率: %.1f%% | 解读来源: %s" % (stats["flywheel_reuse_rate"] * 100, insight_source))
    print("  结论:\n" + "\n".join("    " + ln for ln in insight.split("\n")))
    print("  大屏: %s" % DASHBOARD_FILE)
    print("  数据存储: %s" % HISTORY_FILE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
