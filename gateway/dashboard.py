"""
猫贝（MolBase）飞轮趋势监控大屏生成模块 (dashboard.py)。
用途：把一次采样的监测记录渲染成【自包含 HTML 大屏】（零 CDN、零外部依赖），
      打开即可查看飞轮复用率、越用越精准趋势（置信度/节省率/复用次数）与 27b 解读。
约束：仅用 Python 标准库生成，HTML 内嵌数据 + 原生 JS 渲染 SVG 折线图，离线可用。

用法（供 trend_report.py 调用）：
    from dashboard import render
    html = render(record)   # record 含 ts/stats/series/molbase/insight/insight_source
"""

import os
import json
import time

# 复核模型名（用于大屏标注解读来源）
from config import REVIEW_MODEL


def _fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _build_payload(record: dict) -> dict:
    """把监测记录压成前端友好的 JSON payload。"""
    stats = record["stats"]
    series = record["series"]
    molbase = record.get("molbase") or {}

    # 省 token%：优先库级指标，否则取时间桶平均节省率
    saved = molbase.get("saved_ratio")
    if not isinstance(saved, (int, float)):
        vals = [b["avg_saved_ratio"] for b in series if b.get("avg_saved_ratio")]
        saved = (sum(vals) / len(vals)) if vals else None

    series_out = [
        {
            "label": time.strftime("%m-%d\n%H:%M", time.localtime(b["ts"])),
            "confidence": b["avg_confidence"],
            "saved": round(b["avg_saved_ratio"] * 100, 1),
            "reuse": b["flywheel_reuse_hits"],
            "queries": b["queries"],
        }
        for b in series
    ]

    return {
        "updated": _fmt_ts(record["ts"]),
        "source": ("本地 27b（%s）" % REVIEW_MODEL) if record.get("insight_source") == "27b" else "规则兜底（27b 不可用）",
        "reuse_rate": round(stats["flywheel_reuse_rate"] * 100, 1),
        "harvested": stats["flywheel_harvested"],
        "discarded": stats["flywheel_discarded"],
        "reused_entries": stats["flywheel_reused_entries"],
        "reuse_hits": stats["flywheel_reuse_hits"],
        "query_total": stats["query_total"],
        "saved": round(saved * 100, 1) if isinstance(saved, (int, float)) else None,
        "insight": [ln for ln in record["insight"].split("\n") if ln.strip()],
        "series": series_out,
    }


_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>猫贝 · 飞轮趋势监控大屏</title>
<style>
  :root{
    --bg:#0b0f1a; --card:#121826; --line:#1e2638;
    --tx:#e5e7eb; --sub:#8a94a6;
    --cyan:#22d3ee; --green:#34d399; --amber:#f59e0b; --purple:#a78bfa;
  }
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--tx);font-family:"Segoe UI","Microsoft YaHei",sans-serif;
       min-height:100vh;padding:24px;}
  .head{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;
        border-bottom:1px solid var(--line);padding-bottom:16px;margin-bottom:20px;}
  .head h1{font-size:26px;font-weight:700;letter-spacing:1px;}
  .head h1 span{color:var(--cyan);}
  .head .meta{color:var(--sub);font-size:13px;}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:20px;}
  .kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;}
  .kpi .v{font-size:30px;font-weight:700;line-height:1.1;}
  .kpi .k{color:var(--sub);font-size:12px;margin-top:6px;}
  .kpi.hero{border-color:var(--cyan);}
  .kpi.hero .v{color:var(--cyan);}
  .insight{background:linear-gradient(135deg,#0f1b2d,#121826);border:1px solid var(--line);
           border-radius:12px;padding:18px;margin-bottom:20px;}
  .insight .t{color:var(--sub);font-size:12px;margin-bottom:10px;}
  .insight .line{font-size:17px;line-height:1.9;color:var(--tx);}
  .insight .line::before{content:"· ";color:var(--cyan);font-weight:700;}
  .charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-bottom:20px;}
  .chart{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;}
  .chart .t{font-size:13px;color:var(--sub);margin-bottom:8px;}
  .chart svg{width:100%;height:auto;display:block;}
  table{width:100%;border-collapse:collapse;background:var(--card);border-radius:12px;overflow:hidden;
        border:1px solid var(--line);}
  th,td{padding:10px 12px;text-align:right;font-size:13px;border-bottom:1px solid var(--line);}
  th{background:#0f1626;color:var(--sub);font-weight:600;}
  th:first-child,td:first-child{text-align:left;}
  tr:last-child td{border-bottom:none;}
  .foot{color:var(--sub);font-size:12px;margin-top:16px;text-align:center;}
</style>
</head>
<body>
  <div class="head">
    <h1>猫贝 <span>MolBase</span> · 飞轮趋势监控大屏</h1>
    <div class="meta">更新时间：<b id="updated"></b>　解读来源：<b id="source"></b></div>
  </div>

  <div class="kpis">
    <div class="kpi hero"><div class="v" id="k-reuse">--</div><div class="k">飞轮复用率（核心）</div></div>
    <div class="kpi"><div class="v" id="k-harvest">--</div><div class="k">知识沉淀数</div></div>
    <div class="kpi"><div class="v" id="k-reused">--</div><div class="k">被复用条目</div></div>
    <div class="kpi"><div class="v" id="k-query">--</div><div class="k">查询总数</div></div>
    <div class="kpi"><div class="v" id="k-saved">--</div><div class="k">省 token</div></div>
  </div>

  <div class="insight">
    <div class="t">27b 解读 · 飞轮是否在转 / 越用越精准趋势 / 下一步建议</div>
    <div id="insight"></div>
  </div>

  <div class="charts">
    <div class="chart"><div class="t">平均置信度趋势（越用越准信号）</div><svg id="c-conf" viewBox="0 0 560 200"></svg></div>
    <div class="chart"><div class="t">平均节省率趋势（%）</div><svg id="c-saved" viewBox="0 0 560 200"></svg></div>
    <div class="chart"><div class="t">飞轮复用次数趋势（次/桶）</div><svg id="c-reuse" viewBox="0 0 560 200"></svg></div>
  </div>

  <table>
    <thead><tr><th>时间</th><th>查询数</th><th>均命中</th><th>均节省率</th><th>均置信度</th><th>复用次</th></tr></thead>
    <tbody id="tbody"></tbody>
  </table>

  <div class="foot">数据来源：本地 telemetry 埋点库 + 本地 27b 解读 · 打开即看，无需联网</div>

<script>
const DATA = __DATA__;

document.getElementById("updated").textContent = DATA.updated;
document.getElementById("source").textContent = DATA.source;
document.getElementById("k-reuse").textContent = DATA.reuse_rate + "%";
document.getElementById("k-harvest").textContent = DATA.harvested;
document.getElementById("k-reused").textContent = DATA.reused_entries;
document.getElementById("k-query").textContent = DATA.query_total;
document.getElementById("k-saved").textContent = (DATA.saved==null?"--":(DATA.saved+"%"));

const insightEl = document.getElementById("insight");
insightEl.innerHTML = DATA.insight.map(l => '<div class="line">'+esc(l)+'</div>').join("");

function esc(s){ return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }

function drawChart(id, data, color, unit){
  const svg = document.getElementById(id);
  const W=560, H=200, padL=46, padR=14, padT=16, padB=30;
  if(!data || data.length===0){
    svg.innerHTML = '<text x="'+(W/2)+'" y="'+(H/2)+'" text-anchor="middle" fill="#5a6478" font-size="14">暂无数据</text>';
    return;
  }
  const vals = data.map(d=>d.y);
  let mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals);
  if(mn===mx){ mn = mn===0 ? -1 : mn*0.8; mx = mx===0 ? 1 : mx*1.2; }
  const x = i => data.length===1 ? (padL+(W-padL-padR)/2) : (padL + i*(W-padL-padR)/(data.length-1));
  const y = v => padT + (1-(v-mn)/(mx-mn))*(H-padT-padB);
  let html = "";
  for(let g=0; g<=4; g++){
    const vv = mn + (mx-mn)*g/4, yy = y(vv);
    html += '<line x1="'+padL+'" y1="'+yy.toFixed(1)+'" x2="'+(W-padR)+'" y2="'+yy.toFixed(1)+'" stroke="#1e2638" stroke-width="1"/>';
    html += '<text x="'+(padL-6)+'" y="'+(yy+4).toFixed(1)+'" text-anchor="end" fill="#8a94a6" font-size="11">'+fmt(vv,unit)+'</text>';
  }
  const d = data.map((p,i)=>(i===0?"M":"L")+x(i).toFixed(1)+" "+y(p.y).toFixed(1)).join(" ");
  html += '<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="2.2" stroke-linejoin="round"/>';
  data.forEach((p,i)=>{
    html += '<circle cx="'+x(i).toFixed(1)+'" cy="'+y(p.y).toFixed(1)+'" r="3.4" fill="'+color+'"/>';
  });
  const step = data.length<=10 ? 1 : Math.ceil(data.length/10);
  data.forEach((p,i)=>{
    if(i%step===0){
      html += '<text x="'+x(i).toFixed(1)+'" y="'+(H-8)+'" text-anchor="middle" fill="#8a94a6" font-size="10">'+p.label.split("\\n")[1]+'</text>';
    }
  });
  svg.innerHTML = html;
}
function fmt(v, unit){
  if(unit==="pct") return (Math.round(v*10)/10)+"%";
  if(unit==="int") return String(Math.round(v));
  return (Math.round(v*100)/100).toFixed(2);
}

drawChart("c-conf",  DATA.series.map(s=>({label:s.label, y:s.confidence})), "#22d3ee", "f");
drawChart("c-saved", DATA.series.map(s=>({label:s.label, y:s.saved})),      "#34d399", "pct");
drawChart("c-reuse", DATA.series.map(s=>({label:s.label, y:s.reuse})),      "#f59e0b", "int");

const tb = document.getElementById("tbody");
if(DATA.series.length===0){
  tb.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#5a6478">暂无查询事件，趋势待积累</td></tr>';
}else{
  tb.innerHTML = DATA.series.map(s=>
    '<tr><td>'+esc(s.label.replace("\\n"," "))+'</td><td>'+s.queries+'</td><td>'+
    '--</td><td>'+s.saved+'%</td><td>'+s.confidence.toFixed(3)+'</td><td>'+s.reuse+'</td></tr>'
  ).join("");
}
</script>
</body>
</html>
"""


def render(record: dict) -> str:
    """把监测记录渲染成自包含 HTML 大屏字符串。"""
    payload = _build_payload(record)
    return _HTML.replace("__DATA__", json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    # 供调试：用一条假记录渲染大屏，验证模板可出 HTML
    demo = {
        "ts": time.time(),
        "stats": {
            "flywheel_harvested": 3, "flywheel_discarded": 1, "flywheel_failed": 0,
            "flywheel_reused_entries": 2, "flywheel_reuse_hits": 5,
            "flywheel_reuse_rate": 0.667, "query_total": 12,
        },
        "series": [
            {"ts": time.time() - 7200, "queries": 4, "avg_hits": 3.1, "avg_saved_ratio": 0.90, "avg_confidence": 0.82, "flywheel_reuse_hits": 1},
            {"ts": time.time() - 3600, "queries": 5, "avg_hits": 3.5, "avg_saved_ratio": 0.92, "avg_confidence": 0.86, "flywheel_reuse_hits": 2},
            {"ts": time.time(), "queries": 3, "avg_hits": 4.0, "avg_saved_ratio": 0.93, "avg_confidence": 0.90, "flywheel_reuse_hits": 2},
        ],
        "molbase": {"queries": 490, "saved_ratio": 0.921},
        "insight": "飞轮在转：复用率 66.7%\n越用越精准：置信度呈上升趋势\n下一步建议：持续积累数据验证",
        "insight_source": "27b",
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "monitor", "dashboard.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(render(demo))
    print("demo dashboard ->", os.path.abspath(out))
