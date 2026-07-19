#!/usr/bin/env python3
"""Build offline benchmark_viewer.html (no server / port forward needed)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Reuse scan logic from server.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from server import (  # noqa: E402
    EVAL_ROOT,
    POLICY_DIRS,
    TASK_LABELS,
    _ckpt_meta,
    _ckpt_sort_key,
    _list_checkpoints,
    _list_tasks,
    _read_summary,
    _scan_episodes,
)

OUTPUT_NAME = "benchmark_viewer.html"
TASK_ORDER = [
    "move_playingcard_away",
    "place_object_stand",
    "turn_switch",
]


def _episodes_for_static(ckpt_dir: Path, task: str) -> list[dict]:
    eps = []
    for ep in _scan_episodes(ckpt_dir, task):
        rel = ep["url"].replace("/media/", "")
        eps.append(
            {
                "seed": ep["seed"],
                "outcome": ep["outcome"],
                "filename": ep["filename"],
                "rel": rel,
            }
        )
    return eps


def collect() -> dict:
    policies: dict = {}
    for policy_key in POLICY_DIRS:
        ckpts = _list_checkpoints(policy_key)
        episodes: dict[str, list] = {}
        for ckpt in ckpts:
            label = ckpt["label"]
            ckpt_dir = EVAL_ROOT / POLICY_DIRS[policy_key] / label
            for task in _list_tasks(ckpt_dir, _read_summary(ckpt_dir)):
                key = f"{policy_key}|{label}|{task}"
                episodes[key] = _episodes_for_static(ckpt_dir, task)
        policies[policy_key] = {"checkpoints": ckpts, "episodes": episodes}
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "eval_root": str(EVAL_ROOT),
        "html_dir": str(EVAL_ROOT),
        "task_labels": TASK_LABELS,
        "task_order": TASK_ORDER,
        "policies": policies,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>RoboTwin Benchmark (Offline)</title>
<style>
:root{--bg:#0f1117;--surface:#1a1d27;--surface2:#242836;--border:#333848;--text:#e8eaf0;--muted:#9aa3b5;--accent:#5b8def;--ok:#3ecf8e;--bad:#f07178;--warn:#e6b450}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}
header{padding:18px 22px;border-bottom:1px solid var(--border);background:var(--surface);position:sticky;top:0;z-index:5}
h1{margin:0 0 4px;font-size:21px}h2{margin:0 0 12px;font-size:16px}
.sub{color:var(--muted);font-size:12px}.warn{color:var(--warn);font-size:12px;margin-top:8px}
main{padding:18px 22px 36px;max-width:1400px;margin:0 auto}
section{margin-top:18px;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;margin-top:12px}
.seg{display:inline-flex;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.seg button{border:0;background:transparent;color:var(--muted);padding:7px 14px;cursor:pointer;font-size:13px}
.seg button.on{background:var(--accent);color:#fff}
label{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:3px}
select{background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px 9px;min-width:180px;font-size:13px}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{border:1px solid var(--border);padding:7px 8px;text-align:center}
th:first-child,td:first-child{text-align:left}th{background:var(--surface2);color:var(--muted)}
.cell{border-radius:4px;padding:2px 6px;display:inline-block;min-width:48px}
.c0{background:#3a2024;color:#f5a8ad}.c1{background:#3a3020;color:#e6c878}.c2{background:#203528;color:#7ddea0}.c3{background:#1a3d2a;color:#3ecf8e}
.na{color:var(--muted)}.flag{font-size:10px;color:var(--warn);margin-left:3px}
.chart{display:grid;gap:8px;margin-top:12px}.chart-row{display:grid;grid-template-columns:130px 1fr 50px;gap:8px;align-items:center;font-size:12px}
.bar-track{height:20px;background:var(--surface2);border-radius:4px;overflow:hidden;display:flex}
.bar-seg{height:100%}.b1{background:#5b8def}.b2{background:#a78bfa}.b3{background:#3ecf8e}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.stat{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:8px 12px;min-width:100px}
.stat .v{font-size:20px;font-weight:700}.stat .l{font-size:11px;color:var(--muted)}
.detail{display:grid;grid-template-columns:1fr 340px;gap:14px}
@media(max-width:960px){.detail{grid-template-columns:1fr}}
.eps{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;max-height:480px;overflow:auto}
.ep{border:1px solid var(--border);border-radius:8px;padding:8px;cursor:pointer;background:var(--surface2)}
.ep.on{border-color:var(--accent)}.ep .s{font-weight:600;font-size:13px}.ep .o{font-size:11px;margin-top:3px}
.ep .o.succ{color:var(--ok)}.ep .o.fail{color:var(--bad)}
.player{background:#000;border:1px solid var(--border);border-radius:8px;overflow:hidden}
video{width:100%;display:block;background:#000;min-height:200px}
.pmeta{padding:10px;font-size:12px;color:var(--muted);border-top:1px solid var(--border);background:var(--surface2);word-break:break-all}
.path{font-family:monospace;font-size:11px;color:var(--muted);margin-top:6px}
</style>
</head>
<body>
<header>
  <h1>RoboTwin Benchmark (Offline HTML)</h1>
  <div class="sub">生成时间: __GENERATED_AT__ · 数据目录: __EVAL_ROOT__</div>
  <div class="warn">请用浏览器直接打开本文件（file://）。HTML 必须与 eval_result 子目录在同一文件夹内，视频才能播放。</div>
  <div class="toolbar">
    <div class="seg" id="policySeg">
      <button data-p="DP" class="on">DP</button>
      <button data-p="Dual">Dual</button>
    </div>
    <label>Checkpoint<select id="ckpt"></select></label>
    <label>Task<select id="task"></select></label>
    <label>Episode<select id="ep"></select></label>
  </div>
</header>
<main>
<section><h2>全部 Checkpoint 对比</h2><div style="overflow:auto"><table id="heat"><thead></thead><tbody></tbody></table></div><div class="chart" id="chart"></div></section>
<section><h2>样本回放</h2><div class="stats" id="stats"></div><div class="detail"><div class="eps" id="eps"></div><div><div class="player"><video id="vid" controls playsinline></video><div class="pmeta" id="pmeta">选择 episode</div><div class="path" id="path"></div></div></div></div></section>
</main>
<script>
const DATA = __DATA_JSON__;
const TASK_ORDER = DATA.task_order;
const TASK_SHORT = {move_playingcard_away:"Playingcard",place_object_stand:"Place Stand",turn_switch:"Turn Switch"};
let policy="DP", ckpt="", task="", ep=null;

function $(id){return document.getElementById(id)}
function cls(r){if(r==null||isNaN(r))return"na";const p=Math.round(r*100);return p===0?"c0":p<40?"c1":p<70?"c2":"c3"}
function pct(r){return r==null||isNaN(r)?"—":Math.round(r*100)+"%"}
function ckpts(){return (DATA.policies[policy]||{}).checkpoints||[]}
function episodes(key){return ((DATA.policies[policy]||{}).episodes||{})[key]||[]}

function renderOverview(){
  const list=ckpts(), thead=$("heat").tHead, tbody=$("heat").tBodies[0];
  thead.innerHTML=""; tbody.innerHTML="";
  const hr=document.createElement("tr");
  hr.innerHTML="<th>Task</th>"+list.map(c=>`<th>${c.label}${(c.flags||[]).map(f=>`<span class="flag">${f}</span>`).join("")}</th>`).join("")+"<th>Avg</th>";
  thead.appendChild(hr);
  for(const t of TASK_ORDER){
    const tr=document.createElement("tr");
    const lab=DATA.task_labels[t]||TASK_SHORT[t]||t;
    let sum=0,n=0;
    const cells=list.map(c=>{
      const x=(c.tasks||{})[t];
      if(!x||!x.episodes) return '<td class="na">—</td>';
      sum+=x.success_rate;n++;
      const star=x.complete===false?"*":"";
      return `<td><span class="cell ${cls(x.success_rate)}">${x.success_count}/${x.episodes}${star}</span><br><span class="na">${pct(x.success_rate)}</span></td>`;
    }).join("");
    tr.innerHTML=`<td>${lab}</td>${cells}<td><b>${pct(n?sum/n:null)}</b></td>`;
    tbody.appendChild(tr);
  }
  const ar=document.createElement("tr");
  ar.innerHTML="<td><b>Checkpoint Avg</b></td>"+list.map(c=>`<td><b>${pct(c.avg_success_rate)}</b></td>`).join("")+"<td></td>";
  tbody.appendChild(ar);
  const ch=$("chart"); ch.innerHTML="";
  for(const c of list){
    const row=document.createElement("div"); row.className="chart-row";
    const segs=TASK_ORDER.map((t,i)=>{
      const x=(c.tasks||{})[t];
      const w=x&&x.episodes?(x.success_rate*100/3):0;
      return `<div class="bar-seg b${i+1}" style="width:${w}%" title="${TASK_SHORT[t]}: ${pct(x?.success_rate)}"></div>`;
    }).join("");
    row.innerHTML=`<div>${c.label}</div><div class="bar-track">${segs}</div><div>${pct(c.avg_success_rate)}</div>`;
    ch.appendChild(row);
  }
}

function fillCkpt(){
  const sel=$("ckpt"), list=ckpts();
  sel.innerHTML=list.map(c=>`<option value="${c.label}">${c.label}${(c.flags||[]).length?" ["+c.flags.join(",")+"]":""}</option>`).join("");
  if(!list.find(c=>c.label===ckpt)) ckpt=list.length?list[list.length-1].label:"";
  sel.value=ckpt;
}

function fillTask(){
  const meta=ckpts().find(c=>c.label===ckpt), sel=$("task");
  const tasks=TASK_ORDER.filter(t=>meta&&meta.tasks&&meta.tasks[t]);
  if(!tasks.includes(task)) task=tasks[0]||"";
  sel.innerHTML=tasks.map(t=>`<option value="${t}">${DATA.task_labels[t]||t}</option>`).join("");
  sel.value=task;
}

function fillEp(){
  const key=`${policy}|${ckpt}|${task}`, list=episodes(key), sel=$("ep");
  if(!list.find(e=>e.seed===(ep&&ep.seed))) ep=list[0]||null;
  sel.innerHTML=list.map(e=>`<option value="${e.seed}">seed ${e.seed} (${e.outcome})</option>`).join("");
  if(ep) sel.value=String(ep.seed);
  const meta=(ckpts().find(c=>c.label===ckpt)||{}).tasks?.[task];
  const st=$("stats");
  if(!meta){st.innerHTML="";return}
  st.innerHTML=`<div class="stat"><div class="v">${pct(meta.success_rate)}</div><div class="l">成功率</div></div><div class="stat"><div class="v">${meta.success_count}/${meta.episodes}</div><div class="l">成功/总数</div></div><div class="stat"><div class="v">${ckpt}</div><div class="l">Checkpoint</div></div><div class="stat"><div class="v">${policy}</div><div class="l">Policy</div></div>`;
  const grid=$("eps"); grid.innerHTML="";
  for(const e of list){
    const d=document.createElement("div");
    d.className="ep"+(ep&&ep.seed===e.seed?" on":"");
    d.innerHTML=`<div class="s">seed ${e.seed}</div><div class="o ${e.outcome}">${e.outcome.toUpperCase()}</div>`;
    d.onclick=()=>{ep=e;$("ep").value=String(e.seed);fillEp();play()};
    grid.appendChild(d);
  }
  play();
}

function play(){
  const v=$("vid"), m=$("pmeta"), p=$("path");
  if(!ep){v.removeAttribute("src");m.textContent="选择 episode";p.textContent="";return}
  const src=ep.rel;
  v.src=src; v.load();
  const tl=DATA.task_labels[task]||task;
  m.textContent=`${policy} / ${ckpt} / ${tl} / seed ${ep.seed} / ${ep.outcome}`;
  p.textContent="视频路径: "+src;
}

$("policySeg").onclick=e=>{
  const b=e.target.closest("button[data-p]"); if(!b) return;
  document.querySelectorAll("#policySeg button").forEach(x=>x.classList.remove("on"));
  b.classList.add("on"); policy=b.dataset.p; ckpt=""; task=""; renderOverview(); fillCkpt(); fillTask(); fillEp();
};
$("ckpt").onchange=()=>{ckpt=$("ckpt").value;fillTask();fillEp()};
$("task").onchange=()=>{task=$("task").value;fillEp()};
$("ep").onchange=()=>{const s=Number($("ep").value);ep=episodes(`${policy}|${ckpt}|${task}`).find(x=>x.seed===s)||null;fillEp()};

renderOverview(); fillCkpt(); fillTask(); fillEp();
</script>
</body>
</html>
"""


def build(out_path: Path) -> None:
    data = collect()
    html = (
        HTML_TEMPLATE.replace("__GENERATED_AT__", data["generated_at"])
        .replace("__EVAL_ROOT__", data["eval_root"])
        .replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False))
    )
    out_path.write_text(html, encoding="utf-8")
    print(f"[build_static] wrote {out_path} ({out_path.stat().st_size // 1024} KB)")


def main() -> None:
    out = EVAL_ROOT / OUTPUT_NAME
    build(out)
    alt = Path("/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex/RoboTwin/eval_result") / OUTPUT_NAME
    if alt.parent.is_dir() and alt.resolve() != out.resolve():
        build(alt)


if __name__ == "__main__":
    main()
