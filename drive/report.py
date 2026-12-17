"""Build a self-contained RoadLab report from local episode logs."""
import csv
import json
import math
import os
import re
import shlex
from collections import deque
from html import escape
from itertools import groupby
from pathlib import Path

from .io_utils import read_json, save_text
from .task import BACKENDS, POLICIES, STAGES


BACKEND_NAMES = {"fast": "Fast · 运动学仿真", "airsim": "AirSim"}
STAGE_NAMES = {"basics": "基础驾驶", "traffic": "单车避障", "challenge": "双车避障"}


def _read(path):
    valid, skipped = [], 0
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    if (row["backend"] not in BACKENDS or row["stage"] not in STAGES
                            or row["policy"] not in POLICIES):
                        raise ValueError
                    for key in ("step", "seed", "steps"):
                        row[key] = int(row[key])
                    for key in ("success", "collision", "offroad", "timeout",
                                "return", "completion", "mean_speed_kmh"):
                        row[key] = float(row[key])
                        if not math.isfinite(row[key]):
                            raise ValueError
                    if not 0 <= row["completion"] <= 1 or any(
                            row[k] not in (0, 1) for k in ("success", "collision", "offroad", "timeout")):
                        raise ValueError
                except (KeyError, TypeError, ValueError):
                    skipped += 1
                else:
                    valid.append(row)
    return valid, skipped


def _series(rows):
    """Keep rolling windows inside one continuous training stage."""
    groups = []
    for (backend, policy, stage), items in groupby(
            rows, lambda r: (r["backend"], r["policy"], r["stage"])):
        points = []
        window = deque(maxlen=50)
        for row in items:
            window.append(row)
            values = [round(sum(r[k] for r in window) / len(window), 5)
                      for k in ("success", "collision", "return", "completion")]
            points.append([row["step"], *values])
        label = f"{STAGE_NAMES[stage]} · {policy.upper()} · {BACKEND_NAMES[backend]}"
        groups.append({"label": label, "points": points})
    return groups


def _comparison(rows):
    by_policy = {}
    for row in rows:
        by_policy.setdefault(row["policy"], {})[row["seed"]] = row
    seeds = set.intersection(*(set(group) for group in by_policy.values()))
    counts = "　".join(f"{name.upper()} {len(group)}" for name, group in by_policy.items())
    html = f'<p>各策略有效种子数　{counts}。同策略同种子取最后一条记录。</p>'
    if seeds:
        html += f"""<p>仅比较共同的 <b>{len(seeds)}</b> 个种子。单独评测某个策略时使用该策略全部有效种子。</p>
        <div class="scroll"><table><thead><tr><th>策略</th><th>成功率</th><th>碰撞率</th>
        <th>越界率</th><th>超时率</th><th>路线完成度</th><th>平均回报</th><th>均速 km/h</th>
        </tr></thead><tbody>"""
        for policy, group in by_policy.items():
            def avg(key):
                return sum(group[s][key] for s in seeds) / len(seeds)

            html += f"""<tr><th>{policy.upper()}</th>
            <td class="good">{avg('success'):.1%}</td><td class="bad">{avg('collision'):.1%}</td>
            <td>{avg('offroad'):.1%}</td><td>{avg('timeout'):.1%}</td>
            <td>{avg('completion'):.1%}</td><td>{avg('return'):.2f}</td>
            <td>{avg('mean_speed_kmh'):.1f}</td></tr>"""
        html += "</tbody></table></div>"
    else:
        html += '<p class="notice">策略之间没有共同种子，无法做配对比较。</p>'
    failures = [r for group in by_policy.values() for r in group.values() if not r["success"]]
    return html, failures


def _failures(rows, run_dir, checkpoint):
    if not rows:
        return '<p>有效评测记录中没有失败回合。</p>'
    path = run_dir.as_posix()
    if os.name == "nt" and re.search(r"[^a-zA-Z0-9._:/-]", path):
        quoted = "'" + path.replace("'", "''") + "'"  # PowerShell
    else:
        quoted = shlex.quote(path)
    policies = sorted({r["policy"] for r in rows})
    options = "".join(f'<option value="{p}">{p.upper()}</option>' for p in policies)
    html = [f"""<div class="failures"><div class="row"><h3>失败回放 · {len(rows)} 回合</h3>
    <select aria-label="筛选失败策略"><option value="">全部策略</option>{options}</select></div>
    <p>包含配对集合以外的种子。使用相同的环境和模型文件复现，复制后在项目根目录运行。</p>
    <div class="scroll cases"><table><thead><tr><th>策略</th><th>种子</th><th>原因</th>
    <th>路线完成度</th><th>复现命令</th></tr></thead><tbody>"""]
    for row in sorted(rows, key=lambda r: (r["policy"], r["seed"])):
        why = "、".join(label for k, label in
                       (("collision", "碰撞"), ("offroad", "越界"), ("timeout", "超时")) if row[k])
        cmd = (f"python -m drive demo --run {quoted} --stage {row['stage']} "
               f"--policy {row['policy']} --seed {row['seed']} --backend {row['backend']}")
        if row["policy"] == "ppo" and checkpoint:
            cmd += f" --checkpoint {checkpoint}"
        html.append(f"""<tr data-policy="{row['policy']}"><th>{row['policy'].upper()}</th>
        <td>{row['seed']}</td><td>{why or '未完成'}</td><td>{row['completion']:.1%}</td>
        <td><button type="button">复制</button> <code>{escape(cmd)}</code></td></tr>""")
    return "".join(html) + "</tbody></table></div></div>"


def build_report(run_dir: Path) -> Path:
    """Read the available CSVs and return the generated report.html path."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    training, bad_train = _read(run_dir / "episodes.csv")
    testing, bad_eval = _read(run_dir / "evaluation.csv")
    warnings = ""
    if bad_train + bad_eval:
        warnings = f'<p class="notice">跳过不完整或无效记录 {bad_train + bad_eval} 条。</p>'
    plots = _CHARTS if training else "<p>暂无训练记录。训练回合写入 episodes.csv 后重新生成报告。</p>"
    try:
        meta = read_json(run_dir / "evaluation.json")
    except ValueError:
        meta = {}
    results = []
    for backend, stage in dict.fromkeys((r["backend"], r["stage"]) for r in testing):
        rows = [r for r in testing if (r["backend"], r["stage"]) == (backend, stage)]
        table, failed = _comparison(rows)
        checkpoint = ""
        if isinstance(meta, dict) and meta.get("backend") == backend:
            label={"state":"状态向量","rgb":"前视 RGB + 自车量","depth":"前视深度 + 自车量"}.get(meta.get("sensor"))
            if label:
                table+=f"<p>PPO 的输入为{label}。规则策略直接使用仿真几何信息。</p>"
            name = re.fullmatch(r"([A-Za-z0-9_-]+)\.zip", str(meta.get("checkpoint")))
            if name:
                checkpoint = name[1]
                table += f'<p>PPO 权重　<code>{name[0]}</code>　复现时请核对文件摘要。</p>'
                digest = str(meta.get("sha256"))
                if re.fullmatch("[0-9a-f]{64}", digest):
                    table += f"<code>SHA-256　{digest}</code>"
        results.append(f'<h3>{BACKEND_NAMES[backend]} · {STAGE_NAMES[stage]}</h3>'
                       + table + _failures(failed, run_dir, checkpoint))
    evaluation = "".join(results) or "<p>尚未评测。生成 evaluation.csv 后重新生成报告。</p>"
    data = json.dumps(_series(training), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = _HEAD + f"""
    <header><strong>RoadLab</strong><span>驾驶策略实验报告</span></header>
    <main><h1>避障训练与评测</h1><code>{escape(run_dir.as_posix())}</code>
    <p class="notice">Fast 使用简化运动学模型。快训成绩不能代表 AirSim 表现，两个后端分别统计。</p>{warnings}
    <section><div class="row"><h2>训练趋势</h2><b>{len(training):,} 回合</b></div>{plots}</section>
    <section><h2>独立评测</h2>{evaluation}</section>
    <footer>RoadLab　 /　 离线快照　 ·　 数据取自 episodes.csv 与 evaluation.csv</footer>
    </main><script type="application/json" id="data">{data}</script>""" + _SCRIPT
    path = run_dir / "report.html"
    save_text(path, page)
    return path


_HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoadLab · 避障训练与评测</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#142f41;font:15px/1.65
system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:#122f42;color:#fff;display:flex;align-items:center;gap:24px;
padding:18px max(5%,(100vw - 1120px)/2)}strong{font-size:22px;letter-spacing:-.6px}
strong:before{content:"";display:inline-block;width:16px;height:17px;transform:skew(-24deg);
border-inline:5px solid #4dd8b3;margin-right:13px}header span{color:#c7dbe6;font-size:14px}
main{width:min(90%,1120px);margin:38px auto}h1,h2,h3,p{margin:0}h1{font-size:30px}
h2{font-size:21px}h3{margin-top:22px;font-size:17px}
p,footer,code{font-size:13px;color:#52697b}p{margin:8px 0}code{overflow-wrap:anywhere}
.notice{border-left:3px solid #137e71;padding:10px 14px;background:#e7f2f1;margin:20px 0;color:#275e59}
section{padding:26px;background:white;border:1px solid #dfe6ec;border-radius:16px;margin:20px 0}
.row{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}
select,button{font:inherit;font-size:14px;border:1px solid #d4e0e7;border-radius:7px;
padding:6px 10px;color:#183c52;cursor:pointer;background:white;max-width:100%}
button:hover,button:focus{border-color:#087966;background:#e9f7f4}
.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}
article{border:1px solid #e0e8ed;border-radius:10px;padding:14px}
output{font-size:25px;font-weight:650}.good{color:#087965}.bad{color:#bc4933}
canvas{display:block;width:100%;height:154px;cursor:crosshair}
input{width:100%;accent-color:#15766b}.scroll{overflow:auto;margin-top:14px}
table{border-collapse:separate;border-spacing:0;white-space:nowrap;font-size:14px;width:100%}
td,th{padding:12px 11px;text-align:right;border-bottom:1px solid #e7edf1}
thead th{position:sticky;top:0;background:#f4f7fa;font-weight:500;color:#52697b}
th:first-child,.cases :last-child{text-align:left}.cases{max-height:380px}
.cases code{white-space:normal;display:inline-block;vertical-align:middle;width:min(40vw,495px)}
tbody tr:hover{background:#f6fbfa}
@media(max-width:820px){.charts{grid-template-columns:1fr}section{padding:16px}
h1{font-size:25px}main{margin-top:20px}canvas{height:120px}.cases code{width:290px}}
</style></head><body>"""

_CHARTS = """
<p>按训练阶段分别计算最近 50 回合的均值，不足 50 回合时使用已有记录。横轴为累计训练步数。</p>
<div class="row"><select id="stage" aria-label="训练阶段"></select><span id="detail"></span></div>
<div class="charts">
<article><div class="row">成功率<output class="good"></output></div><canvas></canvas></article>
<article><div class="row">碰撞率<output class="bad"></output></div><canvas></canvas></article>
<article><div class="row">平均回报<output></output></div><canvas></canvas></article>
</div>
<input type="range" min="0" step="1" id="cursor" aria-label="查看训练回合">
<p id="progress"></p>"""

_SCRIPT = """<script>
const byId=id=>document.getElementById(id);
const groups=JSON.parse(byId('data').textContent);
if(groups.length){
  const stage=byId('stage'), slider=byId('cursor'), fmt=n=>n.toLocaleString('zh-CN');
  const plots=[...document.querySelectorAll('canvas')], labels=document.querySelectorAll('output');
  const colors=['#087965','#bc4933','#2866ad'];
  const pct=v=>(100*v).toFixed(1)+'%';
  groups.forEach((g,i)=>stage.add(new Option((i+1)+' · '+g.label,i)));
  let points, xs, yRange;
  function draw(){
    const index=+slider.value,p=points[index];
    byId('detail').textContent='第 '+fmt(p[0])+' 步　·　阶段回合 '+fmt(index+1)+' / '+fmt(points.length);
    byId('progress').textContent='最近 '+Math.min(index+1,50)+' 回合平均路线完成度 '+pct(p[4])+'。拖动滑块或在曲线上移动光标查看历史。';
    plots.forEach((canvas,k)=>{
      const w=canvas.clientWidth,h=canvas.clientHeight,d=window.devicePixelRatio||1;
      canvas.width=w*d;canvas.height=h*d;
      const ctx=canvas.getContext('2d');ctx.scale(d,d);
      const [lo,hi]=k===2?yRange:[0,1];
      labels[k].textContent=k===2?p[3].toFixed(2):pct(p[k+1]);
      const x=i=>44+xs[i]*(w-52), y=v=>10+(hi-v)/(hi-lo)*(h-37);
      ctx.font='11px system-ui';ctx.fillStyle='#5b7281';ctx.strokeStyle='#e2e9ee';
      for(let j=0;j<3;j++){
        const v=lo+(hi-lo)*j/2;
        ctx.fillText(k===2?v.toFixed(1):Math.round(100*v)+'%',0,y(v)+4,40);
        ctx.beginPath();ctx.moveTo(44,y(v));ctx.lineTo(w-8,y(v));ctx.stroke();
      }
      ctx.fillText(fmt(points[0][0]),44,h-4);
      if(points.length>1){ctx.textAlign='right';ctx.fillText(fmt(points[points.length-1][0]),w-8,h-4)}
      ctx.beginPath();points.forEach((r,i)=>ctx.lineTo(x(i),y(r[k+1])));
      ctx.strokeStyle=colors[k];ctx.lineWidth=1.8;ctx.stroke();
      ctx.beginPath();ctx.moveTo(x(index),10);ctx.lineTo(x(index),h-27);
      ctx.strokeStyle='#90a8b7';ctx.lineWidth=1;ctx.stroke();
      ctx.beginPath();ctx.arc(x(index),y(p[k+1]),4,0,2*Math.PI);
      ctx.fillStyle=colors[k];ctx.fill();
    });
  }
  function choose(){
    points=groups[+stage.value].points;
    const start=points[0][0],span=points[points.length-1][0]-start;
    xs=points.map((p,i)=>span?(p[0]-start)/span:i/Math.max(1,points.length-1));
    let lo=Infinity,hi=-Infinity;
    points.forEach(p=>{lo=Math.min(lo,p[3]);hi=Math.max(hi,p[3])});
    const pad=Math.max(0.1,(hi-lo)*0.08);
    yRange=[lo-pad,hi+pad];
    slider.max=points.length-1;slider.value=slider.max;draw();
  }
  plots.forEach(canvas=>canvas.onpointermove=e=>{
    const x=(e.offsetX-44)/(canvas.clientWidth-52);
    let i=0;while(i+1<xs.length&&(xs[i]+xs[i+1])/2<x)i++;
    if(i!==+slider.value){slider.value=i;draw()}
  });
  stage.value=groups.length-1;stage.onchange=choose;slider.oninput=draw;
  window.addEventListener('resize',draw);choose();
}
document.querySelectorAll('.cases').forEach(box=>{
  const filter=box.closest('.failures').querySelector('select');
  filter.onchange=()=>box.querySelectorAll('tr[data-policy]').forEach(row=>{
    row.hidden=Boolean(filter.value && row.dataset.policy!==filter.value);
  });
  box.querySelectorAll('button').forEach(btn=>btn.onclick=async()=>{
    const code=btn.nextElementSibling;
    try{await navigator.clipboard.writeText(code.textContent);btn.textContent='已复制'}
    catch {
      const range=document.createRange();range.selectNodeContents(code);
      const s=window.getSelection();s.removeAllRanges();s.addRange(range);
      btn.textContent='已选中';
    }
    setTimeout(()=>btn.textContent='复制',1800);
  });
});
</script></body></html>"""
