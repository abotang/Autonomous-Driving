"""Paired comparison of PPO checkpoints on a shared set of held-out layouts."""
import argparse
from html import escape
from pathlib import Path
from .io_utils import csv_rows, read_json, save_text


def compare(paths, output):
    if len(paths)<2:
        raise ValueError("至少需要两个实验目录")
    groups=[]
    for folder in paths:
        metadata=read_json(folder/"evaluation.json")
        rows={int(row["seed"]):row for row in csv_rows(folder/"evaluation.csv")
              if row["policy"]=="ppo" and row["stage"]=="challenge"}
        if not rows or not metadata:
            raise ValueError(f"{folder} 尚未完成评测")
        if any(row["backend"]!=metadata["backend"] or int(row["step"])!=metadata["steps"]
               for row in rows.values()):
            raise ValueError(f"{folder} 的评测摘要与日志不匹配")
        groups.append((folder,metadata,rows))
    if len({meta["backend"] for _,meta,_ in groups})>1:
        raise ValueError("不能合并不同后端，请使用同一仿真器重测")
    seeds=sorted(set.intersection(*(set(rows) for _,_,rows in groups)))
    if not seeds:
        raise ValueError("没有共同评测种子")
    header,table,details=[],[],[]
    metrics=("success","collision","offroad","timeout","completion","mean_speed_kmh")
    for folder,meta,rows in groups:
        label=escape(folder.as_posix())+" · "+escape(meta["sensor"].upper())
        header.append("<th>"+label+"</th>")
        values=[sum(float(rows[s][key]) for s in seeds)/len(seeds) for key in metrics]
        cells="".join(f"<td>{v:.1%}</td>" for v in values[:-1])
        table.append(f'<tr><th>{label}</th><td>{int(meta["steps"]):,}</td>{cells}<td>{values[-1]:.1f}</td></tr>')
    for s in seeds:
        outcomes=[]
        for _,_,rows in groups:
            r=rows[s]
            outcomes.append("通过" if r["success"]=="1" else "碰撞" if r["collision"]=="1"
                            else "越界" if r["offroad"]=="1" else "超时")
        if len(set(outcomes))>1:
            details.append(f"<tr><th>{s}</th>"+"".join(f"<td>{o}</td>" for o in outcomes)+"</tr>")
    budget_note="训练步数不同，请结合预算解读。" if len({m["steps"] for _,m,_ in groups})>1 else "训练步数相同。"
    title=escape(groups[0][1]["backend"].upper())
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>RoadLab · 输入对照</title>
    <style>body{{max-width:1160px;margin:50px auto;padding:20px;background:#09141e;color:#edf7fc;font:16px system-ui}}
    h1,b{{color:#4ee0bd}}p{{line-height:1.7;color:#afc7d6}}div{{overflow:auto;border-radius:12px}}
    table{{background:#132735;border-collapse:collapse;min-width:100%;font-variant-numeric:tabular-nums}}
    th,td{{text-align:left;border-bottom:1px solid #335063;padding:15px;white-space:nowrap}}th{{color:#9cd1e3}}</style>
    <b>ROADLAB　/　{title}　/　PPO</b><h1>感知输入对照</h1>
    <p>双车绕障 · 共同测试场景 {len(seeds)} 个。{budget_note}感知模态和特征编码器都可能影响结果。</p>
    <div><table><tr><th>实验与输入</th><th>训练步数</th><th>通过率</th><th>碰撞率</th><th>越界率</th>
    <th>超时率</th><th>路线完成度</th><th>均速 km/h</th></tr>{''.join(table)}</table></div>
    <h2>结果不一致的种子 · {len(details)}</h2><p>从这里选择一个种子，在驾驶演示里切换实验复看。</p>
    <div><table><tr><th>场景种子</th>{''.join(header)}</tr>{''.join(details)}</table></div>
    <details><summary>查看共同测试种子</summary><p>{', '.join(map(str,seeds))}</p></details></html>"""
    save_text(output,page)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="汇总多个实验中使用相同后端和测试布局的 PPO 结果")
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,default=Path("runs/compare.html"))
    args=parser.parse_args()
    print(compare(args.runs,args.output).resolve())
