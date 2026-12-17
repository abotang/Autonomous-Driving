"""Evaluate actual rollouts. The rule policy is always separate from PPO."""
import hashlib
import random
import webbrowser
from pathlib import Path
from .task import Episode, POLICIES, DT, rule, LENGTH, CENTER, LIMIT
from .io_utils import read_json, save_json, replace_rows, save_text
from .compute import check_policy


def rollout(sim,backend,stage,seed,policy,model=None,trace=False,sensor="state"):
    rng=random.Random(seed+120000)
    ep=Episode(sim,backend,stage,seed)
    frames,images=[],[]
    while True:
        if policy=="ppo":
            from .sensors import observation,preview
            obs=observation(ep,sensor)
            if trace and sensor!="state":
                images.append(preview(obs["image"]))
            a=model.predict(obs,deterministic=True)[0]
        elif policy=="rule":
            a=rule(ep)
        elif policy=="random":
            a=(rng.uniform(-1,1),rng.uniform(-1,1))
        elif policy=="straight":
            a=(0.,.55)
        else:
            raise ValueError(policy)
        if trace:
            frames.append([ep.s.x,ep.s.y,ep.s.yaw,ep.s.v,float(a[0]),float(a[1])])
        _,_,done,trunc,row=ep.step(a)
        if done or trunc:
            if trace:
                frames.append([ep.s.x,ep.s.y,ep.s.yaw,ep.s.v,0.,0.])
            row.update(policy=policy,step=model.num_timesteps if model is not None else 0)
            record=dict(dt=DT, length=LENGTH, center=CENTER,limit=LIMIT, cars=ep.cars,
                        frames=frames,result=row,images=images,sensor=sensor if policy=="ppo" else "state")
            return row,record


def run_experiment(args):
    from .learning import simulator, PPO
    run=Path(args.run)
    run.mkdir(parents=True,exist_ok=True)
    test=args.command=="evaluate"
    ckpt=run/(args.checkpoint+".zip")
    model=None
    sensor=read_json(run/"run.json").get("sensor","state")
    if test or args.policy=="ppo":
        if sensor!="state" and args.backend!="airsim":
            raise ValueError("视觉模型仅可在 AirSim 中运行，请设置 --backend airsim")
        if not ckpt.exists():
            raise ValueError(f"缺少权重 {ckpt}。请先训练，或选择 rule 作为对照。")
        model=PPO.load(str(ckpt),device=args.compute["device"])
        check_policy(model,args.compute)
    if test and not (10000<=args.seed<=10999 and args.seed+args.episodes<=11000):
        raise ValueError("测试集场景种子须在 10000 至 10999 之间")
    sim=simulator(args.backend)
    results=[]
    try:
        if test:
            for seed in range(args.seed,args.seed+args.episodes):
                for p in POLICIES:
                    row,_=rollout(sim,args.backend,"challenge",seed,p,model if p=="ppo" else None,sensor=sensor)
                    results.append(row)
                print(f"场景 {seed} · 已完成 {len(results)//len(POLICIES)}/{args.episodes}",flush=True)
                if (run/"STOP").exists() and seed+1 < args.seed+args.episodes:
                    replace_rows(run/"partial.csv",results)
                    print("评测提前结束，只保存完整配对的 partial.csv，不覆盖上次报告。")
                    return
        else:
            row,record=rollout(sim,args.backend,args.stage,args.seed,args.policy,model,True,sensor)
            print(row)
            save_json(run/"trace.json",record)
            from .replay import render
            page=render(run,record)
            print(f"轨迹复盘 {page.resolve()}")
            if not args.no_browser:
                webbrowser.open(page.resolve().as_uri())
            return
    finally:
        sim.close()
    key=f"{args.backend}-{args.checkpoint}-{model.num_timesteps}-{args.seed}-{args.episodes}"
    saved=run/"evaluations"/key
    saved.mkdir(parents=True,exist_ok=True)
    meta=dict(checkpoint=ckpt.name,sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
              backend=args.backend,sensor=sensor,steps=model.num_timesteps,seed=args.seed,episodes=args.episodes,
              compute=args.compute)
    for parent in (saved,run):
        replace_rows(parent/"evaluation.csv",results)
        save_json(parent/"evaluation.json",meta)
    from .report import build_report
    page=build_report(run)
    save_text(saved/"report.html",page.read_text(encoding="utf-8"))
    print(f"报告 {page.resolve()}，历史结果 {saved}")
