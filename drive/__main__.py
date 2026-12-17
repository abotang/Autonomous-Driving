"""RoadLab CLI. All heavyweight imports are deferred to the target machine."""
import argparse
import os
from pathlib import Path

from .task import PRESETS, POLICIES, STAGES, BACKENDS, SENSORS
from .compute import DEVICES, default_device


def arguments(argv=None):
    p=argparse.ArgumentParser(prog="python -m drive",description="RoadLab · 模拟驾驶训练和评测")
    commands=p.add_subparsers(dest="command",required=True)
    for name,title in [("panel","打开实验面板"),("doctor","验证计算设备和梯度"),
                       ("smoke","验证接口和车辆动作"),("train","新建训练"),
                       ("resume","从最新检查点继续"),("evaluate","四种策略的配对测试"),
                       ("demo","驾驶演示和轨迹复盘"),("report","生成离线评测报告")]:
        c=commands.add_parser(name,help=title)
        if name=="panel":
            c.add_argument("--port",type=int,default=8765)
            c.add_argument("--no-browser",action="store_true")
            continue
        if name!="report":
            c.add_argument("--device",choices=DEVICES,default=default_device(),
                           help="rocm 必须检测到 AMD HIP，auto 优先 GPU，cpu 只用 CPU")
        if name=="doctor":
            continue
        c.add_argument("--run",type=Path,default=Path("runs/first"))
        if name in {"train","evaluate","demo","smoke"}:
            c.add_argument("--backend",choices=BACKENDS,default="fast")
        if name in {"train","smoke","demo"}:
            c.add_argument("--sensor",choices=SENSORS,default="state")
        if name=="train":
            c.add_argument("--preset",choices=PRESETS,default="standard")
            c.add_argument("--workers",type=int,choices=(1,2,4),default=1)
            c.add_argument("--seed",type=int,default=42)
            c.add_argument("--init",help="可选，仅加载指定实验的策略权重，创建新的实验")
        if name in {"evaluate","demo"}:
            c.add_argument("--seed",type=int,default=10000)
            c.add_argument("--checkpoint",choices=("latest","initial",*STAGES),default="latest")
        if name=="demo":
            c.add_argument("--stage",choices=STAGES,default="challenge")
            c.add_argument("--policy",choices=POLICIES,default="ppo")
            c.add_argument("--no-browser",action="store_true")
        if name=="evaluate":
            c.add_argument("--episodes",type=int,default=30)
    args=p.parse_args(argv)
    if getattr(args,"sensor","state")!="state" and args.backend!="airsim":
        p.error("摄像头模式需要 --backend airsim")
    if not 1<=getattr(args,"episodes",1)<=1000 or not 0<=getattr(args,"seed",0)<2**31:
        p.error("回合数应为 1 至 1000，seed 应在 [0, 2^31) 内")
    return args


def main():
    args=arguments()
    if args.command=="panel":
        from .panel import serve
        serve(args)
        return
    if args.command=="report":
        from .report import build_report
        print(build_report(args.run))
        return
    os.environ.setdefault("OMP_NUM_THREADS","1")
    import torch
    torch.set_num_threads(1)
    from .compute import announce, doctor, resolve_device
    if args.command!="demo" or args.policy=="ppo":
        args.compute=resolve_device(args.device,torch)
        announce(args.compute)
        if args.command in ("doctor","smoke"):
            doctor(torch,args.compute)
            if args.command=="doctor":
                return
    from filelock import FileLock
    args.run.mkdir(exist_ok=True,parents=True)
    with FileLock(str(args.run/".job.lock"),timeout=0):
        from contextlib import nullcontext
        from .io_utils import read_json
        backend=getattr(args,"backend",None) or read_json(args.run/"run.json").get("backend")
        air_lock=FileLock(str(Path(__file__).resolve().parents[1]/".sim.lock"),timeout=0)
        with air_lock if backend=="airsim" else nullcontext():
            if args.command=="smoke":
                from .learning import smoke
                smoke(args.backend,args.sensor,args.run)
            elif args.command in {"train","resume"}:
                from .learning import train
                train(args)
            else:
                from .evaluation import run_experiment
                if args.command=="evaluate":
                    (args.run/"STOP").unlink(missing_ok=True)
                run_experiment(args)


if __name__=="__main__":
    main()
