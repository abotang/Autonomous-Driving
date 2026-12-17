"""Gymnasium adapter and resumable curriculum. No pretrained policy is required."""
import importlib.metadata
import os
import platform
import shutil
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .task import Episode, Bicycle, STAGES, PRESETS, DT
from .perception import policy_input, spaces_for
from .pipeline import Pipeline
from .sensors import picture
from .compute import check_policy
from .io_utils import save_json, read_json, csv_rows, append_rows, replace_rows


def simulator(backend):
    if backend == "airsim":
        from .bridge import AirSim
        return AirSim()
    if backend == "fast":
        return Bicycle()
    raise ValueError(backend)


class DriveEnv(gym.Env):
    metadata = {"render_modes":[]}

    def __init__(self, backend, stage, seed, sensor="state", *, publish=None):
        if sensor!="state" and backend!="airsim":
            raise ValueError("图像训练仅适用于 AirSim")
        self.sensor=sensor
        self.pipeline = Pipeline(sensor, publish=publish)
        self.frame = None
        self.backend = backend
        self.stage = stage
        self.sim = simulator(backend)
        self.gen = np.random.default_rng(seed)
        self.action_space = gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)
        self.observation_space = spaces_for(sensor)

    def reset(self, *, seed=None, options=None):
        # The seed passed by SB3 initializes an RNG, never indexes the test set.
        super().reset(seed=seed)
        if seed is not None:
            self.gen = np.random.default_rng(seed)
        layout_seed = int(self.gen.integers(0, 10000))
        if options and "layout_seed" in options:
            layout_seed = int(options["layout_seed"])
        self.ep = Episode(self.sim, self.backend, self.stage, layout_seed)
        self.frame = self.pipeline.sense(self.ep)
        return policy_input(self.frame), {"seed":layout_seed}

    def step(self, action):
        if self.frame is None:
            raise RuntimeError("需要先调用 reset()")
        # Stable-Baselines3 already sampled this action. Do not predict a second time.
        result = self.pipeline.act(self.frame, action=action)
        reward, terminal, limit, stats = self.ep.apply(result.command)
        self.frame = self.pipeline.sense(self.ep)
        info = {"stats":stats} if stats else {}
        return policy_input(self.frame), reward, terminal, limit, info

    def close(self):
        self.sim.close()


class Metrics(BaseCallback):
    def __init__(self, run):
        super().__init__()
        self.run=run

    def _on_step(self):
        rows = [dict(info["stats"], step=self.num_timesteps, policy="ppo")
                for info in self.locals["infos"] if "stats" in info]
        append_rows(self.run/"episodes.csv",rows)
        for row in rows:
            for key in ("collision","success","completion","offroad","mean_speed_kmh"):
                self.logger.record_mean("road/"+key,row[key])
        return True


def make_vec(backend, stage, count, seed, sensor):
    from functools import partial
    factories = [partial(DriveEnv,backend,stage,seed+i,sensor) for i in range(count)]
    if count==1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories,start_method="spawn")


def checkpoint(model,run,stage):
    target = run/"latest.zip"
    model.save(str(run/"pending.zip"))
    os.replace(run/"pending.zip",target)
    save_json(run/"progress.json",dict(step=model.num_timesteps, stage=stage))


def policy_options(sensor):
    return dict(policy="MlpPolicy" if sensor=="state" else "MultiInputPolicy",
                policy_kwargs=dict(net_arch=dict(pi=[96,96],vf=[96,96]),log_std_init=-.9))


def train(args):
    device=args.compute["device"]
    run=Path(args.run)
    run.mkdir(parents=True,exist_ok=True)
    current=run/"latest.zip"
    spec=run/"run.json"
    resume=args.command=="resume"
    if resume:
        if not (current.is_file() and spec.is_file()):
            raise ValueError("缺少续训文件，请先从零训练")
        cfg=read_json(spec)
    else:
        if current.exists() or spec.exists() or (run/"episodes.csv").exists():
            raise ValueError("实验已存在，请更换实验名或选择续训")
        if args.backend=="airsim" and args.workers!=1:
            raise ValueError("一个 AirSim 服务只能由一个环境控制，请用 --workers 1")
        if args.init and not Path(args.init).is_file():
            raise ValueError("初始权重文件不存在")
        cfg=dict(backend=args.backend, sensor=args.sensor, preset=args.preset, workers=args.workers, seed=args.seed,
                 init=args.init, stages=dict(zip(STAGES,PRESETS[args.preset])), dt=DT,
                 python=platform.python_version(),
                 versions={p:importlib.metadata.version(p) for p in
                           ("numpy","gymnasium","torch","stable-baselines3","msgpack")})
    backend=cfg["backend"]
    sensor=cfg["sensor"]
    count=cfg["workers"]
    seed=cfg["seed"]
    n=256 if backend=="airsim" else 512
    # Restore weights, optimiser and counters. Simulation restarts at an episode boundary.
    model=PPO.load(str(current),device=device) if resume else None
    step=model.num_timesteps if resume else 0
    if resume:
        rows=csv_rows(run/"episodes.csv")
        replace_rows(run/"episodes.csv",[r for r in rows if int(r["step"])<=step])
    stop=run/"STOP"
    if not os.environ.get("ROADLAB_PANEL"):
        stop.unlink(missing_ok=True)
    end=0
    for j,stage in enumerate(STAGES):
        end+=cfg["stages"][stage]
        if step>=end:
            continue
        print(f"进入 {stage}，累计目标 {end:,} 步，环境 {backend}，并行数 {count}",flush=True)
        env=make_vec(backend,stage,count,seed+step+j*100000,sensor)
        try:
            if model is None:
                model=PPO(**policy_options(sensor),env=env,
                          n_steps=n,batch_size=256 if sensor=="state" else 64,n_epochs=6,learning_rate=.0003,
                          gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=.001,
                          device=device,seed=seed,verbose=0,tensorboard_log=str(run/"tb"))
                if cfg["init"]:
                    base=PPO.load(cfg["init"],device=device)
                    model.policy.load_state_dict(base.policy.state_dict())
                    del base
                    print("从指定实验迁移网络参数，优化器和计数已重置")
                check_policy(model,args.compute)
                cfg["compute"]=args.compute
                save_json(spec,cfg)
                checkpoint(model,run,stage)
                shutil.copyfile(current,run/"initial.zip")
            else:
                model.set_env(env,force_reset=True)
                check_policy(model,args.compute)
                if cfg.get("compute")!=args.compute:
                    cfg["compute"]=args.compute
                    save_json(spec,cfg)
                model.tensorboard_log=str(run/"tb")
                model.set_random_seed(seed+step+j*100000)
            while step<end:
                if stop.exists():
                    print(f"已在 {step:,} 步安全停止，可继续训练。")
                    return
                size=min(end-step,256 if backend=="airsim" else 4096)
                started=time.perf_counter()
                model.learn(total_timesteps=size,reset_num_timesteps=False,callback=Metrics(run),
                            tb_log_name="roadlab",progress_bar=False)
                rate=(model.num_timesteps-step)/max(time.perf_counter()-started,1e-9)
                step=model.num_timesteps
                checkpoint(model,run,stage)
                print(f"{stage} · {step:,} / {end:,} 步 · {rate:.2f} 步/秒（含采样）· 已保存至 {current}",flush=True)
            shutil.copyfile(current,run/(stage+".zip"))
        finally:
            env.close()
    print(f"训练完成，共 {step:,} 步。请另运行评测，在未见布局上计算成绩。")


def smoke(backend,sensor="state",run=Path("runs/first")):
    """One short target-machine integration test. No updates or run files."""
    from stable_baselines3.common.env_checker import check_env
    if backend=="fast":
        e=DriveEnv("fast","challenge",1)
        try:
            check_env(e,warn=True)
        finally:
            e.close()
    env=DriveEnv(backend,"challenge",17,sensor)
    try:
        obs,_=env.reset(seed=17)
        x0=env.ep.s.x
        print(f"观测 {env.observation_space}，动作 {env.action_space}，障碍车 {env.ep.cars}")
        if sensor!="state":
            run.mkdir(parents=True,exist_ok=True)
            preview_path=run/("sample-"+sensor+".png")
            picture(obs["image"]).save(preview_path)
            print(f"前置相机预览 {preview_path.resolve()}")
            if np.ptp(obs["image"])==0:
                raise RuntimeError("相机图像为纯色，请检查画面")
        for _ in range(10):
            obs,r,term,trunc,_=env.step(np.array([0.,.75],dtype=np.float32))
            if not env.observation_space.contains(obs) or not np.isfinite(r) or term or trunc:
                raise RuntimeError("初始直行测试未通过，请检查出生点、动作及地图")
        if env.ep.s.x<=x0+.25:
            raise RuntimeError("未检测到正向位移，请检查 API 接管、手刹及仿真暂停状态")
        print(f"自检通过，10 步前进 {env.ep.s.x-x0:.2f} 米。未进行训练。")
    finally:
        env.close()
