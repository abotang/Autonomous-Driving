"""Local-only experiment controller. One explicit, allow-listed subprocess at a time."""
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from .io_utils import csv_rows,read_json
from .compute import DEVICES, default_device
from .task import BACKENDS, PRESETS, POLICIES,STAGES,SENSORS

BASE=Path(__file__).resolve().parents[1]
RUNS=BASE/"runs"
TASKS=("train","resume","smoke","demo","report","evaluate")


def folder(name):
    if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}",name):
        raise ValueError("实验名只支持 1–48 个英文字母、数字、下划线或短横线")
    path=RUNS/name
    if path.resolve().parent!=RUNS.resolve():
        raise ValueError("实验名不可指向外部路径")
    return path


def choice(data,k,values,default):
    v=data.get(k,default)
    if v not in values:
        raise ValueError(f"不支持的选项 {k}")
    return str(v)


def command(data):
    task=choice(data,"task",TASKS,"")
    name=data.get("run","first")
    path=folder(name)
    argv=[sys.executable,"-u","-m","drive",task,"--run","runs/"+name]
    if task!="report":
        argv+=["--device",choice(data,"device",DEVICES,default_device())]
    if task in ("train","demo","evaluate","smoke"):
        engine=choice(data,"backend",BACKENDS,"fast")
        argv+=["--backend",engine]
        if task in ("train","smoke","demo"):
            sensor=choice(data,"sensor",SENSORS,"state")
            if engine!="airsim" and sensor!="state":
                raise ValueError("摄像头只在 AirSim 中提供")
            argv+=["--sensor",sensor]
    if task=="train":
        if (path/"run.json").exists():
            raise ValueError("已有训练记录，请更换名称或续训")
        workers=choice(data,"workers",("1","2","4",1,2,4),1)
        argv+=["--preset",choice(data,"preset",PRESETS,"standard"),
               "--workers","1" if engine=="airsim" else workers]
    if task=="demo":
        seed=int(data.get("seed",10000))
        if seed not in range(11000):
            raise ValueError("场景种子应在 0 至 10999 之间")
        argv+=["--policy",choice(data,"policy",POLICIES,"ppo"),
               "--stage",choice(data,"stage",STAGES,"challenge"),"--seed",str(seed)]
    if task=="evaluate":
        n=int(data.get("episodes",30))
        if not 1<=n<=1000:
            raise ValueError("测试场景数量应在 1 至 1000 之间")
        argv+=["--episodes",str(n)]
    return argv


def summary(run):
    path=folder(run)
    meta=read_json(path/"run.json")
    progress=read_json(path/"progress.json")
    rows=csv_rows(path/"episodes.csv")
    curve=[]
    window=deque(maxlen=50)
    interval=max(1,len(rows)//160)
    for idx,row in enumerate(rows):
        if window and row["stage"]!=window[-1]["stage"]:
            window.clear()
        window.append(row)
        if idx%interval and idx+1!=len(rows):
            continue
        point={k:sum(float(r[k]) for r in window)/len(window)
               for k in ("success","collision","completion","return")}
        point["reward"]=point.pop("return")
        curve.append(dict(point,step=int(row["step"])))
    return dict(run=run,checkpoint=(path/"latest.zip").is_file(),report=(path/"report.html").is_file(),
                default_device=default_device(),compute=meta.get("compute",{}),
                replay=(path/"replay.html").is_file(),
                episodes=len(rows),step=progress.get("step",0),stage=progress.get("stage",""),
                backend=meta.get("backend","fast"),sensor=meta.get("sensor","state"),preset=meta.get("preset","standard"),
                workers=meta.get("workers",1), curve=curve,platform="AirSim",baseline="rule",
                runs=sorted(d.name for d in RUNS.glob("*") if d.is_dir() and not d.is_symlink()
                            and re.fullmatch(r"[A-Za-z0-9_-]{1,48}",d.name)))


class Job:
    def __init__(self):
        self.lock=threading.Lock()
        self.logs=deque(maxlen=80)
        self.busy=False
        self.task=self.name=""
        self.code=None

    def state(self,run):
        snap=summary(run)
        with self.lock:
            return dict(snap,busy=self.busy,task=self.task,active=self.name,
                        exit_code=self.code,logs=list(self.logs))

    def start(self,data):
        args=command(data)
        name=data.get("run","first")
        with self.lock:
            if self.busy:
                raise ValueError("当前任务结束后才能启动下一个任务")
            folder(name).mkdir(parents=True,exist_ok=True)
            (folder(name)/"STOP").unlink(missing_ok=True)
            env=dict(os.environ,PYTHONUTF8="1",PYTHONUNBUFFERED="1",ROADLAB_PANEL="1")
            process=subprocess.Popen(args,cwd=BASE,env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            self.busy,self.name,self.task,self.code=True,name,data["task"],None
            self.logs.clear()
            self.logs.append("python "+" ".join(args[2:]))
        threading.Thread(target=self.collect,args=(process,),daemon=True).start()

    def collect(self,process):
        for line in process.stdout:
            with self.lock:
                self.logs.append(line.rstrip()[:600])
        with self.lock:
            self.code=process.wait()
            self.busy=False

    def stop(self):
        with self.lock:
            if not self.busy or self.task not in ("train","resume","evaluate"):
                raise ValueError("没有可暂停的训练或评测")
            (folder(self.name)/"STOP").touch()
            self.logs.append("已请求停止，正等待本轮检查点或配对场景结束。")


job=Job()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def valid(self):
        port=self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def send_data(self,value,status=200,mime="application/json"):
        if mime=="application/json":
            value=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(value)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(value)

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        url=urlsplit(self.path)
        name=parse_qs(url.query).get("run",["first"])[0]
        try:
            if url.path=="/":
                return self.send_data(Path(__file__).with_name("panel.html").read_bytes(),mime="text/html")
            if url.path=="/api/state":
                return self.send_data(job.state(name))
            if url.path=="/report":
                return self.send_data((folder(name)/"report.html").read_bytes(),mime="text/html")
            if url.path=="/replay":
                return self.send_data((folder(name)/"replay.html").read_bytes(),mime="text/html")
            self.send_error(404)
        except (OSError,ValueError) as error:
            self.send_data(dict(ok=False,error=str(error)),400)

    def do_POST(self):
        if not self.valid() or self.headers.get("X-Drive")!="1":
            return self.send_error(403)
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=8192:
                raise ValueError("请求长度不正确")
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):
                raise ValueError("请求格式不正确")
            if self.path=="/api/run":
                job.start(data)
            elif self.path=="/api/stop":
                job.stop()
            else:
                return self.send_error(404)
            self.send_data(dict(ok=True))
        except (OSError,ValueError,TypeError,KeyError) as error:
            self.send_data(dict(ok=False,error=str(error)),400)


def serve(args):
    with ThreadingHTTPServer(("127.0.0.1",args.port), Handler) as server:
        url=f"http://127.0.0.1:{server.server_port}/"
        print("RoadLab  "+url+"  请在任务完成后关闭本窗口。")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if job.busy and job.task in ("train","resume","evaluate"):
                job.stop()
        finally:
            import time
            while job.busy:
                time.sleep(.5)
