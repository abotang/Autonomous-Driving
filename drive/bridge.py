"""Local MessagePack-RPC transport for the Microsoft AirSim v1.8.1 car API."""
import json
from math import atan2, hypot, isfinite
from pathlib import Path
import socket
import time

from .control import controls
from .interfaces import DT, State

SETTINGS = Path(__file__).resolve().parents[1]/"configs"/"settings.json"


class LocalRPC:
    def __init__(self):
        import msgpack
        self.pack = msgpack.packb
        self.unpack = msgpack.Unpacker(raw=False, max_buffer_size=8*1024*1024)
        self.sock = socket.create_connection(("127.0.0.1",41451), timeout=15)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.seq = 0

    def __call__(self, name, *args):
        self.seq += 1
        self.sock.sendall(self.pack([0,self.seq,name,list(args)], use_bin_type=True))
        while True:
            buf = self.sock.recv(65536)
            if not buf:
                raise ConnectionError("AirSim closed the RPC connection")
            self.unpack.feed(buf)
            for kind, seq, error, result in self.unpack:
                if kind != 1 or seq != self.seq or error is not None:
                    raise RuntimeError(f"AirSim RPC {name}: {error or 'invalid reply'}")
                return result

    def close(self):
        self.sock.close()


def command(steer=0., gas=0., brake=0., parked=False):
    return dict(steering=float(steer), throttle=float(gas), brake=float(brake),
                handbrake=parked, is_manual_gear=False, manual_gear=0, gear_immediate=True)


class AirSim:
    """The server is stepped, never driven with wall-clock sleeps as action duration."""
    def __init__(self, rpc=None):
        if rpc is None:
            from .launch import ensure_airsim
            ensure_airsim()
        self.rpc = rpc or LocalRPC()
        self.origins = json.loads(SETTINGS.read_text(encoding="utf-8"))["Vehicles"]
        try:
            names = set(self.rpc("listVehicles"))
            if set(self.origins) != names:
                raise RuntimeError(f"车辆配置不符 {names}，请关闭旧场景并用本项目启动 AirSimNH")
        except Exception:
            self.rpc.close()
            raise

    def tick(self, seconds):
        self.rpc("simContinueForTime", float(seconds))
        deadline = time.monotonic()+10
        while not self.rpc("simIsPaused"):
            if time.monotonic()>deadline:
                self.rpc("simPause", True)
                raise TimeoutError("AirSim 未在时间步结束后暂停，请检查仿真窗口和时钟")
            time.sleep(.003)

    def state(self):
        data = self.rpc("getCarState","Ego")
        kin = data["kinematics_estimated"]
        pos, q = kin["position"], kin["orientation"]
        yaw = atan2(2*(q["w_val"]*q["z_val"]+q["x_val"]*q["y_val"]),
                    1-2*(q["y_val"]**2+q["z_val"]**2))
        return State(pos["x_val"],pos["y_val"],yaw,abs(float(data["speed"])))

    def reset(self, cars, seed):
        rpc = self.rpc
        rpc("simPause",False)
        rpc("reset")
        for name in self.origins:
            rpc("enableApiControl",True,name)
            if not rpc("isApiControlEnabled",name):
                raise RuntimeError(f"API 未能接管 {name}")
            rpc("setCarControls",command(brake=1., parked=True),name)
        rpc("simPause",True)
        # In AirSim vehicle poses are local to each vehicle's spawn, NOT Ego.
        for name,(x,y) in zip(("Park1","Park2"), cars):
            pose = rpc("simGetVehiclePose",name)
            origin = self.origins[name]
            pose["position"].update(x_val=x-origin["X"], y_val=y-origin["Y"])
            rpc("simSetVehiclePose",pose,True,name)
        self.tick(.45)
        ego=rpc("simGetObjectPose","Ego")["position"]
        for name,(x,y) in zip(("Park1","Park2"),cars):
            p = rpc("simGetObjectPose", name)["position"]
            error=hypot(p["x_val"]-ego["x_val"]-x, p["y_val"]-ego["y_val"]-y)
            if not isfinite(error) or error>.75:
                raise RuntimeError(f"{name} 位置校验失败，请核对场景与坐标原点")
        rpc("simGetCollisionInfo","Ego")  # clear any contact from the reset
        state = self.state()
        if hypot(state.x, state.y) > 1.5 or abs(state.yaw)>.25:
            raise RuntimeError("Ego 出生点不符合 AirSimNH 标定，已停止本次任务")
        return state

    def advance(self, action):
        self.rpc("setCarControls",command(*controls(action)),"Ego")
        self.tick(DT)
        return self.state(), bool(self.rpc("simGetCollisionInfo","Ego")["has_collided"])

    def image(self, sensor):
        from .sensors import decode_frame
        depth=sensor=="depth"
        request=dict(camera_name="0",image_type=2 if depth else 0,
                     pixels_as_float=depth,compress=not depth)
        for _ in range(3):
            frames=self.rpc("simGetImages",[request],"Ego",False)
            if frames and frames[0]["width"] and frames[0]["height"]:
                return decode_frame(frames[0],sensor)
        raise RuntimeError("AirSim 前视相机 0 未返回有效画面，请检查 Car 模式及画面渲染。")

    def close(self):
        try:
            for name in self.origins:
                self.rpc("setCarControls", command(brake=1.,parked=True), name)
            self.rpc("simPause",False)
        except (OSError,RuntimeError):
            pass
        finally:
            self.rpc.close()
