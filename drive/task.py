"""Task definition shared by the bicycle model and AirSimNH. Distances in metres."""
from math import sin, cos, tan, exp, isfinite
from random import Random
from uuid import uuid4

from .control import clip, controls
from .interfaces import CENTER, DT, LENGTH, LIMIT, OBS_SIZE, Command, Header, State
from .perception import observe

HORIZON = 150
STAGES = ("basics", "traffic", "challenge")
POLICIES = ("ppo", "straight", "random", "rule")
BACKENDS = ("fast", "airsim")
SENSORS = ("state", "rgb", "depth")
PRESETS = {"quick": (4096, 4096, 4096), "standard": (196608, 393216, 614400),
           "long": (589824, 1179648, 1843200)}
FIELDS = ("step", "stage", "policy", "seed", "return", "steps", "success",
          "collision", "offroad", "timeout", "completion", "mean_speed_kmh", "cost", "backend")


def layout(stage, seed):
    """Two parked vehicles on the same road. Inactive ones stay beyond the finish."""
    r = Random(seed)
    n = STAGES.index(stage)
    side = r.choice((-1, 1))
    second = -side if r.random() < .75 else side
    return [(r.uniform(35, 46) if n > 0 else 120., CENTER + side*r.uniform(1.15, 1.58)),
            (r.uniform(78, 88) if n > 1 else 127., CENTER + second*r.uniform(1.15, 1.58))]


def overlap(s, car):
    """Separating axes of an oriented 4.7 x 1.9 m ego and an axis-aligned parked car."""
    x, y = car
    dx, dy = x-s.x, y-s.y
    c, d = cos(s.yaw), sin(s.yaw)
    hl, hw = 2.35, .95
    along = hl*(1+abs(c))+hw*abs(d)
    across = hw*(1+abs(c))+hl*abs(d)
    return (abs(dx) <= along and abs(dy) <= across
            and abs(dx*c+dy*d) <= along and abs(-dx*d+dy*c) <= across)


class Bicycle:
    """Kinematic training proxy with randomized steering gain, thrust and drag."""
    def reset(self, cars, seed):
        r = Random(seed ^ 3985)
        self.gain, self.power, self.drag = r.uniform(.42,.64), r.uniform(4.3,6.8), r.uniform(.009,.018)
        self.cars, self.s = cars, State(yaw=r.uniform(-.025,.025))
        return self.s

    def advance(self, action):
        steer, throttle, brake = controls(action)
        s = self.s
        h = DT/5
        for _ in range(5):
            v = clip(s.v + (self.power*throttle-9*brake-self.drag*s.v**2-.12)*h, 0., 24.)
            yaw = s.yaw + v/2.72*tan(steer*self.gain)*h
            s = State(s.x+h*v*cos(yaw), s.y+h*v*sin(yaw), yaw, v)
            hit = any(overlap(s, car) for car in self.cars)
            if hit:
                break
        self.s = s
        return s, hit

    def close(self):
        pass


class Episode:
    def __init__(self, simulator, backend, stage, seed):
        self.sim, self.stage, self.seed, self.backend = simulator, stage, seed, backend
        self.episode_id = uuid4().hex
        self.cars = layout(stage, seed)
        self.s = simulator.reset(self.cars, seed)
        self.prev = (0.,0.)
        self.n = self.total = self.speed_sum = 0

    @property
    def header(self):
        # Logical time since reset, independent of RPC latency and GPU speed.
        return Header(self.episode_id, self.n, self.n * round(DT * 1e9))

    def obs(self):
        return observe(self.s, self.cars, self.prev)

    def step(self, action):
        """Legacy normalized-action interface for standalone simulation clients."""
        from .decision import direct
        a = direct(self.header, action)
        outcome = self.apply(Command(a.header, a.action))
        return self.obs(), *outcome

    def apply(self, command: Command):
        """The simulator accepts only the command for this episode and step."""
        if not isinstance(command, Command):
            raise TypeError("执行端只接受 Command")
        if command.header != self.header:
            raise ValueError("控制指令来自其他回合或时间步")
        a = command.action
        old = self.s
        self.s, hit = self.sim.advance(a)
        s = self.s
        if not all(isfinite(v) for v in (s.x, s.y, s.yaw, s.v)):
            raise RuntimeError("Invalid state returned by simulator")
        self.n += 1
        self.speed_sum += s.v
        offset = abs(s.y-CENTER)
        off = offset > LIMIT or s.x < -2
        success = s.x >= LENGTH and not (hit or off)
        done = bool(success or hit or off)
        truncated = self.n >= HORIZON and not done
        # Progress, speed, smooth inputs, heading and a local proximity cost.
        risk = max((exp(-((x-s.x-3)/8)**2)*clip((2.55-abs(y-s.y))/1.1,0,1)
                    for x,y in self.cars if x < LENGTH), default=0.)
        reward = (.32*clip(s.x-old.x, -4., 4.) - .025 - .06*(a[0]-self.prev[0])**2
                  - .012*(a[1]-self.prev[1])**2 - .10*(1-cos(s.yaw))
                  - .05*max(0.,s.v-11.) - .03*(offset/LIMIT)**2 - .65*risk)
        reward += 18.*success - 22.*hit - 14.*off - 4.*truncated
        self.total += reward
        self.prev = a
        data = {}
        if done or truncated:
            data = dict(stage=self.stage, seed=self.seed, steps=self.n, success=int(success),
                        collision=int(hit), offroad=int(off), timeout=int(truncated),
                        completion=round(clip(s.x/LENGTH,0,1),5),
                        mean_speed_kmh=round(3.6*self.speed_sum/self.n,3),
                        cost=int(hit or off), backend=self.backend)
            data["return"] = round(self.total,5)
        return float(reward), done, truncated, data


def rule(ep):
    """Compatibility entry point for the separate rule baseline."""
    from .decision import rule_decision
    from .pipeline import Pipeline
    pipe = Pipeline("state", rule_decision)
    return pipe.act(pipe.sense(ep)).command.action
