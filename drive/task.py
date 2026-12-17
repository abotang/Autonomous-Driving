"""Task definition shared by the bicycle model and AirSimNH. Distances in metres."""
from dataclasses import dataclass
from math import sin, cos, tan, exp, isfinite
from random import Random

DT = 0.20
LENGTH = 112.0
CENTER = -1.0  # AirSimNH first east/west street, coordinates relative to Ego spawn
LIMIT = 2.70   # maximum lateral centre offset
HORIZON = 150
STAGES = ("basics", "traffic", "challenge")
POLICIES = ("ppo", "straight", "random", "rule")
BACKENDS = ("fast", "airsim")
SENSORS = ("state", "rgb", "depth")
PRESETS = {"quick": (4096, 4096, 4096), "standard": (196608, 393216, 614400),
           "long": (589824, 1179648, 1843200)}
FIELDS = ("step", "stage", "policy", "seed", "return", "steps", "success",
          "collision", "offroad", "timeout", "completion", "mean_speed_kmh", "cost", "backend")
OBS_SIZE = 12


def clip(x, lo=-1., hi=1.):
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class State:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    v: float = 0.


def layout(stage, seed):
    """Two parked vehicles on the same road. Inactive ones stay beyond the finish."""
    r = Random(seed)
    n = STAGES.index(stage)
    side = r.choice((-1, 1))
    second = -side if r.random() < .75 else side
    return [(r.uniform(35, 46) if n > 0 else 120., CENTER + side*r.uniform(1.15, 1.58)),
            (r.uniform(78, 88) if n > 1 else 127., CENTER + second*r.uniform(1.15, 1.58))]


def observe(s, cars, previous):
    values = [(s.y-CENTER)/LIMIT, sin(s.yaw), cos(s.yaw), s.v/20., *previous]
    for x,y in cars:
        dx = x-s.x
        if x < LENGTH and -5. < dx < 55.:
            values.extend((1., dx/55., (y-s.y)/6.))
        else:
            values.extend((0., 0., 0.))
    return [clip(v) for v in values]


def controls(action):
    """Both outputs are continuous. The second one is a signed pedal."""
    a, b = map(float, action)
    if not isfinite(a) or not isfinite(b):
        raise ValueError("Non-finite control")
    return .52*clip(a), max(clip(b), 0.), max(-clip(b), 0.)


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
        self.cars = layout(stage, seed)
        self.s = simulator.reset(self.cars, seed)
        self.prev = (0.,0.)
        self.n = self.total = self.speed_sum = 0

    def obs(self):
        return observe(self.s, self.cars, self.prev)

    def step(self, action):
        old = self.s
        a = tuple(clip(float(v)) for v in action)
        if not all(isfinite(float(v)) for v in action):
            raise ValueError("Invalid action")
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
        return self.obs(), float(reward), done, truncated, data


def rule(ep):
    """A deliberately separate feedback baseline, never invoked by PPO."""
    s = ep.s
    target = CENTER
    for x,y in ep.cars:
        if x<LENGTH and -5.5 <= x-s.x < 25:
            target += -1.52 if y>CENTER else 1.52
            break
    return (clip(.28*(target-s.y)-2.35*s.yaw), clip(.32*(8.5-s.v)))
