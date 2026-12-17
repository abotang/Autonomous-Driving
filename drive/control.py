"""Convert a path reference or a direct policy action to vehicle controls."""
from math import isfinite

from .interfaces import Command, Direct, Observation, Plan, Scene


def clip(x, lo=-1., hi=1.):
    return max(lo, min(hi, x))


def controls(action):
    """AirSim inputs are normalized, including steering (not a wheel angle)."""
    steer, pedal = map(float, action)
    if not (isfinite(steer) and isfinite(pedal)):
        raise ValueError("Non-finite control")
    return .52*clip(steer), max(clip(pedal), 0.), max(-clip(pedal), 0.)


def control(frame: Observation, plan: Plan) -> Command:
    if frame.header != plan.header:
        raise ValueError("规划和观测不属于同一帧")
    if isinstance(plan, Direct):
        return Command(frame.header, plan.action)
    if not isinstance(frame, Scene):
        raise ValueError("参考路径跟踪需要自车位置")
    # Match the previous straight-road controller using the path endpoint.
    s = frame.vehicle
    target_y = plan.path[-1][1]
    steer = clip(.28*(target_y-s.y) - 2.35*s.yaw)
    pedal = clip(.32*(plan.speed_mps-s.v))
    return Command(frame.header, (steer, pedal))
