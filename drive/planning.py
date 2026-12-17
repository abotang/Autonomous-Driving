"""Short reference paths for the straight RoadLab course."""
from .interfaces import CENTER, Decision, Direct, Observation, PathPlan, Plan, Scene


def plan(frame: Observation, decision: Decision) -> Plan:
    if frame.header != decision.header:
        raise ValueError("决策和观测不属于同一帧")
    if isinstance(decision, Direct):
        # The existing PPO and open-loop baselines already specify both actuators.
        return decision
    if not isinstance(frame, Scene):
        raise ValueError("几何规划需要自车位置")
    offset = {"keep": 0., "left": -1.52, "right": 1.52}[decision.intent]
    start = frame.vehicle
    # Blend into the desired lateral reference over a 12 m horizon. Zero
    # endpoint slopes align with the road. Regenerate at each simulation step.
    points = []
    for i in range(13):
        t = i / 12.
        blend = t*t*(3.-2.*t)
        y = (1.-blend)*start.y + blend*(CENTER+offset)
        points.append((start.x+i, y))
    return PathPlan(frame.header, tuple(points), speed_mps=8.5)
