"""Behavior selection. Learned policies receive only their declared observation."""
from math import isfinite
from random import Random

from .interfaces import CENTER, LENGTH, Decision, Direct, Header, Maneuver, Observation, Scene
from .perception import policy_input


def direct(header: Header, action) -> Direct:
    steer, pedal = map(float, action)
    if not (isfinite(steer) and isfinite(pedal)):
        raise ValueError("动作必须是两个有限数")
    # Match the original Gymnasium action bounds, including for external actors.
    return Direct(header, (max(-1., min(1., steer)), max(-1., min(1., pedal))))


def rule_decision(frame: Observation) -> Maneuver:
    if not isinstance(frame, Scene):
        raise ValueError("规则基线需要结构化场景")
    for x, y in frame.cars:
        if x < LENGTH and -5.5 <= x-frame.vehicle.x < 25:
            # Positive y is right in AirSim's local NED frame.
            return Maneuver(frame.header, "left" if y > CENTER else "right")
    return Maneuver(frame.header, "keep")


class Driver:
    """One policy per episode. SB3 samples training actions outside this class."""

    def __init__(self, policy: str, seed: int, model=None):
        if policy not in ("ppo", "rule", "random", "straight"):
            raise ValueError(f"未知策略 {policy}")
        if policy == "ppo" and model is None:
            raise ValueError("PPO 推理需要已加载的模型")
        self.policy, self.model = policy, model
        self.rng = Random(seed + 120000)

    def __call__(self, frame: Observation) -> Decision:
        if self.policy == "rule":
            return rule_decision(frame)
        if self.policy == "ppo":
            action, _ = self.model.predict(policy_input(frame), deterministic=True)
        elif self.policy == "random":
            action = (self.rng.uniform(-1, 1), self.rng.uniform(-1, 1))
        else:
            action = (0., .55)
        return direct(frame.header, action)
