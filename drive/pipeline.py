"""Synchronous Python orchestration. Hooks are optional and never replace control."""
from dataclasses import dataclass

from .control import control, controls
from .decision import direct
from .interfaces import (
    COMMAND_TOPIC, DECISION_TOPIC, OBSERVATION_TOPIC, PLAN_TOPIC,
    Command, Controller, Decider, Decision, Maneuver, Observation, PathPlan,
    Perception, Plan, Planner, Publisher, Source,
)
from .perception import capture
from .planning import plan


@dataclass(frozen=True)
class Result:
    decision: Decision
    plan: Plan
    command: Command

    def trace(self):
        """Small replay record. Never include privileged coordinates for a direct policy."""
        steering, throttle, brake = controls(self.command.action)
        return dict(intent=self.decision.intent if isinstance(self.decision, Maneuver) else "direct",
                    path=self.plan.path if isinstance(self.plan, PathPlan) else (),
                    speed_mps=self.plan.speed_mps if isinstance(self.plan, PathPlan) else None,
                    steering=steering, throttle=throttle, brake=brake)


class Pipeline:
    """Either run a decider or accept the action sampled externally by SB3."""

    def __init__(self, sensor: str, decider: Decider | None = None, *,
                 perception: Perception = capture, planner: Planner = plan,
                 controller: Controller = control, publish: Publisher | None = None):
        self.sensor, self.decider = sensor, decider
        self.perception, self.planner, self.controller = perception, planner, controller
        self.publish = publish

    def _emit(self, topic, message, header):
        if message.header != header:
            raise ValueError(f"消息与当前帧不匹配 {topic}")
        if self.publish is not None:
            self.publish(topic, message)

    def sense(self, source: Source) -> Observation:
        frame = self.perception(source, self.sensor)
        self._emit(OBSERVATION_TOPIC, frame, source.header)
        return frame

    def act(self, frame: Observation, *, action=None) -> Result:
        if self.decider is None:
            if action is None:
                raise ValueError("请传入外部动作或配置决策器")
            decision = direct(frame.header, action)
        else:
            if action is not None:
                raise ValueError("不能同时启用内部决策器和外部动作")
            decision = self.decider(frame)
        self._emit(DECISION_TOPIC, decision, frame.header)
        reference = self.planner(frame, decision)
        self._emit(PLAN_TOPIC, reference, frame.header)
        cmd = self.controller(frame, reference)
        if not isinstance(cmd, Command):
            raise TypeError("控制器必须返回 Command")
        self._emit(COMMAND_TOPIC, cmd, frame.header)
        return Result(decision, reference, cmd)
