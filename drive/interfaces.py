"""Transport-independent RoadLab messages and module boundaries.

All positions use the local AirSim road frame, +x forward and +y right.
An episode owns its own simulated clock. A header identifies one input sample.
"""
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

if TYPE_CHECKING:
    from numpy import ndarray

DT = 0.20
LENGTH = 112.0
CENTER = -1.0
LIMIT = 2.70
OBS_SIZE = 12
HEIGHT, WIDTH = 64, 96
Pair: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class Header:
    episode_id: str
    step: int
    stamp_ns: int
    frame_id: str = "roadlab_ned"


@dataclass(frozen=True)
class State:
    x: float = 0.
    y: float = 0.
    yaw: float = 0.
    v: float = 0.


@dataclass(frozen=True)
class Scene:
    """World coordinates for the rule baseline and for encoding state observations."""
    header: Header
    vehicle: State
    cars: tuple[Pair, ...]
    previous: Pair


@dataclass(frozen=True)
class Camera:
    """CHW uint8. Only speed and action history accompany the image."""
    header: Header
    sensor: Literal["rgb", "depth"]
    image: "ndarray"
    ego: tuple[float, float, float]


Observation: TypeAlias = Scene | Camera


@dataclass(frozen=True)
class Maneuver:
    header: Header
    intent: Literal["left", "right", "keep"]


@dataclass(frozen=True)
class Direct:
    """End-to-end policies supply normalized steering and a signed pedal."""
    header: Header
    action: Pair


@dataclass(frozen=True)
class PathPlan:
    header: Header
    path: tuple[Pair, ...]
    speed_mps: float


@dataclass(frozen=True)
class Command:
    header: Header
    action: Pair

    def __post_init__(self):
        if len(self.action) != 2 or any(not isfinite(v) or abs(v) > 1 for v in self.action):
            raise ValueError("控制指令必须是两个位于 [-1, 1] 的有限数")


Decision: TypeAlias = Maneuver | Direct
Plan: TypeAlias = PathPlan | Direct


class CameraSource(Protocol):
    def image(self, sensor: str) -> "ndarray": ...


class Source(Protocol):
    @property
    def header(self) -> Header: ...
    s: State
    cars: list[Pair]
    prev: Pair
    sim: CameraSource


class Perception(Protocol):
    def __call__(self, source: Source, sensor: str, /) -> Observation: ...


class Decider(Protocol):
    def __call__(self, frame: Observation, /) -> Decision: ...


class Planner(Protocol):
    def __call__(self, frame: Observation, decision: Decision, /) -> Plan: ...


class Controller(Protocol):
    def __call__(self, frame: Observation, plan: Plan, /) -> Command: ...


class Publisher(Protocol):
    def __call__(self, topic: str, message: Observation | Decision | Plan | Command, /) -> None: ...


# Project topics for the future adapter. No dependency on rclpy or ROS messages.
OBSERVATION_TOPIC = "/roadlab/observation"
DECISION_TOPIC = "/roadlab/decision"
PLAN_TOPIC = "/roadlab/plan"
COMMAND_TOPIC = "/roadlab/command"
