"""RoadLab JSON text for a future ROS 2 std_msgs/String.data transport.

No ROS runtime, nodes or Autoware messages. Version 1 fixes camera frames to
base64-encoded uint8 bytes in CHW order, with shape determined by the sensor.
"""
import base64
import json
import math
from dataclasses import fields
from numbers import Real
from typing import Callable

from .interfaces import (
    COMMAND_TOPIC, DECISION_TOPIC, HEIGHT, OBSERVATION_TOPIC, PLAN_TOPIC, WIDTH,
    Camera, Command, Direct, Header, Maneuver, PathPlan, Publisher, Scene, State,
)

Message = Scene | Camera | Maneuver | Direct | PathPlan | Command
VERSION = 1
_TOPICS = {
    OBSERVATION_TOPIC: (Scene, Camera),
    DECISION_TOPIC: (Maneuver, Direct),
    PLAN_TOPIC: (PathPlan, Direct),
    COMMAND_TOPIC: (Command,),
}


def _types(topic):
    if not isinstance(topic, str) or topic not in _TOPICS:
        raise ValueError("Unknown RoadLab topic")
    return _TOPICS[topic]


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real):
        raise ValueError("Expected a number")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError("Number out of range") from exc
    if not math.isfinite(value):
        raise ValueError("Non-finite number")
    return value


def _vector(values, size=2, *, bounded=False):
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"Expected {size} components")
    result = tuple(map(_number, values))
    if bounded and any(abs(x) > 1 for x in result):
        raise ValueError("Expected normalized values in [-1, 1]")
    return result


def _image(sensor, image, writing):
    import numpy as np
    shape = (3 if sensor == "rgb" else 1, HEIGHT, WIDTH)
    if writing:
        if not isinstance(image, np.ndarray) or image.shape != shape or image.dtype != np.uint8:
            raise ValueError(f"Expected uint8 CHW image {shape}")
        return base64.b64encode(image.tobytes(order="C")).decode("ascii")
    size = math.prod(shape)
    if not isinstance(image, str) or len(image) != 4 * ((size + 2) // 3):
        raise ValueError("Unexpected encoded image size")
    raw = base64.b64decode(image, validate=True)
    if len(raw) != size:
        raise ValueError("Unexpected decoded image size")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()


def _fields(cls, value, writing):
    if writing and type(value) is cls:
        value = vars(value)
    elif writing or not isinstance(value, dict):
        raise ValueError(f"Expected {cls.__name__}")
    if value.keys() != {f.name for f in fields(cls)}:
        raise ValueError(f"Invalid {cls.__name__} fields")
    return value.copy()


def _convert(cls, value, *, writing):
    """Use identical checks on locally published and received messages."""
    data = _fields(cls, value, writing)
    header = _fields(Header, data["header"], writing)
    for k in ("episode_id", "frame_id"):
        if not isinstance(header[k], str) or not header[k].strip():
            raise ValueError(f"Invalid {k}")
    for k in ("step", "stamp_ns"):
        if type(header[k]) is not int or header[k] < 0:
            raise ValueError(f"Invalid {k}")
    data["header"] = header if writing else Header(**header)
    if cls in (Direct, Command):
        data["action"] = _vector(data["action"], bounded=True)
    elif cls is Maneuver:
        if data["intent"] not in ("left", "right", "keep"):
            raise ValueError("Unknown maneuver")
    elif cls is Camera:
        if data["sensor"] not in ("rgb", "depth"):
            raise ValueError("Unknown camera sensor")
        data["ego"] = _vector(data["ego"], 3, bounded=True)
        data["image"] = _image(data["sensor"], data["image"], writing)
    else:
        key = "cars" if cls is Scene else "path"
        if not isinstance(data[key], (tuple, list)) or (cls is PathPlan and not data[key]):
            raise ValueError(f"Invalid {key}")
        data[key] = tuple(map(_vector, data[key]))
        if cls is Scene:
            state = _fields(State, data["vehicle"], writing)
            state = {k: _number(v) for k, v in state.items()}
            data["vehicle"] = state if writing else State(**state)
            data["previous"] = _vector(data["previous"], bounded=True)
        else:
            data["speed_mps"] = _number(data["speed_mps"])
    return data if writing else cls(**data)


def encode(topic: str, message: Message) -> str:
    cls = type(message)
    if cls not in _types(topic):
        raise ValueError("Message type does not match topic")
    return json.dumps(dict(version=VERSION, topic=topic, type=cls.__name__,
                           data=_convert(cls, message, writing=True)),
                      allow_nan=False, separators=(",", ":"))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def decode(topic: str, payload: str) -> Message:
    types = _types(topic)
    if not isinstance(payload, str):
        raise ValueError("Expected a JSON string")
    obj = json.loads(payload, object_pairs_hook=_unique)
    if not isinstance(obj, dict) or obj.keys() != {"version", "topic", "type", "data"}:
        raise ValueError("Invalid RoadLab envelope")
    if type(obj["version"]) is not int or obj["version"] != VERSION or obj["topic"] != topic:
        raise ValueError("Version or topic mismatch")
    for cls in types:
        if obj["type"] == cls.__name__:
            return _convert(cls, obj["data"], writing=False)
    raise ValueError("Unknown message type for topic")


def make_publisher(send_text: Callable[[str, str], None]) -> Publisher:
    def publish(topic: str, message: Message, /) -> None:
        send_text(topic, encode(topic, message))
    return publish
