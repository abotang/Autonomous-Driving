"""Build a typed local scene or camera sample, then encode the PPO input."""
from math import cos, sin

from .interfaces import (CENTER, HEIGHT, LENGTH, LIMIT, OBS_SIZE, WIDTH,
                         Camera, Observation, Scene, Source)


def observe(s, cars, previous):
    """Keep two fixed slots, including a zero-filled slot for a hidden car."""
    values = [(s.y-CENTER)/LIMIT, sin(s.yaw), cos(s.yaw), s.v/20., *previous]
    for x, y in cars:
        dx = x-s.x
        if x < LENGTH and -5. < dx < 55.:
            values.extend((1., dx/55., (y-s.y)/6.))
        else:
            values.extend((0., 0., 0.))
    if len(values) != OBS_SIZE:
        raise ValueError("状态策略固定使用两个障碍车槽位")
    return [max(-1., min(1., v)) for v in values]


def capture(source: Source, sensor: str) -> Observation:
    if sensor == "state":
        return Scene(source.header, source.s, tuple(source.cars), source.prev)
    if sensor not in ("rgb", "depth"):
        raise ValueError(f"未知传感器 {sensor}")
    # Do not read positions, yaw, layout, or reward on the camera path.
    image = source.sim.image(sensor)
    expected = (3 if sensor == "rgb" else 1, HEIGHT, WIDTH)
    if image.shape != expected or image.dtype != "uint8":
        raise ValueError(f"{sensor} 相机应返回 uint8 {expected}")
    return Camera(source.header, sensor, image, (min(source.s.v/20., 1.), *source.prev))


def policy_input(frame: Observation):
    import numpy as np
    if isinstance(frame, Scene):
        return np.asarray(observe(frame.vehicle, frame.cars, frame.previous), dtype=np.float32)
    return {"image": frame.image, "ego": np.asarray(frame.ego, dtype=np.float32)}


def spaces_for(sensor):
    import numpy as np
    from gymnasium import spaces
    if sensor == "state":
        return spaces.Box(-1., 1., (OBS_SIZE,), dtype=np.float32)
    if sensor not in ("rgb", "depth"):
        raise ValueError(sensor)
    channels = 3 if sensor == "rgb" else 1
    return spaces.Dict({"image": spaces.Box(0, 255, (channels, HEIGHT, WIDTH), dtype=np.uint8),
                        "ego": spaces.Box(-1., 1., (3,), dtype=np.float32)})
