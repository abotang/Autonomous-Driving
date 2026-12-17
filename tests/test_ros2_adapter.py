"""Offline adapter tests. No ROS installation or simulator required."""
import json
import unittest

from drive.interfaces import (
    COMMAND_TOPIC, DECISION_TOPIC, HEIGHT, OBSERVATION_TOPIC, PLAN_TOPIC, WIDTH,
    Camera, Command, Direct, Header, Maneuver, PathPlan, Scene, State,
)
from drive.ros2_adapter import decode, encode, make_publisher


class AdapterTests(unittest.TestCase):
    header = Header("实验-42", 5, 1_000_000_000)

    def test_publish_round_trip(self):
        h = self.header
        messages = [
            (OBSERVATION_TOPIC, Scene(h, State(2, -1, .2, 4), ((30, 1), (74, -2)), (.1, -.3))),
            (DECISION_TOPIC, Maneuver(h, "right")),
            (DECISION_TOPIC, Direct(h, (-1, 1))),
            (PLAN_TOPIC, Direct(h, (-1, 1))),
            (PLAN_TOPIC, PathPlan(h, ((2, -1), (8, .2)), 8.5)),
            (COMMAND_TOPIC, Command(h, (.125, -.5))),
        ]
        queue = []
        publish = make_publisher(lambda topic, payload: queue.append((topic, payload)))
        for topic, message in messages:
            publish(topic, message)
        self.assertEqual([(topic, decode(topic, text)) for topic, text in queue], messages)
        with self.assertRaises(ValueError):
            publish(COMMAND_TOPIC, Direct(h, (0, 0)))
        self.assertEqual(len(queue), len(messages))

    def test_camera_bytes_and_shape(self):
        import numpy as np
        for sensor, channels in (("rgb", 3), ("depth", 1)):
            with self.subTest(sensor=sensor):
                # A sliced array checks the logical CHW order across row strides.
                image = np.arange(channels * HEIGHT * WIDTH, dtype=np.uint8)
                image = image.reshape(channels, HEIGHT, WIDTH)[:, :, ::-1]
                frame = Camera(self.header, sensor, image, (.5, -.25, 0))
                text = encode(OBSERVATION_TOPIC, frame)
                result = decode(OBSERVATION_TOPIC, text)
                self.assertIsInstance(result, Camera)
                self.assertEqual((result.header, result.sensor, result.ego),
                                 (self.header, sensor, frame.ego))
                self.assertEqual(result.image.dtype, np.uint8)
                np.testing.assert_array_equal(image, result.image)
                for bad in (image[:, :-1, :], image.astype(np.float32)):
                    with self.assertRaises(ValueError):
                        encode(OBSERVATION_TOPIC, Camera(self.header, sensor, bad, frame.ego))
                obj = json.loads(text)
                raw = obj["data"]["image"]
                for bad in (raw[4:], "!" + raw[1:], raw[:-1] + "="):
                    obj["data"]["image"] = bad
                    with self.assertRaises(ValueError):
                        decode(OBSERVATION_TOPIC, json.dumps(obj))

    def test_strict_envelope_and_topic(self):
        text = encode(DECISION_TOPIC, Direct(self.header, (0, 0)))
        # A Direct is legal on both topics, but a packet belongs to only one.
        for topic in (PLAN_TOPIC, "/other", COMMAND_TOPIC):
            with self.assertRaises(ValueError):
                decode(topic, text)
        for bad in ("{", "null", "[]", '{"version":1,' + text[1:]):
            with self.assertRaises(ValueError):
                decode(DECISION_TOPIC, bad)
        for change in ({"version": True}, {"version": 2}, {"type": "Command"},
                       {"type": "Unknown"}, {"extra": 0}, {"data": {}}):
            with self.assertRaises(ValueError):
                decode(DECISION_TOPIC, json.dumps({**json.loads(text), **change}))

    def test_invalid_data_rejected_both_ways(self):
        h = self.header
        with self.assertRaises(ValueError):
            Command(h, (1.01, 0))
        invalid = json.loads(encode(COMMAND_TOPIC, Command(h, (0, 0))))
        invalid["data"]["action"] = [1.01, 0]
        with self.assertRaises(ValueError):
            decode(COMMAND_TOPIC, json.dumps(invalid))
        for topic, obj in [
            (OBSERVATION_TOPIC, Scene(h, State(x=float("nan")), (), (0, 0))),
            (COMMAND_TOPIC, Command(Header("a", -1, 2), (0, 0))),
            (DECISION_TOPIC, Direct(h, (0, -1.2))),
            (PLAN_TOPIC, Direct(h, (float("inf"), 0))),
            (PLAN_TOPIC, PathPlan(h, ((1, 2, 3),), 1)),
            (PLAN_TOPIC, PathPlan(h, (), 1)),
            (DECISION_TOPIC, Maneuver(h, "stop")),
        ]:
            with self.subTest(message=obj):
                with self.assertRaises(ValueError):
                    encode(topic, obj)
                forged = json.dumps(dict(version=1, topic=topic, type=type(obj).__name__,
                                         data=vars(obj)), default=vars)
                with self.assertRaises(ValueError):
                    decode(topic, forged)


if __name__ == "__main__":
    unittest.main()
