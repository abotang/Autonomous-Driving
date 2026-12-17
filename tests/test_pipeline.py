"""End-to-end interface checks without downloads, ROS, model updates or GUI."""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from drive.control import control, controls
from drive.decision import Driver, rule_decision
from drive.evaluation import rollout
from drive.interfaces import (
    CENTER, COMMAND_TOPIC, DECISION_TOPIC, OBSERVATION_TOPIC, PLAN_TOPIC,
    Camera, Command, Direct, Header, Maneuver, PathPlan, Scene, State,
)
from drive.loopback import run
from drive.pipeline import Pipeline
from drive.planning import plan
from drive.ros2_adapter import decode, make_publisher
from drive.task import Bicycle, Episode


class PipelineTests(unittest.TestCase):
    def test_maneuvers_generate_a_reference_and_commands(self):
        for dx, side, intent, shift in [(18, 1, "left", -1.52), (12, -1, "right", 1.52),
                                        (35, -1, "keep", 0)]:
            with self.subTest(intent=intent):
                origin = State(20, CENTER, 0, 10)
                frame = Scene(Header("session", 0, 0), origin, ((20+dx, CENTER+side),), (0, 0))
                result = Pipeline("state", rule_decision).act(frame)
                self.assertEqual(result.decision, Maneuver(frame.header, intent))
                self.assertIsInstance(result.plan, PathPlan)
                self.assertEqual(result.plan.path[0], (20, CENTER))
                self.assertEqual(result.plan.path[-1], (32, CENTER+shift))
                self.assertAlmostEqual(result.command.action[0], .28*shift)
                self.assertAlmostEqual(result.trace()["brake"], .48)
                self.assertEqual(result.trace()["throttle"], 0.)

    def test_reference_round_trip_and_replay(self):
        log = []
        row, record = rollout(Bicycle(), "fast", "challenge", 10000, "rule", trace=True,
            publish=make_publisher(lambda topic, text: log.append((topic, decode(topic, text)))))
        self.assertEqual(row["steps"], 77)
        self.assertEqual(run(log=lambda line: None)["return"], row["return"])
        self.assertEqual(len(log), 4*row["steps"])
        self.assertEqual(len(record["pipeline"]), row["steps"])
        for i, event in enumerate(record["pipeline"]):
            batch = log[i*4:i*4+4]
            self.assertEqual([t for t, _ in batch],
                             [OBSERVATION_TOPIC, DECISION_TOPIC, PLAN_TOPIC, COMMAND_TOPIC])
            frame, intent, path, cmd = [msg for _, msg in batch]
            self.assertEqual({m.header for _, m in batch}, {frame.header})
            self.assertEqual(frame.header.stamp_ns, i*200_000_000)
            self.assertEqual(event["intent"], intent.intent)
            self.assertEqual(event["path"], path.path)
            self.assertEqual((event["steering"], event["throttle"], event["brake"]),
                             controls(cmd.action))

    def test_stage_replacement_and_stale_frames(self):
        ep = Episode(Bicycle(), "fast", "challenge", 42)
        frame = Scene(ep.header, ep.s, tuple(ep.cars), ep.prev)
        custom = PathPlan(frame.header, ((ep.s.x, ep.s.y), (8., 1.)), 1.)
        planner = Mock(return_value=custom)
        pipe = Pipeline("state", rule_decision, planner=planner)
        result = pipe.act(frame)
        planner.assert_called_once_with(frame, result.decision)
        self.assertEqual(result.command, control(frame, custom))
        ep.apply(result.command)
        # Reject stale commands, mixed planning inputs and same-seed resets.
        with self.assertRaises(ValueError):
            ep.apply(result.command)
        other = Episode(Bicycle(), "fast", "challenge", 42)
        with self.assertRaises(ValueError):
            other.apply(result.command)
        with self.assertRaises(ValueError):
            pipe.act(pipe.sense(ep))
        fresh = replace(frame, header=ep.header)
        for fn, msg in ((plan, result.decision), (control, custom)):
            with self.assertRaises(ValueError):
                fn(fresh, msg)
        self.assertEqual(ep.n, 1)

    def test_external_actor_is_not_combined_with_a_second_decider(self):
        ep = Episode(Bicycle(), "fast", "challenge", 22)
        pipe = Pipeline("state")
        frame = pipe.sense(ep)
        result = pipe.act(frame, action=(2., -.25))
        self.assertEqual(result.command.action, (1., -.25))
        self.assertIs(result.decision, result.plan)
        self.assertEqual(result.trace()["path"], ())
        self.assertIsNone(result.trace()["speed_mps"])
        with self.assertRaises(ValueError):
            pipe.act(frame, action=(0., float("nan")))
        with self.assertRaises(ValueError):
            Pipeline("state", Driver("straight", 1)).act(frame, action=(0., 0.))

    def test_gym_camera_step_and_wire_have_no_world_pose(self):
        import numpy as np
        from drive.learning import DriveEnv
        for sensor, channels in (("rgb", 3), ("depth", 1)):
            with self.subTest(sensor=sensor):
                sim = Bicycle()
                sim.image = Mock(return_value=np.ones((channels, 64, 96), dtype=np.uint8))
                events = []
                with patch("drive.learning.simulator", return_value=sim):
                    env = DriveEnv("airsim", "challenge", 11, sensor,
                                   publish=lambda topic, item: events.append(item))
                try:
                    first, _ = env.reset()
                    action = np.array([.2, .6], dtype=np.float32)
                    second, *_ = env.step(action)
                    self.assertTrue(all(env.observation_space.contains(o) for o in (first, second)))
                    self.assertEqual(sim.image.call_count, 2)
                    self.assertEqual([type(x) for x in events], [Camera, Direct, Direct, Command, Camera])
                    self.assertEqual(set(vars(events[0])), {"header", "sensor", "image", "ego"})
                    self.assertEqual(set(second), {"image", "ego"})
                    np.testing.assert_allclose(second["ego"][1:], action)
                    # Real rollout should pass one image to the PPO model for each action.
                    model = Mock(num_timesteps=0)
                    model.predict.return_value = (action, None)
                    row, trace = rollout(sim, "airsim", "challenge", 11, "ppo", model, True, sensor)
                    self.assertEqual(sim.image.call_count, 2 + row["steps"])
                    self.assertEqual(len(trace["images"]), row["steps"])
                    self.assertTrue(all(x["intent"] == "direct" for x in trace["pipeline"]))
                    self.assertEqual(set(model.predict.call_args.args[0]), {"image", "ego"})
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
