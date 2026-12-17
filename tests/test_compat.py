"""Regression fixtures from the original RoadLab bicycle simulator, no training."""
import unittest
from unittest.mock import Mock

from drive.evaluation import rollout
from drive.task import Bicycle, Episode


class CompatibilityTests(unittest.TestCase):
    def assert_vector(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for i, (observed, reference) in enumerate(zip(actual, expected)):
            self.assertAlmostEqual(observed, reference, delta=1e-6, msg=f"component {i}")

    def test_state_order_and_action_history(self):
        ep = Episode(Bicycle(), "fast", "challenge", 10003)
        # Only the first car is in range. Preserve the second car's empty slot.
        self.assert_vector(ep.obs(), (
            .37037037, .01516264, .99988504, 0, 0, 0,
            1, .66980334, -.38682282, 0, 0, 0,
        ))
        obs, reward, done, truncated, _ = ep.step((.25, .75))
        self.assert_vector(obs, (
            .37101779, .01745775, .99984760, .04388673, .25, .75,
            1, .66788794, -.38711415, 0, 0, 0,
        ))
        self.assertAlmostEqual(reward, -.00593374, delta=1e-6)
        self.assertFalse(done or truncated)

    def test_reference_rollouts(self):
        # Policy, seed, end condition, steps, return, completion, speed, sampled action.
        cases = [
            ("rule", 10000, "success", 77, 51.47159, 1., 26.461, 45, (-.20460931, .23461655)),
            ("rule", 10017, "success", 75, 51.72604, 1., 27.428, 45, (.18230588, .14608874)),
            ("random", 10003, "timeout", 150, -12.48180, .27021, 3.704, 22, (.31185788, -.59533719)),
            ("straight", 10000, "collision", 31, -13.17067, .33889, 23.242, 15, (0., .55)),
            ("straight", 10003, "collision", 43, -1.76193, .69522, 33.257, 32, (0., .55)),
        ]
        for policy, seed, outcome, steps, total, progress, speed, frame, action in cases:
            with self.subTest(policy=policy, seed=seed):
                row, replay = rollout(Bicycle(), "fast", "challenge", seed, policy, trace=True)
                self.assertEqual((row["policy"], row["seed"], row["steps"]), (policy, seed, steps))
                for key in ("success", "collision", "offroad", "timeout"):
                    self.assertEqual(row[key], int(key == outcome))
                self.assertAlmostEqual(row["return"], total, delta=2e-5)
                self.assertAlmostEqual(row["completion"], progress, delta=2e-5)
                self.assertAlmostEqual(row["mean_speed_kmh"], speed, delta=.002)
                self.assert_vector(replay["frames"][frame][4:6], action)

    def test_ppo_actions_reach_simulator_unchanged(self):
        # A deliberately poor policy leaves the road. A rule override would
        # hide this failure, possibly even if the replay showed raw actions.
        sim = Bicycle()
        sim.advance = Mock(wraps=sim.advance)
        action = (.04, .70)
        model = Mock(num_timesteps=777)
        model.predict.return_value = (action, None)
        row, replay = rollout(sim, "fast", "challenge", 10000, "ppo", model=model,
                              sensor="state", trace=True)
        self.assertEqual((row["offroad"], row["steps"], row["step"]), (1, 25, 777))
        self.assertAlmostEqual(row["return"], -4.92307, delta=2e-5)
        self.assertEqual(model.predict.call_count, row["steps"])
        self.assertEqual(sim.advance.call_count, row["steps"])
        self.assertEqual(len(replay["frames"]), row["steps"] + 1)
        for i, call in enumerate(sim.advance.call_args_list):
            self.assert_vector(call.args[0], action)
            self.assert_vector(replay["frames"][i][4:6], action)
            prediction = model.predict.call_args_list[i]
            self.assertTrue(prediction.kwargs["deterministic"])
            self.assert_vector(prediction.args[0][4:6], action if i else (0., 0.))


if __name__ == "__main__":
    unittest.main()
