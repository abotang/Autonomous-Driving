"""Exercise the actual PPO device and serialization paths without learning or RPC."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from drive.compute import check_policy, default_device, resolve_device


class PolicyCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        previous = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        cls.info = resolve_device(default_device(), torch)

    def check_round_trip(self, sensor):
        import numpy as np
        from drive.learning import DriveEnv, PPO, policy_options

        # Construct the same observation and action spaces used by AirSim without
        # opening any sockets, driving, or updating the policy.
        with ExitStack() as stack:
            stack.enter_context(patch("drive.learning.simulator"))
            env = DriveEnv("airsim", "challenge", 17, sensor)
            stack.callback(env.close)
            env.observation_space.seed(17)
            obs = env.observation_space.sample()
            model = PPO(**policy_options(sensor), env=env, n_steps=2, batch_size=2,
                        device=self.info["device"], seed=17)
            check_policy(model, self.info)
            before, _ = model.predict(obs, deterministic=True)
            self.assertTrue(env.action_space.contains(before))
            directory = stack.enter_context(tempfile.TemporaryDirectory())
            path = Path(directory) / "untrained.zip"
            model.save(str(path))
            restored = PPO.load(str(path), device=self.info["device"])
            check_policy(restored, self.info)
            after, _ = restored.predict(obs, deterministic=True)
            self.assertEqual(restored.num_timesteps, 0)
            np.testing.assert_allclose(before, after, atol=1e-5)

    def test_state(self):
        self.check_round_trip("state")

    def test_rgb(self):
        self.check_round_trip("rgb")

    def test_depth(self):
        self.check_round_trip("depth")


if __name__ == "__main__":
    unittest.main()
