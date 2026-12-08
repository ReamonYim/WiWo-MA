"""Check the observation boundary and the counterfactual state contract."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/research"))

from dcn_env import WiWoMAEnv, communication  # noqa: E402


class World:
    time = 0.

    def snapshot(self):
        return self.time

    def restore(self, snapshot):
        self.time = snapshot

    def state(self):
        return dict(timestamp=self.time, positions=np.ones((16, 3))*self.time,
                    rotations=np.broadcast_to(np.eye(3), (16, 3, 3)))

    def advance_to(self, target):
        self.time = target
        return self.state()

    def submit_many(self, commands):
        if commands == ["illegal"]:
            raise ValueError("Rejected action")


class Field:
    profile = {}

    def __call__(self, states):
        return np.stack([np.full((40, 64, 64), x["timestamp"]*.01, np.complex64) for x in states])

    def observe(self, states):
        full = self(states)
        return full[:, :, :4, ::8], communication(full)


class TestEnv(unittest.TestCase):
    def test_resident_policy_observation_and_snapshot(self):
        env = WiWoMAEnv(World(), Field(), resident=True)
        first = env.reset()
        first["partial_csi"][:] = 1
        self.assertEqual(float(abs(env.get_observation()["partial_csi"]).max()), 0.)
        self.assertEqual(env.get_full_channel().shape, (40, 64, 64))
        self.assertEqual(env.clone_state(), 0.)
        branches = env.batch_step([[], []])
        self.assertEqual(env.clone_state(), 0.)
        self.assertNotIn("H", branches[0][0])
        after, reward, info = env.step([])
        self.assertEqual(env.clone_state(), .4)
        self.assertEqual(info["time_s"], .4)
        self.assertEqual(reward, branches[0][1])
        np.testing.assert_array_equal(after["partial_csi"], env.get_full_channel()[:, :4, ::8])
        with self.assertRaises(ValueError):
            env.step(["illegal"])
        self.assertEqual(env.clone_state(), .4)
        self.assertEqual(env.native_state_queries, 0)


if __name__ == "__main__":
    unittest.main()
