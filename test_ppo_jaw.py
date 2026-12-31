"""Checks of the PPO pickup environment. No serial connection."""
import unittest
from unittest.mock import patch

import numpy as np

from ppo_jaw import SNACKS, UNSEEN, JawEnv, evaluate, fast_ik


class JawTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = JawEnv()

    def test_gymnasium_rules(self):
        from gymnasium.utils.env_checker import check_env
        check_env(self.env, skip_render_check=True)

    def test_jaws_follow_the_action(self):
        self.env.reset(seed=1)
        before = self.env._tcp().copy()
        for _ in range(60):  # the shoulder first has to overcome its friction
            left = before + [0.02, 0, 0] - self.env._tcp()
            self.env.step([*np.clip(left / 0.004, -1, 1), 0, 0])
        moved = (self.env._tcp() - before) * 1000
        self.assertLess(abs(moved - [20, 0, 0]).max(), 2.5)

    def test_floor_stops_a_downward_action(self):
        self.env.reset(seed=2)
        for _ in range(40):
            _, _, end, _, _ = self.env.step([0, 0, -1, 0, 0])
            tcp = self.env._place(self.env.command)
            self.assertGreater(tcp[2], self.env.floor - 0.001)
            if end:
                break

    def test_closed_jaws_in_the_air_do_not_count(self):
        self.env.reset(seed=3)
        for _ in range(100):
            _, _, end, _, info = self.env.step([0, 0, 0.2, -1, 0])
            self.assertFalse(info["is_success"])
            if end:
                break

    def test_reward_stays_small(self):
        """A failed simulation once gave a reward of minus ten million."""
        rng, faults = np.random.default_rng(0), 0
        for seed in range(40):
            self.env.reset(seed=seed)
            push, end, late = rng.uniform(-1, 1, 5) * [1, 1, 1, 0.3, 1] - [0, 0, 0.5, 0.7, 0], False, False
            while not (end or late):
                _, reward, end, late, info = self.env.step(push + rng.normal(0, 0.6, 5))
                self.assertLess(abs(reward), 40)
            faults += info["fault"] == "Simulation failed."
        print("failed simulations", faults, "of 40")

    def test_jaws_turn_to_the_narrow_side(self):
        for seed in range(4):
            self.env.reset(seed=seed, options=dict(snacks=["almond"]))
            obs, _, _, _, _ = self.env.step(np.zeros(5))
            for _ in range(60):
                action = fast_ik(obs, {})
                obs, *_ = self.env.step([0, 0, 0, 0, action[4]])
            jaw = self.env.d.body("gripper").xmat.reshape(3, 3)[:, 0]
            self.assertLess(self.env._reach(jaw) - self.env.size[1], 0.001)

    def test_constant_turning_is_safe(self):
        for side in (-1, 1):
            self.env.reset(seed=4)
            for _ in range(80):
                _, _, end, _, info = self.env.step([0, 0, 0, 0, side])
                self.assertFalse(end, info["fault"])

    def test_every_snack_rests_on_the_plate(self):
        for snack in (*SNACKS, *UNSEEN):
            self.env.reset(seed=5, options=dict(snacks=[snack]))
            start = self.env.d.xpos[self.env.base.snack].copy()
            for _ in range(20):
                self.env.step(np.zeros(5))
            self.assertLess(np.linalg.norm(self.env.d.xpos[self.env.base.snack] - start), 0.002, snack)

    def test_jaws_notice_a_thin_almond(self):
        """The jaw goal stopped at zero, so a grip narrower than 8 mm did not count."""
        with patch.dict(SNACKS, almond=("ellipsoid", (17, 17), (9, 9), (8, 8))):
            rows = evaluate(fast_ik, range(12), dict(snacks=["almond"]))
        self.assertGreaterEqual(sum(row["lifted"] for row in rows), 8)

    def test_same_seed_same_result(self):
        self.assertEqual(evaluate(fast_ik, [7, 8]), evaluate(fast_ik, [7, 8]))


if __name__ == "__main__":
    unittest.main()
