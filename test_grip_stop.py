"""Offline checks. No serial connection."""
import unittest
from unittest.mock import Mock

import numpy as np

from mirror_arm import GRIP_LIMIT, GRIP_STOP_LOAD, GRIPPER_SPEED, GripMonitor, engage, hold_grip, step_goal


class GripTest(unittest.TestCase):
    def test_limit_before_enable(self):
        bus = Mock()
        bus.calibration = {"gripper": Mock(range_min=20, range_max=3425)}
        pos = {"gripper": 1700}
        off = {"gripper": 0}
        bus.sync_read.side_effect = [off, off, off, off, pos, pos, {"gripper": 1}]
        bus.read.side_effect = [0, GRIP_LIMIT, GRIPPER_SPEED]
        self.assertTrue(engage(bus, pos))
        bus.enable_torque.assert_not_called()
        self.assertIsNone(engage(bus, pos))
        bus.write.assert_any_call("Torque_Limit", "gripper", GRIP_LIMIT, normalize=False, num_retry=2)
        bus.write.assert_called_with("Goal_Speed", "gripper", GRIPPER_SPEED, normalize=False, num_retry=2)
        bus.enable_torque.assert_called_once()
        for call in bus.sync_read.call_args_list + bus.read.call_args_list:  # one damaged message stopped run face_1
            self.assertEqual(call.kwargs.get("num_retry"), 2)

    def test_closing_at_limit_while_moving(self):
        bus = Mock()
        monitor = GripMonitor()
        samples = [(97.80, 500, 172), (94.45, 500, 180), (91.13, 500, 176),
                   (87.75, 500, 172), (84.82, 500, 184), (81.53, 500, 192)]
        for i, (position, speed, load) in enumerate(samples):
            bus.read.side_effect = [speed, load]
            self.assertIsNone(monitor.check(bus, position, 0, i * 0.2))
        bus.read.side_effect = [500, 200]
        self.assertEqual(monitor.check(bus, 78.30, 0, 1.2), "Closing load limit")
        self.assertIn("Reverse", monitor.check(bus, 78.30, 0, 1.3))
        bus.read.side_effect = [-500, -180]
        self.assertIsNone(monitor.check(bus, 78.30, 100, 1.4))
        bus.read.side_effect = [-500, -200]
        self.assertEqual(monitor.check(bus, 80, 100, 1.5), "Opening load limit")
        self.assertIn("Reverse", monitor.check(bus, 80, 100, 1.6))
        bus.read.side_effect = [500, 180]
        self.assertIsNone(monitor.check(bus, 80, 0, 1.7))

    def test_open_at_lower_active_limit(self):
        bus = Mock()
        bus.read.side_effect = [-450, 150]
        self.assertEqual(GripMonitor().check(bus, 50, 100, 0, limit=150), "Opening load limit")

    def test_load_stop_and_reopen(self):
        bus = Mock()
        bus.read.side_effect = [0, GRIP_STOP_LOAD, -500, GRIP_STOP_LOAD, 0, -GRIP_STOP_LOAD,
                                1700, 49, 0, 0, 500, 20]
        monitor = GripMonitor()
        self.assertIsNone(monitor.check(bus, 50, 0, 0))
        self.assertIsNone(monitor.check(bus, 49, 0, 0.1))
        self.assertEqual(monitor.check(bus, 49, 0, 0.2), "Load stop")
        prev = {"gripper": 48}
        hold_grip(bus, prev)
        bus.write.assert_called_once_with("Goal_Position", "gripper", 1700, normalize=False, num_retry=2)
        self.assertEqual(prev["gripper"], 49)
        self.assertIn("Reverse", monitor.check(bus, 49, 0, 0.3))
        self.assertIsNone(monitor.check(bus, 49, 100, 0.4))
        self.assertIsNone(monitor.check(bus, 50, 100, 0.5))
        self.assertEqual(monitor.blocked, 0)

    def test_open_stall(self):
        bus = Mock()
        bus.read.return_value = 0
        monitor = GripMonitor()
        self.assertIsNone(monitor.check(bus, 50, 100, 0))
        self.assertEqual(monitor.check(bus, 50, 100, 0.31), "No progress")

    def test_grip_lead(self):
        pos = {"gripper": 50}
        for target in ({"gripper": 100}, {"gripper": 0}):
            goal = step_goal(target, pos, pos)
            self.assertLess(abs(goal["gripper"] - 50), 2)
            self.assertEqual(step_goal(target, pos, goal), goal)
        self.assertIsNone(step_goal(pos, pos, {"gripper": 53}))

    def test_cookie_stop_and_reopen(self):
        from test_feed_env import FeedEnv, run_expert

        env = FeedEnv()
        run_expert(env, 0, stop=106)
        close = np.array([0.] * 5 + [-1.])
        for _ in range(20):
            env.step(close)
            if env.grip_stop.hold is not None:
                break
        hold = env.grip_stop.hold
        self.assertIsNotNone(hold)
        self.assertGreater(hold, 0)
        env.step(close)
        self.assertEqual(env.d.ctrl[5], hold)
        env.step(-close)
        self.assertIsNone(env.grip_stop.hold)
        self.assertGreater(env.d.ctrl[5], hold)


if __name__ == "__main__":
    unittest.main()
