"""Offline checks of the joint correction with a friction model. No serial connection."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from align_pickup import ReferenceAlign
from grasp_arm import SHOULDER_SPEED, AlignmentMotion, FastMotion
from hover_arm import ARM_JOINTS, LEAD_DEAD_ZONE, HoverMotion, JointCorrection
from plan_delivery import LIFT_SPEED

COUNT = 360 / 4095  # degrees per encoder count
HEAVY = ("shoulder_lift", "elbow_flex")
TICK = 0.055  # seconds, the window loop period plus bus time


class FrictionBus:
    lag = 0.05  # seconds; the real joints need about 0.1
    """Joints rest inside a band of goal error, as in motor test 20261228_150450."""
    def __init__(self, start=0.0, band=2.4, half_span=100):
        self.q = dict.fromkeys(ARM_JOINTS, float(start))
        self.goal = self.q.copy()
        self.band = band
        self.wall = {}  # joint: (lowest, highest) angle
        self.writes = 0
        self.gripper = 95.0
        self.calibration = {n: Mock(range_min=2047.5 - half_span / COUNT, range_max=2047.5 + half_span / COUNT)
                            for n in ARM_JOINTS}

    def sync_write(self, register, values):
        assert register == "Goal_Position"
        self.writes += 1
        self.goal.update(values)

    def sync_read(self, register, normalize=True, num_retry=0):
        if register == "Torque_Enable":
            return dict.fromkeys(self.calibration, 1)
        if register == "Present_Load":
            return {**self.loads(), "gripper": 0}
        assert register == "Present_Position" and normalize
        return {**self.measured(), "gripper": self.gripper}

    def read(self, register, motor, normalize=True, num_retry=0):
        assert register == "Torque_Limit"
        return 200

    def measured(self):
        return {n: round(q / COUNT) * COUNT for n, q in self.q.items()}

    def loads(self):
        return {n: 45 * (self.goal[n] - self.q[n]) for n in ARM_JOINTS}

    def advance(self, seconds):
        for n in ARM_JOINTS:
            low, high = (-self.band, 0.2) if n in HEAVY else (-0.8, 0.8)
            gap = self.goal[n] - self.q[n]
            slide = gap - low if gap < low else gap - high if gap > high else 0
            self.q[n] += slide * (1 - np.exp(-seconds / self.lag))
            if n in self.wall:
                self.q[n] = float(np.clip(self.q[n], *self.wall[n]))


class CorrectionTest(unittest.TestCase):
    def setUp(self):
        self.bus = FrictionBus()
        self.now = 0.0
        self.correction = JointCorrection(self.bus, self.bus.measured())

    def run_for(self, seconds, goal=None):
        """Return the largest target error during the run."""
        worst = 0
        for _ in range(round(seconds / TICK)):
            measured = self.bus.measured()
            target = self.correction.target
            if goal and max(abs(target[n] - measured[n]) for n in goal) <= 1.5:
                for n, end in goal.items():
                    target[n] += float(np.clip(end - target[n], -0.25, 0.25))
            self.correction.update(self.now, measured, self.bus.loads())
            self.bus.advance(TICK)
            self.now += TICK
            worst = max(worst, max(abs(target[n] - self.bus.q[n]) for n in ARM_JOINTS))
        return worst

    def test_raise_and_lower(self):
        for end in (-10, 0):
            goal = dict.fromkeys(HEAVY, end)
            self.run_for(6, goal)
            self.assertLess(self.run_for(10, goal), 0.5)
            self.assertAlmostEqual(self.bus.q["shoulder_lift"], end, delta=0.5)

    def test_uncorrected_bus_stops_short(self):
        self.bus.goal["shoulder_lift"] = -4
        self.bus.advance(2)
        self.assertAlmostEqual(self.bus.q["shoulder_lift"], -1.6, delta=0.1)

    def test_release_keeps_the_arm_in_place(self):
        self.run_for(1.5, {"shoulder_lift": -10})
        before = self.bus.q["shoulder_lift"]
        self.correction.hold(self.bus.measured())
        self.run_for(10)
        self.assertAlmostEqual(self.bus.q["shoulder_lift"], before, delta=0.5)

    def test_blocked_joint_stops_in_both_directions(self):
        for wall, end, limit in (((-3, 90), -10, 5), ((-90, 3), 10, 2)):
            self.setUp()
            self.bus.wall["shoulder_lift"] = wall
            with self.assertRaisesRegex(RuntimeError, "shoulder_lift cannot move"):
                self.run_for(10, {"shoulder_lift": end})
            self.assertLess(self.now, 5)
            self.assertLessEqual(abs(self.bus.goal["shoulder_lift"] - self.bus.measured()["shoulder_lift"]), limit + 0.01)

    def test_limit_is_large_only_upward(self):
        for n in ARM_JOINTS:
            for direction in (-1, 1):
                self.setUp()
                self.correction.target[n] = 1.9 * direction
                expected = {"shoulder_lift": 5, "elbow_flex": 5, "wrist_flex": 3}.get(n, 2) if direction < 0 else 2
                still = dict.fromkeys(ARM_JOINTS, 0.0)
                largest = 0
                try:
                    for i in range(200):
                        self.correction.update(i * 0.05, still, still)
                        largest = max(largest, abs(self.bus.goal[n]))
                except RuntimeError:
                    pass
                self.assertAlmostEqual(largest, expected)

    def test_correction_stays_for_the_next_target(self):
        self.run_for(6, {"shoulder_lift": -4})
        kept = self.bus.goal["shoulder_lift"] - self.correction.target["shoulder_lift"]
        self.assertLess(kept, -1.5)
        self.assertLess(self.run_for(3, {"shoulder_lift": -4.5}), 1)

    def test_pause_does_not_jump(self):
        zero = dict.fromkeys(ARM_JOINTS, 0.0)
        self.correction.target["elbow_flex"] = -1.0
        self.correction.update(0, zero, zero)
        self.correction.update(20, zero, zero)
        self.assertAlmostEqual(self.bus.goal["elbow_flex"], -1.2)  # 2/s * 1 degree * 0.1 s

    def test_goal_stays_in_calibrated_range(self):
        self.bus = FrictionBus(start=-49, half_span=50)
        self.correction = JointCorrection(self.bus, self.bus.measured())
        # The goal has no room for the correction here, so the joint stops short and reports it.
        with self.assertRaisesRegex(RuntimeError, "cannot move"):
            self.run_for(5, {"shoulder_lift": -49.9})
        self.assertGreaterEqual(self.bus.goal["shoulder_lift"], -50)

    def test_high_load_on_target_is_not_a_jam(self):
        zero = dict.fromkeys(ARM_JOINTS, 0.0)
        self.correction.lead["shoulder_lift"] = -5.0
        for i in range(100):
            self.correction.update(i * 0.05, zero, zero)

    def test_load_and_tracking_stops_write_nothing(self):
        zero = dict.fromkeys(ARM_JOINTS, 0.0)
        with self.assertRaisesRegex(RuntimeError, "load"):
            self.correction.update(0, zero, dict(zero, elbow_flex=-300))
        with self.assertRaisesRegex(RuntimeError, "Tracking"):
            self.correction.update(0, dict(zero, wrist_flex=2.1), zero)
        self.assertEqual(self.bus.writes, 0)


class PickupMotionTest(unittest.TestCase):
    def setUp(self):
        self.bus = FrictionBus()
        self.now = 0.0
        self.correction = JointCorrection(self.bus, self.bus.measured())

    def motion(self, cls=HoverMotion, **move):
        start = self.bus.sync_read("Present_Position")
        goal = {n: a + move.get(n, 0) for n, a in start.items()}
        options = dict(holding_grip=True, only_joints=["shoulder_lift"]) if self.bus.gripper < 90 else {}
        motion = cls(self.bus, dict(start=start, goal=goal), self.correction, **options)
        motion.enabled = True
        return motion

    def drive(self, motion, seconds=10):
        """Same order as the windows: move the target, then correct."""
        for _ in range(round(seconds / TICK)):
            if not motion.finished:
                motion.tick(self.now)
            self.correction.tick(self.now)
            self.bus.advance(TICK)
            self.now += TICK
            yield self.bus.sync_read("Present_Position")

    def test_five_joint_move_arrives_and_stays(self):
        motion = self.motion(shoulder_pan=3, shoulder_lift=-6, elbow_flex=-4, wrist_flex=5, wrist_roll=1)
        for measured in self.drive(motion, 20):
            pass
        self.assertTrue(motion.finished)
        for n in ARM_JOINTS:
            self.assertAlmostEqual(measured[n], motion.goal[n], delta=0.35)

    def test_segments_stay_inside_the_checked_interval(self):
        for move in (dict(shoulder_lift=-3, elbow_flex=2), dict(shoulder_lift=2, elbow_flex=-3), dict(shoulder_lift=1)):
            motion = self.motion(AlignmentMotion, **move)
            motion.overshoot = 0.5
            for measured in self.drive(motion, 5):
                self.assertEqual(motion.check_interval(measured), [])
            self.assertTrue(motion.finished)

    def fast(self, lag, limit=1.0, seconds=14, tick=lambda: 0.035):
        """The main move of run me_1 (degrees). Returns the time, the largest distance from the path and the angles."""
        self.setUp()
        self.bus.lag, self.bus.gripper = lag, 50.0
        start = self.bus.sync_read("Present_Position")
        move = dict(shoulder_pan=-81, shoulder_lift=6, elbow_flex=8, wrist_flex=-79, wrist_roll=-90)
        goal = {n: a + move.get(n, 0) for n, a in start.items()}
        motion = FastMotion(self.bus, dict(start=start, goal=goal), self.correction, np.full(21, limit))
        motion.last_send = self.now
        worst, rows = 0, []
        while not motion.finished and self.now < seconds:
            motion.tick(self.now)
            self.correction.tick(self.now)
            step = tick()
            self.bus.advance(step)
            self.now += step
            measured = self.bus.measured()
            done = np.array([measured[n] - start[n] for n in ARM_JOINTS])
            way = np.array([goal[n] - start[n] for n in ARM_JOINTS])
            worst = max(worst, abs(done - way * np.clip(done @ way / (way @ way), 0, 1)).max())
            rows.append(measured["shoulder_pan"])
        self.assertTrue(motion.finished)
        for n in ARM_JOINTS:
            self.assertAlmostEqual(self.bus.measured()[n], goal[n], delta=0.6)
        return self.now, worst, np.array(rows)

    def test_fast_move(self):
        """The checked path allows 2 degrees of joint error, also when the motors are slower than expected."""
        for lag, longest in ((0.05, 7), (0.1, 6), (0.13, 8), (0.2, 13)):  # slower motors make a slower move
            seconds, worst, _ = self.fast(lag, limit=0.28)  # 25 degrees per second for the wrist roll
            print(f"motor lag {lag} s: 90 degrees in {seconds:.1f} s, largest distance from the path {worst:.2f} degrees")
            self.assertLess(seconds, longest)
            self.assertLess(worst, 1.9)

    def test_long_raise_does_not_overshoot(self):
        """In ppo_3 the motor setting stopped the shoulder at 9.5 degrees per second. Its lead grew to 5 and carried it too far."""
        self.bus.lag, self.bus.band, self.bus.gripper = 0.11, 2.2, 50.0
        top = SHOULDER_SPEED * 360 / 4096
        start = self.bus.sync_read("Present_Position")
        speed = LIFT_SPEED["shoulder_lift"]
        motion = FastMotion(self.bus, dict(start=start, goal=dict(start, shoulder_lift=-23)), self.correction, np.full(21, speed / 23))
        motion.last_send = self.now
        past = 0
        while not motion.finished and self.now < 12:
            motion.tick(self.now)
            self.correction.tick(self.now)
            before = self.bus.q["shoulder_lift"]
            self.bus.advance(0.028)
            self.bus.q["shoulder_lift"] = max(self.bus.q["shoulder_lift"], before - top * 0.028)
            self.now += 0.028
            past = max(past, -23 - self.bus.q["shoulder_lift"])
        self.assertTrue(motion.finished)
        self.assertLess(past, 1.2)

    def test_fast_move_with_late_ticks(self):
        rng = np.random.default_rng(0)
        for lag in (0.05, 0.1, 0.13, 0.16):
            for late in (0.06, 0.1, 0.15, 0.25):
                _, worst, _ = self.fast(lag, limit=0.28, seconds=30, tick=lambda: late if rng.random() < .2 else .035)
                self.assertLess(worst, 1.9)

    def test_fast_move_with_uneven_motors(self):
        """In ppo_7 the target braked while the base was ahead of it. The base ran 2.24 degrees past it."""
        def tick():
            if rng.random() < 0.1:
                self.bus.lag = 0.1 * rng.uniform(0.3, 1.7)
            return rng.choice([0.016, 0.031, 0.031, 0.047])
        for seed in range(20):  # the correction raises an error at 2 degrees; the old code failed for 4 of these seeds
            rng = np.random.default_rng(seed)
            self.fast(0.1, limit=40 / 90, seconds=25, tick=tick)

    def test_fast_move_obeys_the_speed_limit(self):
        seconds, _, pan = self.fast(0.1, limit=0.05, seconds=30)
        self.assertGreater(seconds, 19)
        self.assertLess(np.abs(pan[30:] - pan[:-30]).max() / (30 * 0.035), 81 * 0.05 * 1.25)

    def test_fast_move_lets_only_open_jaws_settle(self):
        """After the opening, the jaws moved 0.8% on the real arm. A held snack must not move more than 1%."""
        for jaw, passes in ((93.6, True), (50.0, False)):
            self.bus.gripper = jaw
            start = self.bus.sync_read("Present_Position")
            motion = FastMotion(self.bus, dict(start=start, goal=dict(start, shoulder_pan=-80)), self.correction, np.full(21, .3))
            self.bus.gripper = jaw + 1.4
            if passes:
                motion.tick(self.now)
            else:
                with self.assertRaisesRegex(RuntimeError, "Unexpected gripper"):
                    motion.tick(self.now)

    def test_fast_move_stops_on_release(self):
        self.bus.lag, self.bus.gripper = 0.1, 50.0
        start = self.bus.sync_read("Present_Position")
        motion = FastMotion(self.bus, dict(start=start, goal=dict(start, shoulder_pan=-80)), self.correction, np.full(21, .3))
        for _ in range(60):
            motion.tick(self.now)
            self.correction.tick(self.now)
            self.bus.advance(0.035)
            self.now += 0.035
        at = self.bus.q["shoulder_pan"]
        self.correction.hold(self.bus.measured())
        for _ in range(60):
            self.correction.tick(self.now)
            self.bus.advance(0.035)
            self.now += 0.035
        self.assertLess(at, -20)
        self.assertLess(abs(self.bus.q["shoulder_pan"] - at), 1.5)

    def test_blocked_fast_move_stops(self):
        self.bus.gripper = 50.0
        self.bus.wall["shoulder_pan"] = (-20, 90)
        start = self.bus.sync_read("Present_Position")
        motion = FastMotion(self.bus, dict(start=start, goal=dict(start, shoulder_pan=-80)), self.correction, np.full(21, .3))
        with self.assertRaisesRegex(RuntimeError, "cannot move|Tracking error"):
            for _ in self.drive(motion):
                pass

    def test_lift_with_closed_jaws(self):
        self.bus.gripper = 50.0
        motion = self.motion(shoulder_lift=-8)
        for measured in self.drive(motion):
            pass
        self.assertTrue(motion.finished)
        self.assertAlmostEqual(measured["shoulder_lift"], -8, delta=0.35)

    def test_blocked_lift_stops(self):
        self.bus.gripper = 50.0
        self.bus.wall["shoulder_lift"] = (-2, 90)
        with self.assertRaisesRegex(RuntimeError, "cannot move"):
            for _ in self.drive(self.motion(shoulder_lift=-8)):
                pass

    def test_last_real_segment_has_room_for_the_joint_error(self):
        """The run corrected_1 stopped here, because it allowed only 0.25 degrees."""
        folder = Path(__file__).parent / "runs/real/vision/grasp/corrected_1"
        positions = json.loads((folder / "align_11.json").read_text())
        plan = ReferenceAlign().plan(positions, cv2.imread(str(folder / "align_11.png")))
        self.assertGreaterEqual(plan["overshoot_deg"], 2 * LEAD_DEAD_ZONE)
        self.assertGreaterEqual(plan["reference_clearance_mm"], 1)
        self.assertGreater(max(abs(plan["goal"][n] - positions[n]) for n in ARM_JOINTS), 0.3)


if __name__ == "__main__":
    unittest.main()
