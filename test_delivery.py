"""Offline checks of the delivery plan, from the first automatic pickup. No serial connection."""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from align_pickup import ReferenceAlign
from grasp_arm import ProtectedOpen
from hover_arm import ARM_JOINTS
from plan_delivery import NEAR, NEAR_SPEED, cookie_held, plan_delivery, speed_limits
from real_ppo import wrist_projection

RUN = Path(__file__).parent / "runs/real/vision/grasp/corrected_2"
LIFTED = json.loads((RUN / "lifted.json").read_text())


class JawBus:
    """Jaws that follow their goal until they reach a wall."""
    def __init__(self, wall=100):
        self.wall, self.gripper = wall, 50.0

    def sync_read(self, register, **_):
        return {"gripper": 1} if register == "Torque_Enable" else {"gripper": self.gripper}
    calibration = {"gripper": None}

    def read(self, register, motor, normalize=True, num_retry=0):
        blocked = self.gripper >= self.wall
        return {"Torque_Limit": 200, "Present_Position": self.gripper,
                "Present_Speed": 0 if blocked else 400, "Present_Load": 120 if blocked else 20}[register]

    def write(self, register, motor, value, normalize=True, num_retry=0):
        self.gripper = min(value, self.wall)


class OpeningTest(unittest.TestCase):
    def run_opening(self, wall):
        bus = JawBus(wall)
        opening = ProtectedOpen(bus, {"gripper": 50.0})
        for i in range(200):
            opening.tick(i * 0.05)
        return opening.reason, bus.gripper

    def test_opens_and_stops(self):
        reason, jaw = self.run_opening(100)
        self.assertEqual(reason, "Jaws open")
        self.assertTrue(90 < jaw <= 95)
        self.assertEqual(self.run_opening(70), ("Load stop", 70))


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = ReferenceAlign()

    def tcp(self, positions):
        view = wrist_projection(self.geometry.m, positions, self.geometry.camera)
        return view.site("tcp").xpos.copy(), -view.body("gripper").xmat.reshape(3, 3)[:, 2]

    def test_path(self):
        lifted, raised, delivered = plan_delivery(self.geometry, LIFTED)
        self.assertEqual(lifted, LIFTED)
        for pose in (raised, delivered):
            self.assertEqual(pose["gripper"], LIFTED["gripper"])
        point, fingers = self.tcp(raised)
        self.assertAlmostEqual(point[2], 0.12, delta=0.002)
        self.assertAlmostEqual(np.rad2deg(np.arcsin(-fingers[2])), 65, delta=1)
        point, fingers = self.tcp(delivered)
        feed = self.geometry.env.d.site("feed").xpos
        self.assertAlmostEqual(np.linalg.norm(point - feed), 0.10, delta=0.002)
        self.assertAlmostEqual(fingers[2], 0, delta=0.03)
        self.assertAlmostEqual(delivered["wrist_roll"] - LIFTED["wrist_roll"], -90, delta=0.01)

    def test_close_stop(self):
        site = self.geometry.env.d.site
        photo = np.array([-0.011, -0.186, 0.297])  # mouth position of run face_3
        feed = site("feed").xpos + photo - site("mouth").xpos
        delivered = plan_delivery(self.geometry, LIFTED, photo, standoff=0.03)[2]
        self.assertAlmostEqual(np.linalg.norm(self.tcp(delivered)[0] - feed), 0.03, delta=0.002)
        with self.assertRaisesRegex(ValueError, "contact"):  # the cookie would touch the face
            plan_delivery(self.geometry, LIFTED, photo, standoff=0)
        with self.assertRaisesRegex(ValueError, "cannot reach"):
            plan_delivery(self.geometry, LIFTED, photo + [0, 0, 0.1], standoff=0.03)

    def test_slow_only_near_the_mouth(self):
        mouth = np.array([-0.011, -0.186, 0.297])
        _, raised, delivered = plan_delivery(self.geometry, LIFTED, mouth, standoff=0.03)
        for a, b in ((raised, delivered), (delivered, raised)):
            limits = speed_limits(self.geometry, a, b, mouth)
            poses = [{n: a[n] + s * (b[n] - a[n]) for n in a} for s in np.linspace(0, 1, len(limits))]
            points = np.array([self.tcp(p)[0] for p in poses])
            speed = np.linalg.norm(np.gradient(points, axis=0), axis=1) * (len(limits) - 1) * limits
            near = np.linalg.norm(points - mouth, axis=1) < NEAR
            self.assertLess(speed[near].max(), NEAR_SPEED * 1.02)
            self.assertGreater(speed[~near].max(), 5 * NEAR_SPEED)

    def test_alignment_accepts_a_height_the_joints_cannot_improve(self):
        """Run deliver_1 stopped 2.1 mm high, because the last steps were below the joint dead zone."""
        run = RUN.with_name("deliver_1")
        for tag, reached in (("align_11", False), ("align_12", True)):
            aligner = ReferenceAlign()
            result = aligner.plan(json.loads((run / f"{tag}.json").read_text()), cv2.imread(str(run / f"{tag}.png")))
            self.assertEqual(result is None, reached)

    def test_alignment_straightens_tilted_jaws(self):
        """Run deliver_3 started centered but 10 degrees tilted, and kept the tilt until it stopped."""
        run = RUN.with_name("deliver_3")
        aligner = ReferenceAlign()
        plan = aligner.plan(json.loads((run / "align_00.json").read_text()), cv2.imread(str(run / "align_00.png")))
        tilt = [np.linalg.norm(self.tcp(plan[k])[1] - aligner.reference_axis) for k in ("start", "goal")]
        self.assertGreater(np.rad2deg(tilt[0] - tilt[1]), 1.5)

    def test_blocked_path(self):
        plate = self.geometry.m.body("plate")
        old = plate.pos.copy()
        try:
            plate.pos[:] = [0.05, 0.05, 0.25]
            with self.assertRaisesRegex(ValueError, "contact"):
                plan_delivery(self.geometry, LIFTED)
        finally:
            plate.pos[:] = old

    def test_joint_limit(self):
        env = self.geometry.env
        old = env.lo.copy()
        try:
            env.lo[0] = np.deg2rad(-20)
            with self.assertRaises(ValueError):
                plan_delivery(self.geometry, LIFTED)
        finally:
            env.lo[:] = old

    def test_cookie_check(self):
        image = cv2.imread(str(RUN / "lifted.png"))
        self.assertTrue(cookie_held(image, image))
        self.assertTrue(cookie_held(np.roll(image, 25, axis=1), image))
        self.assertFalse(cookie_held(np.roll(image, 60, axis=1), image))
        self.assertFalse(cookie_held(np.zeros_like(image), image))


if __name__ == "__main__":
    unittest.main()
