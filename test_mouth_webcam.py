"""Offline checks of the mouth position. Run with .venv. No camera and no arm."""
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import mouth_webcam as M

IMAGE = cv2.imread(str(Path(__file__).parent / "runs/real/calibration/webcam_intrinsics/019_webcam.png"))
K, D = M.lens()
WORLD = np.eye(4)  # webcam at the origin, looking to the user (-y), with z up
WORLD[:3, :3] = [[-1, 0, 0], [0, 0, -1], [0, -1, 0]]


def turn(yaw, pitch):
    return cv2.Rodrigues(np.radians([pitch, 0., 0.]))[0] @ cv2.Rodrigues(np.radians([0., yaw, 0.]))[0]


class MouthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.finder = M.make_finder()
        cls.marks = M.find_face(cls.finder, IMAGE, limit=40)
        true = cls.marks - cls.marks[1]
        cls.true = true * 0.063 / np.linalg.norm(true[468] - true[473])  # a face with 63 mm between the pupils

    def view(self, rng, z, yaw=0., pitch=0., x=0., y=0., noise=2., size=1.):
        """Landmarks in pixels for a face at x, y, z in the webcam frame, and the true points."""
        points = size * self.true @ turn(yaw, pitch).T + [x, y, z]
        pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
        return np.column_stack([pixels, np.zeros(len(pixels))]) + rng.normal(0, noise, (len(pixels), 3)), points

    def test_any_face_size(self):
        """Left-right and height, without a learned size, for small and large faces that are not exactly at 50 cm."""
        rng = np.random.default_rng(0)
        errors = []
        for _ in range(300):
            size = rng.uniform(52, 66) / 63
            marks, points = self.view(rng, rng.uniform(.47, .55), *rng.uniform(-20, 20, 2), *rng.uniform(-.08, .08, 2), size=size)
            true = WORLD[:3, :3] @ points[[13, 14]].mean(0)
            point = M.aim(marks, WORLD)
            self.assertAlmostEqual(point[1], -0.50)
            errors.append(abs(point - true)[[0, 2]].max() * 1000)
        print("simulated left-right and height error mm: mean", np.mean(errors).round(1), "max", max(errors).round(1))
        self.assertLess(max(errors), 20)

    def test_face_too_close(self):
        rng = np.random.default_rng(0)
        with self.assertRaisesRegex(ValueError, "Move back"):
            M.aim(self.view(rng, .37)[0], WORLD)
        with self.assertRaisesRegex(ValueError, "Move back"):  # the close stop leaves only about 2 cm
            M.aim(self.view(rng, .39)[0], WORLD)

    def test_face_during_the_approach(self):
        helper = M.MouthHelper.__new__(M.MouthHelper)  # no process
        point = np.array([0, -.5, .3])
        helper.seen = None
        self.assertIn("lost", helper.problem(point, 100, 10.0))
        helper.seen = 10.0, point + [.02, 0, .01], 103
        self.assertIsNone(helper.problem(point, 100, 10.4))
        self.assertIn("lost", helper.problem(point, 100, 10.6))
        helper.seen = 10.0, point + [.025, 0, .025], 100
        self.assertIn("moved", helper.problem(point, 100, 10.0))
        helper.seen = 10.0, point, 108  # 8% larger in the image: 50 cm became 46 cm
        self.assertIn("closer", helper.problem(point, 100, 10.0))

    def test_refused_faces(self):
        with self.assertRaisesRegex(ValueError, "one face"):
            M.find_face(self.finder, np.zeros_like(IMAGE))
        with self.assertRaisesRegex(ValueError, "one face"):
            M.find_face(self.finder, np.hstack([IMAGE[:, 180:500], IMAGE[:, 180:500]]).copy())
        turned = cv2.imread(str(Path(__file__).parent / "runs/real/calibration/webcam_intrinsics/010_webcam.png"))
        with self.assertRaisesRegex(ValueError, "Face the webcam"):
            M.find_face(self.finder, turned)

    def test_movement_report(self):
        times = np.arange(0, 60, .05)
        points = np.zeros((len(times), 3))
        points[:, 1] = np.where(times > 40, np.clip((times - 40) * .1, 0, .05), 0)  # 100 mm/s for half a second
        found = np.ones(len(times), bool)
        found[(times > 50) & (times < 51)] = False
        report = M.movement(times, points, found)
        self.assertAlmostEqual(report["still_mm"], 0, delta=.01)
        self.assertAlmostEqual(report["largest_move_in_0.3_s_mm"], 30, delta=5.1)
        self.assertAlmostEqual(report["longest_loss_s"], 1, delta=.11)
        self.assertAlmostEqual(report["found_percent"], 98.3, delta=.3)

    def test_reading(self):
        rng = np.random.default_rng(1)
        still = [self.view(rng, .52, noise=.3)[0] for _ in range(M.IMAGES)]
        moving = [self.view(rng, .52, x=.02 * i, noise=.3)[0] for i in range(M.IMAGES)]

        class Stream:
            def fresh(self, after):
                return None

        near = np.array([0, -.5, 0])
        with patch.object(M, "find_face", side_effect=still):
            point, size = M.read_mouth(Stream(), None, WORLD, near)
        self.assertAlmostEqual(size, M.pupils(still[0]), delta=1)
        true = WORLD[:3, :3] @ self.view(rng, .52)[1][[13, 14]].mean(0)
        self.assertLess(abs(point - true)[[0, 2]].max(), .005)
        with patch.object(M, "find_face", side_effect=moving), self.assertRaisesRegex(ValueError, "still"):
            M.read_mouth(Stream(), None, WORLD, near)
        with patch.object(M, "find_face", side_effect=still), self.assertRaisesRegex(ValueError, "far"):
            M.read_mouth(Stream(), None, WORLD, near + [.3, 0, 0])

        class Dead:
            def fresh(self, after):
                raise RuntimeError("No fresh camera frame.")
        with self.assertRaises(RuntimeError):
            M.read_mouth(Dead(), None, WORLD, near)


if __name__ == "__main__":
    unittest.main()
