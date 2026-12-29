"""Offline checks of the webcam marker, with the saved calibration images. No camera and no arm."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import webcam_marker
from align_pickup import ReferenceAlign
from plan_delivery import plan_delivery
from real_ppo import wrist_projection

RIG = Path(__file__).parent / "runs/real/calibration/rig"
LIFTED = json.loads((RIG.parents[1] / "vision/grasp/deliver_4/lifted.json").read_text())


class Stream:
    def __init__(self, *images):
        self.images = list(images)

    def fresh(self, after):
        return self.images.pop(0) if len(self.images) > 1 else self.images[0]


def image(name):
    return cv2.imread(str(RIG / f"{name}_webcam.png"))


class MarkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = ReferenceAlign()
        cls.mouth = webcam_marker.mouth(cls.geometry)

    def read(self, *images, limit=1.0):
        with patch.object(webcam_marker, "RANGE", limit):
            return webcam_marker.read_marker(Stream(*images), self.geometry)

    def test_cameras_agree(self):
        """At the delivery point. deliver_4 is not in the fit."""
        grasp = RIG.parents[1] / "vision/grasp"
        for run, picture in (("deliver_4", "marker_webcam"), ("marker_1", "lifted_webcam"), ("marker_2", "lifted_webcam")):
            wrist = webcam_marker.wrist_marker(cv2.imread(str(grasp / run / "delivered.png")),
                                               json.loads((grasp / run / "delivered.json").read_text()), self.geometry)
            webcam = self.read(cv2.imread(str(grasp / run / f"{picture}.png")))
            self.assertLess(np.linalg.norm(webcam - wrist), 0.005)

    def test_bad_markers(self):
        good = image("003")
        with self.assertRaisesRegex(ValueError, "not find"):
            self.read(good, np.zeros_like(good))
        with self.assertRaisesRegex(ValueError, "moves"):
            self.read(good, good, np.roll(good, 8, axis=1))
        with self.assertRaisesRegex(ValueError, "far"):
            self.read(good, limit=0.01)

    def test_old_fit(self):
        fit = json.loads(webcam_marker.FIT.read_text())
        with patch.object(webcam_marker, "load_fit_file", return_value=dict(fit, offset_deg=0)):
            with self.assertRaisesRegex(ValueError, "desk fit"):
                self.read(image("003"))

    def test_plan_follows_marker(self):
        def end(marker):
            pose = plan_delivery(self.geometry, LIFTED, marker)[-1]
            return wrist_projection(self.geometry.m, pose, self.geometry.camera).site("tcp").xpos.copy()
        before = self.geometry.m.body("person").pos.copy()
        fixed = end(None)
        np.testing.assert_allclose(end(self.mouth), fixed, atol=1e-6)
        target = self.geometry.env.d.site("feed").xpos.copy()
        moved = np.array([0.05, 0, -0.05])
        self.assertAlmostEqual(np.linalg.norm(end(self.mouth + moved) - target - moved), 0.10, delta=0.001)
        with self.assertRaises(ValueError):
            end(self.mouth + [0, 0, 0.09])
        np.testing.assert_array_equal(self.geometry.m.body("person").pos, before)


if __name__ == "__main__":
    unittest.main()
