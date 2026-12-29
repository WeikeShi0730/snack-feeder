"""Small camera-guided moves toward a verified open-jaw pickup pose."""
import json
from itertools import product
from pathlib import Path

import cv2
import mujoco
import numpy as np

from feed_env import FeedEnv, XML
from real_ppo import CALIBRATION, THICKNESS, cookie_center_from_diameter, mirror, wrist_projection
from real_vision import cookie_ellipse
from side_layout import configure
from test_feed_env import DOWN, solve_ik

REFERENCE = Path(__file__).parent / "runs/real/vision/grasp/20261227_220932"
STEPS = (0.006, 0.005, 0.004, 0.003, 0.002, 0.001, 0.0005)  # metres per fresh image; the first safe one is used
# Allowed joint error in degrees, and the clearance it needs above the reference in mm.
# JointCorrection rests within 0.25 degrees and can pass its target, so 0.5 is the smallest usable error.
INTERVALS = ((0.75, 8), (0.5, 1))
MARGIN = 0.003  # aim 3 mm above the successful manual grasp
TOO_HIGH, TOO_LOW = 0.0025, 0.0015  # metres; at 2.5 mm the pads still cover 6 mm of the 8.5 mm cookie
MAX_TILT = np.deg2rad(1)  # from the reference; tilted jaws have no safe way down near the plate
TURNS = (2, 1, 0)  # degrees of straightening per image; near a joint limit only a smaller one fits
PAD_NAMES = ("left_pad", "right_pad")


class ReferenceAlign:
    def __init__(self, reference=REFERENCE):
        spec = mujoco.MjSpec.from_file(str(XML))
        configure(spec, "remeasured")
        spec.geom("snack").size[:2] = [0.025, THICKNESS / 2]
        self.env = FeedEnv(model=spec.compile())
        self.m = self.env.m
        self.camera = json.loads(CALIBRATION.read_text())["wrist"]
        positions = json.loads((reference / "start.json").read_text())
        image = cv2.imread(str(reference / "start.png"))
        self.reference_views = self.views(positions, image)
        view, cookie = self.reference_views[0]
        self.reference_local = self.local(view, cookie)
        self.target_local = self.reference_local - [0, 0, MARGIN]
        self.floor = [self.pad_clearance(d, c) for d, c in self.reference_views]
        self.reference_axis = -view.body("gripper").xmat.reshape(3, 3)[:, 2]
        self.reference_rotation = view.body("gripper").xmat.reshape(3, 3).copy()
        self.previous_cookie = None

    def views(self, positions, image):
        if image is None or positions["gripper"] < 90:
            raise ValueError("Need open jaws and a fresh wrist image.")
        ellipse = cookie_ellipse(image, max_area_fraction=0.30)
        if ellipse is None:
            raise ValueError("Cookie outline missing from wrist image.")
        corrected = wrist_projection(self.m, positions, self.camera)
        raw = mujoco.MjData(self.m)
        mirror(self.m, raw, positions)
        return [(d, cookie_center_from_diameter(ellipse, self.camera, d)) for d in (corrected, raw)]

    @staticmethod
    def local(view, cookie):
        rotation = view.body("gripper").xmat.reshape(3, 3)
        return rotation.T @ (cookie - view.site("tcp").xpos)

    def pad_clearance(self, view, cookie):
        return np.array([view.geom(n).xpos[2] - abs(view.geom(n).xmat.reshape(3, 3)[2])
                         @ self.m.geom(n).size - cookie[2] + THICKNESS / 2 for n in PAD_NAMES])

    def check_move(self, views, delta, overshoot):
        """Sample asynchronous joint lag and bounded overshoot."""
        m, env = self.m, self.env
        robot = set(env.robot)
        desk_z, plate_z = m.body("desk").pos[2], m.body("plate").pos[2]
        minimum = np.inf
        try:
            for i, (view, cookie) in enumerate(views):
                # Shift the local plate plane to the current camera-derived height.
                shift = cookie[2] - THICKNESS / 2 - 0.008
                m.body("desk").pos[2] = desk_z + shift
                m.body("plate").pos[2] = plate_z + shift
                d = mujoco.MjData(m)
                d.qpos[env.snack_qadr:env.snack_qadr + 3] = cookie
                margin = np.deg2rad(overshoot)
                low = np.minimum(delta, 0) - margin
                high = np.maximum(delta, 0) + margin
                samples = [np.zeros(5), delta / 2, delta]
                samples.extend(np.where(signs, high, low) for signs in product((0, 1), repeat=5))
                for sample in samples:
                    q = view.ctrl.copy()
                    q[:5] += sample
                    if np.any(q < env.lo) or np.any(q > env.hi):
                        return None
                    d.qpos[env.qadr] = q
                    d.joint("gripper_follow").qpos[:] = q[-1]
                    mujoco.mj_forward(m, d)
                    clearance = self.pad_clearance(d, cookie)
                    minimum = min(minimum, float(np.min(clearance - self.floor[i])))
                    if np.any(clearance < self.floor[i] + 0.001):
                        return None
                    for contact in d.contact:
                        a, b = contact.geom
                        if (m.geom_bodyid[a] in robot) == (m.geom_bodyid[b] in robot):
                            continue
                        names = {m.geom(a).name, m.geom(b).name}
                        # At the verified real grasp the model predicts pad/plate contact.
                        # Keep the relative clearance above that reference; reject other contacts.
                        if not (names & set(PAD_NAMES) and names & {"desk_top", "plate"}):
                            return None
        finally:
            m.body("desk").pos[2], m.body("plate").pos[2] = desk_z, plate_z
        return minimum * 1000

    def plan(self, positions, image):
        views = self.views(positions, image)
        view, cookie = views[0]
        rotation = view.body("gripper").xmat.reshape(3, 3)
        if -rotation[:, 2] @ DOWN < 0.95 or np.trace(rotation.T @ self.reference_rotation) < 2.85:
            raise ValueError("Aim the jaws nearly straight down, with the same roll as the reference.")
        if self.previous_cookie is not None and np.linalg.norm(cookie - self.previous_cookie) > 0.010:
            raise ValueError("Cookie estimate shifted more than 10 mm between images.")
        self.previous_cookie = cookie.copy()
        relative = self.local(view, cookie)
        error = relative - self.target_local
        print("Alignment error (mm)", np.round(error * 1000, 2), flush=True)
        if np.linalg.norm(error[:2]) <= 0.003 and -TOO_HIGH <= error[2] <= TOO_LOW:
            if all(np.all(self.pad_clearance(d, c) >= floor + 0.001)
                   for (d, c), floor in zip(views, self.floor)):
                return None
            raise ValueError("Reference clearance too small at the measured endpoint.")
        if error[2] > 0.005 or np.linalg.norm(error) > 0.080:
            raise ValueError("Start above the cookie within 80 mm of the reference.")
        self.env.d.qpos[:] = view.qpos
        ik = mujoco.MjData(self.m)
        movement = rotation @ error
        lateral_only = np.linalg.norm(error[:2]) > 0.004 and abs(error[2]) < 0.020
        if lateral_only:
            # Align sideways before lowering the last 20 mm.
            movement = rotation @ np.r_[error[:2], 0]
            # Recover room for the lateral move when the jaws are already low.
            movement[2] = max(0, movement[2], 0.012 + error[2])
        # Correct accumulated tilt toward the validated grasp orientation.
        axis = -rotation[:, 2]
        difference = self.reference_axis - axis
        straighten = np.linalg.norm(error[:2]) > 0.004 or np.linalg.norm(difference) > MAX_TILT
        for turn, step in product(TURNS if straighten else (0,), STEPS):
            aim = axis + difference * min(1, np.deg2rad(turn) / max(np.linalg.norm(difference), 1e-9))
            aim /= np.linalg.norm(aim)
            target = view.site("tcp").xpos + movement * min(1, step / np.linalg.norm(movement))
            q = solve_ik(self.env, ik, view.ctrl[:5], target, aim, iters=200, tol=1e-4)
            q[4] = view.ctrl[4]
            delta = q - view.ctrl[:5]
            if np.max(abs(delta)) > np.deg2rad(6):
                continue
            ik.qpos[self.env.qadr] = np.r_[q, view.ctrl[5]]
            mujoco.mj_forward(self.m, ik)
            if np.linalg.norm(ik.site("tcp").xpos - target) > 0.0015:
                continue
            for overshoot, minimum in INTERVALS:
                clearance = self.check_move(views, delta, overshoot)
                if clearance is None or clearance < minimum:
                    continue
                goal = positions.copy()
                for i in range(5):
                    goal[self.m.actuator(i).name] += float(np.rad2deg(delta[i]))
                return dict(start=positions, goal=goal, reference_clearance_mm=clearance,
                            overshoot_deg=overshoot, lateral_only=bool(lateral_only),
                            error_mm=(error * 1000).tolist())
        raise ValueError("No checked short move with clearance above the reference.")
