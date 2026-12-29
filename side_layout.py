"""Side mount. Seated axes: +x right, +y away from the person, +z up. Units are metres."""
import json
from pathlib import Path

import mujoco
import numpy as np

from arm_limits import apply_arm_limits

# Provisional desk measurements. Base origin is 38.835 mm behind the pan pivot.
BASE = np.array([0.30, 0.08, 0.0])
PLATE = BASE[:2] + [-0.213, 0.135]
CALIBRATION = Path(__file__).parent / "runs/real/calibration/calibration.json"


def configure(spec, layout):
    calibration = json.loads(CALIBRATION.read_text())
    base = spec.body("base")
    # Rotate the original base and calibrated webcam together by 90 degrees.
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    web = np.array(calibration["webcam"]["world_from_camera"])
    lens = BASE + turn @ (web[:3, 3] - base.pos)
    base.pos[:] = BASE
    base.quat[:] = [0, 0, 0, 1]
    plate = PLATE
    if layout in ("remeasured", "measured", "old35"):
        pivot = BASE + [-0.0388353, 0, 0]
        if layout != "old35":
            apply_arm_limits(spec)
        if layout == "remeasured":
            # Approximate centers from the desk sketch. Keep the paired camera calibration.
            mouth = pivot + [-0.30, -0.29, 0.33]
            plate = pivot[:2] + [-0.15, 0.15]
        elif layout == "measured":
            mouth = pivot + [-0.35, -0.19, 0.35]
            plate = pivot[:2] + [-0.15, 0.20]
        else:
            mouth = pivot + [-0.35, -0.35, 0.35]
        shift = mouth - spec.site("mouth").pos - spec.body("person").pos
        spec.body("person").pos[:] += shift
        spec.geom("chair").pos[:2] += shift[:2]
        spec.body("desk").pos[1] += shift[1]
    for name in ("snack", "plate"):
        spec.body(name).pos[:2] = plate
    spec.geom("plate").size[0] = 0.105
    spec.mesh("plate").scale[:] *= [1.4, 1.4, 1]
    for name in ("monitors", "keyboard", "mug"):
        spec.delete(spec.body(name))
    spec.delete(spec.geom("mouse"))
    # OpenCV looks along +Z with Y down. MuJoCo looks along -Z with Y up.
    flip = np.diag([1, -1, -1])
    webcam = spec.worldbody.add_camera(name="webcam", pos=lens)
    mujoco.mju_mat2Quat(webcam.quat, (turn @ web[:3, :3] @ flip).ravel())
    hand = np.array(calibration["wrist"]["gripper_from_camera"])
    spec.delete(spec.camera("wrist_cam"))
    wrist = spec.body("gripper").add_camera(name="wrist_cam", pos=hand[:3, 3])
    mujoco.mju_mat2Quat(wrist.quat, (hand[:3, :3] @ flip).ravel())
    for camera, key in [(webcam, "webcam"), (wrist, "wrist")]:
        fy = calibration[key]["matrix"][1][1]
        camera.fovy = np.degrees(2 * np.arctan(calibration["image_size"][1] / (2 * fy)))
