"""Find the marker (the calibration board) with the webcam. It stands for the mouth. No motor commands.

--fit: calculate the webcam position again from the saved image pairs, with the desk fit, then correct it
       at the delivery point with the wrist camera images of RUNS.
FOLDER: read the webcam once and compare it with the wrist camera at the end of that delivery run.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from calibrate_real import OUT, SQUARE, CameraStream, board_pose, corners, mean_pose, pose
from real_ppo import CALIBRATION, DESK_FIT, board_points, wrist_projection

FIT = OUT / "webcam_fit.json"
CENTER = np.array([3.5 * SQUARE, 2.5 * SQUARE, 0, 1])
IMAGES = 5
SPREAD = 0.003  # metres between the readings of a marker that stands still
RANGE = 0.10  # metres from the sketch position, in each direction; a larger offset is probably wrong
RUNS = [OUT.parent / "vision/grasp" / name for name in ("marker_1", "marker_2")]
MOVED = 0.010  # metres; the marker moved after the plan


def fit(geometry):
    """The old webcam position used the arm model without the desk fit, about 46 mm lower at the target."""
    calibration = json.loads(CALIBRATION.read_text())
    lens = {k: (np.array(calibration[k]["matrix"]), np.array(calibration[k]["distortion"])) for k in ("webcam", "wrist")}
    flip = np.diag([1, -1, -1])
    pairs = []
    for path in sorted((OUT / "rig").glob("*.json")):
        view = wrist_projection(geometry.m, json.loads(path.read_text()), geometry.camera).cam("wrist_cam")
        wrist = pose(view.xmat.reshape(3, 3) @ flip, view.xpos) @ board_pose(
            path.with_name(path.stem + "_wrist.png"), lens["wrist"])
        pairs.append((wrist, board_pose(path.with_name(path.stem + "_webcam.png"), lens["webcam"])))
    webcams = np.array([wrist @ np.linalg.inv(web) for wrist, web in pairs])
    errors = []
    for i, (wrist, web) in enumerate(pairs):
        others = mean_pose(np.delete(webcams, i, axis=0))
        errors.append(np.linalg.norm(((others @ web - wrist) @ CENTER)[:3]) * 1000)
    # The arm holds its own weight at the delivery point, and the calibration pairs were made lower and by hand.
    # The wrist camera moves with the jaws, so its reading there decides where the jaws stop.
    world = mean_pose(webcams)
    shifts = np.array([wrist_marker(cv2.imread(str(run / "delivered.png")), json.loads((run / "delivered.json").read_text()),
                                    geometry)
                       - (world @ board_pose(run / "lifted_webcam.png", lens["webcam"]) @ CENTER)[:3] for run in RUNS])
    world[:3, 3] += shifts.mean(axis=0)
    print("Correction at the delivery point (mm):", np.round(shifts.mean(axis=0) * 1000, 1),
          "runs differ by", np.round(np.linalg.norm(shifts[0] - shifts[1]) * 1000, 1))
    FIT.write_text(json.dumps(dict(world_from_camera=world.tolist(), delivery_shift_mm=(shifts * 1000).tolist(),
                                   offset_deg=json.loads(DESK_FIT.read_text())["offset_deg"],
                                   held_out_mm=errors), indent=2), encoding="utf-8")
    print(f"{len(pairs)} pairs before the correction. Held-out error: mean {np.mean(errors):.1f} mm, largest {max(errors):.1f} mm.")


def load_fit_file():
    return json.loads(FIT.read_text())


def mouth(geometry):
    mujoco.mj_forward(geometry.m, geometry.env.d)
    return geometry.env.d.site("mouth").xpos.copy()


def webcam_pose():
    saved = load_fit_file()
    if saved["offset_deg"] != json.loads(DESK_FIT.read_text())["offset_deg"]:
        raise ValueError("The desk fit changed. Run webcam_marker.py --fit.")
    return np.array(saved["world_from_camera"])


def read_marker(stream, geometry):
    """Marker center in the arm frame. Raises ValueError if it is missing, moving, or far away."""
    world = webcam_pose()
    webcam = json.loads(CALIBRATION.read_text())["webcam"]
    centers = []
    for _ in range(IMAGES):
        points = corners(stream.fresh(time.monotonic()))
        if points is None:
            raise ValueError("The webcam did not find the marker.")
        ok, r, t = cv2.solvePnP(*points, np.array(webcam["matrix"]), np.array(webcam["distortion"]))
        if not ok or t[2, 0] <= 0:
            raise ValueError("The webcam did not find the marker.")
        centers.append((world @ pose(cv2.Rodrigues(r)[0], t) @ CENTER)[:3])
    center = np.mean(centers, axis=0)
    if np.linalg.norm(centers - center, axis=1).max() > SPREAD:
        raise ValueError("The marker moves. Hold it still.")
    offset = center - mouth(geometry)
    if np.abs(offset).max() > RANGE:
        raise ValueError(f"The marker is too far from the planned area: {np.round(offset * 1000)} mm.")
    return center


def wrist_marker(image, positions, geometry):
    """The same center from the wrist camera."""
    view = wrist_projection(geometry.m, positions, geometry.camera)
    return board_points(image, geometry.camera, view, "wrist_cam")[0]


if __name__ == "__main__":
    from align_pickup import ReferenceAlign
    geometry = ReferenceAlign()
    if "--fit" in sys.argv:
        fit(geometry)
        sys.exit()
    folder = Path(sys.argv[1])
    wrist = wrist_marker(cv2.imread(str(folder / "delivered.png")),
                         json.loads((folder / "delivered.json").read_text()), geometry)
    stream = CameraStream(0)
    try:
        deadline = time.monotonic() + 20
        while stream.latest is None and stream.error is None and time.monotonic() < deadline:
            time.sleep(0.05)
        webcam = read_marker(stream, geometry)
    finally:
        if stream.latest is not None:
            cv2.imwrite(str(folder / "marker_webcam.png"), stream.latest[1])
        stream.close()
    pivot = geometry.env.d.joint("shoulder_pan").xanchor * [1, 1, 0]
    for name, point in (("Webcam", webcam), ("Wrist camera", wrist)):
        print(f"{name}: marker at {np.round((point - pivot) * 1000)} mm from the arm axis (right, away, up)")
    print(f"Difference {np.linalg.norm(webcam - wrist) * 1000:.1f} mm. Pass: 20 mm or less.")
