"""Read-only Run 17 or --run18 test with a ChArUco target and a 50 x 8.5 mm cookie."""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from calibrate_real import CameraStream, SQUARE, corners
from feed_env import XML
from mirror_arm import mirror
from side_layout import CALIBRATION, configure

ROOT = Path(__file__).parent
PLATE_HEIGHT = 0.008
THICKNESS = 0.0085
DESK_FIT = CALIBRATION.with_name("desk_fit.json")


def wrist_projection(model, positions, camera):
    # This local correction only estimates the wrist camera pose over the desk.
    view = mujoco.MjData(model)
    angles = positions.copy()
    if DESK_FIT.exists():
        fit = json.loads(DESK_FIT.read_text())
        if fit["camera"] != camera:
            raise ValueError("Wrist calibration changed. Repeat the desk fit.")
        angles["elbow_flex"] += fit["offset_deg"]
    mirror(model, view, angles)
    return view


def board_points(image, camera, data, name):
    points = corners(image)
    if points is None:
        raise ValueError(f"{name} needs at least ten board corners.")
    objects, pixels = points
    ok, r, t = cv2.solvePnP(objects, pixels, np.array(camera["matrix"]), np.array(camera["distortion"]))
    if not ok or t[2, 0] <= 0:
        raise ValueError("Invalid board pose.")
    rotation = cv2.Rodrigues(r)[0]
    return np.array([camera_point(data, name, rotation @ point + t.ravel())
                     for point in ([3.5 * SQUARE, 2.5 * SQUARE, 0], *objects)])


def camera_point(data, name, xyz):
    cam = data.cam(name)
    return cam.xpos + cam.xmat.reshape(3, 3) @ (xyz * [1, -1, -1])


def cookie_rays(ellipse, camera, data):
    center, axes, angle = ellipse
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    outline = np.column_stack([np.cos(theta), np.sin(theta)]) * axes / 2
    rotation = cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2]
    pixels = outline @ rotation.T + center
    xy = cv2.undistortPoints(pixels, np.array(camera["matrix"]), np.array(camera["distortion"]))
    cam = data.cam("wrist_cam")
    rays = np.column_stack([xy.reshape(-1, 2), np.ones(len(xy))]) * [1, -1, -1]
    rays = rays @ cam.xmat.reshape(3, 3).T
    if np.any(rays[:, 2] >= 0):
        raise ValueError("Aim the wrist camera down at the plate.")
    return cam.xpos.copy(), rays


def cookie_center_from_diameter(ellipse, camera, data, diameter=0.050, max_radius_cv=0.10):
    """Infer depth from a known round cookie, independent of the nominal plate height."""
    origin, rays = cookie_rays(ellipse, camera, data)
    unit_plane = rays / -rays[:, 2, None]
    center = unit_plane.mean(axis=0)
    radii = np.linalg.norm(unit_plane[:, :2] - center[:2], axis=1)
    radius = radii.mean()
    if radius <= 0 or radii.std() / radius > max_radius_cv:
        raise ValueError("Cookie outline does not fit a horizontal circle.")
    top = origin + center * (diameter / 2 / radius)
    return top - [0, 0, THICKNESS / 2]


def cookie_center(ellipse, camera, data, issues):
    # Project the outline onto the known top surface, then fit a circle in desk coordinates.
    origin, rays = cookie_rays(ellipse, camera, data)
    if origin[2] <= PLATE_HEIGHT + THICKNESS:
        raise ValueError("Aim the wrist camera down at the plate.")
    scale = (PLATE_HEIGHT + THICKNESS - origin[2]) / rays[:, 2]
    points = origin + rays * scale[:, None]
    xy = points[:, :2].mean(axis=0)
    radii = np.linalg.norm(points[:, :2] - xy, axis=1)
    print("Projected diameter (mm)", round(2000 * radii.mean(), 1))
    if abs(radii.mean() - 0.025) > 0.005 or radii.std() > 0.003:
        issues.append("Outline inconsistent with a 50 mm round cookie.")
    if np.linalg.norm(xy - data.geom("plate").xpos[:2]) > 0.03:
        issues.append("Cookie outside the trained 30 mm placement radius.")
    return np.r_[xy, PLATE_HEIGHT + THICKNESS / 2]


def preview(streams, expected, desk, instruction=None):
    import tkinter as tk
    from PIL import Image, ImageTk
    from real_vision import cookie_ellipse

    root = tk.Tk()
    root.title("Read-only PPO | Space to capture | Q to cancel")
    labels = [tk.Label(root) for _ in streams]
    for column, label in enumerate(labels):
        label.grid(row=0, column=column)
    status = tk.Label(root, text=instruction or "Space to capture | Q to cancel")
    status.grid(row=1, columnspan=len(labels))
    accepted = False
    failure = None

    def capture(_):
        nonlocal accepted
        accepted = True
        root.quit()

    def update():
        nonlocal failure
        if any(stream.error for stream in streams):
            failure = next(stream.error for stream in streams if stream.error)
            root.quit()
            return
        if all(stream.latest is not None for stream in streams):
            frames = [stream.latest[1].copy() for stream in streams]
            wrist = frames[-1]
            board = None
            if instruction is None:
                web = frames[0]
                board_view = wrist if desk else web
                board = corners(board_view)
                if not desk:
                    cv2.drawMarker(web, expected, (0, 200, 255), cv2.MARKER_CROSS, 36, 2)
                if board is not None:
                    for p in board[1].reshape(-1, 2):
                        cv2.circle(board_view, tuple(p.astype(int)), 3, (0, 255, 0), -1)
            ellipse = None if desk else cookie_ellipse(wrist)
            if ellipse is not None:
                cv2.ellipse(wrist, ellipse, (0, 255, 0), 2)
            for label, frame in zip(labels, frames):
                image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                label.configure(image=image)
                label.image = image
            message = instruction or f"Board detected: {board is not None}"
            if not desk:
                message += f" | Cookie candidate: {ellipse is not None}"
            status.configure(text=message + " | Space to capture | Q to cancel")
        root.after(60, update)

    root.bind("<space>", capture)
    root.bind("<q>", lambda _: root.quit())
    root.protocol("WM_DELETE_WINDOW", root.quit)
    update()
    if failure is None:
        root.mainloop()
    root.destroy()
    if failure is not None:
        raise RuntimeError(str(failure))
    if not accepted:
        raise SystemExit("Preview closed.")


def stationary_capture(bus, streams):
    before = bus.sync_read("Present_Position", num_retry=2)
    cutoff = time.monotonic() + 0.5
    images = [stream.fresh(cutoff) for stream in streams]
    after = bus.sync_read("Present_Position", num_retry=2)
    if any(abs(after[n] - before[n]) > 0.4 for n in before):
        raise ValueError("Arm moved. Hold it still during capture.")
    return after, images


def read_sensors(expected=None, desk=False):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    arm = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False))
    bus = arm.bus
    streams = []
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise ValueError("Check the snack_feeder motor calibration.")
        for index in (0, 1):
            streams.append(CameraStream(index))
        deadline = time.monotonic() + 20
        for stream in streams:
            while stream.latest is None and stream.error is None and time.monotonic() < deadline:
                time.sleep(0.05)
        if expected is not None:
            preview(streams, expected, desk)
        return stationary_capture(bus, streams)
    finally:
        for stream in streams:
            stream.close()
        bus.disconnect(disable_torque=False)


def predict(obs):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from feed_env import FeedEnv, ACTION_SCALE
    torch.set_num_threads(1)
    run = ROOT / ("runs/v18" if "--run18" in sys.argv else "runs/v17")
    norm = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([FeedEnv]))
    try:
        model = PPO.load(run / "best/best_model", device="cpu")
        action = model.predict(norm.normalize_obs(np.asarray(obs, np.float32)), deterministic=True)[0]
        delta = ACTION_SCALE * action
        print("Read-only PPO joint changes (degrees)", np.rad2deg(delta[:5]).round(3))
        print("Jaw gap change (mm)", round(2000 * delta[5], 3))
    finally:
        norm.close()


def desk_report(folder, model, data, camera):
    centers = []
    for path in sorted(folder.glob("*.json")):
        mirror(model, data, json.loads(path.read_text()))
        image = cv2.imread(str(path.with_name(path.stem + "_wrist.png")))
        view = wrist_projection(model, json.loads(path.read_text()), camera)
        points = board_points(image, camera, view, "wrist_cam")
        pivot = data.joint("shoulder_pan").xanchor * [1, 1, 0]
        center = (points[0] - pivot) * 1000
        centers.append(center)
        print(path.stem, "center xyz (mm)", center.round(1),
              "corner height spread (mm)", round(float(np.ptp(points[1:, 2]) * 1000), 1))
    if len(centers) >= 2:
        print("Fixed center variation, max minus min xyz (mm)", np.ptp(centers, axis=0).round(1))


def live():
    from real_vision import cookie_ellipse
    cal = json.loads(CALIBRATION.read_text())
    spec = mujoco.MjSpec.from_file(str(XML))
    configure(spec, "remeasured" if "--run18" in sys.argv else "measured")
    model = spec.compile()
    data = mujoco.MjData(model)
    if "--desk-series" in sys.argv:
        from calibrate_real import capture
        folder = capture(False, desk=True)
        desk_report(folder, model, data, cal["wrist"])
        return
    expected = None
    desk = "--desk" in sys.argv
    if "--preview" in sys.argv or desk:
        mujoco.mj_forward(model, data)
        cam = data.cam("webcam")
        point = (data.site("mouth").xpos - cam.xpos) @ cam.xmat.reshape(3, 3) * [1, -1, -1]
        web = cal["webcam"]
        pixels = cv2.projectPoints(point, np.zeros(3), np.zeros(3), np.array(web["matrix"]),
                                   np.array(web["distortion"]))[0]
        expected = tuple(np.rint(pixels.ravel()).astype(int))
    if "--replay" in sys.argv:
        folder = ROOT / "runs/real/vision"
        positions = json.loads((folder / "check.json").read_text())
        webcam, wrist = [cv2.imread(str(folder / f"check{i}.png")) for i in range(2)]
    else:
        positions, (webcam, wrist) = read_sensors(expected, desk)
    mirror(model, data, positions)
    view = wrist_projection(model, positions, cal["wrist"])
    issues = []
    for i, value in enumerate(data.ctrl):
        low, high = model.actuator_ctrlrange[i]
        if not low <= value <= high:
            issues.append(f"{model.actuator(i).name} outside simulation limits.")
    pivot = data.joint("shoulder_pan").xanchor * [1, 1, 0]
    if desk:
        points = board_points(wrist, cal["wrist"], view, "wrist_cam")
        print("Board center from pivot, height above desk (mm)", ((points[0] - pivot) * 1000).round(1))
        print("Corner heights, min/max (mm)", (np.array([points[:, 2].min(), points[:, 2].max()]) * 1000).round(1))
        print("Joint readings", positions)
        for issue in issues:
            print(issue)
        return
    target = board_points(webcam, cal["webcam"], data, "webcam")[0]
    print("Board center relative to shoulder, height above desk (mm)", ((target - pivot) * 1000).round(1))
    ellipse = cookie_ellipse(wrist)
    if ellipse is None:
        raise ValueError("Wrist camera cannot see the cookie.")
    cookie = cookie_center(ellipse, cal["wrist"], view, issues)
    print("Cookie relative to shoulder, height above desk (mm)", ((cookie - pivot) * 1000).round(1))
    print("Cookie minus trained plate center XY (mm)", ((cookie - data.geom("plate").xpos)[:2] * 1000).round(1))
    print("Board minus trained mouth center XYZ (mm)", ((target - data.site("mouth").xpos) * 1000).round(1))
    if np.any(np.abs(target - data.site("mouth").xpos) > 0.02):
        issues.append("Board center outside the trained mouth range (+/-20 mm).")
    if issues:
        print("Failed checks:", *issues, sep="\n", flush=True)
        if "--replay" not in sys.argv:
            raise SystemExit("Live inference blocked.")
        print("Diagnostic replay only. Inputs outside training range.", flush=True)
    feed = target + data.site("feed").xpos - data.site("mouth").xpos
    # Stationary snapshot. Assume zero velocity and no servo tracking error.
    obs = np.r_[data.ctrl, np.zeros(12), cookie - data.site("tcp").xpos, feed - cookie]
    command = [str(ROOT / ".venv/Scripts/python.exe"), __file__, "--predict"]
    if "--run18" in sys.argv:
        command.append("--run18")
    subprocess.run(command, input=json.dumps(obs.tolist()), text=True, check=True)


if __name__ == "__main__":
    if "--predict" in sys.argv:
        predict(json.load(sys.stdin))
    else:
        live()
