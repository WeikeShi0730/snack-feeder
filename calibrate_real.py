"""Read-only camera calibration for the real SO-101.

--board: printable ChArUco board; --webcam: intrinsic images; --rig: paired images and joint readings;
--solve: calculate the camera transforms from those captures.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Condition, Event, Thread

import cv2
import numpy as np

OUT = Path(__file__).parent / "runs/real/calibration"
SIZE = (640, 480)
SQUARE = 0.025  # m, print at 100% and verify a square measures 25 mm
BOARD = cv2.aruco.CharucoBoard((7, 5), SQUARE, 0.018,
                               cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
DETECTOR = cv2.aruco.CharucoDetector(BOARD)


def print_board():
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    pattern = BOARD.generateImage((2100, 1500))
    page = Image.new("L", (2520, 3564), 255)  # A4, 12 pixels/mm
    page.paste(Image.fromarray(pattern), (210, 1032))
    page.save(OUT / "board.pdf", "PDF", resolution=304.8)
    print("Print at actual size: a square must be 25 mm.", OUT / "board.pdf")


def corners(image, minimum=10, detector=DETECTOR):
    points, ids, _, _ = detector.detectBoard(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < minimum:
        return None
    objects = BOARD.getChessboardCorners()[ids.ravel()]
    return objects.astype(np.float32), points.astype(np.float32)


def capture_camera(index):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    camera.set(cv2.CAP_PROP_FPS, 30)
    # DirectShow can reset the format to YUY2 when size or frame rate changes.
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Cannot open camera {index}")
    fourcc = int(camera.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)).strip("\x00")
    print(f"Camera {index}: {codec or 'unknown format'}, {camera.get(cv2.CAP_PROP_FPS):.1f} fps",
          flush=True)
    return camera


def frame(camera):
    ok, image = camera.read()
    if not ok or image.shape[:2] != SIZE[::-1]:
        raise RuntimeError(f"Expected camera image size {SIZE}")
    return image


class CameraStream:
    """A reader keeps the latest frame only, even when the preview is busy."""

    def __init__(self, index):
        self.latest = None
        self.error = None
        self.stop = Event()
        self.changed = Condition()
        self.thread = Thread(target=self.read, args=(index,), daemon=True)
        self.thread.start()

    def read(self, index):
        camera = None
        try:
            camera = capture_camera(index)
            while not self.stop.is_set():
                image = frame(camera)
                with self.changed:
                    self.latest = (time.monotonic(), image)
                    self.changed.notify_all()
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()
        finally:
            if camera is not None:
                camera.release()

    def fresh(self, after):
        with self.changed:
            self.changed.wait_for(lambda: self.error is not None or self.stop.is_set()
                                  or (self.latest is not None and self.latest[0] >= after),
                                  timeout=2)
            if self.error is not None:
                raise RuntimeError(str(self.error))
            if self.latest is None or self.latest[0] < after or self.stop.is_set():
                raise RuntimeError("No fresh camera frame. Check the USB connection.")
            return self.latest[1]

    def close(self):
        self.stop.set()
        with self.changed:
            self.changed.notify_all()
        self.thread.join(timeout=1)


def detect_preview(image):
    return corners(image, minimum=1, detector=cv2.aruco.CharucoDetector(BOARD))


def capture_fresh(streams, bus):
    before = bus.sync_read("Present_Position") if bus is not None else None
    # The readers continue to drain the cameras while we wait for new images.
    cutoff = time.monotonic() + 0.10
    frames = [stream.fresh(cutoff) for stream in streams]
    after = bus.sync_read("Present_Position") if bus is not None else None
    if before is not None and any(abs(after[n] - before[n]) > 0.4 for n in before):
        return None, "Arm moved during capture. Hold still and try again."
    counts = [0 if points is None else len(points[0])
              for points in map(detect_preview, frames)]
    if min(counts) < 10:
        return None, "Need 10 or more corners in every saved image."
    return (frames, after, counts), None


def preview_image(image, points):
    result = image.copy()
    count = 0 if points is None else len(points[0])
    color = (0, 220, 0) if count >= 10 else (0, 165, 255)
    if points is not None:
        for pixel in points[1].reshape(-1, 2):
            cv2.circle(result, tuple(np.round(pixel).astype(int)), 3, color, -1)
    return result, count


def preview_capture(folder, webcam, wrist, bus):
    import tkinter as tk
    from PIL import Image, ImageTk

    desk = webcam is None
    cameras = [("webcam", "Webcam 0", webcam), ("wrist", "Wrist camera 1", wrist)]
    cameras = [item for item in cameras if item[2] is not None]
    streams = [item[2] for item in cameras]
    existing = [int(p.stem.split("_")[0]) for p in folder.glob(f"*_{cameras[0][0]}.png")]
    index = max(existing, default=0) + 1
    root = tk.Tk()
    root.title("SO-101 camera calibration")
    requested, failure = False, []
    labels, images = [], []
    names = [item[1] for item in cameras]
    width = min(SIZE[0], (root.winfo_screenwidth() - 80) // len(names))
    height = round(SIZE[1] * width / SIZE[0])
    for i, name in enumerate(names):
        label = tk.Label(root, text=name, font=("Arial", 14))
        label.grid(row=0, column=i, padx=8, pady=5)
        labels.append(label)
        image = tk.Label(root)
        image.grid(row=1, column=i, padx=8)
        images.append(image)
    status = tk.StringVar(value=f"{len(existing)} captures saved. Aim for {8 if desk else 15}.")
    tk.Label(root, textvariable=status, font=("Arial", 12)).grid(
        row=2, column=0, columnspan=len(names), pady=10)

    def request(_event=None):
        nonlocal requested
        requested = True

    def quit_preview(_event=None):
        root.destroy()

    buttons = tk.Frame(root)
    buttons.grid(row=3, column=0, columnspan=len(names), pady=8)
    tk.Button(buttons, text="Capture (Space)", command=request).pack(side="left", padx=8)
    tk.Button(buttons, text="Finish (Q)", command=quit_preview).pack(side="left", padx=8)
    root.bind("<space>", request)
    root.bind("<Return>", request)
    root.bind("<q>", quit_preview)
    root.bind("<Q>", quit_preview)
    root.protocol("WM_DELETE_WINDOW", quit_preview)
    pool = ThreadPoolExecutor(max_workers=len(streams) + 1)
    jobs = [None] * len(streams)
    last_scan = [0.0] * len(streams)
    detected = [None] * len(streams)
    displayed = [None] * len(streams)
    capture_job = None

    def update():
        nonlocal requested, index, capture_job
        try:
            if capture_job is not None and capture_job.done():
                try:
                    saved, warning = capture_job.result()
                except Exception as exc:
                    saved, warning = None, str(exc)
                capture_job = None
                if warning:
                    status.set(warning)
                else:
                    frames, after, counts = saved
                    stem = f"{index:03d}"
                    for (key, _, _), image in zip(cameras, frames):
                        if not cv2.imwrite(str(folder / f"{stem}_{key}.png"), image):
                            raise OSError(f"Cannot save {stem}_{key}.png")
                    if bus is not None:
                        (folder / f"{stem}.json").write_text(json.dumps(after), encoding="utf-8")
                    index += 1
                    status.set(f"Saved {index - 1} | corners {counts} | Space for next")
                    print(status.get(), flush=True)
            if requested and capture_job is None:
                status.set("Capturing fresh images. Hold the arm still.")
                capture_job = pool.submit(capture_fresh, streams, bus)
            requested = False
            now = time.monotonic()
            for i, (name, label, widget, stream) in enumerate(zip(names, labels, images, streams)):
                latest = stream.latest
                if stream.error is not None:
                    label.configure(text=f"{name}: {stream.error}", fg="red")
                    continue
                if latest is None:
                    label.configure(text=f"{name}: waiting for camera", fg="darkorange")
                    continue
                stamp, im = latest
                if jobs[i] is not None and jobs[i][1].done():
                    detected[i] = (jobs[i][0], jobs[i][1].result())
                    jobs[i] = None
                if jobs[i] is None and now - last_scan[i] >= 0.20 and now - stamp < 0.5:
                    jobs[i] = (stamp, pool.submit(detect_preview, im))
                    last_scan[i] = now
                result = detected[i]
                recent = result is not None and now - result[0] < 0.7
                detected_points = result[1] if recent else None
                points = detected_points if recent and stamp - result[0] <= 0.25 else None
                if now - stamp >= 0.5:
                    label.configure(text=f"{name}: no fresh frame", fg="red")
                    continue
                count = 0 if detected_points is None else len(detected_points[0])
                label.configure(text=f"{name}: {count}/24 corners" if recent
                                else f"{name}: checking board",
                                fg="green" if count >= 10 else "darkorange")
                key = (stamp, result[0] if points is not None else None)
                if displayed[i] != key:
                    annotated, _ = preview_image(im, points)
                    picture = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
                                                 .resize((width, height)))
                    widget.configure(image=picture)
                    widget.image = picture
                    displayed[i] = key
            root.after(25, update)
        except Exception as exc:
            failure.append(exc)
            root.destroy()

    try:
        update()
        if not failure:
            root.mainloop()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if failure:
        raise failure[0]


def capture(rig, *, desk=False):
    folder = OUT / ("rig" if rig else "webcam_intrinsics")
    if desk:
        folder = OUT / "desk" / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    webcam = wrist = bus = None
    try:
        cv2.setNumThreads(2)
        if not desk:
            webcam = CameraStream(0)
        if rig or desk:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            arm = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                                     disable_torque_on_disconnect=False))
            bus = arm.bus
            bus.connect()
            if not bus.is_calibrated:
                raise RuntimeError("The motor calibration differs from snack_feeder.")
            if any(bus.sync_read("Torque_Enable").values()):
                raise RuntimeError("Release torque in the mirror before moving the arm by hand.")
            wrist = CameraStream(1)
        if desk:
            print("Keep the board flat and fixed. Capture 8 varied wrist poses.", folder)
        else:
            print("Capture at least 15 varied views. Keep the board still during each capture.")
        print("Space to capture, Q to exit. Hold the arm still for each capture.")
        preview_capture(folder, webcam, wrist, bus)
        return folder
    finally:
        for camera in (webcam, wrist):
            if camera is not None:
                camera.close()
        if bus is not None:
            bus.disconnect(disable_torque=False)


def pose(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation).reshape(3)
    return result


def intrinsic(images):
    observations = [corners(cv2.imread(str(p))) for p in images]
    if len(observations) < 12 or any(p is None for p in observations):
        raise ValueError("Need at least 12 valid calibration images.")
    objects, pixels = zip(*observations)
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(list(objects), list(pixels), SIZE, None, None)
    return matrix, distortion, rms


def board_pose(path, camera):
    objects, pixels = corners(cv2.imread(str(path)))
    ok, r, t = cv2.solvePnP(objects, pixels, camera[0], camera[1])
    if not ok:
        raise ValueError(f"Cannot estimate board pose at {path}")
    return pose(cv2.Rodrigues(r)[0], t)


def hand_eye(gripper, board_in_camera):
    rotation, translation = cv2.calibrateHandEye(
        [g[:3, :3] for g in gripper], [g[:3, 3] for g in gripper],
        [b[:3, :3] for b in board_in_camera], [b[:3, 3] for b in board_in_camera],
        method=cv2.CALIB_HAND_EYE_PARK)
    return pose(rotation, translation)


def mean_pose(poses):
    u, _, vt = np.linalg.svd(np.mean([p[:3, :3] for p in poses], axis=0))
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    return pose(u @ correction @ vt, np.mean([p[:3, 3] for p in poses], axis=0))


def pose_errors(target, estimates):
    mm = [np.linalg.norm(p[:3, 3] - target[:3, 3]) * 1000 for p in estimates]
    deg = [np.degrees(np.arccos(np.clip((np.trace(target[:3, :3].T @ p[:3, :3]) - 1) / 2, -1, 1)))
           for p in estimates]
    return {"translation_mm": mm, "rotation_deg": deg}


def solve():
    import mujoco
    from mirror_arm import mirror, scene

    files = sorted((OUT / "rig").glob("*.json"))
    if len(files) < 15:
        raise ValueError("Need at least 15 rig captures, including three validation views.")
    web = intrinsic(sorted((OUT / "webcam_intrinsics").glob("*_webcam.png")))
    wrist_paths = [p.with_name(p.stem + "_wrist.png") for p in files]
    wrist = intrinsic(wrist_paths[:-3])
    model = scene(parallel=True)
    data = mujoco.MjData(model)
    gripper, wrist_board, web_board = [], [], []
    for p, image in zip(files, wrist_paths):
        mirror(model, data, json.loads(p.read_text(encoding="utf-8")))
        gripper.append(pose(data.body("gripper").xmat.reshape(3, 3), data.body("gripper").xpos))
        wrist_board.append(board_pose(image, wrist))
        web_board.append(board_pose(p.with_name(p.stem + "_webcam.png"), web))

    # Cancel the board pose within each pair. Only the webcam and base must stay fixed.
    wrist_from_web = np.array(wrist_board) @ np.linalg.inv(web_board)
    hand = hand_eye(gripper[:-3], wrist_from_web[:-3])
    world_webcam = mean_pose((np.array(gripper) @ hand @ wrist_from_web)[:-3])
    center = np.array([3.5 * SQUARE, 2.5 * SQUARE, 0, 1])
    checks = []
    for g, w, v in zip(gripper[-3:], wrist_board[-3:], web_board[-3:]):
        a, b = g @ hand @ w, world_webcam @ v
        checks.append({"center_mm": np.linalg.norm((a - b) @ center) * 1000,
                       "rotation_deg": pose_errors(a, [b])["rotation_deg"][0]})
    result = {"image_size": SIZE, "frame": "MuJoCo world, fixed relative to arm base",
              "webcam": {"matrix": web[0].tolist(), "distortion": web[1].tolist(), "rms_px": web[2],
                         "world_from_camera": world_webcam.tolist()},
              "wrist": {"matrix": wrist[0].tolist(), "distortion": wrist[1].tolist(), "rms_px": wrist[2],
                        "gripper_from_camera": hand.tolist()},
              "validation": {"paired_board": checks}}
    print("Intrinsic reprojection RMS (px)", web[2], wrist[2])
    print("Validation views", result["validation"])
    (OUT / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--board", action="store_true")
    mode.add_argument("--webcam", action="store_true")
    mode.add_argument("--rig", action="store_true")
    mode.add_argument("--solve", action="store_true")
    args = parser.parse_args()
    if args.board:
        print_board()
    elif args.solve:
        solve()
    else:
        capture(args.rig)
