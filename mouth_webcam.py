"""Find the mouth of any face with the webcam. Run with .venv. No motor commands.

The webcam gives left-right and height. The distance from the webcam is fixed (DISTANCE), not measured.

--read: print the mouth position in the arm frame until Ctrl+C.
--move: measure for one minute how much the mouth moves. Only positions are saved.
--serve: answer each line of standard input with one reading, for the arm window (class MouthHelper).
"""
import base64
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate_real import CameraStream
from real_ppo import CALIBRATION
from webcam_marker import RANGE, mouth, webcam_pose

ROOT = Path(__file__).parent
DISTANCE = 0.50  # metres from the webcam to the mouth along the desk: 21 + 29 cm in the desk sketch
TOO_CLOSE = 0.45  # metres; a closer face could touch the cookie
ADULT_PUPILS = 0.063  # metres, average; only for the TOO_CLOSE check
TURN = 20  # degrees away from the webcam
IMAGES = 5
STILL_TIME, MOVE_TIME = 20, 60  # seconds: sit still until the first, move until the second
REACTION = 0.3  # seconds; the oldest position that the arm may use
STILL = 0.010  # metres between the readings; the user's mouth moved up to 12 mm in 1 s while sitting still
FACE_MOVED = 0.030  # metres left-right or up-down since the last plan; the arm pauses
FACE_CLOSER = 1.06  # times larger in the image: 50 cm became about 47 cm; the arm pauses
FACE_LOST = 0.5  # seconds with no usable face; the arm pauses


def lens():
    webcam = json.loads(CALIBRATION.read_text())["webcam"]
    return np.array(webcam["matrix"]), np.array(webcam["distortion"])


def make_finder():
    from mediapipe.tasks.python import BaseOptions, vision
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "assets/face_landmarker.task")),
        output_facial_transformation_matrixes=True, num_faces=2))


def find_face(finder, image, limit=TURN):
    """478 landmarks in pixels; the third value is MediaPipe's relative depth at the same scale."""
    import mediapipe as mp
    result = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if len(result.face_landmarks) != 1:
        raise ValueError(f"Need one face, found {len(result.face_landmarks)}.")
    turned = np.degrees(np.arccos(np.clip(result.facial_transformation_matrixes[0][2, 2], -1, 1)))
    if turned > limit:
        raise ValueError(f"Face the webcam. The head is turned {turned:.0f} degrees.")
    height, width = image.shape[:2]
    return np.array([[p.x * width, p.y * height, p.z * width] for p in result.face_landmarks[0]])


def pupils(marks):
    """Pixels between the pupils. It grows when the face comes closer."""
    return float(np.linalg.norm(marks[468, :2] - marks[473, :2]))


def aim(marks, world_from_camera):
    """Mouth center in the arm frame: where the line from the webcam through the mouth is DISTANCE away."""
    # ponytail: fixed distance; an error of 5 cm in it moves left-right and height by about 1 cm
    matrix, distortion = lens()
    distance = matrix[0, 0] * ADULT_PUPILS / pupils(marks)
    if distance < TOO_CLOSE:
        raise ValueError(f"Move back. The face seems to be {distance * 100:.0f} cm from the webcam.")
    pixel = marks[[13, 14], :2].mean(axis=0).reshape(1, 1, 2)
    ray = world_from_camera[:3, :3] @ np.r_[cv2.undistortPoints(pixel, matrix, distortion).ravel(), 1]
    return world_from_camera[:3, 3] - ray * DISTANCE / ray[1]  # the user is in the -y direction


def read_mouth(stream, finder, world_from_camera, near):
    """Mouth center in the arm frame, and the face size. Raises ValueError if the face is not usable."""
    points, sizes = [], []
    for _ in range(IMAGES):
        marks = find_face(finder, stream.fresh(time.monotonic()))
        points.append(aim(marks, world_from_camera))
        sizes.append(pupils(marks))
    center = np.mean(points, axis=0)
    if np.linalg.norm(points - center, axis=1).max() > STILL:
        raise ValueError("Hold your head still.")
    if np.abs(center - near).max() > RANGE:
        raise ValueError(f"The mouth is too far from the planned area: {np.round((center - near) * 1000)} mm.")
    return center, float(np.mean(sizes))


def wait_for(stream):
    deadline = time.monotonic() + 20
    while stream.latest is None and stream.error is None and time.monotonic() < deadline:
        time.sleep(0.05)


def draw(image, message, good, dots=(), mirror=False):
    """Webcam image with a status line. Green: ready. Orange: the message says what to change."""
    color = (0, 200, 0) if good else (0, 140, 255)
    image = image.copy()
    for x, y in np.reshape(dots, (-1, 2)):
        cv2.circle(image, (int(x), int(y)), 4, color, -1)
    if mirror:
        image = cv2.flip(image, 1)
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(image, message, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


def show(image, message, good, dots=()):
    """Live window, mirrored like a mirror. Esc stops."""
    cv2.imshow("Webcam", draw(image, message, good, dots, mirror=True))
    if cv2.waitKey(1) == 27:
        raise KeyboardInterrupt


class MouthHelper:
    """Used in the arm window. MediaPipe is only in .venv, so another process reads the webcam."""
    def __init__(self):
        self.process = subprocess.Popen([str(ROOT / ".venv/Scripts/python.exe"), str(ROOT / "mouth_webcam.py"),
                                         "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, cwd=ROOT)
        self.answers = queue.Queue()
        self.asked = 0
        self.latest = None  # (time, webcam image with the mouth mark), like CameraStream
        self.seen = None  # (time, mouth center, face size) of the last usable face
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in self.process.stdout:
            if line.startswith("{"):
                message = json.loads(line)
                if "frame" in message:
                    data = np.frombuffer(base64.b64decode(message["frame"]), np.uint8)
                    self.latest = time.monotonic(), cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if "point" in message:
                        self.seen = time.monotonic(), np.array(message["point"]), message["size"]
                else:
                    self.answers.put(message)

    def read(self, picture, timeout=3):
        """Mouth center in the arm frame, and the face size. An answer to an older question is not used."""
        self.asked += 1
        try:
            self.process.stdin.write(json.dumps(dict(id=self.asked, picture=str(Path(picture).absolute()))) + "\n")
            self.process.stdin.flush()
            end = time.monotonic() + timeout
            while True:
                answer = self.answers.get(timeout=max(0, end - time.monotonic()))
                if answer["id"] == self.asked:
                    break
        except (OSError, queue.Empty):
            raise RuntimeError("The mouth program does not answer.") from None
        if "error" in answer:
            raise ValueError(answer["error"])
        self.seen = time.monotonic(), np.array(answer["point"]), answer["size"]
        return self.seen[1:]

    def problem(self, point, size, now):
        """Why the arm must not continue to a face that was at this point with this size, or None."""
        if self.seen is None or now - self.seen[0] > FACE_LOST:
            return "The webcam lost the face."
        if np.linalg.norm(self.seen[1] - point) > FACE_MOVED:
            return "The face moved."
        if self.seen[2] > FACE_CLOSER * size:
            return "The face came closer."
        return None

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def send_frame(stream, finder, world):
    try:
        image = stream.fresh(time.monotonic())
    except RuntimeError:
        return  # the arm window shows that the feed stopped; a question gets the error text
    found = {}
    try:
        marks = find_face(finder, image)
        found = dict(point=aim(marks, world).tolist(), size=pupils(marks))
        dots, good = marks[[13, 14], :2].mean(axis=0), True
        message = f"Mouth found, about {lens()[0][0, 0] * ADULT_PUPILS / found['size'] * 100:.0f} cm away"
    except ValueError as exc:
        dots, message, good = [], str(exc), False
    small = cv2.resize(draw(image, message, good, dots), (480, 360))
    data = base64.b64encode(cv2.imencode(".jpg", small)[1]).decode()
    print(json.dumps(dict(found, frame=data)), flush=True)


def serve():
    from align_pickup import ReferenceAlign
    near, world, finder = mouth(ReferenceAlign()), webcam_pose(), make_finder()
    stream = CameraStream(0)
    questions = queue.Queue()

    def listen():
        for line in sys.stdin:
            questions.put(json.loads(line))
        questions.put(None)  # the arm window closed

    threading.Thread(target=listen, daemon=True).start()
    try:
        wait_for(stream)
        while True:
            try:
                question = questions.get(timeout=0.05)
            except queue.Empty:
                send_frame(stream, finder, world)
                continue
            if question is None:
                break
            try:
                point, size = read_mouth(stream, finder, world, near)
                answer = dict(point=point.tolist(), size=size)
            except (ValueError, RuntimeError) as exc:
                answer = dict(error=str(exc))
            if stream.latest is not None:
                cv2.imwrite(question["picture"], stream.latest[1])
            print(json.dumps(dict(answer, id=question["id"])), flush=True)
    finally:
        stream.close()


def movement(times, points, found):
    """How still the mouth is, how far it moves before the arm can react, and how long it is lost."""
    times, points, found = np.asarray(times), np.asarray(points), np.asarray(found)
    t, p = times[found], points[found]
    still = p[t < STILL_TIME]
    moves = [np.linalg.norm(p[i:np.searchsorted(t, t[i] + REACTION, "right")] - p[i], axis=1).max() for i in range(len(t))]
    edges = np.r_[times[0], t, times[-1]]
    return {"readings_per_s": len(times) / (times[-1] - times[0]), "found_percent": found.mean() * 100,
            "longest_loss_s": np.diff(edges).max(),
            "still_mm": np.percentile(np.linalg.norm(still - np.median(still, axis=0), axis=1), 95) * 1000,
            "range_mm": (np.ptp(p, axis=0) * 1000).tolist(),
            "usual_move_in_0.3_s_mm": np.percentile(moves, 95) * 1000, "largest_move_in_0.3_s_mm": max(moves) * 1000}


def move():
    import winsound
    world, finder, stream = webcam_pose(), make_finder(), CameraStream(0)
    times, points, found, reasons = [], [], [], {}
    try:
        wait_for(stream)
        print(f"Sit still for {STILL_TIME} s. After the beep, move and talk normally until the long beep.", flush=True)
        start, beeped = time.monotonic(), False
        while (now := time.monotonic() - start) < MOVE_TIME:
            if now > STILL_TIME and not beeped:
                beeped = True
                winsound.Beep(1000, 150)
            image = stream.fresh(time.monotonic())
            phase = f"{MOVE_TIME - now:.0f} s  " + ("Sit still" if now < STILL_TIME else "Move and talk normally")
            try:
                marks = find_face(finder, image)
                points.append(aim(marks, world))
                found.append(True)
                show(image, phase, True, marks[[13, 14], :2].mean(axis=0))
            except ValueError as exc:
                points.append(np.zeros(3))
                found.append(False)
                reason = str(exc).split(".")[0]
                reasons[reason] = reasons.get(reason, 0) + 1
                show(image, f"{phase}  {exc}", False)
            times.append(time.monotonic() - start)
        winsound.Beep(1500, 700)
    finally:
        stream.close()
        cv2.destroyAllWindows()
    if not any(f and t < STILL_TIME for f, t in zip(found, times)):
        raise SystemExit(f"No mouth found while you sat still: {reasons}")
    report = movement(times, points, found)
    path = ROOT / "runs/real/vision/mouth" / time.strftime("%Y%m%d_%H%M%S_move.json")
    path.write_text(json.dumps(dict(report=report, lost=reasons, times=times, points=np.array(points).tolist(),
                                    found=found)), encoding="utf-8")
    for name, value in report.items():
        print(f"{name}: {np.round(value, 1)}")
    print("Lost because:", reasons or "never lost")
    print("Saved", path)


def read():
    from align_pickup import ReferenceAlign
    geometry = ReferenceAlign()
    near = mouth(geometry)
    pivot = geometry.env.d.joint("shoulder_pan").xanchor * [1, 1, 0]
    world, finder, stream = webcam_pose(), make_finder(), CameraStream(0)
    try:
        wait_for(stream)
        while True:
            try:
                point, _ = read_mouth(stream, finder, world, near)
                message, good = f"Mouth offset {np.round((point - near) * 1000).astype(int).tolist()} mm", True
                print("Mouth at", np.round((point - pivot) * 1000), "mm from the arm axis (right, away, up)", flush=True)
            except ValueError as exc:
                message, good = str(exc), False
                print(exc, flush=True)
            for _ in range(10):  # about half a second of live image
                show(stream.fresh(time.monotonic()), message, good)
    except KeyboardInterrupt:
        pass
    finally:
        stream.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--read" in sys.argv:
        read()
    elif "--move" in sys.argv:
        move()
    elif "--serve" in sys.argv:
        serve()
    else:
        print(__doc__)
