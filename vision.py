"""Finds the cookie (wrist camera) and the mouth (webcam) in rendered images, as 3D positions in meters.

uv run vision.py                measures the errors, then runs the IK expert with the camera positions
uv run vision.py --images       saves what the cameras see to runs/vision/

Needs assets/face_landmarker.task (3.8 MB):
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
"""
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")   # hides the MediaPipe start messages
import cv2
import mediapipe as mp
import mujoco
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from failure_test import DEG, SEEDS, WrongEnv
from test_feed_env import LOOK, run_expert

FACE_MODEL = Path(__file__).parent / "assets/face_landmarker.task"

# Measure these again on the real setup.
FACE_SIZE = 0.0453                   # m, RMS distance of the face points from their center, at a known distance once
FACE_CROP = 440, 110, 400            # px: left, top, size. The full image makes the face too small for MediaPipe
COOKIE_Z = 0.0179                    # m, cookie center above the desk, when it is on the plate
COOKIE_DIAMETER = 0.044              # m
PLATE_RADIUS = 0.075                 # m, the plate middle is LOOK. Brown things outside (wood floor) are not the cookie
COOKIE_HSV = (5, 90, 30), (19, 255, 255)
WEBCAM, WRIST = (1280, 720), (640, 480)
LIPS = 13, 14                        # MediaPipe points: middle of the upper and the lower lip


class Eyes:
    """Uses only the images, the joint angles and the mounting position of each camera. aim: camera aim error in rad.
    face: relative error of FACE_SIZE."""

    def __init__(self, env, aim=0, face=0):
        self.env, self.m, self.aim, self.face = env, env.m, aim, face
        self.cookie_diameter, self.cookie_z = COOKIE_DIAMETER, COOKIE_Z
        self.fk = mujoco.MjData(env.m)          # camera positions from joint angles; its cookie is never read
        self.renderers = {s: mujoco.Renderer(env.m, s[1], s[0]) for s in (WEBCAM, WRIST)}
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0               # the green gripper marker is not real
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(FACE_MODEL))))
        self.to_feed = env.m.site("feed").pos - env.m.site("mouth").pos   # chosen by us, the person does not turn

    def reset(self, seed):                      # each camera gets a new wrong direction
        v = np.random.default_rng([11, seed]).normal(size=(2, 3))
        self.wrong = dict(zip(("webcam", "wrist_cam"), self.aim * v / np.linalg.norm(v, axis=1, keepdims=True)))

    def image(self, cam, size):
        r = self.renderers[size]
        r.update_scene(getattr(self.env, "true", self.env.d), cam, self.opt)
        return r.render()

    def ray(self, cam, size, px):
        """Camera position, and the direction through a pixel, scaled to 1 m of depth."""
        m, d, c = self.m, self.fk, self.m.camera(cam).id
        d.qpos[self.env.qadr] = self.env.d.qpos[self.env.qadr]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        x, y = (np.array(px) - np.array(size) / 2) / self.focal(cam, size)
        v = d.cam_xmat[c].reshape(3, 3) @ [x, -y, -1]
        return d.cam_xpos[c].copy(), v + np.cross(self.wrong[cam], v)

    def focal(self, cam, size):                 # px
        return size[1] / 2 / np.tan(np.radians(self.m.camera(cam).fovy[0]) / 2)

    def mouth(self):
        x, y, s = FACE_CROP
        img = self.image("webcam", WEBCAM)[y:y + s, x:x + s].copy()
        faces = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img)).face_landmarks
        if not faces:
            return None
        p = np.array([[q.x * s + x, q.y * s + y] for q in faces[0]])
        # One camera sees no distance. It comes from the face size: half as large in the image = twice as far.
        # ponytail: right only while the head faces the webcam. Use a second camera if the person turns.
        spread = np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean())
        depth = self.focal("webcam", WEBCAM) * FACE_SIZE * (1 + self.face) / spread
        lips = p[list(LIPS)].mean(0)
        pos, v = self.ray("webcam", WEBCAM, lips)
        self.mouth_px = p, lips, spread, depth  # for vision_video.py
        return pos + depth * v

    def feed(self):
        mouth = self.mouth()
        return None if mouth is None else mouth + self.to_feed

    def cookie(self):
        hsv = cv2.cvtColor(self.image("wrist_cam", WRIST), cv2.COLOR_RGB2HSV)
        mask = cv2.morphologyEx(cv2.inRange(hsv, *COOKIE_HSV), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        best = None
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            hull = cv2.convexHull(c)            # fills the dark chips at the edge
            mo = cv2.moments(hull)
            if mo["m00"] < 100:
                continue
            pos, v = self.ray("wrist_cam", WRIST, (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]))
            t = (self.cookie_z - pos[2]) / v[2] # the ray meets the height of the cookie center
            diameter = 2 * np.sqrt(mo["m00"] / np.pi) * t / self.focal("wrist_cam", WRIST)
            wrong = abs(diameter / self.cookie_diameter - 1)
            p = pos + t * v
            on_plate = t > 0 and np.linalg.norm((p - LOOK)[:2]) < PLATE_RADIUS
            if on_plate and wrong < 0.3 and (best is None or wrong < best[0]):
                best = wrong, p
                self.cookie_px = hull[:, 0], (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]), pos, t     # for vision_video.py
        return None if best is None else best[1]

    def carried_offset(self):
        """Estimate the 44 mm cookie center in gripper coordinates from wrist RGB."""
        hsv = cv2.cvtColor(self.image("wrist_cam", WRIST), cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, *COOKIE_HSV)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            mo = cv2.moments(cv2.convexHull(contour))
            area = mo["m00"]
            if not 6000 <= area <= 9000:
                continue
            u, v = mo["m10"] / area, mo["m01"] / area
            if abs(u - 320) > 50 or abs(v - 260) > 60:
                continue
            pos, ray = self.ray("wrist_cam", WRIST, (u, v))
            rotation = self.env.d.body("gripper").xmat.reshape(3, 3)
            origin = (pos - self.env._tcp()) @ rotation
            direction = ray @ rotation
            projected = (origin - direction * origin[2] / direction[2]) * 1000
            # Local calibration from held frames on seeds 1000-1029. Area gives depth.
            size = (area - 7500) / 100
            y = -3.576 + 0.691 * projected[1] + 0.347 * size
            z = -0.744 - 0.477 * projected[1] + 0.511 * size
            return np.array([projected[0] + 0.25, y, z]) / 1000
        return None


class Log(Eyes):                                # keeps the estimates and the true positions
    def reset(self, seed):
        super().reset(seed)
        self.found = {}

    def mouth(self):
        self.found["mouth"] = p = super().mouth()
        self.true_mouth = self.env.true.site("mouth").xpos.copy()
        return p

    def cookie(self):
        self.found["cookie"] = p = super().cookie()
        self.true_cookie = self.env.true.xpos[self.env.snack].copy()
        return p

    def errors(self):                           # mm: cookie xyz, mouth xyz. nan = not found
        pairs = [(self.found.get("cookie"), getattr(self, "true_cookie", None)), (self.found.get("mouth"), self.true_mouth)]
        return np.concatenate([np.full(3, np.nan) if p is None else (p - t) * 1000 for p, t in pairs])


ROWS = [("true positions", None, {}),
        ("camera positions", {}, {}),
        ("  + cameras aimed 0.5 deg wrong", dict(aim=0.5 * DEG), {}),
        ("  + cameras aimed 1 deg wrong", dict(aim=1 * DEG), {}),
        ("  + face size 3% too small", dict(face=-0.03), {}),
        ("  + face size 3% too large", dict(face=0.03), {}),
        ("  + face size 5% too large", dict(face=0.05), {}),
        ("  + each arm joint 1 deg off", {}, dict(joint=1 * DEG))]
CHUNK = 25


def job(args):
    see, errors, start = args
    env = WrongEnv(**errors)
    eyes = None if see is None else Log(env, **see)
    lifted, step, out = [], env.step, []

    def spy(action):
        res = step(action)
        lifted.append(res[4]["reward_terms"]["lift"] > 0)
        return res
    env.step = spy
    for seed in range(start, start + CHUNK):
        lifted.clear()
        info = run_expert(env, seed, eyes=eyes)[1]
        what = "hit" if info["hit_person"] else "fed" if info["is_success"] else "lost" if any(lifted) else "no grasp"
        out.append((seed, what, None if eyes is None else eyes.errors()))
    return out


def show(name, err, target):
    ok = err[~np.isnan(err)]
    print(f"  {name:24} median {np.median(ok):5.1f}  95% below {np.percentile(ok, 95):5.1f}  max {ok.max():5.1f} mm"
          f"   not found {np.isnan(err).sum()}/{len(err)}   within {target} mm: {(ok <= target).sum()}/{len(err)}")


def save_images():
    out = Path("runs/vision")
    out.mkdir(parents=True, exist_ok=True)
    env = WrongEnv()
    eyes = Log(env)
    cookie = eyes.cookie

    def look():
        cv2.imwrite(str(out / "wrist.png"), cv2.cvtColor(eyes.image("wrist_cam", WRIST), cv2.COLOR_RGB2BGR))
        return cookie()
    eyes.cookie = look
    run_expert(env, SEEDS[0], eyes=eyes, stop=60)
    cv2.imwrite(str(out / "webcam.png"), cv2.cvtColor(eyes.image("webcam", WEBCAM), cv2.COLOR_RGB2BGR))
    print("errors (mm), cookie xyz, mouth xyz:", eyes.errors().round(1), "\nsaved to", out)


if __name__ == "__main__":
    if "--images" in sys.argv:
        save_images()
        sys.exit()
    jobs = [(see, errors, s) for _, see, errors in ROWS for s in SEEDS[::CHUNK]]
    with Pool(8) as pool:
        res = pool.imap(job, jobs)
        for name, see, _ in ROWS:
            runs = [r for _ in SEEDS[::CHUNK] for r in next(res)]
            c = Counter(what for _, what, _ in runs)
            print(f"{name:34} clean feeds {c['fed']:3}  hits {c['hit']:3}  no grasp {c['no grasp']:3}  lost {c['lost']:3}")
            if see is not None:
                e = np.array([x for *_, x in runs])
                show("cookie, sideways", np.linalg.norm(e[:, :2], axis=1), 6)
                show("mouth", np.linalg.norm(e[:, 3:], axis=1), 10)
                show("mouth, distance only", np.abs(e[:, 4]), 10)
            bad = [(seed, what) for seed, what, _ in runs if what != "fed"]
            if bad:
                print("  failed starts:", bad[:8])
            sys.stdout.flush()
