"""Records one feed that uses the camera positions: the scene, both camera views, and how each position is found.

uv run vision_video.py [seed]          writes runs/vision/demo.mp4 (needs ffmpeg)
"""
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from failure_test import WrongEnv
from test_feed_env import run_expert
from vision import FACE_CROP, FACE_SIZE, WEBCAM, WRIST, Log

W, H, FPS, PAUSE = 1920, 1080, 25, 6         # PAUSE: seconds that each detection stays on the screen
BLUE, ORANGE, RED = (70, 190, 255), (255, 160, 40), (255, 60, 60)
big, small = ImageFont.truetype("arial.ttf", 34), ImageFont.truetype("arial.ttf", 26)

env = WrongEnv()
eyes = Log(env)
scene = mujoco.Renderer(env.m, 720, 1280)
view = mujoco.MjvCamera()
view.lookat[:], view.distance, view.azimuth, view.elevation = [0.05, 0.15, 0.2], 1.35, 205, -22
marks = {}                                   # name -> (position, color): the estimates, drawn in the scene


def connector(a, b, color, width=0.002, kind=mujoco.mjtGeom.mjGEOM_CAPSULE):
    g = scene.scene.geoms[scene.scene.ngeom]
    mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([*color, 255], np.float32) / 255)
    mujoco.mjv_connector(g, kind, width, a, b)
    scene.scene.ngeom += 1


def draw_scene(ray=None):
    d = env.true
    scene.update_scene(d, view, eyes.opt)
    for cam, (w, h), color in (("webcam", WEBCAM, BLUE), ("wrist_cam", WRIST, ORANGE)):     # what each camera can see
        c = env.m.camera(cam).id
        t = np.tan(np.radians(env.m.cam_fovy[c]) / 2)
        pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
        corners = [pos + 0.09 * R @ [x * t * w / h, y * t, -1] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            connector(pos, corners[i], color)
            connector(corners[i], corners[(i + 1) % 4], color)
        if ray == cam:
            connector(pos, marks[cam][0], RED, 0.003)
    for p, color in marks.values():
        g = scene.scene.geoms[scene.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.008), p, np.eye(3).ravel(),
                            np.array([*color, 255], np.float32) / 255)
        scene.scene.ngeom += 1
    return Image.fromarray(scene.render())


def frame(title, lines, detail=None, ray=None):
    """detail: an image that covers the left half of the scene view."""
    out = Image.new("RGB", (W, H), (24, 26, 30))
    main = draw_scene(ray)
    if detail is None:
        out.paste(main, (0, 0))
    else:
        out.paste(detail, (0, (720 - detail.height) // 2))
        out.paste(main.crop((320, 0, 960, 720)), (640, 0))
    out.paste(Image.fromarray(eyes.image("webcam", WEBCAM)).resize((640, 360)), (1280, 0))
    out.paste(Image.fromarray(eyes.image("wrist_cam", WRIST)).resize((480, 360)), (1360, 360))
    draw = ImageDraw.Draw(out)
    for y, text, color in ((8, "webcam", BLUE), (368, "wrist camera", ORANGE)):
        draw.text((1290, y), text, font=small, fill=color, stroke_width=3, stroke_fill="black")
    draw.text((30, 745), title, font=big, fill="white")
    for i, line in enumerate(lines):
        draw.text((30, 805 + 42 * i), line, font=small, fill=(215, 215, 215))
    ffmpeg.stdin.write(out.tobytes())
    return out


def cm(p):
    return f"x {p[0] * 100:.1f}, y {p[1] * 100:.1f}, z {p[2] * 100:.1f} cm"


def explain(name, title, lines, detail, ray):
    for _ in range(PAUSE * FPS):
        img = frame(title, lines, detail, ray)
    img.save(out.with_name(f"demo_{name}.png"))


def find_mouth():
    p = find["mouth"]()
    pts, lips, spread, depth = eyes.mouth_px
    x, y, s = FACE_CROP
    k = 640 / s
    detail = Image.fromarray(eyes.image("webcam", WEBCAM)).crop((x, y, x + s, y + s)).resize((640, 640))
    draw = ImageDraw.Draw(detail)
    for a, b in (pts - [x, y]) * k:
        draw.ellipse([a - 1, b - 1, a + 1, b + 1], fill=(90, 255, 90))
    a, b = (lips - [x, y]) * k
    draw.ellipse([a - 6, b - 6, a + 6, b + 6], outline=RED, width=3)
    marks["webcam"] = p, RED
    f = eyes.focal("webcam", WEBCAM)
    explain("mouth", "1. Find the mouth: webcam", [
        f"Direction: the lips are at pixel ({lips[0]:.0f}, {lips[1]:.0f}). That pixel gives the red line.",
        f"Distance: focal length {f:.0f} px x real face size {FACE_SIZE * 100:.2f} cm / face size in the image {spread:.1f} px = {depth * 100:.1f} cm",
        f"Estimate:  {cm(p)}",
        f"True:         {cm(eyes.true_mouth)}      error {np.linalg.norm(p - eyes.true_mouth) * 1000:.1f} mm",
    ], detail, "webcam")
    return p


def find_cookie():
    p = find["cookie"]()
    if p is None:
        return None
    hull, center, pos, t = eyes.cookie_px
    detail = Image.fromarray(eyes.image("wrist_cam", WRIST))
    draw = ImageDraw.Draw(detail)
    draw.line([tuple(map(int, q)) for q in [*hull, hull[0]]], fill=(90, 255, 90), width=3)
    a, b = center
    draw.ellipse([a - 5, b - 5, a + 5, b + 5], outline=RED, width=3)
    marks["wrist_cam"] = p, RED
    explain("cookie", "2. Find the cookie: wrist camera", [
        f"Direction: the middle of the brown shape is at pixel ({a:.0f}, {b:.0f}). That pixel gives the red line.",
        f"Camera position: from the joint angles. The camera is {pos[2] * 100:.1f} cm above the desk.",
        "Distance: follow the red line down to the known height of the cookie, 1.8 cm above the desk.",
        f"Estimate:  {cm(p)}",
        f"True:         {cm(eyes.true_cookie)}      sideways error {np.linalg.norm((p - eyes.true_cookie)[:2]) * 1000:.1f} mm",
    ], detail, "wrist_cam")
    del marks["wrist_cam"]                   # the cookie moves from here on
    return p


def step_and_record(action):
    res = step(action)
    count[0] += 1
    n, info = count[0], res[4]
    phase = next(text for end, text in ((40, "Move above the plate to look"), (80, "Go to the estimated cookie position"),
                                        (100, "Close the jaws"), (130, "Lift"), (200, "Move toward the estimated mouth position"),
                                        (300, "Move slowly over the last 8 cm to the mouth")) if n <= end)
    status = "HIT THE PERSON" if info["hit_person"] else "FED" if info["is_success"] else "not at the mouth yet"
    frame(phase, [f"Action {n} of 300      {status}", "Colored frames in the scene: what each camera looks at.",
                  "Red dot: the estimated mouth position."])
    return res


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    out = Path("runs/vision/demo.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)
    find = {"mouth": eyes.mouth, "cookie": eyes.cookie}
    eyes.mouth, eyes.cookie = find_mouth, find_cookie
    step, env.step, count = env.step, step_and_record, [0]
    info = run_expert(env, seed, eyes=eyes)[1]
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print("written", out, "| fed:", info["is_success"], "| hit:", info["hit_person"], "| errors mm:", eyes.errors().round(1))
