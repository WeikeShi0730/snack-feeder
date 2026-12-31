"""Find any snack on the grey plate in the wrist image and measure it in the arm frame. No motor connection.

Check one image:  find_snack.py runs/real/vision/snacks/nuts/00.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from real_ppo import wrist_projection

PLATE_Z = 0.0030  # metres in the corrected arm frame; 2.0 to 3.6 mm at the end of 13 real alignments
WARM = 8  # Lab a + b above neutral; the plate is below 0, almonds and cashews are above 20
STRONG = 14  # mean warmth of a snack; a warm shadow on the white desk has about 9
SMALLEST, LARGEST = 0.006, 0.070  # metres, smallest width and largest length
SOLID = 0.84  # part of the convex outline that one snack fills; real free nuts 0.86 to 0.97, touching nuts 0.44 to 0.81
ROOM = 0.008  # metres beside the snack for each pad: 6 mm of space and 2 mm for the measurement error


def snack_mask(image):
    """Warm colors without the red jaws."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(int)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    red = ((a > 25) & (a > 1.55 * b)).astype(np.uint8)  # jaws 1.8; a nut in the red light between them 1.3
    red = cv2.dilate(cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((9, 9))), np.ones((7, 7)))
    mask = ((a + b > WARM) & (red == 0)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), a + b, red


def on_plane(pixels, camera, view, z):
    """Points of the arm frame at height z that these pixels show."""
    xy = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), np.array(camera["matrix"]),
                             np.array(camera["distortion"])).reshape(-1, 2)
    cam = view.cam("wrist_cam")
    rays = np.c_[xy, np.ones(len(xy))] * [1, -1, -1] @ cam.xmat.reshape(3, 3).T
    if np.any(rays[:, 2] >= 0):
        raise ValueError("Aim the wrist camera down at the plate.")
    return cam.xpos + rays * ((z - cam.xpos[2]) / rays[:, 2])[:, None]


def guess_height(width):
    """One image from above does not show the height. Real almond: 11 mm wide, 8 mm high. Test cookie: 8.5 mm."""
    return float(np.clip(0.7 * width, 0.006, 0.0085 if width > 0.035 else 0.012))


def find_snacks(image, positions, model, camera):
    """Center (x, y), length, width, height guess and direction of the long side. "problem" tells why not to grip it."""
    view = wrist_projection(model, positions, camera)
    mask, warm, red = snack_mask(image)
    height, width = mask.shape
    snacks = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(contour) < 60:
            continue
        inside = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1) > 0
        if warm[inside].mean() < STRONG:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        tall = 0.008
        for _ in range(2):  # the outline is at half the height of the snack
            points = on_plane(contour, camera, view, PLATE_Z + tall / 2)[:, :2]
            center, sides, angle = cv2.minAreaRect((points * 1000).astype(np.float32))
            tall = guess_height(min(sides) / 1000)
        if min(sides) / 1000 < SMALLEST:
            continue
        problem = None
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1 or cv2.dilate(
                inside.astype(np.uint8), np.ones((5, 5)))[red > 0].any():
            problem = "partly hidden"
        elif max(sides) / 1000 > LARGEST or cv2.contourArea(contour) < SOLID * cv2.contourArea(cv2.convexHull(contour)):
            problem = "touches another snack"
        snacks.append(dict(center=np.array(center) / 1000, length=max(sides) / 1000, width=min(sides) / 1000,
                           height=tall, yaw=np.deg2rad(angle + (90 if sides[1] > sides[0] else 0)), outline=contour,
                           points=points, problem=problem))
    for snack in snacks:
        if snack["problem"] is None and not has_room(snack, snacks, model.geom("left_pad").size):
            snack["problem"] = "no room for the jaws"
    return snacks


def has_room(snack, snacks, pad):
    """No other snack is where the pads go down. The pads close across the long side."""
    along = np.array([np.cos(snack["yaw"]), np.sin(snack["yaw"])])
    across = np.array([-along[1], along[0]])
    for other in snacks:
        if other is snack:
            continue
        gap = other["points"] - snack["center"]
        if np.any((abs(gap @ across) < snack["width"] / 2 + ROOM + 2 * pad[0]) & (abs(gap @ along) < pad[1] + 0.002)):
            return False
    return True


def draw(image, snacks, chosen=None):
    marked = image.copy()
    for s in snacks:
        color = (0, 255, 0) if s is chosen else (0, 200, 255) if s["problem"] is None else (0, 0, 255)
        cv2.drawContours(marked, [s["outline"]], -1, color, 2)
        x, y, w, _ = cv2.boundingRect(s["outline"])
        cv2.putText(marked, f"{s['length'] * 1000:.0f}x{s['width'] * 1000:.0f}", (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return marked


if __name__ == "__main__":
    from align_pickup import ReferenceAlign
    geometry, path = ReferenceAlign(), Path(sys.argv[1])
    found = find_snacks(cv2.imread(str(path)), json.loads(path.with_suffix(".json").read_text()), geometry.m,
                        geometry.camera)
    for s in found:
        print(f"center {np.round(s['center'] * 1000, 1)} mm, {s['length'] * 1000:.1f} x {s['width'] * 1000:.1f} mm,",
              f"direction {np.rad2deg(s['yaw']) % 180:.0f} degrees, {s['problem'] or 'free'}")
    if len(sys.argv) > 2:
        cv2.imwrite(sys.argv[2], cv2.resize(draw(cv2.imread(str(path)), found), None, fx=2, fy=2))


