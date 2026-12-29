"""Print a 50 mm wrist marker or measure it in a 640 x 480 webcam image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_real import OUT

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ID = 42  # Outside the calibration board's set of IDs.
SIDE = 0.050  # metres, outer black square


def print_marker():
    from PIL import Image
    page = Image.new("L", (2520, 3564), 255)
    pixels = round(SIDE * 12000)
    marker = cv2.aruco.generateImageMarker(DICTIONARY, ID, pixels)
    page.paste(Image.fromarray(marker), (240, 240))
    OUT.mkdir(parents=True, exist_ok=True)
    page.save(OUT / "marker.pdf", "PDF", resolution=304.8)
    print("Print at 100%. Verify the black square measures 50 mm. Leave a white margin.")


def measure(image, webcam):
    if image is None or image.shape[:2] != (480, 640):
        raise ValueError("Use a 640 x 480 webcam image.")
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY).detectMarkers(image)
    if ids is None or ID not in ids:
        raise ValueError("Marker 42 is not visible.")
    pixels = corners[list(ids.ravel()).index(ID)][0]
    square = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * (SIDE / 2)
    ok, _, t = cv2.solvePnP(square, pixels, np.array(webcam["matrix"]),
                            np.array(webcam["distortion"]), flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
        raise ValueError("Cannot locate the marker.")
    return t.ravel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?")
    args = parser.parse_args()
    if args.image:
        webcam = json.loads((OUT / "calibration.json").read_text())["webcam"]
        xyz = measure(cv2.imread(args.image), webcam)
        print("Marker center from webcam (right, down, forward), mm:", (xyz * 1000).round(1))
        print("Distance from lens to marker center, mm:", round(np.linalg.norm(xyz) * 1000, 1))
    else:
        print_marker()
