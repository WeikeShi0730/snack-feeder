"""Test pixel detections on the two real camera images. No motor connection."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
CAMERAS = ROOT / "runs/real/cameras"
OUT = ROOT / "runs/real/vision"
COOKIE_HSV = (5, 25, 65), (35, 230, 255)  # OpenCV HSV, fitted to the first real image.


def cookie_ellipse(image, max_area_fraction=0.15, hsv_range=COOKIE_HSV):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(cv2.inRange(hsv, *hsv_range), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    height, width = image.shape[:2]
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        hull = cv2.convexHull(contour)
        if len(hull) < 5 or not 1000 < cv2.contourArea(hull) < width * height * max_area_fraction:
            continue
        x, y, w, h = cv2.boundingRect(hull)
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue  # Reject the desk color at the frame edge.
        ellipse = cv2.fitEllipse(hull)
        a, b = ellipse[1]
        if min(a, b) / max(a, b) >= 0.5:
            return ellipse
    return None


def mouth_pixels(image, landmarker):
    import mediapipe as mp
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None
    height, width = image.shape[:2]
    points = np.array([[p.x * width, p.y * height] for p in result.face_landmarks[0]])
    rotation = result.facial_transformation_matrixes[0][:3, :3]
    yaw = np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2]))
    return points[[13, 14]].mean(0), yaw


def main():
    from mediapipe.tasks.python import BaseOptions, vision
    OUT.mkdir(parents=True, exist_ok=True)
    wrist = cv2.imread(str(CAMERAS / "opencv_1.png"))
    webcam = cv2.imread(str(CAMERAS / "opencv_0.png"))
    ellipse = cookie_ellipse(wrist)
    if ellipse:
        center, axes, _ = ellipse
        cv2.ellipse(wrist, ellipse, (0, 255, 0), 2)
        cv2.drawMarker(wrist, tuple(np.round(center).astype(int)), (0, 255, 0))
        print("Cookie center (px)", np.round(center, 1), "ellipse axes (px)", np.round(axes, 1))
    else:
        print("Cookie not found")

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "assets/face_landmarker.task")),
        output_facial_transformation_matrixes=True)
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        mouth = mouth_pixels(webcam, landmarker)
    if mouth is not None:
        center, yaw = mouth
        cv2.drawMarker(webcam, tuple(np.round(center).astype(int)), (0, 255, 0))
        print("Mouth center (px)", np.round(center, 1), "estimated yaw (deg)", round(yaw, 1))
    else:
        print("Mouth not found")
    cv2.imwrite(str(OUT / "wrist.png"), wrist)
    cv2.imwrite(str(OUT / "webcam.png"), webcam)


if __name__ == "__main__":
    main()
