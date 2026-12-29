"""Fit a local wrist projection correction from a fixed, flat desk board."""
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

from real_ppo import CALIBRATION, DESK_FIT, XML, board_points, configure, mirror


def rotate(sample, angle):
    points, anchor, axis = sample
    rotation = cv2.Rodrigues(axis * angle)[0]
    return (points - anchor) @ rotation.T + anchor


def fit(samples):
    # Minimize squared desk heights. Give each view the same weight.
    def heights(angle):
        return np.concatenate([rotate(s, angle)[:, 2] / np.sqrt(len(s[0])) for s in samples])

    angle = 0.0
    for _ in range(5):
        residual = heights(angle)
        slope = (heights(angle + 1e-5) - residual) / 1e-5
        angle -= (slope @ residual) / (slope @ slope)
    return angle


def main(folder):
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    spec = mujoco.MjSpec.from_file(str(XML))
    configure(spec, "measured")
    model = spec.compile()
    data = mujoco.MjData(model)
    samples = []
    for path in sorted(folder.glob("*.json")):
        mirror(model, data, json.loads(path.read_text()))
        image = cv2.imread(str(path.with_name(path.stem + "_wrist.png")))
        points = board_points(image, camera, data, "wrist_cam")
        joint = data.joint("elbow_flex")
        samples.append((points, joint.xanchor.copy(), joint.xaxis.copy()))
    if len(samples) < 8:
        raise ValueError("Capture at least eight desk poses.")
    checks = []
    for i, sample in enumerate(samples):
        angle = fit(samples[:i] + samples[i+1:])
        corrected = rotate(sample, angle) * 1000
        checks.append([sample[0][0, 2] * 1000, corrected[0, 2],
                       np.ptp(corrected[1:, 2]), *corrected[0, :2]])
    rows = np.array(checks)
    print("Raw Z, held-out Z, corner height spread, world X and Y (mm)")
    print(rows.round(2))
    print("Median absolute height errors (mm)", np.median(abs(rows[:, :2]), axis=0))
    print("XY repeatability, peak to peak (mm)", np.ptp(rows[:, 3:], axis=0))
    if not np.isfinite(rows).all() or np.linalg.norm(rows[:, 1]) >= np.linalg.norm(rows[:, 0]):
        raise ValueError("Fit failed to reduce held-out height errors.")
    offset = float(np.degrees(fit(samples)))
    print("Wrist projection offset about elbow axis (degrees)", offset)
    result = dict(camera=camera, offset_deg=offset, series=folder.name, validation_mm=checks)
    DESK_FIT.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
