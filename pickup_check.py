"""Compare wrist-camera estimates with a manually centered pickup pose."""
import json
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from real_ppo import (CALIBRATION, PLATE_HEIGHT, THICKNESS, ROOT, XML, CameraStream,
                      configure, cookie_center, mirror, preview, stationary_capture,
                      wrist_projection)
from real_vision import cookie_ellipse


VIEWS = ("view1", "view2", "view3")
STAGES = [
    ("view1", "1/4 | Aim the wrist at the cookie. Keep all of it visible."),
    ("view2", "2/4 | Change the camera height. Keep the cookie still."),
    ("view3", "3/4 | Change the arm angle. Keep the cookie still."),
    ("reference", "4/4 | Center the open jaw tips around the cookie. Do not move it."),
]


def capture():
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    arm = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False))
    bus = arm.bus
    folder = ROOT / "runs/real/vision/pickup" / time.strftime("%Y%m%d_%H%M%S")
    stream = None
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise ValueError("Check the snack_feeder motor calibration.")
        if any(bus.sync_read("Torque_Enable").values()):
            raise RuntimeError("Support the arm and release torque in the mirror before this check.")
        folder.mkdir(parents=True, exist_ok=False)
        print("Saving captures to", folder, flush=True)
        stream = CameraStream(1)
        for key, instruction in STAGES:
            while True:
                print(instruction, flush=True)
                preview([stream], None, False, instruction)
                try:
                    positions, (image,) = stationary_capture(bus, [stream])
                    if key in VIEWS and cookie_ellipse(image) is None:
                        raise ValueError("Cookie missing. Try the view again.")
                except ValueError as exc:
                    print(exc, flush=True)
                    continue
                if not cv2.imwrite(str(folder / f"{key}.png"), image):
                    raise OSError("Could not save image.")
                (folder / f"{key}.json").write_text(json.dumps(positions), encoding="utf-8")
                break
        return folder
    finally:
        if stream is not None:
            stream.close()
        bus.disconnect(disable_torque=False)


def report(folder):
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    spec = mujoco.MjSpec.from_file(str(XML))
    configure(spec, "remeasured")
    model = spec.compile()
    data = mujoco.MjData(model)
    reference = json.loads((folder / "reference.json").read_text())
    mirror(model, data, reference)
    corrected = wrist_projection(model, reference, camera)
    references = {"original": data.site("tcp").xpos.copy(),
                  "desk fit": corrected.site("tcp").xpos.copy()}
    pivot = data.joint("shoulder_pan").xanchor * [1, 1, 0]
    for name, tcp in references.items():
        print(name, "manual jaw center XYZ from shoulder (mm)", ((tcp - pivot) * 1000).round(1))
    print("Expected cookie center height (mm)", (PLATE_HEIGHT + THICKNESS / 2) * 1000)
    print("XY errors use the manual jaw center as an approximate reference.")
    results = []
    for key in VIEWS:
        positions = json.loads((folder / f"{key}.json").read_text())
        ellipse = cookie_ellipse(cv2.imread(str(folder / f"{key}.png")))
        if ellipse is None:
            raise ValueError(f"Cookie missing from {key}")
        mirror(model, data, positions)
        view = wrist_projection(model, positions, camera)
        for name, projection in (("original", data), ("desk fit", view)):
            print(key, name, flush=True)
            issues = []
            try:
                cookie = cookie_center(ellipse, camera, projection, issues)
            except ValueError as exc:
                print(exc)
                continue
            # Use the same kinematic correction for the camera and reference.
            error = (cookie - references[name])[:2] * 1000
            print("XY difference (mm)", error.round(1), "| distance", round(np.linalg.norm(error), 1))
            results.append(dict(view=key, projection=name, cookie_xyz_mm=((cookie - pivot) * 1000).tolist(),
                                xy_difference_mm=error.tolist(), checks=issues))
    for name in ("original", "desk fit"):
        estimates = np.array([row["cookie_xyz_mm"][:2] for row in results if row["projection"] == name])
        if len(estimates) >= 2:
            print(name, "XY variation max minus min (mm)", np.ptp(estimates, axis=0).round(1))
    # Preserve reports generated before the reference-frame correction.
    output = folder / "report.json"
    if output.exists() and "manual_tcp_desk_fit_mm" not in json.loads(output.read_text()):
        archive = folder / "report_original.json"
        if not archive.exists():
            archive.write_bytes(output.read_bytes())
    output.write_text(json.dumps(dict(manual_tcp_mm=((references["original"] - pivot) * 1000).tolist(),
                                      manual_tcp_desk_fit_mm=((references["desk fit"] - pivot) * 1000).tolist(),
                                      views=results),
                                 indent=2, allow_nan=False), encoding="utf-8")
    print("Report saved to", output)


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) == 2 else capture())
