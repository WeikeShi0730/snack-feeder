"""SO-101 angular limits for the snack_feeder mirror and measured scene."""
import json
import os
from pathlib import Path

import numpy as np

WRIST_OFFSET_DEG = 90
ENCODER_MAX = 4095  # STS3215, 12-bit position


def apply_arm_limits(spec):
    hf = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
    home = Path(os.getenv("HF_LEROBOT_HOME", hf / "lerobot"))
    root = Path(os.getenv("HF_LEROBOT_CALIBRATION", home / "calibration")).expanduser()
    path = root / "robots/so_follower/snack_feeder.json"
    if not path.exists():
        return  # Standalone simulation without a local robot calibration.
    calibration = json.loads(path.read_text(encoding="utf-8"))
    for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"):
        motor = calibration[name]
        low, high = motor["range_min"], motor["range_max"]
        if not 0 <= low < high <= ENCODER_MAX:
            raise ValueError(f"Invalid encoder range for {name} in {path}")
        # LeRobot measures degrees from the midpoint of the calibrated range.
        half_span = (high - low) * 180 / ENCODER_MAX
        offset = WRIST_OFFSET_DEG if name == "wrist_roll" else 0
        limits = np.deg2rad([-half_span - offset, half_span - offset])
        spec.joint(name).range[:] = limits
        spec.actuator(name).ctrlrange[:] = limits
