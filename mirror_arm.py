r"""Show the real arm in MuJoCo. Run .\.venv-robot\Scripts\python.exe mirror_arm.py"""
import time
from pathlib import Path
from threading import Event

import mujoco
import mujoco.viewer
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

XML = Path(__file__).parent / "assets/so101_mj/office_scene.xml"


def scene():
    spec = mujoco.MjSpec.from_file(str(XML))
    half_thickness = 0.0065  # 13 mm cookie.
    spec.geom("snack").size[:2] = [0.040, half_thickness]
    spec.mesh("cookie").scale[:] = [80 / 45.69, 80 / 43.88, 13 / 21.14]
    spec.geom("snack_visual").pos[2] = -half_thickness
    spec.body("snack").pos[2] = 0.008 + half_thickness
    spec.option.timestep = 0.001
    return spec.compile()


def mirror(model, data, positions, elapsed=0):
    target = data.ctrl.copy()
    for name, value in positions.items():
        if name == "gripper":
            angle = np.interp(value, [0, 100], model.joint(name).range)
        elif name == "wrist_roll":
            angle = np.deg2rad(value - 90)  # Clockwise from the wrist toward the jaws.
        else:
            angle = np.deg2rad(value)
        target[model.actuator(name).id] = angle
    if elapsed:
        # Interpolate the measured motion. Physics moves the cookie between readings.
        steps = max(1, round(min(elapsed, 0.1) / model.opt.timestep))
        start = data.ctrl.copy()
        delta = (target - start) / steps
        for i in range(steps):
            data.ctrl[:] = start + (i + 1) * delta
            mujoco.mj_step(model, data)
    else:
        data.ctrl[:] = target
        data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = target
    mujoco.mj_forward(model, data)


def pose_report(model, data, measured):
    joints = model.actuator_trnid[:, 0]
    actual = data.qpos[model.jnt_qposadr[joints]]
    target_pose = mujoco.MjData(model)
    target_pose.qpos[:] = data.qpos
    target_pose.qpos[model.jnt_qposadr[joints]] = data.ctrl
    mujoco.mj_forward(model, target_pose)
    lines = ["", "Joint                  Measured   Target (deg)   Sim (deg)"]
    for i in range(model.nu):
        name = model.actuator(i).name
        unit = "%" if name == "gripper" else "°"
        lines.append(f"{name:18} {measured[name]:9.2f}{unit} "
                     f"{np.rad2deg(data.ctrl[i]):14.2f} {np.rad2deg(actual[i]):11.2f}")
    for label, pose in (("Target", target_pose), ("Sim", data)):
        tips = [pose.geom(f"{jaw}_jaw_sph_tip2").xpos for jaw in ("fixed", "moving")]
        center = np.mean(tips, axis=0)
        gap = center - pose.body("snack").xpos
        lines.append(f"{label} jaw center relative to cookie (xyz mm): {np.round(gap * 1000, 1)}")
    lines.append("Sim contacts with desk, plate or cookie:")
    surfaces = {"desk_top", "plate", "snack"}
    pairs = set()
    for contact in data.contact:
        names = tuple(model.geom(i).name or model.body(model.geom_bodyid[i]).name
                      for i in contact.geom)
        if surfaces.intersection(names):
            pairs.add(names)
    lines.extend(f"  {a} / {b}" for a, b in sorted(pairs))
    if not pairs:
        lines.append("  None")
    return "\n".join(lines)


def main():
    model = scene()
    data = mujoco.MjData(model)
    arm = SO101Follower(SO101FollowerConfig(
        port="COM5", id="snack_feeder", use_degrees=True, disable_torque_on_disconnect=False))
    bus = arm.bus
    # Connect only the bus. The full robot connection can change motor settings.
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise RuntimeError("The motor calibration differs from snack_feeder.")
        mirror(model, data, bus.sync_read("Present_Position"))
        capture = Event()

        def key_callback(key):
            if key == ord("K"):
                capture.set()

        print("Press K in the MuJoCo window to print joint angles and contacts.", flush=True)
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                          show_left_ui=False, show_right_ui=False) as view:
            with view.lock():
                view.cam.lookat[:] = [0.265, 0.04, 0.17]
                view.cam.distance = 0.85
                view.cam.azimuth = 180
                view.cam.elevation = -20
            last = time.monotonic()
            while view.is_running():
                positions = bus.sync_read("Present_Position", num_retry=2)
                now = time.monotonic()
                with view.lock():
                    mirror(model, data, positions, now - last)
                    if capture.is_set():
                        capture.clear()
                        print(pose_report(model, data, positions), flush=True)
                last = now
                view.sync()
                time.sleep(0.02)
    finally:
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
