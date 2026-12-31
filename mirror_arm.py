r"""Show the real arm in MuJoCo. Run .\.venv-robot\Scripts\python.exe mirror_arm.py"""
import argparse
import ctypes
import os
import time
from pathlib import Path
from threading import Event

import mujoco
import mujoco.viewer
import numpy as np

from arm_limits import ENCODER_MAX, WRIST_OFFSET_DEG, apply_arm_limits
from grip_stop import GripStop

XML = Path(__file__).parent / "assets/so101_mj/office_scene.xml"
STEP_INTERVAL = 1 / 1000  # Minimum seconds between commands. Each loop also sleeps for 20 ms.
GRIPPER_SPEED = 1000  # Register 46, encoder counts per second. Zero would remove the speed limit.
GRIP_LIMIT = 200  # Register 48, 20% output. Stop either direction at the active load limit.
GRIP_STOP_LOAD = 100  # Absolute register 60 reading when the jaws slow down and stop advancing.
JAW_CLOSED = 3.0  # Percent. The screws block the jaws near 0%, and the last free reading was 2%.
JAW_GAP = 0.010, 0.084  # Metres between the pads at 0% and 100%. The screws keep 8 to 10 mm open.


def move_key():
    """Return None outside the viewer, otherwise whether a movement key is down."""
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    window = user32.GetForegroundWindow()
    pid = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(ctypes.c_void_p(window), ctypes.byref(pid))
    if pid.value != os.getpid():
        return None
    return any(user32.GetAsyncKeyState(ord(k)) & 0x8000 for k in "MOC")


def scene(parallel=False):
    include = None if parallel else {"so101.xml": XML.with_name("so101_original.xml").read_bytes()}
    spec = mujoco.MjSpec.from_file(str(XML), include=include)
    apply_arm_limits(spec)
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
            angle = np.deg2rad(value - WRIST_OFFSET_DEG)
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
        if model.joint("gripper").type[0] == mujoco.mjtJoint.mjJNT_SLIDE:
            data.joint("gripper_follow").qpos[:] = data.joint("gripper").qpos
    mujoco.mj_forward(model, data)


def pose_report(model, data, measured):
    joints = model.actuator_trnid[:, 0]
    actual = data.qpos[model.jnt_qposadr[joints]]
    target_pose = mujoco.MjData(model)
    target_pose.qpos[:] = data.qpos
    target_pose.qpos[model.jnt_qposadr[joints]] = data.ctrl
    parallel = model.joint("gripper").type[0] == mujoco.mjtJoint.mjJNT_SLIDE
    if parallel:
        target_pose.joint("gripper_follow").qpos[:] = target_pose.joint("gripper").qpos
    mujoco.mj_forward(model, target_pose)
    lines = ["", "Joint                  Measured   Target        Sim (deg or gap mm)"]
    for i in range(model.nu):
        name = model.actuator(i).name
        if name == "gripper":
            if not parallel:
                lines.append(f"{name:18} {measured[name]:9.2f}% {np.rad2deg(data.ctrl[i]):14.2f} "
                             f"{np.rad2deg(actual[i]):11.2f}")
                continue
            width = actual[i] + data.joint("gripper_follow").qpos[0]
            lines.append(f"{name:18} {measured[name]:9.2f}% {2000 * data.ctrl[i]:14.2f} {1000 * width:11.2f}")
            continue
        lines.append(f"{name:18} {measured[name]:9.2f}\u00b0 "
                     f"{np.rad2deg(data.ctrl[i]):14.2f} {np.rad2deg(actual[i]):11.2f}")
    for label, pose in (("Target", target_pose), ("Sim", data)):
        if parallel:
            center = pose.site("tcp").xpos
        else:
            center = np.mean([pose.geom(f"{jaw}_jaw_sph_tip2").xpos for jaw in ("fixed", "moving")], axis=0)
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


def range_warning(bus, raw):
    for name, limits in bus.calibration.items():
        if not limits.range_min <= raw[name] <= limits.range_max:
            return f"{name}: {raw[name]} counts | Allowed: {limits.range_min} to {limits.range_max}"
    return None


def torque_state(bus):
    values = bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
    if values.keys() != bus.calibration.keys():
        raise RuntimeError("Incomplete torque reading.")
    return values


def engage(bus, raw=None):
    if any(torque_state(bus).values()):
        return "Support the arm and press X to release before takeover."
    if any(bus.sync_read("Operating_Mode", num_retry=2).values()):
        return "All motors must use position mode."
    if raw is None:
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    warning = range_warning(bus, raw)
    if warning:
        return warning
    if not (0 < GRIP_STOP_LOAD <= GRIP_LIMIT <= 1000 and 0 < GRIPPER_SPEED <= 4095):
        return "Invalid gripper speed or load settings. Torque remains off."
    for register, value in (("Torque_Limit", GRIP_LIMIT), ("Goal_Speed", GRIPPER_SPEED)):
        bus.write(register, "gripper", value, normalize=False, num_retry=2)
        if bus.read(register, "gripper", normalize=False, num_retry=2) != value:
            return f"Cannot verify {register}. Torque remains off."
        print(f"Gripper {register} = {value}", flush=True)
    # Seed and verify every goal before enabling torque. Old goals can be zero.
    bus.sync_write("Goal_Position", raw, normalize=False)
    if bus.sync_read("Goal_Position", normalize=False, num_retry=2) != raw:
        return "Could not verify initial motor goals."
    current = bus.sync_read("Present_Position", normalize=False, num_retry=2)
    if any(abs(current[n] - raw[n]) > 3 for n in raw):
        return "Hold the arm still and retry."
    try:
        bus.enable_torque()
        if any(value != 1 for value in torque_state(bus).values()):
            raise RuntimeError("Motor torque check failed.")
    except BaseException:
        bus.disable_torque(num_retry=2)
        raise


def snapshot_goal(model, data, bus, previous, selected):
    goal = previous.copy()
    for i in range(model.nu):
        name = model.actuator(i).name
        if not selected[i]:
            continue
        joint = model.joint(name)
        angle = data.joint(name).qpos[0]
        if not np.isfinite(angle) or not joint.range[0] <= angle <= joint.range[1]:
            return None
        if name == "gripper":
            target = np.interp(angle, joint.range, [0, 100])
        else:
            target = np.rad2deg(angle) + (WRIST_OFFSET_DEG if name == "wrist_roll" else 0)
            limits = bus.calibration[name]
            span = (limits.range_max - limits.range_min) * 360 / ENCODER_MAX
            if abs(target) > span / 2:
                return None
        goal[name] = float(target)
    return goal


def step_goal(target, measured, previous):
    goal = {}
    for name, value in target.items():
        # Cancel if the last command leads or trails the reading by more than 2 degrees or 2 gripper percentage points.
        if not np.isfinite(measured[name]) or abs(previous[name] - measured[name]) > 2:
            return None
        if name == "gripper":
            # The servo controls speed. Bound outstanding travel if communication stops.
            goal[name] = float(np.clip(value, measured[name] - 1.8, measured[name] + 1.8))
            continue
        delta = float(np.clip(value - previous[name], -1, 1))
        remaining = max(0, 1 - abs(previous[name] - measured[name]))
        goal[name] = previous[name] + float(np.clip(delta, -remaining, remaining))
    return goal


class GripMonitor:
    def __init__(self):
        self.direction = 0
        self.blocked = 0

    def check(self, bus, current, requested, now, limit=GRIP_LIMIT):
        if abs(requested - current) <= 0.25:
            self.direction = 0
            return None
        direction = 1 if requested > current else -1
        if direction == self.blocked:
            return "Reverse the gripper before retrying"
        if direction != self.direction:
            self.direction = direction
            self.position, self.since, self.next_log = current, now, now
        speed = bus.read("Present_Speed", "gripper", normalize=False, num_retry=2)
        load = abs(bus.read("Present_Load", "gripper", normalize=False, num_retry=2))
        if (current - self.position) * direction >= 0.1:
            self.position, self.since = current, now
            self.blocked = 0
        reason = None
        action = "Opening" if direction > 0 else "Closing"
        if load >= limit:
            reason = f"{action} load limit"
        elif now - self.since >= 0.08 and abs(speed) <= 50 and load >= GRIP_STOP_LOAD:
            reason = "Load stop"
        elif now - self.since >= 0.3:
            reason = "No progress"
        if reason or now >= self.next_log:
            print(f"{action} | position {current:.2f}% | speed {speed} | load {load}", flush=True)
            self.next_log = now + 0.2
        if reason:
            self.blocked = direction
        return reason


def hold_grip(bus, previous):
    # Replace the pending goal with the current encoder position.
    raw = bus.read("Present_Position", "gripper", normalize=False, num_retry=2)
    bus.write("Goal_Position", "gripper", raw, normalize=False, num_retry=2)
    previous["gripper"] = bus.read("Present_Position", "gripper", num_retry=2)


def main():
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--parallel", action="store_true", help="Use the parallel gripper instead of the original hinge.")
    parser.add_argument("--control", action="store_true", help="Allow T to engage the real motors.")
    args = parser.parse_args()
    control = args.control
    model = scene(parallel=args.parallel)
    data = mujoco.MjData(model)
    arm = SO101Follower(SO101FollowerConfig(
        port="COM5", id="snack_feeder", use_degrees=True, disable_torque_on_disconnect=False))
    bus = arm.bus
    # Connect only the bus. The full robot connection can change motor settings.
    driving = False
    bus.connect()
    try:
        if not bus.is_calibrated:
            raise RuntimeError("The motor calibration differs from snack_feeder.")
        mirror(model, data, bus.sync_read("Present_Position"))
        capture = Event()
        take, release, move = Event(), Event(), Event()
        open_grip, close_grip = Event(), Event()
        target = None
        grip_only = False
        takeover_error = None
        ready = False

        def key_callback(key):
            if key == ord("K"):
                capture.set()
            if control and key == ord("T") and not driving:
                take.set()
            if control and key == ord("X"):
                release.set()
            if driving and ready and key == ord("M"):
                move.set()
            if driving and ready and key == ord("O"):
                open_grip.set()
            if driving and ready and key == ord("C"):
                close_grip.set()

        print("Press K in the MuJoCo window to print joint angles and contacts.", flush=True)
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                          show_left_ui=False, show_right_ui=control) as view:
            with view.lock():
                view.cam.lookat[:] = [0.265, 0.04, 0.17]
                view.cam.distance = 0.85
                view.cam.azimuth = 180
                view.cam.elevation = -20
            last = time.monotonic()
            status = "Real -> sim" + (" | T: engage motors" if control else " | read only")
            last_step = last
            while view.is_running():
                old_status = status
                positions = bus.sync_read("Present_Position", num_retry=2)
                if control:
                    torque = torque_state(bus)
                    if driving and any(value != 1 for value in torque.values()):
                        driving = False
                        ready = False
                        target = None
                        move.clear()
                        open_grip.clear()
                        close_grip.clear()
                        takeover_error = "Torque lost | Motion cancelled | Check arm before T"
                        print(takeover_error, torque, flush=True)
                now = time.monotonic()
                if release.is_set():
                    takeover_error = None
                    release.clear()
                    take.clear()
                    target = None
                    move.clear()
                    open_grip.clear()
                    close_grip.clear()
                    if any(torque.values()):
                        bus.disable_torque(num_retry=2)
                    driving = False
                    ready = False
                    torque = torque_state(bus)
                    status = "Torque OFF | T: engage motors"
                elif control and not driving:
                    raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
                    warning = range_warning(bus, raw)
                    requested = take.is_set()
                    if requested:
                        take.clear()
                        takeover_error = None if warning or any(torque.values()) else engage(bus, raw)
                    status = warning or takeover_error or "Torque OFF | T: engage motors"
                    if requested and not warning and not takeover_error and not any(torque.values()):
                        driving = True
                        monitor = GripMonitor()
                        grip_stop = GripStop(model) if args.parallel else None
                        previous = bus.sync_read("Present_Position")
                        with view.lock():
                            mirror(model, data, previous)
                            initial = data.ctrl.copy()
                            selected = np.zeros(model.nu, dtype=bool)
                        ready = False
                        status = "Motors ON | O: open | C: close | M: copy pose | X: release"
                if control and not driving and any(torque.values()):
                    active = ", ".join(name for name, value in torque.items() if value)
                    status = f"Torque active: {active} | Support arm, X to release"
                with view.lock():
                    if driving:
                        was_moving_grip = target is not None and "gripper" in target
                        selected |= data.ctrl != initial
                        steps = max(1, round(min(now - last, 0.1) / model.opt.timestep))
                        if grip_stop is None:
                            mujoco.mj_step(model, data, steps)
                        else:
                            for _ in range(steps):
                                grip_stop.step(model, data)
                        held = move_key()
                        if held is None or now - last > 0.25:
                            ready = False
                            move.clear()
                            open_grip.clear()
                            close_grip.clear()
                            target = None
                            reason = "Viewer lost focus" if held is None else "Control loop delayed over 250 ms"
                            status = f"Motors ON | {reason} | X: release"
                        elif (open_grip.is_set() or close_grip.is_set()) and not move.is_set():
                            opening, closing = open_grip.is_set(), close_grip.is_set()
                            open_grip.clear()
                            close_grip.clear()
                            ready = False
                            grip_only = True
                            target = None
                            status = "Motors ON | Stopped | O: open | C: close"
                            if opening != closing:
                                target = {"gripper": 100.0 if opening else JAW_CLOSED}
                                deadline = now + 30
                                status = "Motors ON | Gripper moving | M: stop | X: release"
                        elif move.is_set():
                            move.clear()
                            open_grip.clear()
                            close_grip.clear()
                            ready = False
                            if target is not None:
                                target = None
                                status = "Motors ON | Stopped | M: copy pose | X: release"
                            else:
                                grip_only = False
                                target = snapshot_goal(model, data, bus, previous, selected)
                                if target is None:
                                    status = "Motors ON | Pose outside limits | X: release"
                                else:
                                    deadline = now + 2 + max(abs(target[n] - previous[n]) for n in target) / 10
                                    status = "Motors ON | Moving | M: stop | X: release"
                        elif not held:
                            ready = True
                        limit = bus.read("Torque_Limit", "gripper", normalize=False)
                        if not 0 < limit <= GRIP_LIMIT:
                            bus.disable_torque("gripper", num_retry=2)
                            driving = ready = False
                            target = None
                            status = "Gripper limit lost | Gripper OFF | Support arm, X to release"
                        elif target is not None and "gripper" in target:
                            reason = monitor.check(bus, positions["gripper"], target["gripper"], now, limit)
                            if reason:
                                target = None
                                status = f"Gripper stopped | {reason} | X: release"
                        if target is not None and grip_only:
                            data.actuator("gripper").ctrl[0] = np.interp(
                                positions["gripper"], [0, 100], model.joint("gripper").range)
                        if target is not None and now - last_step >= STEP_INTERVAL:
                            goal = step_goal(target, positions, previous)
                            if goal is None or now >= deadline:
                                target = None
                                reason = "Tracking error" if goal is None else "Timeout"
                                status = f"Motors ON | {reason} | X: release"
                            elif all(abs(target[n] - positions[n]) <= 0.25 for n in target):
                                target = None
                                status = "Motors ON | Reached | O: open | C: close | M: copy pose | X: release"
                            elif move_key() is None:
                                target = None
                                ready = False
                                status = "Motors ON | Viewer lost focus | X: release"
                            elif not any(event.is_set() for event in (release, move, open_grip, close_grip)):
                                bus.sync_write("Goal_Position", goal)
                                last_step = time.monotonic()
                                previous.update(goal)
                        if driving and target is None and (was_moving_grip or monitor.direction):
                            hold_grip(bus, previous)
                            monitor.direction = 0
                    else:
                        mirror(model, data, positions, now - last)
                    if capture.is_set():
                        capture.clear()
                        print(pose_report(model, data, positions), flush=True)
                last = now
                if status != old_status:
                    print(status, flush=True)
                view.set_texts((None, None, status, ""))
                view.sync()
                time.sleep(0.02)
    finally:
        bus.disconnect(disable_torque=driving)


if __name__ == "__main__":
    main()
