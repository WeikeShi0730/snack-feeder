"""Supervised, open-jaw IK hover. Hold the on-screen button to move."""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate_real import CameraStream
from mirror_arm import GRIP_LIMIT, GRIP_STOP_LOAD, engage, range_warning, torque_state
from real_vision import cookie_ellipse

PERIOD = 0.05
STEP_DEG = 0.25  # 5 degrees per second at the requested cadence
TRACK_TOLERANCE = 1.5  # degrees; the next waypoint waits above this error
SETTLE = 0.6  # seconds after the last waypoint, before the motion is finished
TRACK_ABORT = 2.0  # degrees; same maximum lag as the mirror controller
ARM_LOAD_STOP = 600  # conservative raw-load abort threshold for this hover test

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LEAD_RATE = 2.0  # correction degrees per second, for each degree of error
LEAD_DEAD_ZONE = 0.25  # degrees, about 3 encoder counts
LEAD_LIMIT = 2.0  # degrees between the goal and the measured angle
LIFT_LEAD_LIMIT = 5.0  # same limit, only upward for the two joints that carry the arm
WRIST_LEAD_LIMIT = 3.0  # same limit for wrist flex; horizontal fingers need up to 1.9 degrees
JAM_TIME = 0.5  # seconds at the limit without motion
JAM_MOVE = 2 * 360 / 4095  # degrees, two encoder counts
MOTOR_LAG = 0.1  # seconds; the real joints move about 10 degrees per second for each degree of goal lead
CORRECTED_LOAD_STOP = 300  # raw; a 5 degree gap gives about 240


class JointCorrection:
    """Move each motor goal past its target until the joint arrives, and keep it there."""
    def __init__(self, bus, measured):
        self.bus = bus
        self.lead = dict.fromkeys(ARM_JOINTS, 0.0)
        self.last = None
        self.limited = {}  # joint: (time, angle) when its goal reached the limit
        self.hold(measured)

    def hold(self, measured):
        """Stop here. Keep the correction, because it carries the arm."""
        self.target = {n: measured[n] for n in ARM_JOINTS}
        self.rate = dict.fromkeys(ARM_JOINTS, 0.0)  # degrees per second of a moving target

    def tick(self, now):
        """Read, correct, and return one record for the run's trace."""
        measured = self.bus.sync_read("Present_Position", num_retry=2)
        loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        self.update(now, measured, loads)
        return dict(time=now, target=self.target.copy(), lead=self.lead.copy(), measured=measured, load=loads)

    def update(self, now, measured, loads):
        """Write corrected goals, or raise before writing. Call at every tick, also during a hold."""
        dt = 0 if self.last is None else min(now - self.last, 0.1)  # a pause must not cause a jump
        self.last = now
        goals = {}
        for n in ARM_JOINTS:
            error = self.target[n] - measured[n]
            if abs(loads[n]) >= CORRECTED_LOAD_STOP:
                raise RuntimeError(f"{n} load cutoff: {loads[n]}")
            if abs(error) > TRACK_ABORT:
                raise RuntimeError(f"Tracking error {n} {error:.2f} degrees.")
            down = {"shoulder_lift": LIFT_LEAD_LIMIT, "elbow_flex": LIFT_LEAD_LIMIT,
                    "wrist_flex": WRIST_LEAD_LIMIT}.get(n, LEAD_LIMIT)
            if abs(error) > LEAD_DEAD_ZONE:
                self.lead[n] = float(np.clip(self.lead[n] + LEAD_RATE * error * dt, -down, LEAD_LIMIT))
            ahead = MOTOR_LAG * self.rate[n]  # a moving joint needs its goal further ahead
            wanted = self.target[n] + self.lead[n] + ahead
            motor = self.bus.calibration[n]
            half_span = (motor.range_max - motor.range_min) * 180 / 4095
            low = max(measured[n] - down + min(ahead, 0), -half_span)
            high = min(measured[n] + LEAD_LIMIT + max(ahead, 0), half_span)
            goals[n] = float(np.clip(wanted, low, high))
            pushing = abs(error) > LEAD_DEAD_ZONE and (wanted <= low + 0.1 if error < 0 else wanted >= high - 0.1)
            if not pushing:
                self.limited.pop(n, None)
            elif n not in self.limited or abs(measured[n] - self.limited[n][1]) > JAM_MOVE:
                self.limited[n] = now, measured[n]
            elif now - self.limited[n][0] >= JAM_TIME:
                raise RuntimeError(f"{n} cannot move. It is {abs(error):.2f} degrees from its target.")
        self.bus.sync_write("Goal_Position", goals)


class HoverMotion:
    def __init__(self, bus, plan, correction=None, holding_grip=False, only_joints=None, arrived=LEAD_DEAD_ZONE):
        self.bus = bus
        self.correction = correction  # begin() makes one if the arm is not engaged yet
        self.start = plan["start"]
        self.goal = plan["goal"]
        self.arm_names = [name for name in self.start if name != "gripper"]
        self.names = self.arm_names if only_joints is None else list(only_joints)
        self.a = np.array([self.start[n] for n in self.names])
        self.b = np.array([self.goal[n] for n in self.names])
        self.count = max(1, int(np.ceil(np.max(abs(self.b - self.a)) / STEP_DEG)))
        self.index = 0
        self.last = self.a.copy()
        self.enabled = False
        self.finished = False
        self.last_send = 0.0
        self.holding_grip = holding_grip
        self.arrived = arrived  # degrees of joint error at which the motion is finished
        self.peak_load = dict.fromkeys(self.start, 0)
        if (not holding_grip and self.start["gripper"] < 90) or self.goal["gripper"] != self.start["gripper"]:
            raise ValueError("Motion requires an unchanged gripper goal.")

    def begin(self):
        if self.enabled:
            return
        if any(torque_state(self.bus).values()):
            raise RuntimeError("Support the arm and release existing torque first.")
        now = self.bus.sync_read("Present_Position", num_retry=2)
        if any(abs(now[n] - self.start[n]) > 0.4 for n in self.start):
            raise RuntimeError("Arm moved since the camera capture. Replan.")
        raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        warning = range_warning(self.bus, raw)
        if warning:
            raise RuntimeError(warning)
        reason = engage(self.bus, raw)
        if reason:
            raise RuntimeError(reason)
        self.correction = JointCorrection(self.bus, now)
        self.enabled = True
        self.last_send = time.monotonic()

    def check(self):
        if any(value != 1 for value in torque_state(self.bus).values()):
            raise RuntimeError("Motor torque changed.")
        limit = self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=2)
        loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        for n, value in loads.items():
            self.peak_load[n] = max(self.peak_load[n], abs(value))
        threshold = limit if self.holding_grip else min(limit, GRIP_STOP_LOAD)
        if not 0 < limit <= GRIP_LIMIT or abs(loads["gripper"]) >= threshold:
            # The jaws are empty in this test. Stop and release gripper torque on overload.
            self.bus.disable_torque("gripper", num_retry=2)
            raise RuntimeError("Gripper load or torque limit triggered.")
        if any(abs(loads[n]) >= ARM_LOAD_STOP for n in self.arm_names):
            raise RuntimeError(f"Arm load cutoff: {loads}")

    def tick(self, now):
        """Move the target. The window then runs the correction, which moves the motors."""
        self.check()
        measured = self.bus.sync_read("Present_Position", num_retry=2)
        if abs(measured["gripper"] - self.start["gripper"]) > 1:
            raise RuntimeError("Unexpected gripper movement.")
        if any(abs(measured[n] - self.start[n]) > 1 for n in self.arm_names if n not in self.names):
            raise RuntimeError("A stationary arm joint moved.")
        if self.names == ["shoulder_lift"] and measured["shoulder_lift"] > self.start["shoulder_lift"] + 0.4:
            raise RuntimeError("Shoulder moved down during upward lift.")
        current = np.array([measured[n] for n in self.names])
        error = np.max(abs(current - self.last))
        if self.index == self.count:
            self.finished = bool(error <= self.arrived and now - self.last_send >= SETTLE)
            return
        if error > TRACK_TOLERANCE or now - self.last_send < PERIOD:
            return
        self.index += 1
        self.last = self.a + (self.b - self.a) * (self.index / self.count)
        # Synchronized interpolation. The gripper receives no moving goal.
        self.correction.target.update(zip(self.names, self.last.tolist()))
        self.last_send = now


def read_plan(folder):
    saved = json.loads((folder / "hover_plan.json").read_text())
    plan = saved["chosen"]
    local = "required_plate_clearance_mm" in saved
    clearance = saved["required_plate_clearance_mm"] if local else 30
    key = "minimum_pad_clearance_mm" if local else "minimum_pad_height_mm"
    if any(c["contacts"] or c[key] < clearance for c in plan["path_checks"].values()):
        raise ValueError("Invalid hover path checks.")
    return saved, plan


def run(folder, live_local=False):
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    if live_local:
        folder.mkdir(parents=True, exist_ok=False)
        saved = plan = None
    else:
        saved, plan = read_plan(folder)
    arm = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False))
    bus = arm.bus
    bus.connect()
    stream = None
    motion = None if live_local else HoverMotion(bus, plan)
    correction = None
    holding = False
    moving = False
    fault = None
    outcome = "cancelled"
    last_tick = time.monotonic()
    try:
        if not bus.is_calibrated:
            raise RuntimeError("Motor calibration mismatch.")
        stream = CameraStream(1)
        original = None if live_local else cookie_ellipse(cv2.imread(str(folder / "start.png")))
        if original is None and not live_local:
            raise ValueError("Missing cookie in the planned image.")
        root = tk.Tk()
        root.title("SO-101 | Supervised hover only")
        height = 20 if live_local else saved.get("height_above_cookie_mm", 50)
        status = tk.StringVar(value="Support arm. Capture and hold current pose." if live_local else
                              f"{height:.0f} mm hover. Keep the area clear. Hold MOVE to hover.")
        tk.Label(root, textvariable=status, font=("Arial", 12), wraplength=630).pack(pady=8)
        image_label = tk.Label(root)
        image_label.pack()
        move = tk.Button(root, text="HOLD TO MOVE", bg="#166534", fg="white", font=("Arial", 16),
                         width=24, height=2)
        move.pack(pady=8)
        if live_local:
            move.configure(state="disabled")

            def capture_plan():
                nonlocal motion, holding, original, saved, plan, correction
                try:
                    if holding:
                        return
                    current = bus.sync_read("Present_Position", num_retry=2)
                    if current["gripper"] < 90:
                        raise RuntimeError("Open the jaws before the approach.")
                    latest = stream.latest
                    if latest is None or time.monotonic() - latest[0] > 0.3 or cookie_ellipse(latest[1]) is None:
                        raise RuntimeError("A fresh wrist image containing the cookie is required.")
                    reason = engage(bus)
                    if reason:
                        raise RuntimeError(reason)
                    holding = True
                    correction = JointCorrection(bus, bus.sync_read("Present_Position", num_retry=2))
                    status.set("Arm holding. Capturing and checking the local approach.")
                    root.update_idletasks()
                    from real_ppo import stationary_capture
                    current, (frame,) = stationary_capture(bus, [stream])
                    original = cookie_ellipse(frame)
                    if original is None:
                        raise ValueError("Cookie disappeared after torque engagement.")
                    cv2.imwrite(str(folder / "start.png"), frame)
                    (folder / "start.json").write_text(json.dumps(current), encoding="utf-8")
                    project = Path(__file__).parent
                    process = subprocess.run([str(project / ".venv/Scripts/python.exe"), str(project / "plan_pickup.py"),
                                              str(folder), "--local"], capture_output=True, text=True, timeout=20)
                    print(process.stdout, flush=True)
                    if process.returncode:
                        raise RuntimeError(process.stderr.strip().splitlines()[-1])
                    saved, plan = read_plan(folder)
                    correction.hold(current)
                    motion = HoverMotion(bus, plan, correction)
                    motion.enabled = True
                    motion.last_send = time.monotonic()
                    capture_button.configure(state="disabled")
                    move.configure(state="normal")
                    status.set("20 mm approach ready. Hold MOVE while watching the jaws.")
                except Exception as exc:
                    stop(exc)

            capture_button = tk.Button(root, text="CAPTURE AND HOLD POSE", command=capture_plan,
                                       font=("Arial", 13))
            capture_button.pack(pady=6)

        def hold_position():
            """Drop the correction and freeze the motor goals."""
            nonlocal correction
            correction = None
            if holding or (motion is not None and motion.enabled):
                raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
                bus.sync_write("Goal_Position", raw, normalize=False)

        def pause():
            nonlocal moving
            if moving:
                moving = False
                correction.hold(bus.sync_read("Present_Position", num_retry=2))
                print("Motion paused", flush=True)
                status.set("Paused. Hold MOVE to continue, or support the arm and release torque.")

        def stop(exc):
            nonlocal fault, moving, outcome
            moving = False
            fault = str(exc)
            outcome = "stopped"
            try:
                hold_position()
                (folder / "stop.json").write_text(json.dumps(bus.sync_read("Present_Position", num_retry=2)),
                                                  encoding="utf-8")
            except Exception as hold_error:
                fault += f" | Hold failed: {hold_error}"
            print("STOP:", fault, flush=True)
            status.set(f"STOP: {fault} | Support the arm, then release torque.")
            move.configure(state="disabled")

        def press(_):
            nonlocal moving, last_tick, correction
            if fault or motion is None or motion.finished or moving:
                return
            try:
                if not motion.enabled or motion.index == 0:
                    latest = stream.latest
                    if latest is None or time.monotonic() - latest[0] > 0.3:
                        raise RuntimeError("No fresh wrist image.")
                    current = cookie_ellipse(latest[1])
                    if (current is None or np.linalg.norm(np.array(current[0]) - original[0]) > 8
                            or np.max(abs(np.array(current[1]) / original[1] - 1)) > 0.10):
                        raise RuntimeError("Cookie or camera moved since planning. Replan.")
                    if not motion.enabled:
                        motion.begin()
                        correction = motion.correction
                    else:
                        current = bus.sync_read("Present_Position", num_retry=2)
                        if any(abs(current[n] - motion.start[n]) > 0.4 for n in motion.start):
                            raise RuntimeError("Arm moved since the held capture. Replan.")
                moving = True
                last_tick = time.monotonic()
            except Exception as exc:
                stop(exc)

        def release(_=None):
            try:
                pause()
            except Exception as exc:
                stop(exc)

        def finish():
            nonlocal moving, holding
            moving = False
            if holding or (motion is not None and motion.enabled):
                # The button explicitly asks the operator to support the arm.
                hold_position()
                bus.disable_torque(num_retry=2)
                if any(torque_state(bus).values()):
                    status.set("Torque release failed. Support the arm.")
                    return
                holding = False
                if motion is not None:
                    motion.enabled = False
            root.destroy()

        def close():
            release()
            if holding or (motion is not None and motion.enabled):
                status.set("Support the arm, then use RELEASE TORQUE.")
            else:
                root.destroy()

        tk.Button(root, text="SUPPORT ARM, THEN RELEASE TORQUE", command=finish,
                  font=("Arial", 11)).pack(pady=8)
        move.bind("<ButtonPress-1>", press)
        move.bind("<ButtonRelease-1>", release)
        root.bind("<Escape>", release)
        root.protocol("WM_DELETE_WINDOW", close)

        def update():
            nonlocal moving, last_tick, outcome
            now = time.monotonic()
            try:
                latest = stream.latest
                if latest is not None:
                    frame = cv2.cvtColor(latest[1], cv2.COLOR_BGR2RGB)
                    picture = ImageTk.PhotoImage(Image.fromarray(frame))
                    image_label.configure(image=picture)
                    image_label.image = picture
                if moving:
                    if (root.focus_displayof() is None or
                            not ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000 or
                            now - last_tick > 0.3 or latest is None or now - latest[0] > 0.5):
                        pause()
                    else:
                        motion.tick(now)
                        status.set(f"Moving slowly | {motion.index}/{motion.count} | release mouse to stop")
                        if motion.finished:
                            moving = False
                            outcome = "hover reached"
                            end = bus.sync_read("Present_Position", num_retry=2)
                            (folder / "end.json").write_text(json.dumps(end), encoding="utf-8")
                            cv2.imwrite(str(folder / "end.png"), latest[1])
                            print("HOVER REACHED", end, "peak loads", motion.peak_load, flush=True)
                            status.set("Hover reached. Inspect the position. Support the arm before releasing torque.")
                            move.configure(state="disabled")
                elif motion is not None and motion.enabled and not fault:
                    motion.check()
                if correction is not None:
                    correction.tick(now)
                last_tick = now
            except Exception as exc:
                stop(exc)
            root.after(50, update)

        root.after(50, update)
        print("Hover window ready. Hold MOVE to begin. Release the mouse to pause.", flush=True)
        root.mainloop()
    finally:
        if stream is not None:
            stream.close()
        if holding or (motion is not None and motion.enabled):
            try:
                hold_position()
            except Exception as exc:
                print("Hold failed:", exc, flush=True)
            print("Arm may still have torque. Support it before release.", flush=True)
        bus.disconnect(disable_torque=False)
        (folder / "motion.json").write_text(json.dumps(dict(outcome=outcome, fault=fault,
            steps=motion.index if motion else 0, total=motion.count if motion else 0,
            peak_load=motion.peak_load if motion else {}), indent=2), encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--live-local" in sys.argv)
