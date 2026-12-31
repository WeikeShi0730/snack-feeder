"""Supervised close with latched load cutoff, a short lift, and delivery to a fixed point, a webcam marker, or a face."""
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from calibrate_real import CameraStream
from hover_arm import ARM_LOAD_STOP, SETTLE, TRACK_TOLERANCE, HoverMotion, JointCorrection
from mirror_arm import GRIP_LIMIT, GripMonitor, engage, hold_grip, torque_state
from mouth_webcam import MouthHelper
from plan_delivery import CLOSE, FREE_SPEED, NEAR_SPEED, STANDOFF, cookie_held, plan_delivery, speed_limits
from real_ppo import stationary_capture, wrist_projection
from real_vision import cookie_ellipse
from webcam_marker import MOVED, mouth, read_marker, wrist_marker

CLOSE_TARGET = 100 * 46 / 84  # 46 mm nominal gap, maximum closing travel for a 50 mm cookie
CLOSE_STEP = 0.8  # percentage points; bound each closing goal near the measured position
OPEN_STEP = 1.4  # the same when the jaws open and already move; the load stays below the limit of 200
LOWERING = 12  # degrees per second for the last part down to the plate
OPEN_TARGET = 95  # percent open; a new capture needs 90
PLACE_GAP = 1.5  # shoulder degrees above the grip pose, about 4 mm; the joints stop within 0.5, and pads on the plate block the jaws
RAMP = 60  # degrees per second squared
WAYPOINT = 1.0  # degrees; a pose on the way does not need the last fraction, and the path is checked with 2
STOP_ERROR = 0.5  # degrees at the mouth and at the plate, about 3 mm
AHEAD = 1.0  # degrees that the arm may be ahead of the target; beyond it the target moves up to the arm
EAT = 3.0  # seconds at the mouth before the automatic return
SHOULDER_SPEED = 400  # raw, 35 degrees per second; a value of 100 from an old lift stayed in the motor and slowed all runs
LIFT_SPEED = 100  # raw shoulder speed setting, used only during a one-joint lift


class ProtectedClose:
    def __init__(self, bus, positions, extra_close=False, target=None):
        self.bus = bus
        self.start = positions.copy()
        self.previous = positions.copy()
        self.monitor = GripMonitor()
        self.reason = None
        self.peak = 0
        self.contact = False
        self.target = max(0, positions["gripper"] - 5) if extra_close else (CLOSE_TARGET if target is None else target)
        self.step = CLOSE_STEP / 2 if extra_close else CLOSE_STEP

    def freeze(self):
        hold_grip(self.bus, self.previous)

    def stop(self, reason, contact=False):
        self.freeze()
        self.reason = reason
        self.contact = contact
        print("JAW STOP:", reason, "position", self.previous["gripper"], "peak load", self.peak, flush=True)

    def tick(self, now):
        if self.reason is not None:
            return  # Latch the cutoff. Another click cannot restart closing.
        if any(v != 1 for v in torque_state(self.bus).values()):
            raise RuntimeError("Motor torque changed.")
        positions = self.bus.sync_read("Present_Position", num_retry=2)
        if any(abs(positions[n] - self.start[n]) > 2 for n in positions if n != "gripper"):
            raise RuntimeError("Arm moved during closing.")
        loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=2)
        if any(abs(v) >= ARM_LOAD_STOP for n, v in loads.items() if n != "gripper"):
            raise RuntimeError("Arm load cutoff.")
        limit = self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=2)
        load = abs(loads["gripper"])
        self.peak = max(self.peak, load)
        if not 0 < limit <= GRIP_LIMIT:
            self.bus.disable_torque("gripper", num_retry=2)
            self.stop("Gripper torque limit invalid")
            return
        if load >= limit:
            self.stop("Closing load limit", contact=True)
            return
        current = positions["gripper"]
        reason = self.monitor.check(self.bus, current, self.target, now, limit)
        if reason:
            self.stop(reason, contact=reason in ("Closing load limit", "Load stop"))
        elif current <= self.target + 0.4:
            self.stop("Closing travel limit")
        elif abs(current - self.previous["gripper"]) > 2:
            self.stop("Gripper tracking error")
        else:
            step = min(self.step, CLOSE_STEP / 2) if self.target < CLOSE_TARGET and current <= CLOSE_TARGET else self.step
            target = max(self.target, current - step)
            self.bus.write("Goal_Position", "gripper", target, num_retry=2)
            self.previous["gripper"] = target


class ProtectedOpen(ProtectedClose):
    """Open the jaws in the same small steps, with the same load checks."""
    def tick(self, now):
        if self.reason is not None:
            return
        if any(v != 1 for v in torque_state(self.bus).values()):
            raise RuntimeError("Motor torque changed.")
        positions = self.bus.sync_read("Present_Position", num_retry=2)
        if any(abs(positions[n] - self.start[n]) > 2 for n in positions if n != "gripper"):
            raise RuntimeError("Arm moved during opening.")
        limit = self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=2)
        if not 0 < limit <= GRIP_LIMIT:
            raise RuntimeError("Gripper torque limit invalid.")
        current = positions["gripper"]
        reason = self.monitor.check(self.bus, current, OPEN_TARGET, now, limit)
        if current >= OPEN_TARGET - 0.4:
            self.stop("Jaws open")
        elif reason:
            self.stop(reason)
        else:
            self.bus.write("Goal_Position", "gripper", min(OPEN_TARGET, current + (OPEN_STEP if current > self.start["gripper"] + 2 else CLOSE_STEP)), num_retry=2)


class FastMotion(HoverMotion):
    """Smooth motion with a speed limit for each part of the path. It slows down when a joint falls behind."""
    def __init__(self, bus, plan, correction, limits, arrived=STOP_ERROR):
        super().__init__(bus, plan, correction, holding_grip=True, arrived=arrived)
        self.travel = max(abs(self.b - self.a).max(), 0.1)
        self.ramp = RAMP / self.travel  # parts of the path per second squared
        steps = np.maximum(np.r_[limits[:-1], 0], 1 / self.travel)  # at least 1 degree per second, to arrive
        for i in range(len(steps) - 2, -1, -1):  # brake early enough for the next limit
            steps[i] = min(steps[i], np.sqrt(steps[i + 1] ** 2 + 2 * self.ramp / (len(steps) - 1)))
        self.limits = steps
        self.part = self.speed = 0.0
        self.enabled = True
        self.last_send = time.monotonic()

    def tick(self, now):
        self.check()
        measured = self.bus.sync_read("Present_Position", num_retry=2)
        if abs(measured["gripper"] - self.start["gripper"]) > (1 if self.start["gripper"] < 90 else 3):  # open jaws hold nothing and still settle
            raise RuntimeError("Unexpected gripper movement.")
        current = np.array([measured[n] for n in self.names])
        late = now - self.last_send > 0.1  # after a delay the motors are ahead: continue from there
        # In ppo_7 the target braked for a joint that was ahead, and the arm ran past it. Not in the slow part near a face.
        fast = np.interp(self.part, np.linspace(0, 1, len(self.limits)), self.limits) > 0.9 * self.limits.max()
        if self.part < 1 and (late or fast):
            way = self.b - self.a
            seen = (current - self.a) @ way / max(way @ way, 1e-9) - (0 if late else AHEAD / self.travel)
            self.part = float(np.clip(seen, self.part, 1))
            self.last = self.a + way * self.part
        error = np.max(abs(current - self.last))
        if self.part == 1:
            self.finished = bool(error <= self.arrived and now - self.last_send >= SETTLE / 2)
            return
        dt = min(max(now - self.last_send, 0), 0.1)
        self.last_send = now
        limit = np.interp(self.part, np.linspace(0, 1, len(self.limits)), self.limits)
        behind = np.clip((TRACK_TOLERANCE - error) / (TRACK_TOLERANCE / 2), 0, 1)
        self.speed = min(self.speed + self.ramp * dt, limit) * behind
        step = min(self.speed * dt, max(0, TRACK_TOLERANCE - error) / self.travel)  # a late tick must not cause a STOP
        self.part = min(1.0, self.part + step)
        self.last = self.a + (self.b - self.a) * self.part
        rate = (self.b - self.a) * (self.speed if self.part < 1 else 0)
        self.correction.target.update(zip(self.names, self.last.tolist()))
        self.correction.rate.update(zip(self.names, rate.tolist()))


class AlignmentMotion(HoverMotion):
    def check_interval(self, measured):
        return [n for n in self.names
                if not min(self.start[n], self.goal[n]) - self.overshoot <= measured[n]
                <= max(self.start[n], self.goal[n]) + self.overshoot]


def run(folder, extra_close=False, reference=None, lift_only=False, auto_align=False, use_marker=False, use_face=False, close=False, use_ppo=False):
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    if close and not use_face:
        raise SystemExit("Use --close with --face.")
    if use_ppo:
        from ppo_arm import HOVER, PLATE_Z, PolicyDelivery, PolicyPickup, Retry, VIEW, above, survey, way
        from align_pickup import ReferenceAlign
        from ppo_live import LiveEnv
        from real_ppo import CALIBRATION
        ppo_env, wrist_camera = LiveEnv(), json.loads(CALIBRATION.read_text())["wrist"]
    pickup = None  # the PPO pickup, after the capture
    carrier = None  # the PPO delivery to a face, after the lift
    folder.mkdir(parents=True, exist_ok=False)
    arm = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False))
    bus = arm.bus
    bus.connect()
    stream = None
    webcam = None
    use_marker = use_marker or use_face
    target_name = "mouth" if use_face else "marker"
    closing = None
    lift = None
    engaged = False
    correction = None
    trace = []
    moving = None
    fault = None
    plan = None
    aligner = None
    alignment = None
    alignment_steps = 0
    alignment_error = None
    weak_steps = 0
    path = None  # delivery poses: placed, lifted, raised, delivered
    opening = None
    leg = 1  # the present part of the path, between path[leg] and path[leg + 1]
    trip = None
    lifted_image = lifted_pose = None
    geometry = None
    marker = None  # marker center in the arm frame, used by the plan
    face_size = None  # pixels between the pupils when the path was planned
    look_again = False  # the face moved in the last part: go back to the raised pose and read it again
    pauses = []  # why the face check stopped the last part
    camera_difference = None
    delivered = returned = False
    auto = False  # one click runs the full PPO cycle; the next click or key stops it
    stage = "open"  # open, home, look, approach, pick, deliver, wait, return, done
    home, hover = VIEW, None  # the pose that sees the whole plate, and the pose above the snack
    route = []  # the next poses of a travel between them
    after = 0.0  # time before which the present stage waits
    picks = []  # every PolicyPickup of the cycle
    tries = stuck = 0  # approaches, and openings in a row that did not open the jaws
    open_reason = None
    shoulder_speed_previous = None
    last_tick = time.monotonic()

    def hold_all():
        """Drop the correction and freeze the motor goals."""
        nonlocal correction
        correction = None
        if engaged:
            raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
            bus.sync_write("Goal_Position", raw, normalize=False)

    def save(tag):
        positions, (image,) = stationary_capture(bus, [stream])
        cv2.imwrite(str(folder / f"{tag}.png"), image)
        (folder / f"{tag}.json").write_text(json.dumps(positions), encoding="utf-8")
        return positions, image

    try:
        if not bus.is_calibrated:
            raise RuntimeError("Motor calibration mismatch.")
        stream = CameraStream(1)
        if use_marker:
            webcam = MouthHelper() if use_face else CameraStream(0)
        root = tk.Tk()
        root.title("SO-101 | Supervised grip and lift")
        status = tk.StringVar(value="Support the arm. Jaws open beside cookie. Capture and hold pose.")
        if use_ppo:
            status.set("Support the arm. Hold the open jaws above a snack.")
        tk.Label(root, textvariable=status, font=("Arial", 12), wraplength=630).pack(pady=5)
        views = tk.Frame(root)
        views.pack()
        image = tk.Label(views)
        image.pack(side="left")
        feed = tk.Label(views)  # webcam, only with a webcam target
        feed.pack(side="left")
        feed_time = time.monotonic()

        def show_feed(picture):
            feed.image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cv2.resize(picture, (480, 360)), cv2.COLOR_BGR2RGB)))
            feed.configure(image=feed.image)

        def no_feed(text):  # same size as the feed, so the buttons do not move
            show_feed(cv2.putText(np.zeros((360, 480, 3), np.uint8), text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                  (0, 0, 255), 2))

        if use_marker:
            no_feed("Webcam starts")
        buttons = tk.Frame(root)
        buttons.pack(pady=7)

        def stop(exc):
            nonlocal moving, fault, auto
            moving, auto = None, False
            fault = str(exc)
            try:
                hold_all()
            except Exception as hold_error:
                fault += f" | Hold failed: {hold_error}"
            print("STOP:", fault, flush=True)
            if picks and stream.latest is not None:
                cv2.imwrite(str(folder / "stop.jpg"), stream.latest[1])
            status.set(f"STOP: {fault} | Support the arm and cookie, then release torque.")
            if use_ppo:
                start_button.configure(state="disabled")
            for button in (capture_button, align_button, close_button, lift_button, deliver_button, return_button):
                button.configure(state="disabled")

        def prepare_grasp(positions):
            nonlocal closing, plan
            project = Path(__file__).parent
            command = [str(project / ".venv/Scripts/python.exe"), str(project / "plan_pickup.py"),
                       str(folder), "--grasp-lift"]
            if extra_close:
                command.append("--extra-close")
            result = subprocess.run(command, text=True, capture_output=True, timeout=20)
            print(result.stdout, flush=True)
            if result.returncode:
                raise RuntimeError(result.stderr.strip().splitlines()[-1])
            plan = json.loads((folder / "lift_plan.json").read_text())
            # Last physical 50 mm cookie lifted at 50.22% open. Keep the same load cutoff.
            closing = ProtectedClose(bus, positions, extra_close, target=50 if auto_align else None)

        def next_alignment():
            nonlocal alignment, alignment_steps, alignment_error, weak_steps, moving, last_tick
            for attempt in range(3):
                try:
                    positions, frame = save(f"align_{alignment_steps:02d}")
                    break
                except ValueError as exc:
                    if str(exc) != "Arm moved. Hold it still during capture." or attempt == 2:
                        raise
                    # Keep the last checked position goal while waiting for a fresh image.
                    if alignment is not None:
                        measured = bus.sync_read("Present_Position", num_retry=2)
                        if alignment.check_interval(measured):
                            raise RuntimeError("Arm left the checked interval while settling.")
                        alignment.check()
            if alignment is not None:
                if alignment.check_interval(positions):
                    raise RuntimeError("Arm left the checked interval during capture.")
                alignment.check()
            candidate = aligner.plan(positions, frame)
            if candidate is None:
                moving = None
                alignment = None
                align_button.configure(state="disabled")
                cv2.imwrite(str(folder / "start.png"), frame)
                (folder / "start.json").write_text(json.dumps(positions), encoding="utf-8")
                correction.hold(positions)
                prepare_grasp(positions)
                close_button.configure(state="normal")
                status.set("Camera alignment reached. Inspect pad clearance, then hold CLOSE.")
                print("CAMERA ALIGNMENT REACHED", flush=True)
                return
            error = np.linalg.norm(candidate["error_mm"])
            if alignment_error is not None:
                previous, lateral_only = alignment_error
                axes = slice(0, 2) if lateral_only else slice(None)
                improved = np.linalg.norm(previous[axes]) - np.linalg.norm(candidate["error_mm"][axes]) >= 0.5
                weak_steps = 0 if improved else weak_steps + 1
                if weak_steps == 2:  # one small step near the end can be lost in the joint error
                    raise RuntimeError("Two alignment steps did not improve by 0.5 mm. Recheck the pose.")
            if alignment_steps >= 20:
                raise RuntimeError("Alignment step limit reached.")
            alignment_error = candidate["error_mm"], candidate["lateral_only"]
            (folder / f"align_{alignment_steps:02d}_plan.json").write_text(json.dumps(candidate, indent=2))
            alignment_steps += 1
            alignment = AlignmentMotion(bus, candidate, correction)
            alignment.overshoot = candidate["overshoot_deg"]
            alignment.enabled = True
            alignment.last_send = last_tick = time.monotonic()
            status.set(f"Camera error {error:.1f} mm. Hold ALIGN to move one checked segment at a time.")

        def switch_on():
            nonlocal engaged, correction
            bus.write("Goal_Speed", "shoulder_lift", SHOULDER_SPEED, normalize=False, num_retry=2)
            if bus.read("Goal_Speed", "shoulder_lift", normalize=False, num_retry=2) != SHOULDER_SPEED:
                raise RuntimeError("Cannot set the shoulder speed.")
            reason = engage(bus)
            if reason:
                raise RuntimeError(reason)
            engaged = True
            correction = JointCorrection(bus, bus.sync_read("Present_Position", num_retry=2))

        def capture():
            nonlocal closing, plan, aligner
            try:
                if engaged:
                    return
                positions = bus.sync_read("Present_Position", num_retry=2)
                if positions["gripper"] < 90 and not (extra_close or lift_only):
                    raise RuntimeError("Open the gripper before capturing.")
                if (extra_close or lift_only) and not 40 <= positions["gripper"] <= 65:
                    raise RuntimeError("Expected a partly closed gripper near the previous stop.")
                switch_on()
                if auto_align:
                    from align_pickup import ReferenceAlign
                    aligner = ReferenceAlign()
                    next_alignment()
                    capture_button.configure(state="disabled")
                    if alignment is not None:
                        align_button.configure(state="normal")
                    return
                status.set("Holding the current pose. Checking visual alignment and lift.")
                root.update_idletasks()
                positions, frame = save("start")
                correction.hold(positions)
                if (extra_close or lift_only) and reference is not None:
                    prior = json.loads((reference / "closed.json").read_text())
                    if any(abs(positions[n] - prior[n]) > 0.4 for n in prior):
                        raise RuntimeError("Arm or jaws moved since the verified grasp.")
                    prior_image = cv2.imread(str(reference / "closed.png"))
                    if prior_image is None or prior_image.shape != frame.shape or cv2.absdiff(prior_image, frame).mean() > 15:
                        raise RuntimeError("The camera view changed since the verified grasp.")
                    plan = json.loads((reference / "lift_plan.json").read_text())
                    if plan["lift_method"] != "shoulder_only":
                        raise RuntimeError("The continuation requires a verified upward shoulder lift.")
                    plan["chosen"]["start"] = positions.copy()
                    plan["chosen"]["goal"] = positions.copy()
                    plan["chosen"]["goal"]["shoulder_lift"] -= 8
                    plan["reference"] = str(reference)
                    (folder / "lift_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
                    print("Previous grasp pose and camera view verified. Reusing upward lift.", flush=True)
                    closing = ProtectedClose(bus, positions, extra_close)
                else:
                    prepare_grasp(positions)
                capture_button.configure(state="disabled")
                if lift_only:
                    closing.reason = "Previous closing travel limit"
                    lift_button.configure(state="normal")
                    status.set("No further closing. Verify cookie held, then hold LIFT.")
                else:
                    close_button.configure(state="normal")
                    status.set("Check pads. Hold CLOSE for up to 5 more percentage points." if extra_close
                               else "Check pads are beside cookie and clear of plate. Hold CLOSE to grip.")
            except Exception as exc:
                stop(exc)

        def travel(poses):
            """IK moves through these poses. The jaws keep their opening."""
            nonlocal route, moving, trip, last_tick
            route, moving = poses, "travel"
            measured = bus.sync_read("Present_Position", num_retry=2)
            goal = dict(route[0], gripper=measured["gripper"])
            trip = FastMotion(bus, dict(start=measured, goal=goal), correction,
                              speed_limits(geometry, measured, goal, mouth(geometry), FREE_SPEED), WAYPOINT)
            last_tick = time.monotonic()

        def advance():
            """Start the next stage of the automatic cycle. A stage that was stopped starts again from the present pose."""
            nonlocal stage, moving, opening, pickup, geometry, hover, route, tries, path, leg, after, last_tick
            nonlocal carrier, look_again
            now = last_tick = time.monotonic()
            if now < after:
                return
            if not engaged:
                geometry = geometry or ReferenceAlign()
                switch_on()
            positions = bus.sync_read("Present_Position", num_retry=2)
            if stage == "open":
                if positions["gripper"] >= 90:
                    stage, route = "home", []
                else:
                    status.set("The jaws open.")
                    opening, moving = opening or ProtectedOpen(bus, positions), "open"
            elif stage == "home":
                if max(abs(positions[n] - home[n]) for n in home if n != "gripper") < 1.5:
                    stage, path, leg, carrier, look_again = "done" if delivered else "look", None, 1, None, False
                    return
                status.set("The arm goes home.")
                low = wrist_projection(geometry.m, positions, geometry.camera).site("tcp").xpos[2] < PLATE_Z + HOVER - 0.005
                if hover is None:  # the first way can start anywhere
                    travel(way(geometry, positions, home))
                else:
                    travel(route or ([above(geometry, positions)] if low else []) + [hover, home])
            elif stage == "look":
                positions, frame = save("home")
                marked, snack, text = survey(ppo_env, wrist_camera, positions, frame)
                if snack is None:
                    status.set(f"{text} The arm waits for a snack.")
                    after = now + 1
                    return
                hover = above(geometry, positions, snack["center"])
                cv2.imwrite(str(folder / "home_marked.png"), marked)
                tries += 1
                print(f"Try {tries}. {text} Center (mm)", np.round(snack["center"] * 1000, 1), flush=True)
                stage, route = "approach", [hover]
            elif stage == "approach":
                status.set(f"Try {tries}. The arm goes to the snack.")
                travel(route)
            elif stage == "pick":
                if pickup is None:
                    positions, frame = save("start")
                    correction.hold(positions)
                    pickup = PolicyPickup(ppo_env, bus, correction, wrist_camera, positions, frame)
                    picks.append(pickup)
                    cv2.imwrite(str(folder / "start_marked.png"), pickup.marked)
                    last_tick = time.monotonic()
                pickup.resume(bus.sync_read("Present_Position", num_retry=2))
                moving = "pick"
                status.set(f"Try {tries}. PPO picks up the snack.")
            elif stage == "deliver":
                if path is None:
                    after = now + 1
                    prepare_delivery(*save("lifted"))
                    if path is None and stage == "deliver":
                        status.set(f"The arm holds the snack and looks for the {target_name} again.")
                    return
                moving = "deliver"
                status.set("The arm goes to the mouth.")
                start_leg()
            elif stage == "wait":
                stage = "return"
            elif stage == "return":
                if (carrier is not None and leg == 2 and opening is None
                        and not carrier.free_way(positions, path[2])):
                    raise RuntimeError("No free way back from here.")
                moving = "return"
                status.set("The arm returns to the plate.")
                if opening is None:
                    start_leg()
            elif stage == "done":
                halt("Done. The arm is home. Support it, then release torque.")
                start_button.configure(state="disabled")

        def try_again(reason):
            """Open the jaws here, go home and look again."""
            nonlocal stage, moving, pickup, opening
            print("TRY AGAIN:", reason, flush=True)
            pickup.freeze()
            correction.hold(bus.sync_read("Present_Position", num_retry=2))
            stage, moving, pickup, opening = "open", None, None, None

        def halt(text):
            nonlocal auto
            release()
            auto = False
            start_button.configure(text="CONTINUE", bg="#166534")
            status.set(text)

        def click(event):
            """One button starts the cycle. Any click or key stops it."""
            nonlocal auto, after
            if fault:
                return
            if auto:
                halt("Stopped. The arm holds. Press CONTINUE, or support the arm and release torque.")
            elif event.type == tk.EventType.ButtonPress and event.widget is start_button and start_button["state"] != "disabled":
                auto, after = True, 0.0
                start_button.configure(text="STOP", bg="#991b1b")

        def press_close(_):
            nonlocal moving, last_tick
            if fault or closing is None or closing.reason is not None or moving:
                return
            moving = "close"
            last_tick = time.monotonic()

        def press_align(_):
            nonlocal moving, last_tick
            if not fault and alignment is not None and not moving and align_button["state"] == "normal":
                moving = "align"
                last_tick = time.monotonic()

        def press_lift(_):
            nonlocal moving, lift, last_tick, shoulder_speed_previous
            if (fault or closing is None or
                    not (closing.contact or closing.reason in ("Closing travel limit", "Previous closing travel limit"))
                    or moving or lift is not None):
                return
            try:
                pos = bus.sync_read("Present_Position", num_retry=2)
                chosen = plan["chosen"]
                if any(abs(pos[n] - chosen["start"][n]) > 0.5 for n in pos if n != "gripper"):
                    raise RuntimeError("Arm shifted since lift planning.")
                chosen = dict(chosen, start=pos.copy(), goal=chosen["goal"].copy())
                chosen["goal"]["gripper"] = pos["gripper"]
                if plan["lift_method"] == "shoulder_only":
                    # Keep every other arm joint at its current measured position.
                    chosen["goal"] = pos.copy()
                    chosen["goal"]["shoulder_lift"] -= 8
                if plan["lift_method"] == "shoulder_only":
                    shoulder_speed_previous = bus.read("Goal_Speed", "shoulder_lift", normalize=False, num_retry=2)
                    bus.write("Goal_Speed", "shoulder_lift", LIFT_SPEED, normalize=False, num_retry=2)
                    if bus.read("Goal_Speed", "shoulder_lift", normalize=False, num_retry=2) != LIFT_SPEED:
                        raise RuntimeError("Cannot verify the lift speed setting.")
                    lift = HoverMotion(bus, chosen, correction, holding_grip=True, only_joints=["shoulder_lift"],
                                       arrived=WAYPOINT)
                else:
                    lift = HoverMotion(bus, chosen, correction, holding_grip=True, arrived=WAYPOINT)
                lift.enabled = True
                lift.last_send = time.monotonic()
                moving = "lift"
                last_tick = time.monotonic()
            except Exception as exc:
                stop(exc)

        def locate(tag):
            if use_face:
                return webcam.read(folder / f"{tag}_webcam.png")[0]
            try:
                return read_marker(webcam, geometry)
            finally:
                if webcam.latest is not None:
                    cv2.imwrite(str(folder / f"{tag}_webcam.png"), webcam.latest[1])

        def held(frame, positions, before):
            return cookie_held(frame, before) if pickup is None else pickup.holds(frame, positions)

        def prepare_delivery(positions, frame):
            nonlocal path, lifted_image, lifted_pose, geometry, marker, carrier, face_size
            if use_ppo and not held(frame, positions, frame):
                try_again("The camera does not see the snack in the jaws.")
                return
            retry = "Support arm and cookie before release."
            try:
                if not held(frame, positions, frame):
                    raise ValueError("Snack not visible between the jaws in the lifted image.")
                lifted_image, lifted_pose = frame, positions
                from align_pickup import ReferenceAlign
                geometry = geometry or aligner or ReferenceAlign()
                found = ""
                if use_marker:
                    deliver_button.configure(state="normal")
                    retry = f"Correct the {target_name}, then press DELIVER to read it again."
                    marker = locate("lifted")
                    face_size = webcam.seen[2] if use_face else None
                    offset = np.round((marker - mouth(geometry)) * 1000).astype(int).tolist()
                    found = f" {target_name.capitalize()} offset {offset} mm (right, away, up)."
                    print("MARKER" + found, flush=True)
                placed = dict(lift.start, gripper=positions["gripper"], shoulder_lift=lift.start["shoulder_lift"] - PLACE_GAP)
                path = [placed, *plan_delivery(geometry, positions, marker, CLOSE if close else STANDOFF)]
                (folder / "delivery_plan.json").write_text(json.dumps(path, indent=2), encoding="utf-8")
                if use_ppo and use_face:
                    carrier = PolicyDelivery(bus, correction, wrist_camera, positions, pickup.snack)
                deliver_button.configure(state="normal")
                status.set(f"Lift reached.{found}{' CLOSE STOP.' if close else ''} Keep people and objects clear of the path.{'' if use_ppo else ' Hold DELIVER.'}")
            except Exception as exc:  # the arm carries the cookie, so keep the correction active
                print("NO DELIVERY:", exc, flush=True)
                status.set(f"Lift reached. No delivery: {exc} | {retry}")

        def marker_problem():
            """Why the raised arm must not continue to the marker, or None."""
            nonlocal marker, face_size
            if not use_marker:
                return None
            if use_face:  # a face is never completely still, so aim at its new place
                try:
                    marker, face_size = webcam.read(folder / "raised_webcam.png")
                    path[3] = plan_delivery(geometry, lifted_pose, marker, CLOSE if close else STANDOFF)[2]
                    return None
                except (ValueError, RuntimeError) as exc:
                    return str(exc)
            try:
                moved = np.linalg.norm(locate("raised") - marker)
            except (ValueError, RuntimeError) as exc:  # a stopped webcam must not let the arm sag
                return str(exc)
            return f"The {target_name} moved {moved * 1000:.0f} mm." if moved > MOVED else None

        def start_leg():
            """Move from the measured pose to the end of the present part of the path."""
            nonlocal trip, last_tick, leg
            measured = bus.sync_read("Present_Position", num_retry=2)
            if carrier is not None and moving == "deliver":
                leg = 2
                carrier.resume(measured)
                last_tick = time.monotonic()
                return
            goal = path[2 if look_again else leg + 1] if moving == "deliver" else path[leg]
            motion = dict(start=dict(measured, gripper=goal["gripper"]), goal=goal)
            person = mouth(geometry) if marker is None else marker
            limits = speed_limits(geometry, motion["start"], goal, person,
                                  NEAR_SPEED if use_face and moving == "deliver" else FREE_SPEED)
            if goal is path[0]:  # down to the plate
                limits = np.minimum(limits, LOWERING / max(abs(goal[n] - measured[n]) for n in goal if n != "gripper"))
            trip = FastMotion(bus, motion, correction, limits, STOP_ERROR if goal is path[3] or goal is path[0] else WAYPOINT)
            last_tick = time.monotonic()

        def press_trip(direction, button):
            nonlocal moving
            if fault or moving or button["state"] == "disabled":
                return
            if (direction == "return" and carrier is not None and leg == 2 and opening is None
                    and not carrier.free_way(bus.sync_read("Present_Position", num_retry=2), path[2])):
                status.set("No free way back from here. Hold DELIVER, or support the arm and release torque.")
                return
            if path is None:  # the marker reading failed; a new press reads it again and does not move
                prepare_delivery(lifted_pose, lifted_image)
                return
            try:
                moving = direction
                return_button.configure(state="normal")
                if direction == "return":
                    deliver_button.configure(state="disabled")
                status.set("Moving. Watch the cookie. Release the mouse to stop.")
                if opening is None:
                    start_leg()
            except Exception as exc:
                stop(exc)

        def end_leg():
            nonlocal moving, leg, delivered, returned, opening, camera_difference, look_again, stage, after
            if moving == "return":
                if leg:
                    leg -= 1
                    start_leg()
                    return
                returned = True
                print("RETURN REACHED", flush=True)
                status.set("The jaws open." if use_ppo else "Cookie at the plate. Keep holding RETURN to open the jaws.")
                opening = ProtectedOpen(bus, bus.sync_read("Present_Position", num_retry=2))
                return
            frame = None
            for _ in range(3):  # the arm can still settle during the first image
                try:
                    positions, frame = save("delivered" if leg == 2 and not look_again else "raised")
                    break
                except ValueError as exc:  # no image is not a reason to let the arm sag from this height
                    print("No image:", exc, flush=True)
            if leg == 2 and not look_again:
                moving, delivered = None, True
                stage, after = "wait", time.monotonic() + EAT
                deliver_button.configure(state="disabled")
                print("DELIVERY REACHED", flush=True)
                status.set(f"Delivery point reached. The arm waits {EAT:.0f} s." if use_ppo
                           else "Delivery point reached. Wait 10 s and inspect the cookie. Then hold RETURN.")
                if use_marker and not use_face and frame is not None:
                    try:
                        difference = (wrist_marker(frame, positions, geometry) - marker) * 1000
                        camera_difference = difference.tolist()
                        print("WRIST MINUS WEBCAM (mm)", difference.round(1), "distance",
                              np.linalg.norm(difference).round(1), flush=True)
                    except ValueError as exc:
                        print("No camera comparison:", exc, flush=True)
            elif frame is None or not held(frame, positions, lifted_image):
                moving, stage = None, "return"
                deliver_button.configure(state="disabled")
                print("COOKIE NOT CONFIRMED", flush=True)
                status.set("The camera did not confirm the cookie. Delivery stopped. Hold RETURN.")
            elif problem := marker_problem():
                moving = None
                print("MARKER NOT CONFIRMED:", problem, flush=True)
                if use_face:
                    status.set(f"{problem} Hold DELIVER to look again, or RETURN.")
                else:
                    deliver_button.configure(state="disabled")
                    status.set(f"{problem} Delivery stopped. Hold RETURN.")
            else:
                leg, look_again = 2, False
                start_leg()

        def release(_=None):
            nonlocal moving, alignment
            try:
                if moving == "close":
                    closing.freeze()
                    closing.monitor.direction = 0
                elif moving == "pick":
                    pickup.freeze()
                    correction.hold(bus.sync_read("Present_Position", num_retry=2))
                elif moving == "lift":
                    correction.hold(bus.sync_read("Present_Position", num_retry=2))
                    lift_button.configure(state="disabled")
                elif moving == "align":
                    correction.hold(bus.sync_read("Present_Position", num_retry=2))
                    alignment = None
                    align_button.configure(state="disabled")
                    status.set("Alignment stopped. Support the arm and release torque before a new capture.")
                elif moving in ("return", "open") and opening is not None:
                    opening.freeze()
                    opening.monitor.direction = 0
                elif moving in ("deliver", "return", "travel"):
                    correction.hold(bus.sync_read("Present_Position", num_retry=2))
                if moving:
                    status.set("Paused. The arm holds. Hold DELIVER or RETURN to continue." if moving == "deliver"
                               else "Paused. The arm holds. Hold RETURN to continue." if moving == "return"
                               else "Paused. The arm holds. Hold PICK UP to continue." if moving == "pick"
                               else "Paused. Gripper goal held. Support arm before release.")
                moving = None
            except Exception as exc:
                stop(exc)

        def finish():
            nonlocal moving, engaged, auto
            moving, auto = None, False
            if engaged:
                hold_all()
                bus.disable_torque(num_retry=2)
                if any(torque_state(bus).values()):
                    status.set("Torque release failed. Support arm and cookie.")
                    return
                engaged = False
            root.destroy()

        capture_button = tk.Button(buttons, text="CAPTURE & HOLD", command=capture)
        if use_ppo:
            start_button = tk.Button(buttons, text="START", bg="#166534", fg="white", width=30)
            start_button.pack(padx=5)
            root.bind("<ButtonPress-1>", click)
            root.bind("<Key>", click)
        else:
            capture_button.pack(side="left", padx=5)
        align_button = tk.Button(buttons, text="HOLD TO ALIGN", state="disabled", bg="#875900", fg="white")
        if auto_align:
            status.set("Open jaws 4–6 cm above cookie. Capture and hold, then hold ALIGN.")
            align_button.pack(side="left", padx=5)
            align_button.bind("<ButtonPress-1>", press_align)
            align_button.bind("<ButtonRelease-1>", release)
        close_button = tk.Button(buttons, text="HOLD TO CLOSE", state="disabled", bg="#166534", fg="white")
        lift_button = tk.Button(buttons, text="HOLD TO LIFT", state="disabled", bg="#1e40af", fg="white")
        if not use_ppo:
            close_button.pack(side="left", padx=5)
            lift_button.pack(side="left", padx=5)
        deliver_button = tk.Button(buttons, text="HOLD TO DELIVER", state="disabled", bg="#6b21a8", fg="white")
        return_button = tk.Button(buttons, text="HOLD TO RETURN", state="disabled", bg="#374151", fg="white")
        for button, direction in ((deliver_button, "deliver"), (return_button, "return")):
            if not use_ppo:
                button.pack(side="left", padx=5)
            button.bind("<ButtonPress-1>", lambda _, b=button, d=direction: press_trip(d, b))
            button.bind("<ButtonRelease-1>", release)
        close_button.bind("<ButtonPress-1>", press_close)
        close_button.bind("<ButtonRelease-1>", release)
        lift_button.bind("<ButtonPress-1>", press_lift)
        lift_button.bind("<ButtonRelease-1>", release)
        tk.Button(root, text="SUPPORT ARM AND COOKIE, THEN RELEASE TORQUE", command=finish).pack(pady=7)
        if not use_ppo:
            root.bind("<Escape>", release)

        def close_window():
            nonlocal auto
            release()
            auto = False
            if engaged:
                status.set("Support the arm and cookie, then release torque.")
            else:
                root.destroy()

        root.protocol("WM_DELETE_WINDOW", close_window)

        def update():
            nonlocal moving, last_tick, feed_time, look_again, lift, stage, opening, open_reason, stuck, pickup
            now = time.monotonic()
            try:
                latest = stream.latest
                if latest is not None:
                    shot = latest[1]
                    if use_ppo and not engaged and not fault:
                        shot, snack, text = survey(ppo_env, wrist_camera, bus.sync_read("Present_Position", num_retry=2), shot)
                        status.set(f"{text} Support the arm in any pose above the plate, then press START.")
                    elif pickup is not None and not pickup.records:
                        shot = pickup.marked  # check the chosen snack before the first motion
                    picture = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shot, cv2.COLOR_BGR2RGB)))
                    image.configure(image=picture)
                    image.image = picture
                shown = webcam.latest if webcam is not None else None
                if shown is not None and shown[0] > feed_time:
                    feed_time = shown[0]
                    show_feed(shown[1])
                elif shown is not None and now - feed_time > 1:
                    no_feed("WEBCAM FEED STOPPED")
                watched = root.focus_displayof() is not None and latest is not None and now - latest[0] <= 0.5
                if auto and not watched:
                    halt("Stopped, because the window or the camera is not active. Press CONTINUE.")
                elif auto and moving and now - last_tick > 0.3:
                    release()  # the stage starts again from the present pose
                elif auto and not moving:
                    try:
                        advance()
                    except Retry as exc:
                        try_again(exc)
                    except ValueError as exc:  # no still image, no free snack here, or no free path
                        print("WAIT:", exc, flush=True)
                        status.set(str(exc))
                        if stage == "pick":
                            stage = "home"
                    now = time.monotonic()
                elif moving:
                    if not auto and (root.focus_displayof() is None or not ctypes.windll.user32.GetAsyncKeyState(1) & 0x8000
                            or now - last_tick > 0.3 or latest is None or now - latest[0] > 0.5):
                        release()
                    elif moving == "align":
                        measured = bus.sync_read("Present_Position", num_retry=2)
                        violations = alignment.check_interval(measured)
                        if violations:
                            (folder / "alignment_stop.json").write_text(json.dumps(measured, indent=2))
                            raise RuntimeError(f"Arm left the checked joint interval: {violations}")
                        alignment.tick(now)
                        if alignment.finished:
                            next_alignment()
                            now = time.monotonic()
                    elif moving == "pick":
                        if len(pickup.records) % 5 == 0:  # an image each 0.5 s shows where a pickup fails
                            cv2.imwrite(str(folder / f"pick_{tries}_{len(pickup.records):03d}.jpg"), latest[1])
                        try:
                            pickup.tick(now, latest)
                        except Retry as exc:
                            try_again(exc)
                        if pickup is not None and pickup.finished:
                            moving, stage = None, "deliver"
                            pos, frame = save("lifted")
                            print("LIFT REACHED", flush=True)
                            lift = SimpleNamespace(start=pickup.start, finished=True, peak_load={})
                            prepare_delivery(pos, frame)
                            now = time.monotonic()
                    elif moving == "close":
                        closing.tick(now)
                        if closing.reason:
                            moving = None
                            close_button.configure(state="disabled")
                            pos, _ = save("closed")
                            if closing.contact or closing.reason == "Closing travel limit":
                                lift_button.configure(state="normal")
                            status.set(f"{closing.reason} | jaw {pos['gripper']:.1f}% | peak load {closing.peak} "
                                       + ("| Verify both jaws hold cookie before LIFT."
                                          if closing.contact or closing.reason == "Closing travel limit" else ""))
                    elif opening is not None:
                        opening.tick(now)
                        if opening.reason and auto:
                            open_reason = opening.reason
                            stuck = 0 if opening.previous["gripper"] >= 90 else stuck + 1
                            if stuck == 3:
                                raise RuntimeError(f"The jaws do not open: {open_reason}.")
                            moving, stage, opening, pickup = None, "open", None, None
                        elif opening.reason:
                            moving = None
                            return_button.configure(state="disabled")
                            status.set(f"{opening.reason} | jaw {opening.previous['gripper']:.1f}% | "
                                       "Support the arm before release.")
                    elif moving == "travel":
                        trip.tick(now)
                        if trip.finished:
                            moving = None
                            route.pop(0)
                            if not route:
                                stage = "pick" if stage == "approach" else stage
                            now = time.monotonic()
                    elif carrier is not None and moving == "deliver":
                        carrier.tick(now, webcam.seen, face_size)
                        status.set(f"{carrier.problem} The arm holds until it sees the face again." if carrier.problem
                                   else "PPO moves to the mouth. Click to stop.")
                        if carrier.finished:
                            end_leg()
                            now = time.monotonic()
                    elif (use_face and moving == "deliver" and leg == 2 and not look_again
                          and (problem := webcam.problem(marker, face_size, now))):
                        release()
                        look_again = True
                        pauses.append(problem)
                        print("PAUSED:", problem, flush=True)
                        status.set(f"{problem} The arm holds. Hold DELIVER to go back and look again, or RETURN.")
                    elif moving in ("deliver", "return"):
                        trip.tick(now)
                        if trip.finished:
                            end_leg()
                            now = time.monotonic()
                    else:
                        lift.tick(now)
                        if lift.finished:
                            moving = None
                            lift_button.configure(state="disabled")
                            pos, frame = save("lifted")
                            print("LIFT REACHED", flush=True)
                            prepare_delivery(pos, frame)
                            now = time.monotonic()
                if correction is not None:
                    trace.append(dict(correction.tick(now), moving=moving))
                last_tick = now
            except Exception as exc:
                stop(exc)
            # Short steps make a fast motion smooth. The jaws keep their old step time.
            root.after(20 if moving in ("pick", "deliver", "return", "travel") and opening is None else 50, update)

        root.after(50, update)
        print("Window ready. Press START." if use_ppo else "Grasp window ready. Capture and hold, then close only with pads aligned.", flush=True)
        root.mainloop()
    finally:
        if stream is not None:
            stream.close()
        if webcam is not None:
            webcam.close()
        if engaged:
            try:
                hold_all()
            except Exception as exc:
                print("Hold failed:", exc, flush=True)
            print("Arm may still have torque. Support it before release.", flush=True)
        if shoulder_speed_previous is not None:
            try:
                bus.write("Goal_Speed", "shoulder_lift", shoulder_speed_previous, normalize=False, num_retry=2)
                print("Shoulder speed restored", shoulder_speed_previous, flush=True)
            except Exception as exc:
                print("Could not restore shoulder speed:", exc, flush=True)
        bus.disconnect(disable_torque=False)
        (folder / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
        if picks:
            (folder / "pickup.json").write_text(json.dumps([row for p in picks for row in p.records]), encoding="utf-8")
        if carrier is not None:
            (folder / "carry.json").write_text(json.dumps(carrier.records), encoding="utf-8")
        (folder / "grasp_result.json").write_text(json.dumps(dict(
            close_reason=closing.reason if closing else None, peak_gripper_load=closing.peak if closing else 0,
            load_contact=closing.contact if closing else False, lift_reached=bool(lift and lift.finished),
            lift_peak_load=lift.peak_load if lift else {},
            alignment_steps=alignment_steps, ppo_grip=picks[-1].reason if picks else None, ppo_misses=sum(p.misses for p in picks),
            marker=None if marker is None else marker.tolist(), camera_difference_mm=camera_difference, face_pauses=pauses,
            delivered=delivered, returned=returned, open_reason=opening.reason if opening else open_reason, tries=tries,
            fault=fault), indent=2), encoding="utf-8")


if __name__ == "__main__":
    reference = Path(sys.argv[sys.argv.index("--reference") + 1]) if "--reference" in sys.argv else None
    run(Path(sys.argv[1]), "--extra-close" in sys.argv, reference, "--lift-only" in sys.argv,
        "--auto-align" in sys.argv, "--marker" in sys.argv,
        "--face" in sys.argv, "--close" in sys.argv, "--ppo" in sys.argv)
