"""Two PPO networks move the real arm: one picks up a snack, one brings it to the mouth. grasp_arm.py runs them."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from find_snack import PLATE_Z, STRONG, draw, find_snacks, snack_mask
from hover_arm import ARM_JOINTS
from mirror_arm import GRIP_LIMIT, JAW_CLOSED, JAW_GAP, torque_state
from plan_delivery import STANDOFF, check, solve
from ppo_deliver import AREA, LOST, MOUTH, REST as STAY, Deliver
from ppo_jaw import FLOOR, PAD_FLOOR, SPIN, STEP, TICK, TICKS, Actor
from ppo_live import CHECK, LIFT, REOPEN, ROUND, SQUEEZE, SURE, TRIES
from real_ppo import wrist_projection
from test_feed_env import DOWN

NETWORK = Path(__file__).parent / "runs/v25/best.npz"
DELIVERY = Path(__file__).parent / "runs/v24/best.npz"
DECISION = TICKS * TICK  # seconds, the same as in the training
TILT = np.deg2rad(6)  # the training used 4 to 9 degrees
START_RADIUS = 0.030  # metres from the jaw center to the snack; simulation: 59 of 70 almonds, 66 of 70 cookies
VIEW = dict(shoulder_pan=42.0, shoulder_lift=-98.0, elbow_flex=58.0, wrist_flex=88.0, wrist_roll=0.0)  # sees the whole plate
HOVER = 0.050  # metres from the plate to the jaw center, where the arm from home stops and PPO starts
START_HEIGHT = 0.025, 0.070  # metres from the plate to the jaw center
JAW_SPEED = 6.6  # percent of the jaw travel per second, measured
JAW_LEAD = 1.0  # percent between the goal and the measured jaw; a moving jaw has 0.8 and a load of about 90
FREE_LEAD = 1.4  # the same when the jaws are clear of the snack; the load should be near 160 of 200
CLEAR = 4  # percent; the jaws are slow from this opening before they touch the snack
ROOM = 12  # percent, 9 mm; the jaws stay this much wider until the arm is low
STILL = 0.25  # seconds without jaw motion at the full lead: the jaws hold something
WIDER = 0.004  # metres; jaws that stop more than this wider than the snack touch the plate, not the snack
THINNEST = 0.0135  # metres; 1 mm more than the gap at the closed limit
HARD_LOAD = 140  # raw; a free jaw had 128 at most, and the bent fingers of ppo_2 had 140 at 39% open
FAR = 0.060  # metres; a snack that is further from the jaws is out of reach
JUMP = 0.045  # metres from the last position; a snack that is further away is another one
SAME = 0.15  # largest change of the measured length; a held snack looks 1.2 times longer, because it is nearer
LOWER = 0.001  # metres below the height of the training; in ppo_6 the jaws held only the upper edge of the cookie
WIDE = 0.025  # metres; only wider snacks use LOWER, because the pads then rub on the plate below a nut
CENTER = 0.0032, 0.008  # metres right and forward from the jaws of the model to the real ones, if the image does not show them
TIP = np.array([0, 0.0065, -0.0053])  # metres; the front lower edge of the pads in the gripper frame, from the jaw center
STAYS = 12  # pixels; a held snack moved 0 to 3 in the image during the lift of 8 real grips, a lost cashew 23 or more
JAW_RED = 0.85  # part of the red of the jaws in the same image; a snack between them has less
OTHER = 0.010  # metres; a snack this close to the last place of another one is that other one
LATE = 1.5  # seconds; the longest wait of the jaws beside the snack for a shoulder that sticks
LOW = 0.001  # metres; the jaws touch the snack only when they are this close to their lowest height
BESIDE = 0.002  # metres between the snack and both pads together, where the jaws wait for that height
NEAR = 0.006  # metres above the lowest height, where the arm goes down fully before the jaws touch the snack
PATIENCE = 240  # decisions, 25 s for each try; most pickups need 7 to 12 s. Then the arm goes home and looks again
GONE = 30  # decisions, 3 s, without a view of a snack that is not in the jaws
RESTS = 0.010  # metres; a snack this close to the grip point and with its old size is still on the plate
SEEN = 0.3  # smallest visible part of a held snack; the fingers hide some of it
CLOSER = 1.06  # times larger in the webcam image: 50 cm became about 47 cm; the arm holds
REST = 0.6  # seconds without motion after the lift, before the camera image


def gap(percent):
    """Metres between the pads. The fingers bend on a snack, so this is only true for free jaws."""
    return JAW_GAP[0] + percent / 100 * (JAW_GAP[1] - JAW_GAP[0])


class Retry(RuntimeError):
    """The try failed, but the arm is safe. It can go home, look again and start a new try."""


def usable(snacks):
    """The free snacks that the jaws can hold."""
    free = [s for s in snacks if s["problem"] is None]
    if not free:
        raise ValueError("No free snack: " + (", ".join(sorted({s["problem"] for s in snacks})) or "nothing found") + ".")
    free = [s for s in free if s["width"] >= THINNEST]
    if not free:
        raise ValueError(f"Too narrow: the screws keep the jaws open. Use a snack wider than {THINNEST * 1000:.1f} mm.")
    return free


def jaw_error(image, view, camera):
    """Metres right and forward from the jaws of the model to the real ones in the image. None if the tips are not clear.
    The jaws and the camera moved up to 10 mm between runs, so this is measured in each image."""
    red, tips = cv2.erode(snack_mask(image)[2].astype(np.uint8), np.ones((7, 7))), []
    for left in (0, 320):
        half = red[:, left:left + 320]
        if half.sum() < 4000:
            return None
        row = np.flatnonzero(half.sum(1) >= 6)[0]
        tips.append((left + np.flatnonzero(half[row]).mean(), row))
    if abs(tips[0][1] - tips[1][1]) > 50:
        return None
    x, y = cv2.undistortPoints(np.mean(tips, 0).reshape(1, 1, 2), np.array(camera["matrix"]),
                               np.array(camera["distortion"])).ravel()
    cam, jaws = view.cam("wrist_cam"), view.body("gripper").xmat.reshape(3, 3)
    ray = cam.xmat.reshape(3, 3) @ [x, -y, -1] @ jaws
    start = (cam.xpos - view.site("tcp").xpos) @ jaws
    error = (start + ray * (TIP[2] - start[2]) / ray[2] - TIP)[:2]
    return error if np.linalg.norm(error) < 0.020 else None


def survey(env, camera, positions, image):
    """The same as look(), but from any pose that sees the plate, such as the home pose."""
    try:
        snacks = find_snacks(image, positions, env.m, camera)
    except ValueError as exc:
        return image, None, str(exc)
    try:
        free = usable(snacks)
    except ValueError as exc:
        return draw(image, snacks), None, str(exc)
    tcp = wrist_projection(env.m, positions, camera).site("tcp").xpos
    snack = min(free, key=lambda s: np.linalg.norm(s["center"] - tcp[:2]))
    size = f"{snack['length'] * 1000:.0f} x {snack['width'] * 1000:.0f} mm"
    return draw(image, snacks, snack), snack, f"Snack of {size} (green)."


def above(geometry, positions, spot=None):
    """IK pose with the jaws straight down at the hover height. spot: x and y of a snack. Without it, straight up."""
    view = wrist_projection(geometry.m, positions, geometry.camera)
    start = view.ctrl.copy()
    q, xy = start.copy(), view.site("tcp").xpos[:2]
    if spot is not None:
        q[4], xy = -np.pi / 2, spot
    goal = solve(geometry, q, np.array([*xy, PLATE_Z + HOVER]), np.pi / 2 - TILT)
    if spot is not None:  # the long way from home, where the arm can rest at a joint limit; the way up is as short as the lift of PPO
        mujoco.mj_forward(geometry.m, geometry.env.d)
        # Only the calibrated model: from home it measures the 50 mm cookie as 49 mm. The jaws are empty.
        check(geometry, start, goal, geometry.env.d.site("feed").xpos.copy(), True, STANDOFF, empty=True)
    return dict(positions, **{n: positions[n] + float(np.rad2deg(goal[i] - start[i])) for i, n in enumerate(ARM_JOINTS)})


def way(geometry, positions, goal):
    """Poses from any pose to the goal without contact: straight, or first up and back."""
    mujoco.mj_forward(geometry.m, geometry.env.d)
    face = geometry.env.d.site("feed").xpos.copy()
    for poses in ([goal], [dict(goal, shoulder_pan=positions["shoulder_pan"]), goal]):
        points = [wrist_projection(geometry.m, dict(p, gripper=positions["gripper"]), geometry.camera).ctrl.copy()
                  for p in (positions, *poses)]
        try:
            for a, b in zip(points, points[1:]):
                check(geometry, a, b, face, True, STANDOFF, empty=True)
            return poses
        except ValueError as exc:
            reason = exc
    raise ValueError(f"No free way from here. Support the arm, release torque and lift it a little. {reason}")


def choose(snacks, view, positions):
    """The free snack nearest to the jaw center, if the pickup can start from this pose."""
    tcp = view.site("tcp").xpos
    down = -view.body("gripper").xmat.reshape(3, 3)[:, 2]
    if positions["gripper"] < 90:
        raise ValueError("Open the jaws.")
    if down @ DOWN < np.cos(np.deg2rad(15)):
        raise ValueError("Aim the jaws straight down.")
    if abs(positions["wrist_roll"]) > 30:
        raise ValueError("Turn the wrist to the middle.")
    if not START_HEIGHT[0] <= tcp[2] - PLATE_Z <= START_HEIGHT[1]:
        raise ValueError(f"The jaws are {(tcp[2] - PLATE_Z) * 1000:.0f} mm above the plate. Use 30 to 60 mm.")
    best = min(usable(snacks), key=lambda s: np.linalg.norm(s["center"] - tcp[:2]))
    offset = best["center"] - tcp[:2]
    if np.linalg.norm(offset) > START_RADIUS:
        right, away = np.round(offset * 1000).astype(int)
        raise ValueError(f"Move the jaws {abs(right)} mm {'right' if right > 0 else 'left'} and "
                         f"{abs(away)} mm {'away from you' if away > 0 else 'toward you'}.")
    return best


def look(env, camera, positions, image):
    """The marked image, the chosen snack or None, and a text for the window."""
    snacks = find_snacks(image, positions, env.m, camera)
    try:
        snack = choose(snacks, wrist_projection(env.m, positions, camera), positions)
    except ValueError as exc:
        return draw(image, snacks), None, str(exc)
    size = f"{snack['length'] * 1000:.0f} x {snack['width'] * 1000:.0f} mm"
    return draw(image, snacks, snack), snack, f"Snack of {size} (green)."


class PolicyPickup:
    def __init__(self, env, bus, correction, camera, positions, image, network=NETWORK):
        self.env, self.bus, self.correction, self.actor = env, bus, correction, Actor(network)
        self.camera = camera
        self.marked, self.snack, self.text = look(env, camera, positions, image)
        if self.snack is None:
            raise ValueError(self.text)
        snack, view = self.snack, wrist_projection(env.m, positions, camera)
        tcp = view.site("tcp").xpos.copy()
        # Motor angles plus this offset are the corrected arm angles of the simulation.
        self.offset = np.rad2deg(view.ctrl[:5]) - [positions[n] for n in ARM_JOINTS]
        env.d.qpos[:] = view.qpos
        radial = (tcp - view.joint("shoulder_pan").xanchor) * [1, 1, 0]
        env.axis = DOWN * np.cos(TILT) + radial / np.linalg.norm(radial) * np.sin(TILT)
        plate = PLATE_Z - (LOWER if snack["width"] > WIDE else 0)
        env.floor, env.pad_floor = plate + FLOOR, plate + PAD_FLOOR
        self.waits = None  # the time when the jaws began to wait beside the snack
        self.spot = snack["center"]  # where the camera sees the snack
        self.others = [s["center"] for s in find_snacks(image, positions, env.m, camera)
                       if np.linalg.norm(s["center"] - self.spot) > OTHER]
        inside = cv2.drawContours(np.zeros(image.shape[:2], np.uint8), [snack["outline"]], -1, 1, -1) > 0
        # The plate between closed jaws gets a red light of 8 to 16. A nut has 40 or more, a cookie about 30.
        self.warmth = np.median(snack_mask(image)[1][inside]) / 2
        self.errors, self.held = [], None  # held: the place of the snack in the image at the grip
        self.see_jaws(image, positions)
        env.seen = np.array([*self.aim(positions), env.floor])
        env.size_seen = np.array([snack["length"], snack["width"], snack["height"]]) / 2
        env.yaw, env.yaw_error = snack["yaw"], 0.0
        env.stop = SimpleNamespace(hold=None)
        env.bus = SimpleNamespace(measured=lambda: self.angles)
        env.correction = SimpleNamespace(target={})
        env.decisions, env.last_action = 0, np.zeros(5)
        env.age = 0  # decisions since the camera saw the snack
        self.misses, self.lost, self.armed = 0, 0, True
        self.blind = 0  # looks in a row that did not find the snack
        self.poses = []  # the last times and poses, to find the one that belongs to an image
        self.start = None  # the pose at the grip
        self.arrived = None  # the time at the end of the lift
        self.reason, self.finished, self.records = None, False, []
        self.resume(positions)

    def resume(self, positions):
        """Continue from the measured pose, also after a pause."""
        self.read(positions)
        self.env.command = self.angles.copy()
        self.delta, self.began, self.last = np.zeros(5), None, None
        self.jaw = positions["gripper"]
        self.moved = None  # the last time and position at which the jaws moved

    def read(self, positions):
        self.positions = positions
        self.angles = np.array([positions[n] for n in ARM_JOINTS]) + self.offset
        # The simulation knows the opening of one jaw in metres.
        self.env.d.qpos[self.env.base.qadr[-1]] = gap(positions["gripper"]) / 2

    def height(self):
        return self.env._place(self.angles)[2] - self.env.floor

    def above(self):
        """Metres that the measured jaws can still go down, until the jaw center or the lower pad is at its limit."""
        env, center = self.env, self.height()
        return min(center, env.lowest() - env.pad_floor)

    def freeze(self):
        """Stop the jaws. A grip keeps its pressure."""
        if self.start is None:
            self.bus.write("Goal_Position", "gripper", max(JAW_CLOSED, self.positions["gripper"]), num_retry=2)

    def pose_at(self, moment):
        return min(self.poses, key=lambda p: abs(p[0] - moment))[1]

    def aim(self, positions):
        """The goal for the jaw center of the model, so that the real jaws are around the snack."""
        jaws = wrist_projection(self.env.m, positions, self.camera).body("gripper").xmat.reshape(3, 3)
        return self.spot - jaws[:2, :2] @ (np.median(self.errors, axis=0) if self.errors else CENTER)

    def see_jaws(self, image, positions):
        error = jaw_error(image, wrist_projection(self.env.m, positions, self.camera), self.camera)
        if error is not None:
            self.errors = [*self.errors[-6:], error]

    def look(self, image):
        """Give PPO the newest position of the snack on the plate."""
        env, best = self.env, None
        self.see_jaws(image[1], self.pose_at(image[0]))
        for snack in find_snacks(image[1], self.pose_at(image[0]), env.m, self.camera):
            if any(np.linalg.norm(snack["center"] - o) < OTHER for o in self.others):
                continue
            away = np.linalg.norm(snack["center"] - self.spot)
            if (snack["problem"] != "touches another snack" and away < JUMP
                    and abs(snack["length"] / self.snack["length"] - 1) < SAME and (best is None or away < best[0])):
                best = away, snack
        # Low jaws hide the snack and color it red. That is normal, so only a higher arm counts the looks.
        env.age, self.blind = env.age + 1, 0 if self.height() < NEAR else self.blind + 1
        if best:
            env.age, self.blind, self.spot, env.yaw = 0, 0, best[1]["center"], best[1]["yaw"]
            env.seen[:2] = self.aim(self.pose_at(image[0]))
        elif self.blind >= GONE:
            raise Retry("The camera does not see the snack.")

    def on_plate(self, image, positions):
        """The snack is still at the grip point with its old size, so the jaws did not lift it."""
        return any(np.linalg.norm(snack["center"] - self.spot) < RESTS
                   and abs(snack["length"] / self.snack["length"] - 1) < SAME / 2
                   for snack in find_snacks(image, positions, self.env.m, self.camera))

    def check(self, image):
        """After a miss, unlock the jaws. PPO then opens them and tries again."""
        shot, positions = image[1], self.pose_at(image[0])
        self.lost = 0 if self.holds(shot, positions) and not self.on_plate(shot, positions) else self.lost + 1
        if self.lost < SURE:
            return
        self.misses, self.lost, self.start, self.armed, self.moved = self.misses + 1, 0, None, False, None
        self.held = None
        self.env.stop.hold, self.env.decisions = None, 0  # each try gets the full time
        print(f"Miss {self.misses}.", flush=True)
        if self.misses >= TRIES:  # the position can be wrong, so take a new look from home
            raise Retry(f"{TRIES} misses in one place.")

    def decide(self, image):
        env = self.env
        env.command = env.command + self.delta
        env.correction.target = {n: self.correction.target[n] + o for n, o in zip(ARM_JOINTS, self.offset)}
        if self.start is None:
            self.look(image)
        elif self.held is None and self.height() < NEAR:  # the first image after the grip, before the lift
            env.age += 1
            self.held = self.between(image[1], self.pose_at(image[0]))
        elif self.height() > CHECK:
            env.age += 1
            self.check(image)
        else:
            env.age += 1
        obs = env._obs()
        action = self.actor(obs)
        if self.snack["length"] < ROUND * self.snack["width"]:
            action = action * [1, 1, 1, 1, 0]
        if env.decisions >= PATIENCE:
            raise Retry(f"PPO did not lift a snack in {PATIENCE * DECISION:.0f} s.")
        if np.linalg.norm(obs[:2] * 0.015) > FAR:
            raise Retry("The jaws moved away from the snack.")
        if self.start is None and self.armed and self.positions["gripper"] < self.beside() and self.height() < NEAR:
            action = np.r_[0, 0, -1, action[3:]]  # stay here and down: the jaws are around the snack, and a move would drag it
        self.delta = env._move(STEP * action[:3], SPIN * action[4])
        env.decisions += 1
        env.last_action = self.action = action
        self.records.append(dict(obs=obs.tolist(), action=action.tolist(), jaw=self.positions["gripper"],
                                 seen=env.seen[:2].tolist(), age=env.age, misses=self.misses,
                                 height=float(self.height())))

    def limit(self):
        """The smallest jaw opening in percent for this snack. The real fingers bend, so the motor does not feel a grip."""
        self.env._place(self.angles)
        jaw = self.env.ik.body("gripper").xmat.reshape(3, 3)[:, 0]
        turn = self.snack["yaw"] - np.arctan2(jaw[1], jaw[0])
        across = np.hypot(self.snack["length"] * np.cos(turn), self.snack["width"] * np.sin(turn))
        return max(JAW_CLOSED, (across - SQUEEZE - JAW_GAP[0]) / (JAW_GAP[1] - JAW_GAP[0]) * 100)

    def beside(self):
        """The jaw opening in percent just before the pads touch the snack."""
        return self.limit() + (SQUEEZE + BESIDE) / (JAW_GAP[1] - JAW_GAP[0]) * 100

    def close(self, now, dt):
        """Follow the jaw speed that PPO wants. Latch at the travel limit, or when the jaws push and do not move."""
        jaw = self.positions["gripper"]
        load = abs(self.bus.sync_read("Present_Load", normalize=False, num_retry=2)["gripper"])
        closing = jaw > self.jaw  # after a jump of the jaws the load can point the other way
        free = jaw > self.beside() + CLEAR
        lead, speed = (FREE_LEAD, 2 * JAW_SPEED) if free else (JAW_LEAD, JAW_SPEED)
        self.jaw = float(np.clip(self.jaw + speed * self.action[3] * dt, max(0, jaw - lead), min(100, jaw + lead)))
        if self.height() > NEAR and self.beside() < jaw < self.beside() + ROOM:
            self.jaw = max(self.jaw, jaw)  # above the snack, narrow jaws would land on it
        pushing = jaw - self.jaw > 0.8 * lead
        if not pushing or self.moved is None or abs(jaw - self.moved[1]) > 0.1:
            self.moved = now, jaw
        limit = self.limit()
        if not self.beside() - 2 < jaw < self.beside():
            self.waits = None
        elif self.above() > LOW:  # the shoulder sticks and arrives late
            self.waits = now if self.waits is None else self.waits
            if now - self.waits < LATE:
                self.jaw, self.moved = max(self.jaw, jaw), (now, jaw)
        self.armed |= bool(gap(jaw) > gap(limit) + 2 * REOPEN)  # after a miss the jaws must open first
        pushed = (closing and not free and load >= HARD_LOAD) or now - self.moved[0] >= STILL
        if self.armed and jaw <= limit + 0.4:  # the motor stops short of its goal; the camera checks the grip after the lift
            self.jaw, self.start = jaw, self.positions.copy()
            self.env.stop.hold = True
            self.reason = f"Travel limit at {jaw:.1f}%, load {load}"
            print(self.reason, flush=True)
        elif pushed and gap(jaw) > self.snack["length"] + WIDER:
            self.jaw, self.moved = jaw, None  # release the pressure and let PPO continue
        elif pushed:
            self.jaw = max(limit, jaw - JAW_LEAD)  # keep the pressure during the lift
            self.start = self.positions.copy()
            self.env.stop.hold = True
            self.reason = f"Grip at {jaw:.1f}%, load {load}"
            print(self.reason, flush=True)
        self.jaw = max(self.jaw, min(limit, jaw + JAW_LEAD), JAW_CLOSED)  # below the limit, always open
        self.bus.write("Goal_Position", "gripper", self.jaw, num_retry=2)

    def tick(self, now, image):
        """image: time and wrist camera picture."""
        if any(v != 1 for v in torque_state(self.bus).values()):
            raise RuntimeError("Motor torque changed.")
        if not 0 < self.bus.read("Torque_Limit", "gripper", normalize=False, num_retry=2) <= GRIP_LIMIT:
            raise RuntimeError("Gripper torque limit invalid.")
        self.read(self.bus.sync_read("Present_Position", num_retry=2))
        self.poses = [*self.poses[-15:], (now, self.positions)]
        if self.arrived is None and self.start is not None and self.height() >= LIFT and self.lost == 0:
            self.arrived = now
            self.correction.hold(self.positions)
        if self.arrived is not None:
            self.finished = now - self.arrived >= REST
            return
        if self.began is None or now - self.began >= DECISION:
            self.decide(image)
            self.began = now
        dt, self.last = 0 if self.last is None else min(now - self.last, 0.1), now
        part = min(1, (now - self.began + TICK) / DECISION)  # the target of the next window tick
        self.correction.target.update(zip(ARM_JOINTS, (self.env.command + self.delta * part - self.offset).tolist()))
        self.correction.rate.update(zip(ARM_JOINTS, (self.delta / DECISION).tolist()))
        if self.start is None:
            self.close(now, dt)

    def between(self, image, positions):
        """The place in the image of a warm object of the right size between the jaws, or None."""
        view = wrist_projection(self.env.m, positions, self.camera)
        cam, jaws = view.cam("wrist_cam"), view.body("gripper").xmat.reshape(3, 3)
        error = np.median(self.errors, axis=0) if self.errors else CENTER
        point = (view.site("tcp").xpos + jaws[:, :2] @ error - cam.xpos) @ cam.xmat.reshape(3, 3) * [1, -1, -1]
        matrix = np.array(self.camera["matrix"])
        pixel = cv2.projectPoints(point[None], np.zeros(3), np.zeros(3), matrix,
                                  np.array(self.camera["distortion"]))[0].ravel()
        expected = np.pi / 4 * self.snack["length"] * self.snack["width"] * (matrix[0, 0] / point[2]) ** 2
        _, warm, jaws = snack_mask(image)
        red = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2LAB)[..., 1].astype(int) - 128
        # A lifted nut is in the shadow of the jaws and has nearly their color, but only 0.6 to 0.75 of their red.
        limit = JAW_RED * np.median(red[(jaws > 0) & (red > 25)]) if np.any((jaws > 0) & (red > 25)) else 128
        mask = ((warm > self.warmth) & (red < limit)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))  # without the red edges of the jaws
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            near = cv2.pointPolygonTest(contour, tuple(map(float, pixel)), True) > -15
            if near and cv2.contourArea(contour) > SEEN * expected:
                inside = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1) > 0
                if warm[inside].mean() > STRONG:
                    return np.argwhere(inside).mean(0)
        return None

    def holds(self, image, positions):
        """The jaws are still apart, and the snack between them moves with them: it stays at its place in the image."""
        if self.start["gripper"] - positions["gripper"] > JAW_LEAD - 0.2:  # nothing stops the jaws before their goal
            return False
        place = self.between(image, positions)
        return place is not None and (self.held is None or bool(np.linalg.norm(place - self.held) < STAYS))


class PolicyDelivery:
    """PPO moves the held snack to the mouth and follows a face that moves."""
    def __init__(self, bus, correction, camera, positions, size, network=DELIVERY):
        self.bus, self.correction, self.actor, self.geometry = bus, correction, Actor(network), Deliver()
        g = self.geometry
        view = wrist_projection(g.m, positions, camera)
        self.offset = np.rad2deg(view.ctrl[:5]) - [positions[n] for n in ARM_JOINTS]
        g.hold([size["length"] / 2, size["width"] / 2, size["height"] / 2], gap(positions["gripper"]) / 2)
        self.gripper, self.finished, self.records, self.problem = positions["gripper"], False, [], None
        self.resume(positions)

    def resume(self, positions):
        self.command = np.array([positions[n] for n in ARM_JOINTS]) + self.offset
        self.delta, self.last, self.began, self.rest = np.zeros(5), np.zeros(5), None, 0

    def free_way(self, positions, goal):
        """The arm can go straight from here to this pose. PPO can stop anywhere, so the way back is not planned."""
        here, there = (np.array([p[n] for n in ARM_JOINTS]) + self.offset for p in (positions, goal))
        least = min(0, self.geometry.room(here)) - 1e-4
        return all(self.geometry.room(here + t * (there - here)) >= least for t in np.linspace(0, 1, 60))

    def decide(self, now, angles, face, size):
        g = self.geometry
        self.command = self.command + self.delta
        self.delta = np.zeros(5)
        age = 99 if face is None else int((now - face[0]) / DECISION)
        self.problem = None
        if age >= LOST:
            self.problem = "The webcam lost the face."
        elif np.any(abs(face[1] - MOUTH) > AREA + 0.005):
            self.problem = "The face is too far to the side, too high or too low."
        elif face[2] > CLOSER * size:
            self.problem = "The face came closer."
        if self.problem:
            self.rest = 0
            return
        g.aim(face[1])
        errors = np.array([self.correction.target[n] + o for n, o in zip(ARM_JOINTS, self.offset)]) - angles
        obs = g.look(angles, g.goal, errors, self.last, age)
        action = self.actor(obs)
        self.delta = g.move(self.command, action, angles, abs(errors).max())
        self.last = action
        self.rest = self.rest + 1 if g.arrived(angles) else 0
        self.records.append(dict(time=now, obs=obs.tolist(), action=action.tolist(), mouth=face[1].tolist(),
                                 jaws=g.place(angles).tolist(), refused=bool(g.refused)))

    def tick(self, now, face, size):
        """face: time, mouth position and size from the webcam. size: the face size at the start."""
        if any(v != 1 for v in torque_state(self.bus).values()):
            raise RuntimeError("Motor torque changed.")
        positions = self.bus.sync_read("Present_Position", num_retry=2)
        if abs(positions["gripper"] - self.gripper) > 1:
            raise RuntimeError("Unexpected gripper movement.")
        if self.finished:
            return
        if self.began is None or now - self.began >= DECISION:
            self.decide(now, np.array([positions[n] for n in ARM_JOINTS]) + self.offset, face, size)
            self.began = now
            if self.rest >= STAY:
                self.finished, self.delta = True, np.zeros(5)
        part = min(1, (now - self.began + TICK) / DECISION)
        self.correction.target.update(zip(ARM_JOINTS, (self.command + self.delta * part - self.offset).tolist()))
        self.correction.rate.update(zip(ARM_JOINTS, (self.delta / DECISION).tolist()))
