"""Checks of the snack finder and the real-arm PPO pickup with simulated motors. No serial connection."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import mujoco
import numpy as np

import ppo_arm
from find_snack import PLATE_Z, find_snacks, guess_height
from hover_arm import ARM_JOINTS, JointCorrection
from mirror_arm import JAW_CLOSED, JAW_GAP
from ppo_deliver import MOUTH, DeliverEnv
from ppo_jaw import SNACKS, JawEnv
from ppo_live import LiveEnv
from real_ppo import CALIBRATION, wrist_projection

ROOT = Path(__file__).parent
CAMERA = json.loads(CALIBRATION.read_text())["wrist"]
IMAGE = np.zeros((480, 640, 3), np.uint8)
REAL = dict(almond=("ellipsoid", (21, 23), (10, 12), (7.5, 8.5)), cashew=("ellipsoid", (20, 26), (14, 17), (8, 13)),
            cookie=("round", (50, 53), None, (8, 9)))


class SimArm:
    """Motors, jaws and contacts of a JawEnv behind the interface of the real bus."""
    error = np.zeros(2)  # metres from the jaws of the model to the ones in the image
    def __init__(self, seed, snack, radius=0.02):
        self.env = env = JawEnv()
        env.heights = {name: z - 0.005 for name, z in env.heights.items()}  # the real plate is 5 mm below the model
        rng = np.random.default_rng(seed)
        turn, start = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.uniform())
        spot = env.m.body("plate").pos[:2] + rng.uniform(-0.02, 0.02, 2)
        with patch.dict(SNACKS, REAL):
            env.reset(seed=seed, options=dict(snacks=[snack], cookie=spot.tolist(), jaws=[
                start * np.cos(turn), start * np.sin(turn), rng.uniform(0.035, 0.055)]))
        for joint in ("gripper", "gripper_follow"):  # the real jaws start at 94% or more
            env.d.joint(joint).qpos[:] = env.d.ctrl[-1] = max(env.d.ctrl[-1], 0.040)
        self.world, self.calibration = env.bus, {**env.bus.calibration, "gripper": env.bus.calibration["wrist_roll"]}
        zero = dict.fromkeys(ARM_JOINTS, 0.0) | dict(gripper=100.0)
        self.offset = np.rad2deg(wrist_projection(env.m, zero, CAMERA).ctrl[:5])
        self.goal = self.jaw()
        self.squeeze = env.d.ctrl[-1]
        # The plate of the simulation is not at the height of the real one.
        self.plate = env.floor - ppo_arm.FLOOR
        error = rng.normal(0, 0.0015, 2)
        self.first = env.d.xpos[env.base.snack][:2].copy()
        a, c, _ = env.size * 2
        self.snack = dict(center=env.d.xpos[env.base.snack][:2] + error, length=a, width=c, height=guess_height(c),
                          yaw=env.yaw, problem=None, outline=np.array([[[9, 9]], [[20, 9]], [[20, 20]]]))

    def see(self):
        """What the snack finder reports. A lifted snack is nearer to the camera and looks longer."""
        spot = self.env.d.xpos[self.env.base.snack]
        up = max(0, spot[2] - self.env.z0)
        return [dict(self.snack, center=self.snack["center"] + spot[:2] - self.first + [up / 2, up / 2],
                     length=self.snack["length"] * (1 + 8 * up))]

    def holds(self, positions):
        """What the camera check reports."""
        away = self.env.d.xpos[self.env.base.snack] - self.env._tcp()
        return bool(np.linalg.norm(away[:2]) < 0.01 and abs(away[2]) < 0.012)  # not a snack that stays below the jaws

    def jaw(self):
        closed, opened = JAW_GAP
        return (2 * self.env.d.qpos[self.env.base.qadr[-1]] - closed) / (opened - closed) * 100

    def push(self):
        return 112 * (self.goal - self.jaw())

    def sync_read(self, register, normalize=True, num_retry=0):
        if register == "Torque_Enable":
            return dict.fromkeys(self.calibration, 1)
        if register == "Present_Load":
            return {**self.world.sync_read(register), "gripper": float(np.clip(self.push(), -200, 200))}
        return {**dict(zip(ARM_JOINTS, (self.world.measured() - self.offset).tolist())), "gripper": self.jaw()}

    def sync_write(self, register, goals):
        self.world.sync_write(register, {n: goals[n] + o for n, o in zip(ARM_JOINTS, self.offset)})

    def read(self, register, motor, normalize=True, num_retry=0):
        return 200

    def write(self, register, motor, value, normalize=True, num_retry=0):
        assert value >= ppo_arm.JAW_CLOSED, "The screws block the real jaws below 3%."
        self.goal = value

    def advance(self, seconds):
        env, m, d = self.env, self.env.m, self.env.d
        before = np.deg2rad(self.world.q)
        self.world.advance(seconds)
        after, steps = np.deg2rad(self.world.q), round(seconds / m.opt.timestep)
        for s in range(1, steps + 1):
            jaw = d.qpos[env.base.qadr[-1]]
            wanted = jaw + (self.goal - self.jaw()) * 0.004  # 1% of lead presses with 12 N
            fast = 0.066 * 0.037 * max(1, abs(self.goal - self.jaw()) / 0.8) * (10 if self.squeeze < jaw - 0.0003 else 1) * m.opt.timestep
            self.squeeze = np.clip(wanted, self.squeeze - fast, self.squeeze + fast)
            d.ctrl[:] = [*(before + (after - before) * s / steps), self.squeeze]
            mujoco.mj_step(m, d)


class BendingArm(SimArm):
    """The real fingers bend: the motor continues to close, with the load of a free jaw, while the pads stand still."""
    motor = 100.0

    def jaw(self):
        return self.motor

    def push(self):
        return max(90, 112 * (self.motor - self.goal)) if self.goal < self.motor else 0

    def advance(self, seconds):
        fast = 6.6 * max(1, abs(self.goal - self.motor) / 0.8) * seconds  # the speed grows with the lead
        self.motor += np.clip(self.goal - self.motor, -fast, fast)
        env, d = self.env, self.env.d
        before = np.deg2rad(self.world.q)
        self.world.advance(seconds)
        after, steps = np.deg2rad(self.world.q), round(seconds / env.m.opt.timestep)
        for s in range(1, steps + 1):
            pads = max(ppo_arm.gap(self.motor) / 2, d.qpos[env.base.qadr[-1]] - 0.004)
            d.ctrl[:] = [*(before + (after - before) * s / steps), pads]
            mujoco.mj_step(env.m, d)


class StickyArm(BendingArm):
    """The shoulder of ppo_6: it stopped about 3 mm too high, and stayed there with its goal 0.8 to 2.5 degrees higher."""
    stuck = None
    loose = False

    def sync_write(self, register, goals):
        if self.stuck is None and self.env._tcp()[2] - self.plate - ppo_arm.FLOOR < 0.0035:
            self.stuck = self.sync_read("Present_Position")["shoulder_lift"]
        if self.stuck is not None:
            self.loose |= not -3.5 < goals["shoulder_lift"] - self.stuck < -0.2
        held = self.stuck is not None and not self.loose
        super().sync_write(register, goals | dict(shoulder_lift=self.stuck) if held else goals)


def pick_up(seed, snack, tick=0.035, change=None, pause=None, robot=SimArm, during=None):
    """during(arm, pickup) runs at each tick, to push or remove the snack."""
    arm = robot(seed, snack)
    positions = arm.sync_read("Present_Position")
    correction = JointCorrection(arm, positions)
    with (patch.object(ppo_arm, "PLATE_Z", arm.plate), patch.object(ppo_arm, "jaw_error", lambda *_: arm.error),
          patch.object(ppo_arm, "find_snacks", lambda *_: arm.see()),
          patch.object(ppo_arm.PolicyPickup, "holds", lambda self, image, positions: arm.holds(positions))):
        pickup = ppo_arm.PolicyPickup(LiveEnv(), arm, correction, CAMERA, positions, IMAGE)
        if change:
            change(arm)
        now = 0.0
        while not pickup.finished:
            if pause and abs(now - pause) < tick / 2:
                pickup.freeze()
                correction.hold(arm.sync_read("Present_Position"))
                for _ in range(60):
                    correction.tick(now)
                    arm.advance(tick)
                    now += tick
                pickup.resume(arm.sync_read("Present_Position"))
            if during:
                during(arm, pickup)
            pickup.tick(now, (now, IMAGE))
            correction.tick(now)
            arm.advance(tick)
            now += tick
    return arm.env.d.xpos[arm.env.base.snack, 2] - arm.env.z0, now, pickup


class FinderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = JawEnv().m

    def find(self, path):
        path = ROOT / "runs/real/vision" / path
        return find_snacks(cv2.imread(str(path)), json.loads(path.with_suffix(".json").read_text()), self.model, CAMERA)

    def test_cookie_position_and_size(self):
        """The last image of each run is close to the plate, so it is the reference for the first one."""
        for run in ("deliver_4", "marker_2", "face_4", "me_1", "fast_1"):
            (first,), (last,) = self.find(f"grasp/{run}/align_00.png"), self.find(f"grasp/{run}/start.png")
            self.assertLess(np.linalg.norm(first["center"] - last["center"]), 0.003, run)
            for side in ("length", "width"):
                self.assertAlmostEqual(first[side], 0.051, delta=0.002)
            self.assertIsNone(first["problem"])

    def test_nuts(self):
        snacks = self.find("snacks/nuts/00.png")
        free = [s for s in snacks if s["problem"] is None]
        self.assertEqual(len(free), 3)
        for s in free:
            self.assertTrue(0.017 < s["length"] < 0.027 and 0.009 < s["width"] < 0.018)
        self.assertEqual(sum(s["problem"] == "touches another snack" for s in snacks), 2)

    def test_empty_plate(self):
        image = np.full((480, 640, 3), (125, 120, 110), np.uint8)
        positions = json.loads((ROOT / "runs/real/vision/grasp/fast_1/align_00.json").read_text())
        self.assertEqual(find_snacks(image, positions, self.model, CAMERA), [])


class HomeTest(unittest.TestCase):
    """Real images and poses of the folded arm, with the 50 mm cookie on the plate."""
    @classmethod
    def setUpClass(cls):
        from align_pickup import ReferenceAlign
        cls.geometry, cls.env = ReferenceAlign(), LiveEnv()

    def test_goes_from_home_to_the_cookie(self):
        for name in ("hover/20261227_214330/start", "pickup/20261227_212815/view1", "pickup/20261227_212815/view2"):
            path = ROOT / "runs/real/vision" / name
            home = json.loads(path.with_suffix(".json").read_text())
            _, snack, text = ppo_arm.survey(self.env, CAMERA, home, cv2.imread(str(path.with_suffix(".png"))))
            self.assertIsNotNone(snack, text)
            self.assertAlmostEqual(snack["length"], 0.050, delta=0.002)
            goal = ppo_arm.above(self.geometry, home, snack["center"])  # raises if the path is not free
            view = wrist_projection(self.env.m, goal, CAMERA)
            tcp = view.site("tcp").xpos
            self.assertLess(np.linalg.norm(tcp - [*snack["center"], PLATE_Z + ppo_arm.HOVER]), 0.002)
            self.assertIs(ppo_arm.choose([snack], view, goal), snack)  # PPO can start from this pose

    def test_empty_jaws_start_from_a_low_home(self):
        """nut_1: the check held a 50 mm cookie in the empty jaws, and the cookie touched the plate."""
        home = dict(shoulder_pan=39.25, shoulder_lift=-104.66, elbow_flex=76.48, wrist_flex=85.85, wrist_roll=1.19, gripper=95.7)
        ppo_arm.above(self.geometry, home, np.array([0.1257, 0.1891]))
        with self.assertRaises(ValueError):  # 20 degrees lower, the jaws themselves touch the plate
            ppo_arm.above(self.geometry, dict(home, elbow_flex=96.48), np.array([0.1257, 0.1891]))

    def test_goes_to_the_view_from_other_poses(self):
        for name in ("grasp/nut_1/home", "grasp/home_1/home", "grasp/ppo_8/start", "grasp/ppo_8/lifted"):
            here = json.loads((ROOT / "runs/real/vision" / name).with_suffix(".json").read_text())
            self.assertEqual(ppo_arm.way(self.geometry, here, ppo_arm.VIEW)[-1], ppo_arm.VIEW)
        cookie = np.array([0.120, 0.186])
        ppo_arm.above(self.geometry, dict(ppo_arm.VIEW, gripper=95.0), cookie)

    def test_goes_straight_up(self):
        low = json.loads((ROOT / "runs/real/vision/grasp/ppo_8/start.json").read_text())
        before = wrist_projection(self.env.m, low, CAMERA).site("tcp").xpos.copy()
        after = wrist_projection(self.env.m, ppo_arm.above(self.geometry, low), CAMERA).site("tcp").xpos
        self.assertLess(np.linalg.norm((after - before)[:2]), 0.002)
        self.assertAlmostEqual(after[2], PLATE_Z + ppo_arm.HOVER, delta=0.002)


class NutTest(unittest.TestCase):
    """Images of run nut_2, where the jaws closed in front of the cashew."""
    @classmethod
    def setUpClass(cls):
        cls.env, cls.folder = LiveEnv(), ROOT / "runs/real/vision/grasp"

    def load(self, name):
        path = self.folder / name
        return cv2.imread(str(path.with_suffix(".png"))), json.loads(path.with_suffix(".json").read_text())

    def pickup(self, run):
        image, positions = self.load(f"{run}/start")
        return ppo_arm.PolicyPickup(self.env, None, None, CAMERA, positions, image)

    def test_finds_the_real_jaws(self):
        for name, forward in (("ppo_4/lifted", 0.004), ("home_2/lifted", 0.0067), ("nut_2/lifted", 0.008)):
            image, positions = self.load(name)
            error = ppo_arm.jaw_error(image, wrist_projection(self.env.m, positions, CAMERA), CAMERA)
            self.assertLess(np.linalg.norm(error - [0.003, forward]), 0.001, name)
        self.assertIsNone(ppo_arm.jaw_error(IMAGE, wrist_projection(self.env.m, positions, CAMERA), CAMERA))

    def test_only_a_snack_that_moves_with_the_jaws_is_held(self):
        for run, grip, held in (("home_2", "pick_055", True), ("home_1", "pick_045", True), ("nut_2", "pick_065", False)):
            image, positions = self.load(f"{run}/lifted")
            pickup = self.pickup(run)
            pickup.start = positions
            pickup.held = pickup.between(cv2.imread(str(self.folder / run / f"{grip}.jpg")), positions)
            self.assertIsNotNone(pickup.held)
            self.assertEqual(pickup.holds(image, positions), held, run)

    def test_sees_a_nut_in_the_red_light_of_the_jaws(self):
        """nut_3: the nut between the closed jaws was as red as the limit for jaws."""
        pickup = self.pickup("nut_3")
        for name in ("pick_1_065", "pick_2_060", "pick_3_070"):
            image = cv2.imread(str(self.folder / f"nut_3/{name}.jpg"))
            row, column = pickup.between(image, self.load("nut_3/start")[1])
            self.assertLess(np.hypot(row - 243, column - 315), 45, name)

    def test_a_lifted_nut_in_the_shadow_of_the_jaws_is_held(self):
        """nut_3_video: the first grip lifted the cashew 25 mm, but the program called it a miss and dropped it."""
        pickup, positions = self.pickup("nut_3_video"), self.load("nut_3_video/start")[1]
        def shot(number):
            image = cv2.imread(str(next((self.folder / "nut_3_video").glob(f"pick_*_{number}.jpg"))))
            pickup.see_jaws(image, positions)
            return image
        pickup.start, pickup.held = positions, pickup.between(shot("080"), positions)
        self.assertIsNotNone(pickup.held)
        for number, held in (("085", True), ("090", True), ("095", True), ("150", False), ("200", False)):
            self.assertEqual(pickup.holds(shot(number), positions), held, number)

    def test_does_not_change_to_another_nut(self):
        pickup = self.pickup("nut_2")
        self.assertEqual(len(pickup.others), 1)
        image, positions = self.load("nut_2/start")
        other = [dict(pickup.snack, center=pickup.others[0])]
        pickup.poses = [(0.0, positions)]
        before = pickup.spot.copy()
        with patch.object(ppo_arm, "find_snacks", lambda *_: other):
            pickup.look((0.0, image))
        np.testing.assert_array_equal(pickup.spot, before)


class PickupTest(unittest.TestCase):
    def test_lifts(self):
        for snack, least in (("cookie", 4), ("cashew", 3)):
            lifted = 0
            for seed in range(4):
                try:
                    lifted += pick_up(seed, snack)[0] > 0.02
                except RuntimeError as exc:
                    print(snack, seed, exc)
            self.assertGreaterEqual(lifted, least, snack)

    def test_round_snack_does_not_turn_the_wrist(self):
        """In ppo_1 the wrist turned 94 degrees around a round cookie."""
        _, _, pickup = pick_up(1, "cookie")
        self.assertLess(abs(pickup.start["wrist_roll"]), 2)

    def test_bending_fingers_stop_at_the_travel_limit(self):
        """In ppo_2 the motor closed from 55% to 36% on a held cookie, bent the fingers and broke the gripper."""
        for seed in range(3):
            height, _, pickup = pick_up(seed, "cookie", robot=BendingArm)
            self.assertGreater(height, 0.02)
            self.assertGreater(pickup.positions["gripper"], 48)

    def test_pause_and_slow_window(self):
        self.assertGreater(pick_up(1, "cookie", tick=0.05)[0], 0.02)
        self.assertGreater(pick_up(1, "cookie", pause=2.0)[0], 0.02)

    def test_empty_jaws_end_the_try(self):
        """The snack leaves the plate, but the camera still reports the old place."""
        def remove(arm):
            seen = arm.see()
            arm.see, arm.holds = lambda: seen, lambda positions: False
            i = arm.env.base.snack_qadr
            arm.env.d.qpos[i:i + 3] = [0.6, 0.6, 0.1]
        for robot in (SimArm, BendingArm):
            with self.assertRaisesRegex(RuntimeError, "3 misses|did not lift"):
                pick_up(0, "cookie", change=remove, robot=robot)

    def test_stops_when_the_snack_is_gone(self):
        def gone(arm, pickup):
            if len(pickup.records) == 5:
                arm.see = lambda: []
                arm.env.d.qpos[arm.env.base.snack_qadr:arm.env.base.snack_qadr + 2] += 0.3  # somebody takes the snack
        with self.assertRaisesRegex(ppo_arm.Retry, "does not see|misses|did not lift"):
            pick_up(0, "cookie", during=gone)

    def test_waits_for_a_shoulder_that_sticks(self):
        """In ppo_6 the jaws closed 4 mm above the plate and held only the upper edge of the cookie."""
        for seed in range(3):
            low = []

            def watch(arm, pickup):
                if pickup.start is not None and not low:
                    pickup.env._place(pickup.angles)
                    low.append(pickup.env.lowest() - ppo_arm.PLATE_Z)
            self.assertGreater(pick_up(seed, "cookie", robot=StickyArm, during=watch)[0], 0.02)
            self.assertLess(low[0], 0.0025)

    def test_closing_jaws_hide_the_nut(self):
        """nut_3: the jaws hid the nut from 45% on, and the program opened them just before the grip."""
        class HidingArm(BendingArm):
            def see(self):
                return super().see() if self.jaw() > 45 else []
        for seed in range(4):
            lift, _, pickup = pick_up(seed, "cashew", robot=HidingArm)
            self.assertGreater(lift, 0.025)

    def test_real_jaws_are_not_where_the_model_puts_them(self):
        """As in nut_2: the real jaws are 3 mm to the right and 8 mm forward, so the camera sees the snack there."""
        class OffsetArm(BendingArm):
            error = np.array([0.0032, 0.008])
            def see(self):
                shift = self.env.d.body("gripper").xmat.reshape(3, 3)[:2, :2] @ self.error
                return [dict(s, center=s["center"] + shift) for s in super().see()]
        for snack in ("cookie", "cashew"):
            moved = []
            for seed in range(5):
                spots = []
                def watch(arm, pickup):
                    if pickup.start is None:
                        spots.append(arm.env.d.xpos[arm.env.base.snack][:2].copy())
                lift, _, _ = pick_up(seed, snack, robot=OffsetArm, during=watch)
                self.assertGreater(lift, 0.025)
                moved.append(np.linalg.norm(spots[-1] - spots[0]))
            self.assertLess(np.median(moved), 0.005)

    def test_follows_a_pushed_snack(self):
        """In 200 other starts 188 were lifted. In start 1 the push drives the cookie into a finger."""
        lifted = 0
        for robot in (SimArm, BendingArm):
            for seed in range(3):
                state = dict(left=12)

                def push(arm, pickup):  # 2 mm at each tick, 57 mm/s, before the jaws are low
                    if len(pickup.records) > 2 and state["left"]:
                        state["left"] -= 1
                        arm.env.d.qpos[arm.env.base.snack_qadr] += 0.002 * (1 if arm.first[0] < 0.11 else -1)
                try:
                    height, _, pickup = pick_up(seed, "cookie", robot=robot, during=push)
                except RuntimeError:
                    continue
                lifted += height > 0.02
                self.assertGreater(abs(pickup.env.seen[0] - pickup.snack["center"][0]), 0.015)
        self.assertGreaterEqual(lifted, 4)

    def test_tries_again_after_a_drop(self):
        for robot in (SimArm, BendingArm):
            lifted = 0
            for seed in range(3):
                state = dict(dropped=False)

                def drop(arm, pickup):
                    if pickup.start is not None and pickup.height() > 0.016 and not state["dropped"]:
                        state["dropped"] = True
                        i = arm.env.base.snack_qadr
                        arm.env.d.qpos[i:i + 7] = [*arm.first, arm.env.z0, 1, 0, 0, 0]
                        arm.env.d.qvel[:] = 0
                try:
                    height, _, pickup = pick_up(seed, "cookie", robot=robot, during=drop)
                    self.assertTrue(state["dropped"])
                    self.assertGreaterEqual(pickup.misses, 1)
                    lifted += height > 0.02
                except RuntimeError as exc:
                    print(robot.__name__, seed, exc)
            self.assertGreaterEqual(lifted, 2)

    def test_real_images_of_a_held_and_a_free_cookie(self):
        """Images of run ppo_5: the cookie in the raised jaws, and the cookie on the plate."""
        folder = ROOT / "runs/real/vision/grasp/ppo_5"
        lifted, start = (json.loads((folder / f"{n}.json").read_text()) for n in ("lifted", "start"))
        pickup = ppo_arm.PolicyPickup(LiveEnv(), None, None, CAMERA, start, cv2.imread(str(folder / "start.png")))
        pickup.start = lifted
        self.assertTrue(pickup.holds(cv2.imread(str(folder / "lifted.png")), lifted))
        self.assertFalse(pickup.on_plate(cv2.imread(str(folder / "lifted.png")), lifted))
        self.assertTrue(pickup.on_plate(cv2.imread(str(folder / "start.png")), start))

    def test_pads_on_the_plate_are_not_a_grip(self):
        """In simulation a pad caught the plate at 78% open, and the program took it for a nut."""
        self.assertGreater(pick_up(2000, "cashew")[0], 0.02)

    def test_closed_limit_and_narrow_snack(self):
        """The screws keep 8 to 10 mm between the pads, so the motor must never go near 0%."""
        goals, write = [], BendingArm.write
        with patch.object(BendingArm, "write", lambda self, *a, **k: (goals.append(a[2]), write(self, *a, **k))):
            for seed in range(3):
                pick_up(seed, "cashew", robot=BendingArm)
        self.assertGreaterEqual(min(goals), JAW_CLOSED)
        with self.assertRaisesRegex(ValueError, "Too narrow"):
            pick_up(0, "almond")

    def test_refuses_a_far_snack(self):
        with patch.object(SimArm, "jaw", lambda self: 95.0):
            arm = SimArm(0, "cashew")
            arm.snack["center"] = arm.snack["center"] + [0.08, 0]
            positions = arm.sync_read("Present_Position")
            with patch.object(ppo_arm, "PLATE_Z", arm.plate), patch.object(ppo_arm, "find_snacks", lambda *_: arm.see()):
                with self.assertRaisesRegex(ValueError, "Move the jaws .* right"):
                    ppo_arm.PolicyPickup(LiveEnv(), arm, None, CAMERA, positions, IMAGE)


class DeliveryArm:
    """The motors of the delivery simulation behind the interface of the real bus."""
    def __init__(self, seed):
        self.env = DeliverEnv()
        self.env.reset(seed=seed, options=dict(move=False, lost=False))
        self.world, self.calibration = self.env.bus, {**self.env.bus.calibration, "gripper": None}
        zero = dict.fromkeys(ARM_JOINTS, 0.0) | dict(gripper=50.0)
        self.offset = np.rad2deg(wrist_projection(self.env.g.m, zero, CAMERA).ctrl[:5])

    def sync_read(self, register, normalize=True, num_retry=0):
        if register == "Torque_Enable":
            return dict.fromkeys(self.calibration, 1)
        if register == "Present_Load":
            return {**self.world.sync_read(register), "gripper": 0}
        return {**dict(zip(ARM_JOINTS, (self.world.measured() - self.offset).tolist())), "gripper": 50.0}

    def sync_write(self, register, goals):
        self.world.sync_write(register, {n: goals[n] + o for n, o in zip(ARM_JOINTS, self.offset)})


class DeliveryTest(unittest.TestCase):
    def carry(self, seed, face, seconds=45):
        """face(now): what the webcam helper reports. Returns the delivery and the time."""
        arm = DeliveryArm(seed)
        positions = arm.sync_read("Present_Position")
        correction = JointCorrection(arm, positions)
        carrier = ppo_arm.PolicyDelivery(arm, correction, CAMERA, positions, dict(length=0.051, width=0.051, height=0.0085))
        now, self.problems = 0.0, set()
        while not carrier.finished and now < seconds:
            carrier.tick(now, face(now), 100.0)
            self.problems.add(carrier.problem)
            correction.tick(now)
            arm.world.advance(0.035)
            now += 0.035
        angles = arm.world.measured()
        self.assertGreater(carrier.geometry.room(angles), -0.002)
        self.away = np.linalg.norm(carrier.geometry.place(angles) - carrier.geometry.goal)
        return carrier, now, arm

    def test_reaches_a_still_face(self):
        for seed in range(6):
            carrier, now, arm = self.carry(seed, lambda now: (now, MOUTH, 100.0))
            self.assertTrue(carrier.finished)
            self.assertLess(self.away, 0.007)
            raised = dict(arm.sync_read("Present_Position"), shoulder_lift=-24 - 0, shoulder_pan=30)
            self.assertIsInstance(carrier.free_way(arm.sync_read("Present_Position"), raised), bool)

    def test_follows_a_moving_face(self):
        def face(now):
            return now, MOUTH + [0.04 * np.clip((now - 5) / 1.0, 0, 1), 0, 0], 100.0
        for seed in range(6):
            carrier, _, _ = self.carry(seed, face)
            self.assertTrue(carrier.finished)
            self.assertLess(self.away, 0.007)

    def test_holds_without_a_usable_face(self):
        cases = {"lost": lambda now: (min(now, 3.0), MOUTH, 100.0) if now < 8 else (now, MOUTH, 100.0),
                 "side": lambda now: (now, MOUTH + [0.12 * (3 < now < 8), 0, 0], 100.0),
                 "closer": lambda now: (now, MOUTH, 110.0 if 3 < now < 8 else 100.0)}
        for word, face in cases.items():
            carrier, _, _ = self.carry(0, face)
            self.assertTrue(carrier.finished, word)
            self.assertTrue(any(p and word in p for p in self.problems), word)
            times = np.array([r["time"] for r in carrier.records])
            self.assertGreater(np.diff(times).max(), 4)


if __name__ == "__main__":
    unittest.main()
