"""PPO chooses small jaw movements for the pickup. IK and the real JointCorrection execute them.

Train:    .venv/Scripts/python.exe ppo_jaw.py --train runs/v20
Compare:  .venv/Scripts/python.exe ppo_jaw.py --compare runs/v20
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np

from feed_env import FeedEnv, cookie_model
from grip_stop import GripStop
from hover_arm import ARM_JOINTS, JointCorrection
from test_feed_env import DOWN, solve_ik

TICKS, TICK = 3, 0.035  # one decision is three ticks of the real window loop, about 0.1 s
STEP = 0.004  # metres per decision, 40 mm/s
JAW_STEP = 0.066 * 0.042 * TICKS * TICK  # metres per jaw; the real jaws moved 6.6% per second
FASTEST = np.array([25, 10, 10, 25])  # degrees per second; the shoulder and elbow carry the arm
FLOOR = 0.007  # metres from the plate to the jaw center; the pads hold a thin nut, and lower they rub on the plate
LIFT = 0.020
DECISIONS = 300  # 32 s; the jaws need 12 s to close from 80 mm to an almond
PAD_FLOOR = 0.0017  # metres from the plate to the lowest pad edge
SPIN = 25 * TICKS * TICK  # degrees of wrist roll per decision
TURN = 88  # degrees of wrist roll to each side; enough for every snack, and it protects the camera cable
# Shape and range of length, width and height in millimetres. Typical sizes, not measured on the real snacks.
SNACKS = dict(cookie=("round", (40, 65), None, (6, 14)), oreo=("round", (43, 47), None, (8, 12)),
              almond=("ellipsoid", (16, 25), (9, 14), (6, 10)), hazelnut=("ellipsoid", (14, 18), (13, 16), (13, 16)),
              walnut=("ellipsoid", (24, 34), (18, 26), (10, 15)), cashew=("ellipsoid", (20, 28), (12, 17), (8, 13)))
UNSEEN = dict(square_cookie=("box", (35, 55), (30, 45), (6, 12)), peanut=("capsule", (25, 40), (11, 15), None))
SHAPES = dict(round=mujoco.mjtGeom.mjGEOM_CYLINDER, ellipsoid=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
              box=mujoco.mjtGeom.mjGEOM_BOX, capsule=mujoco.mjtGeom.mjGEOM_CAPSULE)
CONTACT = 0.005, 1
LIGHTEST = 0.005  # kg; the contact of a lighter object is too soft in MuJoCo
BLOCKED = 1.5  # degrees between the motor and the simulated joint: the arm pushes on something


class SimBus:
    """The friction model of test_joint_correction.py, with a motor lag for each episode."""
    def __init__(self, q, lag, band):
        self.q, self.goal, self.lag = np.array(q, float), np.array(q, float), lag
        self.low = np.array([-0.8, -band, -band, -0.8, -0.8])
        self.high = np.array([0.8, 0.2, 0.2, 0.8, 0.8])
        self.calibration = {n: SimpleNamespace(range_min=0, range_max=4095) for n in ARM_JOINTS}

    def measured(self):
        return np.round(self.q * 4095 / 360) * 360 / 4095

    def sync_read(self, register, **_):
        values = self.measured() if register == "Present_Position" else 45 * (self.goal - self.q)
        return dict(zip(ARM_JOINTS, values.tolist()))

    def sync_write(self, register, goals):
        self.goal = np.array([goals[n] for n in ARM_JOINTS])

    def advance(self, seconds):
        gap = self.goal - self.q
        slide = np.minimum(gap - self.low, 0) + np.maximum(gap - self.high, 0)
        self.q += slide * (1 - np.exp(-seconds / self.lag))


class JawEnv(gym.Env):
    def __init__(self):
        self.base = FeedEnv(model=cookie_model(50, 8.5, "remeasured"))
        self.m, self.d = self.base.m, self.base.d
        m = self.m
        m.opt.timestep = 0.0025  # at 5 ms the grip on a small cookie can become unstable
        m.body_gravcomp[self.base.robot] = 1  # the friction model already contains the weight of the arm
        self.ik = mujoco.MjData(m)
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.geom = m.geom("snack").id
        self.pads = [m.geom(n).id for n in ("left_pad", "right_pad")]
        m.geom_sameframe[self.geom] = 0  # the peanut lies on its side, so its geom turns in the body
        m.geom_condim[self.geom] = 6  # rolling friction, or a hazelnut rolls forever
        for g in (self.geom, *self.pads):  # hard contact; with the default the jaws sink 5 mm into a nut
            m.geom_solref[g], m.geom_solimp[g, :2] = CONTACT, (0.95, 0.99)
        m.actuator_ctrlrange[m.actuator("gripper").id, 0] -= 0.004  # the goal must pass a thin snack to press on it
        near = {m.body(n).id for n in ("gripper", "left_jaw", "right_jaw", "desk", "plate", "snack")}
        for g in range(m.ngeom):  # the person, the floor and the upper arm cannot touch anything during a pickup
            if m.geom_bodyid[g] not in near:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
        self.heights = {n: m.body(n).pos[2].copy() for n in ("desk", "plate")}
        self.top = m.geom("plate").size[1] + m.geom("plate").pos[2]
        self.limit = DECISIONS
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self.observation_space = gym.spaces.Box(-5, 5, (21,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, m, d, base = self.np_random, self.m, self.d, self.base
        options = options or {}
        names = options.get("snacks", list(SNACKS))
        self.snack = names[rng.integers(len(names))]
        self._shape(rng)
        half = self.size[2]
        lower = rng.uniform(-0.003, 0.003)
        for name, z in self.heights.items():
            m.body(name).pos[2] = z + lower
        plate = m.body("plate").pos[2] + self.top
        radius, angle = 0.030 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        cookie = np.array([*m.body("plate").pos[:2], plate + half + 0.0005])
        cookie[:2] += radius * np.cos(angle), radius * np.sin(angle)
        # The camera error stays the same during one pickup.
        error = rng.normal(0, rng.uniform(0.001, 0.003), 3).clip(-0.006, 0.006)
        error[2] = rng.uniform(-0.002, 0.002)
        lag, band = rng.uniform(0.05, 0.20), rng.uniform(1.8, 2.6)
        radius, angle = 0.015 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        start = np.array([cookie[0] + radius * np.cos(angle), cookie[1] + radius * np.sin(angle),
                          plate + rng.uniform(0.030, 0.055)])
        self.size_seen = self.size + rng.normal(0, 0.00075, 3).clip(-0.0015, 0.0015)  # half sizes
        self.yaw, self.yaw_error = rng.uniform(-np.pi, np.pi), rng.normal(0, np.deg2rad(5))
        tilt, opening = np.deg2rad(rng.uniform(4, 9)), rng.uniform(0.038, 0.042)
        if "cookie" in options:  # a saved real start: cookie x and y, and the jaw center relative to the cookie on the plate
            cookie[:2] = options["cookie"]
            start = [*cookie[:2], plate] + np.array(options["jaws"])
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        radial = (start - d.joint("shoulder_pan").xanchor) * [1, 1, 0]
        self.axis = DOWN * np.cos(tilt) + radial / np.linalg.norm(radial) * np.sin(tilt)
        q = np.array([0.75, 0.0, 0.05, 1.4, -np.pi / 2])
        for _ in range(3):
            q = solve_ik(base, self.ik, q, start, self.axis, iters=60, tol=3e-4)
            q[4] = -np.pi / 2
        d.qpos[base.qadr] = d.ctrl[:] = [*q, opening]
        d.joint("gripper_follow").qpos[:] = opening
        d.qpos[base.snack_qadr:base.snack_qadr + 3] = cookie
        d.qpos[base.snack_qadr + 3:base.snack_qadr + 7] = np.cos(self.yaw / 2), 0, 0, np.sin(self.yaw / 2)
        mujoco.mj_step(m, d, 40)
        base.grip_stop = self.stop = GripStop(m)
        base.grasp_history.clear()
        self.z0 = d.xpos[base.snack, 2]
        self.xy0 = d.xpos[base.snack, :2].copy()
        self.floor = plate + error[2] + FLOOR
        self.pad_floor = plate + error[2] + PAD_FLOOR
        self.seen = np.array([*(cookie[:2] + error[:2]), self.floor])  # the target for the jaw center
        self.command = np.rad2deg(q)
        self.bus = SimBus(self.command, lag, band)
        self.correction = JointCorrection(self.bus, self.bus.sync_read("Present_Position"))
        self.now, self.decisions, self.last_action = 0.0, 0, np.zeros(5)
        self.was_held = False
        self.phi = self._potential()
        return self._obs(), {}

    def _shape(self, rng):
        """Give the snack body a random size, weight and friction."""
        m, g, b = self.m, self.geom, self.base.snack
        shape, *ranges = {**SNACKS, **UNSEEN}[self.snack]
        length, width, height = (r and rng.uniform(*r) / 2000 for r in ranges)
        width = width or length
        height = height or width
        self.size = np.array([max(length, width), min(length, width), height])  # half sizes in metres
        self.shape = shape
        a, c, h = self.size
        box = np.array([a, c, h])
        m.geom_type[g] = SHAPES[shape]
        m.geom_quat[g] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0] if shape == "capsule" else [1, 0, 0, 0]
        m.geom_size[g] = dict(round=[a, h, 0], capsule=[c, a - c, 0]).get(shape, box)
        m.geom_aabb[g] = [0, 0, 0, *(np.array([c, c, a]) if shape == "capsule" else box)]
        m.geom_rbound[g] = np.linalg.norm(box)
        volume = 8 * a * c * h * dict(round=np.pi / 4, ellipsoid=np.pi / 6, box=1, capsule=np.pi / 5)[shape]
        mass = max(volume * rng.uniform(400, 1000), LIGHTEST)
        m.body_mass[b] = mass
        m.body_inertia[b] = np.maximum(mass / 5 * np.array([c * c + h * h, a * a + h * h, a * a + c * c]), 3e-7)
        mujoco.mj_setConst(m, self.ik)  # MuJoCo takes the contact stiffness from constants of the old weight
        slide = rng.uniform(0.5, 1.0)
        for geom in (g, *self.pads):
            m.geom_friction[geom] = slide, 0.005, rng.uniform(0.0002, 0.0006)

    def _reach(self, jaw_axis):
        """Half width of the snack along the closing direction of the jaws."""
        a, c, _ = self.size
        d = self.d
        turn = d.xmat[self.base.snack].reshape(3, 3)
        x, y = abs(turn[:, 0] @ jaw_axis), abs(turn[:, 1] @ jaw_axis)
        return {"box": a * x + c * y, "capsule": (a - c) * x + c}.get(self.shape, np.hypot(a * x, c * y))

    def _place(self, angles):
        """Jaw center and jacobian for these arm angles (degrees)."""
        opening = self.d.qpos[self.base.qadr[-1]]
        self.ik.qpos[self.base.qadr] = [*np.deg2rad(angles), opening]
        self.ik.joint("gripper_follow").qpos[:] = opening
        mujoco.mj_kinematics(self.m, self.ik)
        mujoco.mj_comPos(self.m, self.ik)
        return self.ik.site("tcp").xpos.copy()

    def lowest(self):
        """Height of the lowest pad edge after _place. With turned and open jaws one pad is lower than the other."""
        return min(self.ik.geom_xpos[g][2] - abs(self.ik.geom_xmat[g].reshape(3, 3)[2]) @ self.m.geom_size[g]
                   for g in self.pads)

    def _move(self, wish, spin=0.0):
        """Joint steps (degrees) that move the jaw center by this many metres and keep it upright."""
        tcp = self._place(self.command)
        wish = np.array(wish)
        wish[2] = max(wish[2], min(max(self.floor - tcp[2], self.pad_floor - self.lowest()), STEP))
        body = self.m.body("gripper").id
        mujoco.mj_jac(self.m, self.ik, self.jacp, self.jacr, tcp, body)
        turn = np.cross(-self.ik.xmat[body].reshape(3, 3)[:, 2], self.axis)
        J = np.vstack([self.jacp, 0.1 * self.jacr])[:, self.base.dadr[:4]]
        delta = np.rad2deg(np.linalg.solve(J.T @ J + 1e-6 * np.eye(4), J.T @ np.r_[wish, 0.1 * turn]))
        limit = np.where((delta < 0) | (FASTEST == 25), FASTEST, 25) * TICKS * TICK
        delta *= min(1, (limit / np.maximum(abs(delta), 1e-9)).min())
        error = max(abs(self.correction.target[n] - a) for n, a in zip(ARM_JOINTS, self.bus.measured()))
        delta = np.r_[delta, spin] * np.clip((1.5 - error) / 0.75, 0, 1)  # wait for a joint that falls behind
        delta *= min(1, max(0, 1.5 - error) / max(abs(delta).max(), 1e-9))  # one step must not cause a STOP
        low, high = np.rad2deg(self.base.lo[:5]), np.rad2deg(self.base.hi[:5])
        low[4], high[4] = -90 - TURN, -90 + TURN
        return np.clip(self.command + delta, low, high) - self.command

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        d, base, fault = self.d, self.base, None
        delta = self._move(STEP * action[:3], SPIN * action[4])
        jaw = np.clip(d.ctrl[-1] + JAW_STEP * action[3], base.lo[-1] - self.stop.preload, base.hi[-1])
        jaw_start, jaw_ticks = d.ctrl[-1], TICKS * round(TICK / self.m.opt.timestep)
        i = 0
        for k in range(1, TICKS + 1):
            target = self.command + delta * k / TICKS
            self.correction.target = dict(zip(ARM_JOINTS, target.tolist()))
            self.correction.rate = dict(zip(ARM_JOINTS, (delta / (TICKS * TICK)).tolist()))
            try:
                self.correction.tick(self.now)
            except RuntimeError as exc:
                fault = str(exc)
                break
            before = np.deg2rad(self.bus.q)
            self.bus.advance(TICK)
            self.now += TICK
            after = np.deg2rad(self.bus.q)
            steps = round(TICK / self.m.opt.timestep)
            for s in range(1, steps + 1):
                i += 1
                d.ctrl[:5] = before + (after - before) * s / steps
                d.ctrl[-1] = jaw_start + (jaw - jaw_start) * i / jaw_ticks
                self.stop.step(self.m, d)
            base._update_grasp()
        self.command = self.command + delta
        mujoco.mj_forward(self.m, d)
        self.decisions += 1
        self.last_action = action
        held = base._held()
        height = d.xpos[base.snack, 2] - self.z0
        if np.rad2deg(abs(d.qpos[base.qadr[:5]] - np.deg2rad(self.bus.q))).max() > BLOCKED:
            fault = fault or "Arm blocked."
        if self.was_held and height < 0.003 and not held and self._tcp()[2] > self.floor + 0.010:
            fault = fault or "Dropped."
        if np.linalg.norm(d.xpos[base.snack, :2] - self.xy0) > 0.030 and not held:
            fault = fault or "Cookie pushed away."
        if not np.isfinite(d.qpos).all() or np.linalg.norm(d.xpos[base.snack] - self._tcp()) > 0.3:
            fault = "Simulation failed."
        self.was_held |= held
        success = held and height > LIFT and fault is None
        phi = self.phi if fault == "Simulation failed." else self._potential()
        reward = -0.05 + phi - self.phi + 20 * success - 20 * (fault is not None)
        self.phi = phi
        return (self._obs(), float(reward), bool(success or fault), self.decisions >= self.limit,
                dict(is_success=bool(success), fault=fault, seconds=self.decisions * TICKS * TICK))

    def _tcp(self):
        return self.d.site("tcp").xpos

    def _potential(self):
        """Progress: near the cookie, then closed on it, then up. The reward pays only for changes."""
        d, base = self.d, self.base
        cookie = d.xpos[base.snack]
        away = min(0.075, np.linalg.norm(self._tcp() - [cookie[0], cookie[1], self.floor]))
        height = np.clip((cookie[2] - self.z0) / LIFT, 0, 1)
        reach = self._reach(d.body("gripper").xmat.reshape(3, 3)[:, 0])
        if base._held():
            return 6 + 6 * height
        gap = max(0, d.qpos[base.qadr[-1]] - reach) / 0.040
        across = min(1, (reach - self.size[1]) / 0.005)  # zero when the jaws close on the narrow side
        return -away / 0.015 - across + 3 * (1 - min(gap, 1)) * (away < 0.008)

    def _obs(self):
        measured = self.bus.measured()
        error = [self.correction.target[n] - a for n, a in zip(ARM_JOINTS, measured)]
        opening = self.d.qpos[self.base.qadr[-1]]
        offset = self.seen - self._place(measured)
        jaw = self.ik.body("gripper").xmat.reshape(3, 3)[:, 0]
        turn = 2 * (self.yaw + self.yaw_error - np.arctan2(jaw[1], jaw[0]))
        a, c, h = self.size_seen
        longer = np.clip((a - c) / a, 0, 1)  # a round snack has no direction
        obs = np.r_[offset / 0.015, opening / 0.021 - 1, float(self.stop.hold is not None), error, self.last_action,
                    self.decisions / DECISIONS, a / 0.015 - 1, c / 0.015 - 1, h / 0.005 - 1,
                    longer * np.cos(turn), longer * np.sin(turn)]
        return np.clip(obs, -5, 5).astype(np.float32)


def fast_ik(obs, memory):
    """Move above the cookie, lower, close and lift, without a wait for the arm to settle."""
    offset, stopped = obs[:3] * 0.015, obs[4] > 0.5
    if stopped:
        return np.array([0, 0, 1, -1.0, 0])
    side = np.linalg.norm(offset[:2])
    wish = offset.copy()
    if side > 0.004:
        wish[2] = max(wish[2], -0.012 - offset[2]) if offset[2] > -0.012 else wish[2]
    length, width = (obs[16:18] + 1) * 0.015
    # Turn the jaws until the long side of the snack is at 90 degrees to the closing direction.
    turn = np.rad2deg(np.arctan2(-obs[20], -obs[19])) / 2 if np.hypot(*obs[19:21]) > 0.15 else 0.0
    ready = side < 0.002 and abs(offset[2]) < 0.0025 and abs(turn) < 8
    clear = (width if abs(turn) < 15 else length) + 0.006  # 6 mm of space on each side
    jaw = -1 if ready or memory.get("closing") else np.clip((clear - (obs[3] + 1) * 0.021) / JAW_STEP, -1, 0)
    memory["closing"] = memory.get("closing") or ready
    return np.r_[np.clip(wish / STEP, -1, 1), jaw, np.clip(turn / SPIN, -1, 1)]


def present_ik(obs, memory):
    """The rule of the present program: move 6 mm, wait for 0.25 degrees and 1 s, then take the next image."""
    if obs[4] > 0.5 or memory.get("closing"):
        return fast_ik(obs, memory)
    if memory.get("wait"):
        memory["still"] = memory["still"] + 1 if abs(obs[5:10]).max() <= 0.25 else 0
        if memory["still"] >= 10:
            memory["wait"] = 0
        return np.zeros(5)
    action = fast_ik(obs, memory)
    if memory.get("closing"):
        return action
    memory["count"] = memory.get("count", 0) + 1
    if memory["count"] % 2 == 0:  # two decisions of 3 mm
        memory.update(wait=1, still=0)
    return np.r_[action[:3] * 0.75, 0, action[4]]


def evaluate(policy, seeds, options=None, decisions=None, make=JawEnv):
    env, rows = make(), []
    env.limit = decisions or env.limit
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed), options=options)
        memory, done = {}, False
        while not done:
            obs, _, end, late, info = env.step(policy(obs, memory))
            done = end or late
        rows.append(dict(seed=int(seed), snack=getattr(env, "snack", "snack"), lifted=info["is_success"], seconds=info["seconds"],
                         fault=info["fault"] or (None if info["is_success"] else "Time limit"),
                         **info.get("more", {})))
    return rows


def real_starts():
    """The first image of each successful real pickup after the last planner fix."""
    import cv2
    from align_pickup import ReferenceAlign
    from real_ppo import THICKNESS
    align, starts = ReferenceAlign(), {}
    for run in ("deliver_4", "marker_1", "marker_2", "face_2", "face_3", "face_4", "me_1", "fast_1"):
        folder = Path(__file__).parent / "runs/real/vision/grasp" / run
        positions = json.loads((folder / "align_00.json").read_text())
        view, cookie = align.views(positions, cv2.imread(str(folder / "align_00.png")))[0]
        jaws = view.site("tcp").xpos - cookie + [0, 0, THICKNESS / 2]
        starts[run] = dict(cookie=cookie[:2].tolist(), jaws=jaws.tolist())
    return starts


def report(name, rows):
    from collections import Counter
    for snack in sorted({r["snack"] for r in rows}):
        part = [r for r in rows if r["snack"] == snack]
        print(f"   {snack:14}{sum(r['lifted'] for r in part)}/{len(part)}")
    times = [r["seconds"] for r in rows if r["lifted"]]
    print(f"{name}: lifted {len(times)}/{len(rows)}, median {np.median(times) if times else np.nan:.1f} s,",
          "slowest", max(times, default=np.nan), "s, faults",
          dict(Counter(r["fault"].split(" -")[0][:28] for r in rows if r["fault"])), flush=True)


def compare(name, policy, seeds, decisions=None, workers=8, options=None, make=JawEnv):
    """Run the seeds in separate processes. The result does not depend on the number of processes."""
    from multiprocessing import Pool
    parts = [p.tolist() for p in np.array_split(np.asarray(seeds), workers)]
    with Pool(workers) as pool:
        rows = sum(pool.starmap(evaluate, [(policy, p, options, decisions, make) for p in parts]), [])
    report(name, rows)
    return rows


class Actor:
    """The trained network in NumPy, so the robot environment does not need PyTorch."""
    def __init__(self, path):
        with np.load(path) as saved:
            self.layers = [(saved[f"w{i}"], saved[f"b{i}"]) for i in range(len(saved.files) // 2)]

    def __call__(self, obs, memory=None):
        x = np.asarray(obs, np.float32)
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return np.clip(w @ x + b, -1, 1)


def export(model, path):
    linear = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
    linear = [layer for layer in linear if hasattr(layer, "weight")]
    np.savez(path, **{f"{k}{i}": getattr(layer, name).detach().cpu().numpy()
                      for i, layer in enumerate(linear) for k, name in (("w", "weight"), ("b", "bias"))})


def train(folder, steps, start=None, workers=14, make=JawEnv, rate=1e-4):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    env = make_vec_env(make, n_envs=workers, seed=20000, vec_env_cls=SubprocVecEnv)
    test = make_vec_env(make, n_envs=4, seed=90000, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=512, n_epochs=8, learning_rate=lambda left: 3e-4 * left, gamma=0.995,
                target_kl=0.03, policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.5), device="cpu", seed=20,
                verbose=1, tensorboard_log=str(folder / "tb"))
    if start:  # smaller and smaller learning steps, from a trained network
        old = PPO.load(start, device="cpu").policy.state_dict()
        model = PPO("MlpPolicy", env, n_steps=512, batch_size=1024, n_epochs=8, learning_rate=lambda left: rate * left,
                    gamma=0.995, target_kl=0.03, policy_kwargs=dict(net_arch=[128, 128]), device="cpu", seed=21,
                    verbose=1, tensorboard_log=str(folder / "tb"))
        new = model.policy.state_dict()
        for name, value in old.items():  # inputs that the old network did not have start with no effect
            new[name] = torch.zeros_like(new[name])
            new[name][tuple(slice(n) for n in value.shape)] = value
        model.policy.load_state_dict(new)
    every = max(1, 100_000 // workers)
    started = time.monotonic()
    model.learn(steps, callback=[CheckpointCallback(every, str(folder / "checkpoints"), "jaw"),
                                 EvalCallback(test, n_eval_episodes=100, eval_freq=every,
                                              best_model_save_path=str(folder / "best"), log_path=str(folder))])
    model.save(folder / "final")
    export(model, folder / "final.npz")
    best = folder / "best/best_model.zip"
    if best.exists():
        export(PPO.load(best, device="cpu"), folder / "best.npz")
    print(f"Trained {model.num_timesteps} decisions in {time.monotonic() - started:.0f} s", flush=True)
    env.close(), test.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--start", type=Path, help="continue from this network (.zip)")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.steps, args.start)
    if args.compare:
        actor, rows = Actor(args.compare / "best.npz"), {}
        seeds = np.arange(710_000, 710_300)  # not used in training or tuning
        for kind, names in (("trained snacks", SNACKS), ("unseen shapes", UNSEEN)):
            for name, policy in (("PPO", actor), ("fast IK", fast_ik)):
                rows[f"{name}, {kind}"] = compare(f"{name}, {kind}", policy, seeds, options=dict(snacks=list(names)))
        for name, policy in (("PPO", actor), ("fast IK", fast_ik)):
            rows[name + ", real starts"] = sum((evaluate(policy, range(800_000 + 10 * i, 800_010 + 10 * i), start)
                                                for i, start in enumerate(real_starts().values())), [])
            report(name + ", 8 real starts, 10 snacks each", rows[name + ", real starts"])
        (args.compare / "comparison.json").write_text(json.dumps(rows, indent=1))
