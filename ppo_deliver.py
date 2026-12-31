"""PPO brings the held snack to the mouth. It gets a new webcam position at each decision and follows a face that moves.

Train:    .venv/Scripts/python.exe ppo_deliver.py --train runs/v24
Compare:  .venv/Scripts/python.exe ppo_deliver.py --compare runs/v24
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np

from feed_env import FeedEnv, cookie_model
from hover_arm import ARM_JOINTS, JointCorrection
from plan_delivery import CLOSE, MARGIN, NEAR, solve
from ppo_jaw import TICK, TICKS, Actor, SimBus, compare, train

DECISION = TICKS * TICK
STEP, NEAR_STEP = 0.012, 0.0042  # metres per decision: 114 mm/s, and 40 mm/s near the mouth
SPIN = 25 * DECISION  # degrees of pitch or roll per decision
UP = np.array([25, 8, 10, 25])  # degrees per second
DOWN = np.array([25, 8, 25, 25])
SHOULDER = 9.5  # degrees per second, the most that the real shoulder reached, up and down
CLEAR = 0.010  # metres to the desk and the plate
CLEAR_FACE = 0.0035  # metres; after a stop the arm still creeps 1 to 2 mm. The edge of a 51 mm cookie stops 5 mm before the feed point
EDGE = 2.0  # degrees to a joint limit
ARRIVED, LEVEL, REST = 0.005, 5.0, 5  # metres, degrees, decisions in a row
LOST = 5  # decisions without a face, 0.5 s; the arm holds
DECISIONS = 400  # 42 s
ROLL = -180.0  # degrees; one jaw is below the snack
MOUTH, AREA = np.array([-0.025, -0.200, 0.310]), np.array([0.060, 0.020, 0.045])  # real mouth positions were inside


class Deliver:
    """Geometry, movement limits and contact check. The real arm uses the same code."""
    def __init__(self):
        self.base = FeedEnv(model=cookie_model(50, 8.5, "remeasured"))
        m = self.m = self.base.m
        self.view = mujoco.MjData(m)
        self.jacp = np.zeros((3, m.nv))
        self.held = set(self.base.robot) | {self.base.snack}
        mujoco.mj_forward(m, self.view)
        person = m.body("person").id
        self.home, self.site = m.body_pos[person].copy(), self.view.site("mouth").xpos.copy()
        self.feed_offset = self.view.site("feed").xpos - self.site
        self.pivot = self.view.joint("shoulder_pan").xanchor.copy()
        self.foot = self.view.body("base").xpos.copy()
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            m.geom_margin[g] = CLEAR if body in ("desk", "plate") else CLEAR_FACE if body == "person" else 0
        self.low, self.high = np.rad2deg(self.base.lo[:5]) + EDGE, np.rad2deg(self.base.hi[:5]) - EDGE

    def hold(self, size, opening):
        """The held snack as a box around it: half length, width and height in metres."""
        self.size, self.opening = np.array(size), opening
        self.m.geom_type[self.m.geom("snack").id] = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        self.m.geom_size[self.m.geom("snack").id] = self.size
        self.m.geom_rbound[self.m.geom("snack").id] = self.size.max()

    def aim(self, mouth):
        """The stop point of the jaw center for this mouth position."""
        self.m.body("person").pos[:] = self.home + mouth - self.site
        self.feed = mouth + self.feed_offset
        away = (self.foot - self.feed) * [1, 1, 0]
        self.goal = self.feed + CLOSE * away / np.linalg.norm(away)

    def place(self, angles):
        """Jaw center for arm angles in degrees."""
        m, d, base = self.m, self.view, self.base
        d.qpos[base.qadr] = [*np.deg2rad(angles), self.opening]
        d.joint("gripper_follow").qpos[:] = self.opening
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return d.site("tcp").xpos.copy()

    def room(self, angles):
        """Metres left before a limit. Negative: too close to something."""
        m, d, base = self.m, self.view, self.base
        tcp, i = self.place(angles), base.snack_qadr
        d.qpos[i:i + 3] = tcp
        # The jaws close along x of the gripper, across the long side of the snack.
        turn = d.body("gripper").xmat.reshape(3, 3)[:, [1, 0, 2]] * [1, 1, -1]
        mujoco.mju_mat2Quat(d.qpos[i + 3:i + 7], turn.ravel())
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        left = np.linalg.norm(tcp - self.feed) - (CLOSE - MARGIN)
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if (a in self.held) != (b in self.held):
                left = min(left, c.dist - max(m.geom_margin[c.geom]))
        return left

    def move(self, command, action, angles, error):
        """Joint steps in degrees for this action, or no movement if the next pose is not safe.

        The arm is behind its command, so the check uses both the command and the measured angles."""
        tcp = self.place(command)
        near = np.linalg.norm(tcp - self.feed) < NEAR
        wish = np.r_[np.array(action[:3]) * (NEAR_STEP if near else STEP), 0.1 * np.deg2rad(SPIN * action[3])]
        length = np.linalg.norm(wish[:3])
        wish[:3] *= min(1, (NEAR_STEP if near else STEP) / max(length, 1e-9))
        mujoco.mj_jac(self.m, self.view, self.jacp, None, tcp, self.m.body("gripper").id)
        J = np.vstack([self.jacp[:, self.base.dadr[:4]], [0, 0.1, 0.1, 0.1]])
        delta = np.rad2deg(np.linalg.solve(J.T @ J + 1e-5 * np.eye(4), J.T @ wish))
        limit = np.where(delta < 0, UP, DOWN) * DECISION
        delta *= min(1, (limit / np.maximum(abs(delta), 1e-9)).min())
        delta = np.r_[delta, SPIN * action[4]] * np.clip((1.5 - error) / 0.75, 0, 1)  # wait for a slow joint
        delta *= min(1, max(0, 1.5 - error) / max(abs(delta).max(), 1e-9))
        delta = np.clip(command + delta, self.low, self.high) - command
        now, left = self.room(angles), min(self.room(q + delta) for q in (command, angles))
        self.refused = left < 0 and left <= min(now, self.room(command)) + 1e-5
        if not self.refused:
            return delta
        return angles - command if now < 0 else np.zeros(5)  # too close: stop here and do not catch up

    def look(self, angles, goal, errors, last, age):
        """The input of the network."""
        tcp = self.place(angles)
        away = goal - tcp
        return np.clip(np.r_[away / 0.2, away / 0.015, angles[1:4].sum() / 45, (angles[4] - ROLL) / 45, errors, last,
                             (tcp - self.pivot) / 0.2, self.size[:2].max() / 0.015 - 1, min(age, 10) / 10],
                       -5, 5).astype(np.float32)

    def arrived(self, angles):
        return (np.linalg.norm(self.goal - self.place(angles)) < ARRIVED and abs(angles[1:4].sum()) < LEVEL
                and abs(angles[4] - ROLL) < LEVEL)


class SlowShoulder(SimBus):
    def advance(self, seconds):
        before = self.q[1]
        super().advance(seconds)
        self.q[1] = np.clip(self.q[1], before - SHOULDER * seconds, before + SHOULDER * seconds)


class DeliverEnv(gym.Env):
    """options: move forces a moving face on or off; lost makes the webcam lose it once."""
    def __init__(self):
        self.g = Deliver()
        self.limit, self.snack = DECISIONS, "snack"
        self.action_space = gym.spaces.Box(-1, 1, (5,), np.float32)
        self.observation_space = gym.spaces.Box(-5, 5, (23,), np.float32)

    def _reach(self, mouth):
        """The stop point is possible for the arm."""
        self.g.aim(mouth)
        try:
            q = solve(SimpleNamespace(m=self.g.m, env=self.g.base), np.r_[self.start[:4], np.deg2rad(ROLL), 0.02], self.g.goal, 0)
        except ValueError:
            return False
        q = np.rad2deg(q[:5])
        return bool(np.all((q > self.g.low + 1) & (q < self.g.high - 1)) and self.g.room(q) > 0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, g, options = self.np_random, self.g, options or {}
        half = np.sort(rng.uniform([0.0075, 0.0068], [0.0265, 0.0265]))[::-1]
        g.hold([*half, rng.uniform(0.004, 0.0075)], half[1])
        plate = g.m.body("plate").pos[:2]
        while True:
            spot = plate + rng.uniform(-0.045, 0.045, 2)
            q0 = np.r_[0.75, -0.1, 0.1, 1.45, np.deg2rad(-90 + rng.uniform(-88, 88) * (rng.uniform() < 0.6)), 0.02]
            try:
                self.start = solve(SimpleNamespace(m=g.m, env=g.base), q0, np.r_[spot, rng.uniform(0.044, 0.055)],
                                   np.deg2rad(rng.uniform(80, 87)))
            except ValueError:
                continue
            g.aim(MOUTH)
            if g.room(np.rad2deg(self.start[:5])) > 0:
                break
        while not self._reach(mouth := MOUTH + rng.uniform(-AREA, AREA)):
            pass
        self.mouth = mouth
        self.command = np.rad2deg(self.start[:5])
        self.bus = SlowShoulder(self.command, rng.uniform(0.05, 0.25), rng.uniform(1.8, 2.6))
        self.bus.calibration["wrist_roll"] = SimpleNamespace(range_min=0, range_max=6000)  # the motor angle is 90 less
        self.correction = JointCorrection(self.bus, self.bus.sync_read("Present_Position"))
        self.now, self.decisions, self.last, self.rest = 0.0, 0, np.zeros(5), 0
        self.age, self.noise = 0, rng.uniform(0, 0.0015)
        self.delay = rng.integers(1, 4)
        self.trail = [mouth] * 4
        moves = rng.integers(1, 4) if options.get("move", rng.uniform() < 0.6) else 0
        self.moves = sorted(rng.integers(5, 130, moves).tolist())
        self.way, self.blind = [], 0
        self.gone = rng.integers(10, 100) if options.get("lost", rng.uniform() < 0.2) else -1
        self.shift = 0.0
        self.seen = mouth.copy()
        g.aim(self.seen)
        self.phi = self._potential()
        return self._obs(), {}

    def _face(self):
        """The face moves, and the webcam sees it a little later."""
        rng = self.np_random
        if self.moves and self.decisions >= self.moves[0]:
            self.moves.pop(0)
            for _ in range(20):
                way = rng.normal(size=3) * [1, 0, 1]
                new = self.mouth + way / np.linalg.norm(way) * rng.uniform(0.030, 0.060)
                if np.all(abs(new - MOUTH) <= AREA) and self._reach(new):
                    steps = max(1, round(np.linalg.norm(new - self.mouth) / rng.uniform(0.05, 0.4) / DECISION))
                    self.way = list(np.linspace(self.mouth, new, steps + 1)[1:])
                    self.shift = max(self.shift, float(np.linalg.norm(new - self.mouth)))
                    break
        if self.way:
            self.mouth = self.way.pop(0)
        self.trail = [*self.trail[1:], self.mouth]
        if self.decisions == self.gone:
            self.blind = rng.integers(3, 25)
        self.blind = max(0, self.blind - 1)
        if self.blind or rng.uniform() < 0.05:
            self.age += 1
        else:
            self.age, self.seen = 0, self.trail[-self.delay] + rng.normal(0, self.noise, 3) * [1, 0.2, 1]
        self.g.aim(self.seen)

    def _errors(self):
        return np.array([self.correction.target[n] - a for n, a in zip(ARM_JOINTS, self.bus.measured())])

    def _obs(self):
        return self.g.look(self.bus.measured(), self.g.goal, self._errors(), self.last, self.age)

    def _potential(self):
        q = self.bus.measured()
        away = np.linalg.norm(self.g.goal - self.g.place(q))
        return -away / 0.03 - 2 * min(away, 0.02) / 0.02 - abs(q[1:4].sum()) / 20 - abs(q[4] - ROLL) / 30

    def step(self, action):
        action, fault = np.clip(np.asarray(action, float), -1, 1), None
        self._face()
        self.phi = self._potential()  # a face that moves is not the fault of the arm
        delta = self.g.move(self.command, action, self.bus.measured(), abs(self._errors()).max())
        if self.age >= LOST:
            delta = np.zeros(5)
        for k in range(1, TICKS + 1):
            self.correction.target = dict(zip(ARM_JOINTS, (self.command + delta * k / TICKS).tolist()))
            self.correction.rate = dict(zip(ARM_JOINTS, (delta / DECISION).tolist()))
            try:
                self.correction.tick(self.now)
            except RuntimeError as exc:
                fault = str(exc)
                break
            self.bus.advance(TICK)
            self.now += TICK
        self.command = self.command + delta
        self.decisions += 1
        rough = np.sum((action - self.last) ** 2)
        self.last = action
        self.g.aim(self.mouth)  # a contact is with the real face, not with the place that the webcam reports
        self.g.room(self.bus.measured())
        touch = self._contact()
        self.g.aim(self.seen)
        fault = fault or ("Contact." if touch else None)
        self.rest = self.rest + 1 if self.g.arrived(self.bus.measured()) and self.age < LOST else 0
        success = self.rest >= REST and not self.moves and not self.way and fault is None
        phi = self._potential()
        reward = -0.05 + phi - self.phi - 0.02 * rough - 0.1 * self.g.refused + 20 * success - 20 * (fault is not None)
        self.phi = phi
        return (self._obs(), float(reward), bool(success or fault), self.decisions >= self.limit,
                dict(is_success=bool(success), fault=fault, seconds=self.decisions * DECISION,
                     more=dict(shift=self.shift)))

    def _contact(self):
        m, d = self.g.m, self.g.view
        return any(c.dist < 0 and (m.geom_bodyid[c.geom[0]] in self.g.held) != (m.geom_bodyid[c.geom[1]] in self.g.held)
                   for c in d.contact)


def straight_rule(obs, memory):
    """A simple rule: go up first, then straight to the stop point, and turn on the way."""
    away, up = obs[:3] * 0.2, obs[18:21] * 0.2
    fine = obs[3:6] * 0.015
    side = np.linalg.norm(away[:2])
    wish = np.where(abs(away) < 0.05, fine, away)
    memory["up"] = memory.get("up") or up[2] > 0.02 or side < 0.2
    if not memory["up"]:
        wish = np.array([0, 0, 0.05])
    size = NEAR_STEP if np.linalg.norm(away) < NEAR - CLOSE else STEP
    move = wish / max(np.linalg.norm(wish), size)
    turn = np.clip(-obs[6:8] * 45 / SPIN, -1, 1) * memory["up"]
    return np.r_[move, turn]


CASES = {"at rest": dict(move=False, lost=False), "face moves": dict(move=True, lost=False),
         "face moves and is lost": dict(move=True, lost=True)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.train:
        train(args.train, args.steps, args.start, make=DeliverEnv)
    if args.compare:
        rows, seeds = {}, np.arange(730_000, 730_300)  # not used in training or tuning
        for case, options in CASES.items():
            for name, policy in (("PPO", Actor(args.compare / "best.npz")), ("simple rule", straight_rule)):
                rows[f"{name}, {case}"] = compare(f"{name}, {case}", policy, seeds, options=options, workers=14, make=DeliverEnv)
        (args.compare / "comparison.json").write_text(json.dumps(rows, indent=1))
