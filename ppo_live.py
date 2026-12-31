"""PPO picks up a snack that can move. It gets a new camera position at each decision, and it tries again after a miss.

Copy:     .venv/Scripts/python.exe ppo_live.py --copy runs/v25_copy --start runs/v22/best/best_model.zip
Train:    .venv/Scripts/python.exe ppo_live.py --train runs/v25 --start runs/v25_copy/copy.zip
Compare:  .venv/Scripts/python.exe ppo_live.py --compare runs/v25
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from hover_arm import ARM_JOINTS as JOINTS
from ppo_jaw import (BLOCKED, JAW_STEP, SPIN, STEP, TICK, TICKS, Actor, JawEnv, compare, fast_ik, train)

LIFT = 0.035  # metres; the delivery starts here
DECISIONS = 450  # 47 s, enough for three tries
SQUEEZE = 0.004  # metres, as on the real arm: the travel limit is this much less than the snack
NARROWEST = 0.0061  # metres for each jaw at 3%, the smallest safe opening of the real jaws
THINNEST = 0.0135  # metres
ROUND = 1.15  # length / width; no wrist turn for a rounder snack
REOPEN = 0.0025  # metres for each jaw; after a miss the jaws must open this much before they can grip again
CHECK = 0.020  # metres; from this height the camera sees if the snack is in the jaws
SURE = 3  # decisions in a row without the snack
TRIES = 3
PLATE_RADIUS = 0.045  # metres; a pushed snack stays inside
LIVE_SNACKS = ("cookie", "oreo", "hazelnut", "walnut", "cashew")


class LiveEnv(JawEnv):
    """options: live=False keeps the first camera position; push and slip force these events on or off."""
    def __init__(self):
        super().__init__()
        self.limit = DECISIONS
        self.observation_space = gym.spaces.Box(-5, 5, (22,), np.float32)

    def _shape(self, rng):
        while True:
            super()._shape(rng)
            if 2 * self.size[1] >= THINNEST:
                return

    def reset(self, *, seed=None, options=None):
        options = dict(snacks=list(LIVE_SNACKS)) | (options or {})
        self.age, self.misses, self.lost = 0, 0, 0
        super().reset(seed=seed, options=options)
        rng = self.np_random
        self.live, self.tries = options.get("live", True), options.get("tries", TRIES)
        self.bias = self.seen[:2] - self._snack()[:2]
        self.delay = rng.uniform(0, 0.06)  # seconds between the image and the arm pose that belongs to it
        self.trail = [self._snack()] * 3
        self.armed = True
        way = rng.uniform(0, 2 * np.pi)
        self.push = dict(at=rng.integers(5, 100), way=np.array([np.cos(way), np.sin(way)]), speed=rng.uniform(0.03, 0.15),
                         left=rng.uniform(0.010, 0.030) if options.get("push", rng.uniform() < 0.5) else 0.0)
        self.slip = rng.uniform(0.015, 0.033) if options.get("slip", rng.uniform() < 0.3) else None
        self.phi = self._potential()
        return self._obs(), {}

    def _snack(self):
        return self.d.xpos[self.base.snack].copy()

    def _touched(self):
        mujoco.mj_forward(self.m, self.d)
        return any(self.geom in c.geom and any(g in c.geom for g in self.stop.pads) for c in self.d.contact)

    def _put(self, xy, z=None):
        """Move the snack on the plate. Return False if a jaw is there."""
        i, v = self.base.snack_qadr, self.m.jnt_dofadr[self.m.body_jntadr[self.base.snack]]
        old = self.d.qpos[i:i + 7].copy()
        self.d.qpos[i:i + 2] = xy
        if z is not None:
            self.d.qpos[i + 2:i + 7] = z, np.cos(self.yaw / 2), 0, 0, np.sin(self.yaw / 2)
        if self._touched():
            self.d.qpos[i:i + 7] = old
            mujoco.mj_forward(self.m, self.d)
            return False
        self.d.qvel[v:v + 6] = 0
        self.xy0 = self._snack()[:2]
        return True

    def _events(self):
        """Someone pushes the snack, or it falls out of the jaws."""
        rng, push = self.np_random, self.push
        if self.decisions >= push["at"] and push["left"] > 0 and self.stop.hold is None:
            step = min(push["left"], push["speed"] * TICKS * TICK)
            goal = self._snack()[:2] + push["way"] * step
            inside = np.linalg.norm(goal - self.m.body("plate").pos[:2]) < PLATE_RADIUS
            push["left"] = push["left"] - step if inside and self._put(goal) else 0.0
            self.phi = self._potential()
        if self.slip and self.stop.hold is not None and self._tcp()[2] - self.floor > self.slip:
            way, far = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.02)
            spot = self._snack()[:2] + far * np.array([np.cos(way), np.sin(way)])
            middle = self.m.body("plate").pos[:2]
            spot = middle + (spot - middle) * min(1, PLATE_RADIUS / np.linalg.norm(spot - middle))
            self._put(spot, self.z0)
            self.base.grasp_history.clear()
            self.slip, self.was_held = None, False
            self.phi = self._potential()

    def _look(self):
        """The newest camera position. The fingers can hide the snack, and a gripped snack is not on the plate."""
        rng = self.np_random
        self.trail = [*self.trail[1:], self._snack()]
        opening = self.d.qpos[self.base.qadr[-1]]
        hidden = 0.3 if opening < self.size[1] + 0.008 else 0.05
        if not self.live or self.stop.hold is not None or rng.uniform() < hidden:
            self.age += 1
            return
        self.age = 0
        spot = self.trail[rng.integers(1, 3)][:2]
        self.seen[:2] = spot + self.bias + rng.normal(0, 0.0005, 2) + self.speed * self.delay
        turn = self.d.xmat[self.base.snack].reshape(3, 3)
        if np.hypot(turn[0, 0], turn[1, 0]) > 0.5:
            self.yaw = np.arctan2(turn[1, 0], turn[0, 0])

    def _limit(self):
        """The travel limit for each jaw, from the measured snack size."""
        jaw = self.d.body("gripper").xmat.reshape(3, 3)[:, 0]
        turn = self.yaw + self.yaw_error - np.arctan2(jaw[1], jaw[0])
        across = 2 * np.hypot(self.size_seen[0] * np.cos(turn), self.size_seen[1] * np.sin(turn))
        return max(NARROWEST, (across - SQUEEZE) / 2)

    def _raised(self):
        return self._snack()[2] - self.z0 > 0.5 * (self._tcp()[2] - self.floor)

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        if self.size_seen[0] < ROUND * self.size_seen[1]:
            action = action * [1, 1, 1, 1, 0]
        d, base, stop, fault = self.d, self.base, self.stop, None
        self._events()
        before_tcp = self._tcp().copy()
        delta = self._move(STEP * action[:3], SPIN * action[4])
        limit, jaw_start = self._limit(), d.ctrl[-1]
        if stop.hold is None:
            jaw = np.clip(jaw_start + JAW_STEP * action[3], limit - stop.preload, base.hi[-1])
        else:
            jaw = stop.hold  # only the program releases a grip
        steps = round(TICK / self.m.opt.timestep)
        i = 0
        for k in range(1, TICKS + 1):
            self.correction.target = dict(zip(JOINTS, (self.command + delta * k / TICKS).tolist()))
            self.correction.rate = dict(zip(JOINTS, (delta / (TICKS * TICK)).tolist()))
            try:
                self.correction.tick(self.now)
            except RuntimeError as exc:
                fault = str(exc)
                break
            before = np.deg2rad(self.bus.q)
            self.bus.advance(TICK)
            self.now += TICK
            after = np.deg2rad(self.bus.q)
            for s in range(1, steps + 1):
                i += 1
                d.ctrl[:5] = before + (after - before) * s / steps
                if stop.hold is None:
                    d.ctrl[-1] = jaw_start + (jaw - jaw_start) * i / (TICKS * steps)
                stop.step(self.m, d)
                opening = d.qpos[base.qadr[-1]]
                self.armed |= bool(opening > limit + REOPEN)
                if stop.hold is None and self.armed and opening <= limit + 0.0002:
                    stop.hold = d.ctrl[-1] = max(d.ctrl[-1], limit - stop.preload)
            base._update_grasp()
        self.command = self.command + delta
        mujoco.mj_forward(self.m, d)
        self.speed = (self._tcp() - before_tcp)[:2] / (TICKS * TICK)
        self.decisions += 1
        self.last_action = action
        held, height = base._held(), self._snack()[2] - self.z0
        if np.rad2deg(abs(d.qpos[base.qadr[:5]] - np.deg2rad(self.bus.q))).max() > BLOCKED:
            fault = fault or "Arm blocked."
        if np.linalg.norm(self._snack()[:2] - self.xy0) > 0.030 and not held:
            fault = fault or "Snack pushed away."
        if not np.isfinite(d.qpos).all() or np.linalg.norm(self._snack() - self._tcp()) > 0.3:
            fault = "Simulation failed."
        up = stop.hold is not None and self._tcp()[2] - self.floor > CHECK
        self.lost = self.lost + 1 if up and not self._raised() else 0
        if self.lost >= SURE:
            self.misses, self.lost, stop.hold, self.armed = self.misses + 1, 0, None, False
            base.grasp_history.clear()
            if self.misses >= self.tries:
                fault = fault or "Missed."
        self._look()
        success = held and height > LIFT and fault is None
        phi = self.phi if fault == "Simulation failed." else self._potential()
        reward = -0.05 + phi - self.phi + 20 * success - 20 * (fault is not None)
        self.phi = phi
        return (self._obs(), float(reward), bool(success or fault), self.decisions >= self.limit,
                dict(is_success=bool(success), fault=fault, seconds=self.decisions * TICKS * TICK,
                     more=dict(misses=self.misses)))

    def _potential(self):
        """Progress: open jaws around the snack, then closed on it, then up. The reward pays only for changes."""
        d, base = self.d, self.base
        snack = self._snack()
        reach = self._reach(d.body("gripper").xmat.reshape(3, 3)[:, 0])
        if base._held():
            return 6 + 6 * np.clip((snack[2] - self.z0) / LIFT, 0, 1)
        away = min(0.1, np.linalg.norm(self._tcp() - [*snack[:2], self.floor]))
        space = d.qpos[base.qadr[-1]] - reach
        across = 0 if self.size[0] < ROUND * self.size[1] else min(1, max(0, reach - self.size[1]) / 0.005)
        ready = 3 * (1 - np.clip(space / 0.040, 0, 1)) if away < 0.008 else -4 * np.clip((0.004 - space) / 0.030, 0, 1)
        return -away / 0.015 - across + ready

    def _obs(self):
        return np.r_[super()._obs(), min(self.age, 10) / 10].astype(np.float32)


def live_rule(obs, memory):
    """The simple IK rule with the live position and new tries."""
    stopped = obs[4] > 0.5
    if memory.get("stopped") and not stopped:
        memory.clear()  # the program saw a miss
        memory["again"] = True
    memory["stopped"] = stopped
    action = fast_ik(obs, memory)
    space = (obs[3] + 1) * 0.021 - (obs[16] + 1) * 0.015
    if memory.get("again") and not stopped and space < 0.005:  # open above the snack
        memory["closing"] = False
        return np.array([0, 0, np.clip((obs[2] * 0.015 + 0.02) / STEP, -1, 1), 1, 0])
    memory["again"] = False
    return action


def run22(obs, memory, actor=[]):
    actor or actor.append(Actor(Path(__file__).parent / "runs/v22/best.npz"))
    return actor[0](obs[:21])


def copy_rule(folder, start, episodes=700, rounds=3, workers=4):
    """Teach the network the simple rule before PPO. A closed Run 22 network never tried to open its jaws after a miss.

    From the second round the network moves the arm, and the rule only tells what it would do there."""
    import torch
    from multiprocessing import Pool
    from stable_baselines3 import PPO
    from ppo_jaw import export
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    model = PPO("MlpPolicy", LiveEnv(), policy_kwargs=dict(net_arch=[128, 128]), device="cpu", seed=21)
    old, new = PPO.load(start, device="cpu").policy.state_dict(), model.policy.state_dict()
    for name, value in old.items():
        new[name] = torch.zeros_like(new[name])
        new[name][tuple(slice(n) for n in value.shape)] = value
    model.policy.load_state_dict(new)
    seen, wanted = [], []
    for k in range(rounds):
        seeds = np.arange(k * episodes, (k + 1) * episodes) + 40_000
        with Pool(workers) as pool:
            for x, y in pool.starmap(watch_rule, [(p, folder / "copy.npz" if k else None) for p in np.array_split(seeds, workers)]):
                seen.append(x), wanted.append(y)
        x, y = torch.tensor(np.concatenate(seen)), torch.tensor(np.concatenate(wanted), dtype=torch.float32)
        teach = torch.optim.Adam([*model.policy.mlp_extractor.policy_net.parameters(), *model.policy.action_net.parameters()], 1e-3)
        for epoch in range(15):
            for part in torch.randperm(len(x)).split(1024):
                loss = ((model.policy.action_net(model.policy.mlp_extractor.policy_net(x[part])) - y[part]) ** 2).mean()
                teach.zero_grad(), loss.backward(), teach.step()
        print("round", k, len(x), "decisions, error", float(loss), flush=True)
        export(model, folder / "copy.npz")
    with torch.no_grad():
        model.policy.log_std[:] = -0.9
    model.save(folder / "copy")


def watch_rule(seeds, network):
    env, actor, seen, wanted = LiveEnv(), Actor(network) if network else None, [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed), options=dict(push=seed % 3 == 1, slip=seed % 3 == 2))
        memory, done = {}, False
        while not done:
            action = live_rule(obs, memory)
            seen.append(obs), wanted.append(action)
            obs, _, end, late, _ = env.step(actor(obs) if actor else action + env.np_random.normal(0, 0.2, 5))
            done = end or late
    return np.array(seen, np.float32), np.array(wanted, np.float32)


CASES = {"at rest": dict(push=False, slip=False), "pushed": dict(push=True, slip=False),
         "falls out once": dict(push=False, slip=True)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--copy", type=Path, help="teach the simple rule first, from the network --start")
    parser.add_argument("--rate", type=float, default=2e-4)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.copy:
        copy_rule(args.copy, args.start)
    if args.train:
        train(args.train, args.steps, args.start, make=LiveEnv, rate=args.rate)
    if args.compare:
        rows, seeds = {}, np.arange(720_000, 720_300)  # not used in training or tuning
        for case, options in CASES.items():
            for name, policy, more in (("PPO live", Actor(args.compare / "best.npz"), {}), ("simple rule live", live_rule, {}),
                                       ("Run 22, one image, one try", run22, dict(live=False, tries=1))):
                rows[f"{name}, {case}"] = compare(f"{name}, {case}", policy, seeds, options=options | more, workers=14,
                                                  make=LiveEnv)
        (args.compare / "comparison.json").write_text(json.dumps(rows, indent=1))
