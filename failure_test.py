"""How wrong can the world be before the feed fails? Tests the policy and the scripted (IK) expert.

uv run failure_test.py [runs/v13]           100 starts per row, about 5 minutes
"""
import sys
from collections import Counter, deque
from multiprocessing import Pool

import mujoco
import numpy as np

from feed_env import ACTION_SCALE, FeedEnv
from test_feed_env import run_expert

SEEDS, CHUNK = range(2000, 2100), 25         # starts that no training run or earlier test used
MM, DEG = 1e-3, np.pi / 180
TESTS = [("nothing wrong", {})]
TESTS += [(f"cookie position off by {x} mm, sideways", {"cookie": x * MM}) for x in (3, 6, 10, 15, 20)]
TESTS += [(f"cookie height off by {x:+} mm", {"cookie_z": x * MM}) for x in (-10, -5, 5, 10)]
TESTS += [(f"mouth position off by {x} mm", {"mouth": x * MM}) for x in (5, 10, 20, 30, 40)]
TESTS += [(f"both positions jitter by {x} mm at each step", {"jitter": x * MM}) for x in (2, 5, 10)]
TESTS += [(f"each arm joint angle off by {x} deg", {"joint": x * DEG}) for x in (0.5, 1, 2, 3)]
TESTS += [(f"motors react {x * 40} ms late", {"delay": x}) for x in (1, 2, 4, 6)]
TESTS += [(f"jaw friction x {x}", {"friction": x}) for x in (0.7, 0.5, 0.3, 0.2)]
TESTS += [(f"cookie weight x {x}", {"mass": x}) for x in (2, 4)]
TESTS += [(f"motor stiffness x {x}", {"kp": x}) for x in (0.5, 0.25, 0.1)]
TESTS += [("mild mix", dict(cookie=3 * MM, mouth=5 * MM, jitter=1 * MM, joint=0.5 * DEG, delay=1, friction=0.7, kp=0.7)),
          ("rough mix", dict(cookie=6 * MM, mouth=10 * MM, jitter=2 * MM, joint=1 * DEG, delay=2, friction=0.5, kp=0.5))]


class WrongEnv(FeedEnv):
    """self.d is the world as the robot believes it is. The physics, the rewards and the hits use self.true."""

    def __init__(self, cookie=0, cookie_z=0, mouth=0, jitter=0, joint=0, delay=0, friction=1, mass=1, kp=1):
        super().__init__()
        self.true, self.seen = self.d, mujoco.MjData(self.m)
        self.size = cookie, cookie_z, mouth, jitter, joint
        self.delay = delay
        m = self.m
        m.geom_friction[m.geom_priority == 1, 0] *= friction     # the jaws decide the friction of each grasp contact
        m.body_mass[self.snack] *= mass
        m.body_inertia[self.snack] *= mass
        m.actuator_gainprm[:, 0] *= kp
        m.actuator_biasprm[:, 1] *= kp
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def reset(self, *, seed=None, options=None):
        self.d = self.true
        super().reset(seed=seed)
        self.rng = rng = np.random.default_rng([7, seed])        # the errors: fixed size, random direction
        cookie, cookie_z, mouth, self.jitter, joint = self.size
        a, v = rng.uniform(0, 2 * np.pi), rng.normal(size=3)
        self.cookie_err = np.array([cookie * np.cos(a), cookie * np.sin(a), cookie_z])
        self.mouth_err = mouth * v / np.linalg.norm(v)
        self.joint_err = joint * np.append(rng.choice([-1, 1], 5), 0)
        self.cmd = self.true.ctrl + self.joint_err
        self.queue = deque([self.cmd] * (self.delay + 1), maxlen=self.delay + 1)
        return self._look(), {}

    def step(self, action):
        self.cmd = np.clip(self.cmd + ACTION_SCALE * np.clip(action, -1, 1), self.lo, self.hi)
        self.queue.append(self.cmd)
        self.d = self.true
        _, r, terminated, truncated, info = super().step((self.queue[0] - self.joint_err - self.d.ctrl) / ACTION_SCALE)
        return self._look(), r, terminated, truncated, info

    def _look(self):
        t, s, noise = self.true, self.seen, self.rng.normal(0, self.jitter, (2, 3))
        s.qpos[:], s.qvel[:], s.ctrl[:] = t.qpos, t.qvel, self.cmd
        s.qpos[self.qadr] += self.joint_err
        mujoco.mj_kinematics(self.m, s)                          # where the robot thinks its gripper is
        s.xpos[self.snack] += self.cookie_err + noise[0]
        s.site("feed").xpos[:] += self.mouth_err + noise[1]
        self.d = s
        return self._obs()


def run_policy(env, seed, model, norm):
    obs, done = env.reset(seed=seed)[0], False
    while not done:
        obs, _, terminated, truncated, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
        done = terminated or truncated
    return 0, info


def job(args):
    who, run, errors, start = args
    env, seen, rest = WrongEnv(**errors), [], ()
    if who == "policy":
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        torch.set_num_threads(1)
        rest = PPO.load(f"{run}/ppo_feed", device="cpu"), VecNormalize.load(f"{run}/vecnorm.pkl", DummyVecEnv([FeedEnv]))
    step = env.step

    def spy(action):
        out = step(action)
        seen.append(out[4]["reward_terms"]["lift"] > 0)
        return out
    env.step = spy
    results = []
    for seed in range(start, start + CHUNK):
        seen.clear()
        info = (run_policy if rest else run_expert)(env, seed, *rest)[1]
        results.append("hit" if info["hit_person"] else "fed" if info["is_success"] else "lost" if any(seen) else "no grasp")
    return results


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "runs/v13"
    jobs = [(who, run, errors, s) for _, errors in TESTS for who in ("policy", "expert") for s in SEEDS[::CHUNK]]
    print("fed = cookie at the mouth at the end, no contact with the person. no grasp = never lifted."
          " lost = lifted, but not at the mouth at the end.\n")
    print(f"{'':44}|{'policy':^29}|{'IK expert':^29}\n{'':44}" + "|  fed  hit  no grasp   lost   " * 2)
    n = len(SEEDS) // CHUNK
    with Pool(14) as pool:
        res = pool.imap(job, jobs)
        for name, _ in TESTS:
            row = f"{name:44}"
            for _ in range(2):
                c = Counter(x for _ in range(n) for x in next(res))
                row += f"| {c['fed']:4} {c['hit']:4} {c['no grasp']:9} {c['lost']:6}   "
            print(row, flush=True)
