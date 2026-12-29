"""Runs 15–18. Use --layout remeasured for the latest side mount (Run 18)."""
import argparse
import csv
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from evaluate_snacks import DIAMETERS, THICKNESSES, cookie_model
from feed_env import ACTION_SCALE, EPISODE_STEPS, FeedEnv
from test_feed_env import ARM, DOWN, solve_ik

OUT = Path(__file__).parent / "runs/v15"
OPEN = 0.038  # m per jaw, 76 mm total gap
COOKIE_XY, COOKIE_Z, MOUTH_ERROR = 0.006, 0.002, 0.010


class VariedEnv(FeedEnv):
    def __init__(self, noise=True, layout=False):
        self.layout = layout
        super().__init__()
        self.noise = noise
        self.cookie_error = np.zeros(3)
        self.mouth_error = np.zeros(3)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        rng = self.np_random
        self.diameter = rng.uniform(40, 60)
        self.thickness = rng.uniform(6, 14)
        # Separate measurement errors from physical dimensions. Sample even without noise
        # so that the same seed gives the same physical start in both tests.
        angle, radius = rng.uniform(0, 2 * np.pi), COOKIE_XY * np.sqrt(rng.uniform())
        self.cookie_error = np.array([radius * np.cos(angle), radius * np.sin(angle),
                                      rng.uniform(-COOKIE_Z, COOKIE_Z)]) * self.noise
        direction = rng.normal(size=3)
        self.mouth_error = (direction / np.linalg.norm(direction) * MOUTH_ERROR *
                            rng.uniform()**(1 / 3)) * self.noise
        super().__init__(model=cookie_model(self.diameter, self.thickness, self.layout))
        return super().reset(seed=None, options=options)

    def _obs(self):
        obs = super()._obs()
        obs[-6:-3] += self.cookie_error
        obs[-3:] += self.mouth_error - self.cookie_error
        return obs


def expert(env, seed, record=None, push=None):
    obs, _ = env.reset(seed=seed)
    d, m = env.d, env.m
    snack, feed = d.xpos[env.snack].copy(), d.site("feed").xpos.copy()
    # Pad lower edge extends 5.3 mm below the TCP. Leave 0.7 mm clearance.
    plate = d.geom("plate").xpos[2] + m.geom("plate").size[1]
    snack[2] = max(snack[2], plate + 0.006)
    closed = m.geom("snack").size[0] - 0.002  # 2 mm preload per jaw.
    up = np.array([0, 0, 0.020])
    toward = (feed - d.body("base").xpos) * [1, 1, 0]
    toward /= np.linalg.norm(toward)
    pickup = DOWN
    measured = getattr(env, "layout", None) in ("measured", "remeasured")
    if measured:
        # Tilt outward to stay inside the wrist flex limit at the far plate edge.
        radial = (snack - d.joint("shoulder_pan").xanchor) * [1, 1, 0]
        tilt = np.deg2rad(6)
        pickup = DOWN * np.cos(tilt) + radial / np.linalg.norm(radial) * np.sin(tilt)
    plan = [(snack + up, pickup, OPEN, 45), (snack, pickup, OPEN, 25),
            (None, None, closed, 80), (snack + up, pickup, closed, 30),
            (feed - 0.10 * toward, toward, closed, 70),
            (feed - 0.02 * toward, toward, closed, 50)]
    q, ik = d.ctrl[:ARM].copy(), mujoco.MjData(m)
    lifted = False
    for pos, axis, grip, count in plan:
        if pos is not None:
            q = solve_ik(env, ik, q, pos, axis)
            if measured:
                q[4] = -np.pi / 2  # Keep the pads at the same height.
        goal = np.array([*q, grip])
        start = d.ctrl.copy()
        for k in range(count):
            waypoint = start + (goal - start) * (k + 1) / count
            action = np.clip((waypoint - d.ctrl) / ACTION_SCALE, -1, 1)
            if record is not None:
                record.append((obs.copy(), action.copy()))
            obs, _, terminated, truncated, info = env.step(
                action if push is None else action + push.normal(0, 0.1, action.shape))
            lifted |= info["reward_terms"]["lift"] > 0
            if terminated or truncated:
                return "hit" if info["hit_person"] else "clean" if info["is_success"] else "lost" if lifted else "no lift"
    raise AssertionError("Expert plan must end at the episode limit")


def check(diameter, thickness, start, count, layout):
    env = FeedEnv(model=cookie_model(diameter, thickness, layout))
    env.layout = layout
    rows = [(diameter, thickness, seed, expert(env, seed)) for seed in range(start, start + count)]
    env.close()
    print(diameter, thickness, Counter(row[-1] for row in rows), flush=True)
    return rows


def check_grid(count=40, layout=False):
    cases = [(d, h) for d in DIAMETERS for h in THICKNESSES]
    with Pool(5) as pool:
        rows = sum(pool.starmap(check, [(d, h, 9000 + i * count, count, layout)
                                         for i, (d, h) in enumerate(cases)]), [])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "expert_grid.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["diameter_mm", "thickness_mm", "seed", "status"])
        writer.writerows(rows)
    print(Counter(row[-1] for row in rows), flush=True)
    return rows


def demonstrations(start, count, layout):
    env = VariedEnv(layout=layout)
    obs, act = [], []
    results = Counter()
    for seed in range(start, start + count):
        rows = []
        status = expert(env, seed, record=rows, push=np.random.default_rng([15, seed]))
        results[status] += 1
        if status == "clean":
            x, y = zip(*rows)
            obs.extend(x)
            act.extend(y)
    env.close()
    print("demonstrations", start, results, flush=True)
    return np.asarray(obs, np.float32), np.asarray(act, np.float32), results


def train(steps, layout=False):
    from functools import partial
    import math

    import torch as th
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from torch import nn

    from bc import N_DEMOS
    from ppo_finetune import FreezePolicy, EVAL_EVERY, NOISE, REWARD_SCALE, bc
    from train import N_ENVS

    th.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(5) as pool:
        groups = pool.starmap(demonstrations, [(10000 + i, min(100, N_DEMOS - i), layout)
                                              for i in range(0, N_DEMOS, 100)])
    obs = np.concatenate([g[0] for g in groups])
    act = np.concatenate([g[1] for g in groups])
    results = sum((g[2] for g in groups), Counter())
    print("demonstration totals", results, len(obs), "rows", flush=True)
    if not len(obs):
        raise ValueError("No clean IK demonstrations. Check the target distance before training.")
    np.savez_compressed(OUT / "demonstrations.npz", obs=obs, act=act)

    factory = partial(VariedEnv, layout=layout)
    scale = lambda e: gym.wrappers.TransformReward(e, lambda r: r * REWARD_SCALE)
    env = VecNormalize(make_vec_env(factory, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv,
                                    wrapper_class=scale, seed=15000),
                       training=False, norm_reward=False)
    eval_env = VecNormalize(make_vec_env(factory, n_envs=4, seed=20000),
                            training=False, norm_reward=False)
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, n_epochs=10,
                learning_rate=1e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.1,
                ent_coef=0.0, target_kl=0.02, device="cpu", seed=15,
                policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]},
                               "activation_fn": nn.ReLU, "log_std_init": math.log(NOISE)},
                verbose=1, tensorboard_log=str(OUT.parent / "tb"))
    try:
        bc(model, env, (obs, act))
        model.save(OUT / "bc_feed")
        env.save(str(OUT / "vecnorm.pkl"))
        ckpt = CheckpointCallback(EVAL_EVERY // N_ENVS, str(OUT / "ckpt"),
                                  "ppo_feed", save_vecnormalize=True)
        evals = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=EVAL_EVERY // N_ENVS,
                             best_model_save_path=str(OUT / "best"), log_path=str(OUT))
        model.learn(steps, callback=[FreezePolicy(), ckpt, evals], tb_log_name="PPO_varied")
        model.save(OUT / "ppo_feed")
        env.save(str(OUT / "vecnorm.pkl"))
        print("saved", OUT, flush=True)
    finally:
        eval_env.close()
        env.close()


def evaluate(start, count, best=False, layout=False, run=OUT):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = VariedEnv(layout=layout)
    norm = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    norm.training = False
    model = PPO.load(run / ("best/best_model" if best else "ppo_feed"), device="cpu")
    rows = []
    try:
        for seed in range(start, start + count):
            for noise in (False, True):
                env.noise = noise
                obs, _ = env.reset(seed=seed)
                first, lifted = None, False
                for step in range(1, EPISODE_STEPS + 1):
                    action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
                    obs, _, terminated, truncated, info = env.step(action)
                    lifted |= info["reward_terms"]["lift"] > 0
                    if info["is_success"] and first is None:
                        first = step
                    if terminated or truncated:
                        break
                status = ("hit" if info["hit_person"] else "clean" if info["is_success"]
                          else "lost" if lifted else "no lift")
                rows.append(("noisy" if noise else "true", seed, env.diameter, env.thickness,
                             env.m.body("snack").mass[0] * 1000, status, first, step,
                             info["dist"] * 1000, lifted, env._held(),
                             env.d.xpos[env.snack, 2] < -0.05))
        return rows
    finally:
        norm.close()


def evaluate_policy(best=False, layout=False, run=None):
    run = run or OUT
    with Pool(8) as pool:
        rows = sum(pool.starmap(evaluate, [(s, 75, best, layout, run) for s in range(21000, 21600, 75)]), [])
    name = "evaluation_best.csv" if best else "evaluation.csv"
    if run != OUT:
        name = run.name + "_" + name
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "seed", "diameter_mm", "thickness_mm", "mass_g",
                         "status", "first_feed_step", "steps", "distance_mm",
                         "lifted", "final_held", "fell_below_desk"])
        writer.writerows(rows)
    print(Counter((r[0], r[5]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=int, default=40, help="Number of expert starts per size.")
    parser.add_argument("--train", action="store_true", help="Collect demonstrations and train PPO.")
    parser.add_argument("--evaluate", action="store_true", help="Test the saved policy on fresh starts.")
    parser.add_argument("--best", action="store_true", help="Evaluate the best-reward checkpoint.")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--layout", nargs="?", const="closer", choices=["closer", "measured", "old35", "remeasured"],
                        help="Run 18 remeasured, Run 17 measured or Run 16 closer and old35 layouts.")
    parser.add_argument("--baseline", action="store_true", help="Evaluate the previous policy on the side mount.")
    args = parser.parse_args()
    previous = OUT
    if args.layout or args.baseline:
        if args.layout == "remeasured":
            previous = OUT.with_name("v17")
            OUT = OUT.with_name("v18")
        elif args.layout == "measured":
            previous = OUT.with_name("v16")
            OUT = OUT.with_name("v17")
        else:
            OUT = OUT.with_name("v16")
        if args.layout == "old35":
            OUT = OUT / "measured"
        OUT.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        evaluate_policy(True, args.layout or "closer", previous)
        raise SystemExit
    if args.train:
        train(args.steps, args.layout)
    elif args.evaluate:
        evaluate_policy(args.best, args.layout, OUT.parent if args.layout == "old35" else OUT)
    else:
        check_grid(args.check, args.layout)
