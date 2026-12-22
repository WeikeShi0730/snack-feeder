"""Behavior cloning (BC) with DART: train the policy to copy the expert's action in each expert row.
Plain supervised learning: input = what the robot saw (24 numbers), correct answer = the expert's action (6 numbers).

uv run bc.py                       writes runs/v8 (sac_feed.zip, vecnorm.pkl) and prints the honest success rate
uv run watch_run.py runs/v8 BC     video
"""
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from feed_env import FeedEnv
from test_feed_env import run_expert

OUT = Path(__file__).parent / "runs/v8"
N_DEMOS = 500         # expert episodes = 150,000 rows; more examples than SAC's 100, because BC learns only from them
EPOCHS = 30           # passes over all rows
BATCH = 256           # rows per weight change, the same as SAC
N_TEST = 20           # honest test episodes: normal start, no expert help
NOISE = 0.1           # size (std) of the random push added to each expert action; BC's own error is about 0.02


def noisy_expert_rows(n):
    """DART: the arm does the expert's action plus a random push. The row keeps the expert's action without the push,
    so the rows show how the expert corrects back after the arm is a little off."""
    env, rng, obs, act = FeedEnv(), np.random.default_rng(0), [], []
    env_step = env.step

    def push_and_record(action):
        obs.append(env._obs())
        act.append(np.clip(action, -1, 1))
        return env_step(action + rng.normal(0, NOISE, action.shape))

    env.step = push_and_record
    successes = sum(run_expert(env, seed=10_000 + i)[1]["is_success"] for i in range(n))
    print(f"expert with pushes: {successes}/{n} success")
    return np.array(obs, np.float32), np.array(act, np.float32)


if __name__ == "__main__":
    obs, act = noisy_expert_rows(N_DEMOS)
    n = len(obs)
    env = VecNormalize(make_vec_env(FeedEnv), norm_reward=False)
    env.obs_rms.update(obs)                            # scale the 24 numbers the same way SAC training does
    # A SAC model, so that SAC can later continue from this policy. Only its policy network (actor) is trained here.
    model = SAC("MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]})
    x, y = th.as_tensor(env.normalize_obs(obs)).float(), th.as_tensor(act).float()
    opt = th.optim.Adam(model.actor.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        perm, total = th.randperm(n), 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            error = ((model.actor(x[idx], deterministic=True) - y[idx]) ** 2).mean()   # policy action vs expert action
            opt.zero_grad()
            error.backward()
            opt.step()
            total += error.item() * len(idx)
        print(f"epoch {epoch + 1}: mean squared error {total / n:.5f}")
    OUT.mkdir(parents=True, exist_ok=True)
    model.save(OUT / "sac_feed")
    env.save(str(OUT / "vecnorm.pkl"))

    test, results = FeedEnv(), []
    for seed in range(N_TEST):
        o, _ = test.reset(seed=seed)
        for _ in range(300):
            o, _, terminated, truncated, info = test.step(model.predict(env.normalize_obs(o), deterministic=True)[0])
            if terminated or truncated:
                break
        results.append("success" if info["is_success"] else "hit" if info["hit_person"] else
                       "dropped" if terminated else f"timeout {info['dist']:.2f} m")
    print(f"honest test: {results.count('success')}/{N_TEST} success")
    print(results)
