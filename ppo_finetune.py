"""Fine-tune with PPO, starting from BC. PPO has no replay buffer and no guess for (state, action) pairs.
Its guess V(state) scores only states, so the policy cannot search for actions with a wrong high guess (run 9).

uv run ppo_finetune.py --steps 2000000      writes runs/v14 (ppo_feed.zip, vecnorm.pkl, ckpt/)
uv run ppo_finetune.py --play               shows the runs/v14 policy live in the MuJoCo viewer
uv run watch_run.py runs/v14 BC+PPO         video
"""
import argparse
import math

import gymnasium as gym
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from torch import nn

from bc import BATCH, EPOCHS, N_DEMOS, noisy_expert_rows
from feed_env import FeedEnv
from train import N_ENVS, OUT

OUT = OUT / "v14"
EVAL_EVERY = 50_000          # steps between honest tests and checkpoints
NOISE = 0.1                  # size (std) of the random wiggle at the start: the push size that BC was trained with
CRITIC_WARMUP = 100_000      # steps in which only the guess V learns; the policy stays the BC policy
REWARD_SCALE = 0.01          # the guess learns points / 100: a true guess is then 0 to 11.5, not 0 to 1,150


class FreezePolicy(BaseCallback):
    """The guess starts random. PPO's update follows (points - guess), so a random guess would undo BC at once."""

    def _on_training_start(self):
        self.policy_parts = [self.model.policy.mlp_extractor.policy_net, self.model.policy.action_net]
        for part in self.policy_parts:
            part.requires_grad_(False)
        self.model.policy.log_std.requires_grad_(False)

    def _on_step(self):
        if self.num_timesteps >= CRITIC_WARMUP and not self.model.policy.log_std.requires_grad:
            for part in self.policy_parts:
                part.requires_grad_(True)
            self.model.policy.log_std.requires_grad_(True)
            print("policy updates start at step", self.num_timesteps)
        return True


def bc(model, vecnorm, rows=None):
    """The same BC as bc.py, into the PPO policy network: its mean action copies the expert action."""
    obs, act = noisy_expert_rows(N_DEMOS) if rows is None else rows
    vecnorm.obs_rms.update(obs)  # The parallel gripper measures travel in metres instead of radians.
    x, y = th.as_tensor(vecnorm.normalize_obs(obs)).float(), th.as_tensor(act).float()
    params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    opt = th.optim.Adam(params, lr=1e-3)
    for epoch in range(EPOCHS):
        perm, total = th.randperm(len(x)), 0.0
        for i in range(0, len(x), BATCH):
            idx = perm[i:i + BATCH]
            mean = model.policy.action_net(model.policy.mlp_extractor.forward_actor(x[idx]))
            error = ((mean - y[idx]) ** 2).mean()
            opt.zero_grad()
            error.backward()
            opt.step()
            total += error.item() * len(idx)
        print(f"BC epoch {epoch + 1}: mean squared error {total / len(x):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--play", action="store_true", help="show the trained policy in the viewer, new start each episode")
    args = ap.parse_args()

    if args.play:
        norm = VecNormalize.load(str(OUT / "vecnorm.pkl"), make_vec_env(FeedEnv))
        model, env = PPO.load(OUT / "ppo_feed", device="cpu"), FeedEnv(render_mode="human")
        while env.viewer is None or env.viewer.is_running():      # close the viewer window to stop
            obs, _ = env.reset()
            for _ in range(300):
                obs, _, terminated, truncated, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
                if terminated or truncated:
                    break
            print(f"success: {info['is_success']}, hit: {info['hit_person']}, cookie to mouth: {info['dist'] * 100:.1f} cm")
        raise SystemExit

    # BC's scaling of the 24 numbers, kept fixed. Rewards x REWARD_SCALE for training only; the logs show real points.
    scale = lambda e: gym.wrappers.TransformReward(e, lambda r: r * REWARD_SCALE)
    env = VecNormalize(make_vec_env(FeedEnv, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv, wrapper_class=scale),
                       training=False, norm_reward=False)
    # ReLU and [256, 256], as the BC policy. ent_coef 0: no bonus for wiggle. target_kl: stop an update early
    # when the policy changes too much in one go. n_steps 1024 x 8 robots = 8,192 steps per update.
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, n_epochs=10, learning_rate=1e-4, gamma=0.99,
                gae_lambda=0.95, clip_range=0.1, ent_coef=0.0, target_kl=0.02,
                policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "activation_fn": nn.ReLU,
                               "log_std_init": math.log(NOISE)},
                verbose=1, tensorboard_log=str(OUT.parent / "tb"))
    bc(model, env)

    ckpt = CheckpointCallback(EVAL_EVERY // N_ENVS, str(OUT / "ckpt"), "ppo_feed", save_vecnormalize=True)
    eval_env = VecNormalize(make_vec_env(FeedEnv, n_envs=4), training=False, norm_reward=False)
    evals = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=EVAL_EVERY // N_ENVS)
    model.learn(args.steps, callback=[FreezePolicy(), ckpt, evals], tb_log_name="PPO_from_BC")
    model.save(OUT / "ppo_feed")
    env.save(str(OUT / "vecnorm.pkl"))
    print("saved to", OUT)
