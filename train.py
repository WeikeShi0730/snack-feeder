"""Train the feed policy with SAC (Stable-Baselines3, CPU).

Train:   uv run train.py --steps 1000000
Curves:  uv run tensorboard --logdir runs/tb
Watch:   uv run train.py --play                (final policy)
         uv run train.py --play 1000000        (checkpoint after 1M steps)
"""
import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from feed_env import FeedEnv
from test_feed_env import run_expert

OUT = Path(__file__).parent / "runs"
N_ENVS = 8
CKPT_EVERY = 100_000                                   # steps between checkpoints
EXPERT_START = 0.5                                     # part of the training episodes that start on the expert's path


class ExpertStart(gym.Wrapper):
    """Start some episodes at a random step of the scripted expert: cookie grasped, lifted, or on the way.
    Without this, PPO never lifted the cookie, so it never learns that lift and feed pay more than a safe hold."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.np_random.random() < EXPERT_START:
            e = self.env.unwrapped
            run_expert(e, seed=None, stop=int(self.np_random.integers(1, 300)))
            e.steps = 0                                # the policy still gets a full episode of 300 steps
            obs = e._obs()
        return obs, info

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--play", nargs="?", const="final", help="'final' or a checkpoint step count")
    args = ap.parse_args()

    if args.play:
        if args.play == "final":
            model_path, norm_path = OUT / "sac_feed", OUT / "vecnorm.pkl"
        else:
            model_path = OUT / f"ckpt/sac_feed_{args.play}_steps"
            norm_path = OUT / f"ckpt/sac_feed_vecnormalize_{args.play}_steps.pkl"
        env = VecNormalize.load(str(norm_path), make_vec_env(FeedEnv, env_kwargs={"render_mode": "human"}))
        env.training, env.norm_reward = False, False       # use the saved statistics, do not change them
        model = SAC.load(model_path, env=env)
        obs = env.reset()
        while True:
            obs, _, done, info = env.step(model.predict(obs, deterministic=True)[0])
            env.envs[0].render()
            if done[0]:
                print("success:", info[0]["is_success"], "hit:", info[0]["hit_person"])

    # Scale observations and rewards to about mean 0, std 1.
    env = VecNormalize(make_vec_env(FeedEnv, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv, wrapper_class=ExpertStart),
                       clip_obs=10.0)
    # SAC, not PPO: PPO runs 1-5 (5-20M steps) never carried the cookie, its action noise fell too early.
    # SAC reuses old data (replay buffer) and tunes its own noise (ent_coef="auto").
    # gradient_steps = N_ENVS: one network update per collected step.
    model = SAC("MlpPolicy", env, buffer_size=1_000_000, batch_size=256, learning_rate=3e-4, gamma=0.99,
                learning_starts=10_000, train_freq=1, gradient_steps=N_ENVS, policy_kwargs={"net_arch": [256, 256]},
                verbose=1, tensorboard_log=str(OUT / "tb"))
    ckpt = CheckpointCallback(CKPT_EVERY // N_ENVS, str(OUT / "ckpt"), "sac_feed", save_vecnormalize=True)
    # Honest score: normal resets only, no expert start. TensorBoard: eval/success_rate, eval/mean_reward.
    eval_env = VecNormalize(make_vec_env(FeedEnv, n_envs=4), training=False, norm_reward=False)
    evals = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=CKPT_EVERY // N_ENVS)
    model.learn(args.steps, callback=[ckpt, evals])
    model.save(OUT / "sac_feed")
    env.save(str(OUT / "vecnorm.pkl"))
    print("saved to", OUT)
