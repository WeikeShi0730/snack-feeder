"""Fine-tune the BC policy (runs/v8) with SAC. Each update: half own rows, half expert rows (as in train.py).
The guess networks have LayerNorm.

uv run finetune.py --steps 500000       writes runs/sac_feed.zip, runs/vecnorm.pkl, runs/ckpt/
"""
import argparse
import math

import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.sac.policies import SACPolicy
from torch import nn

from feed_env import FeedEnv
from train import N_DEMOS, N_ENVS, OUT, DemoMixBuffer, expert_demos

BC = OUT / "v8"
EVAL_EVERY = 50_000          # steps between honest tests and checkpoints
NOISE = 0.1                  # starting size (std) of the random wiggle: the push size that BC was trained with
CRITIC_WARMUP = 50_000       # steps in which only the guess (critic) learns; the policy stays the BC policy
Q_MAX = 1_150                # 11.5 points per step x 100 steps (gamma 0.99): no true guess can be higher


class LayerNormPolicy(SACPolicy):
    """LayerNorm after each hidden layer of the two guess networks (as in RLPD). It keeps the guess finite for
    actions the robot never tried. Run 9 had no LayerNorm: the guess grew above 100,000 and the policy followed it."""

    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        for i, q in enumerate(critic.q_networks):
            q = nn.Sequential(*create_mlp(q[0].in_features, 1, self.critic_kwargs["net_arch"], nn.ReLU,
                                          post_linear_modules=[nn.LayerNorm])).to(self.device)
            critic.add_module(f"qf{i}", q)
            critic.q_networks[i] = q
        return critic


class StopIfGuessDiverges(BaseCallback):
    """Every 1,000 calls: the largest guess for the policy's own actions on 256 rows. Above Q_MAX the guess is wrong."""

    def _on_step(self):
        if self.n_calls % 1000 == 0:
            rows = self.model.replay_buffer.sample(256, self.model._vec_normalize_env)
            with th.no_grad():
                q1, q2 = self.model.critic(rows.observations, self.model.actor(rows.observations, deterministic=True))
            q = th.min(q1, q2).max().item()
            self.logger.record("train/q_max", q)
            if q > Q_MAX:
                print(f"guess {q:.0f} > {Q_MAX} at step {self.num_timesteps}: the guess diverged, stop")
                return False
        return True


class FreezePolicy(BaseCallback):
    """The guess starts empty. A policy that followed an empty guess would forget BC in the first updates."""

    def _on_training_start(self):
        self.model.actor.requires_grad_(False)

    def _on_step(self):
        if self.num_timesteps >= CRITIC_WARMUP and not self.model.actor.latent_pi[0].weight.requires_grad:
            self.model.actor.requires_grad_(True)
            print("policy updates start at step", self.num_timesteps)
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500_000)
    args = ap.parse_args()

    # Keep BC's scaling of the 24 numbers fixed: the BC policy only works with that scaling.
    # Rewards are not scaled, so the guess is in real points.
    env = VecNormalize.load(str(BC / "vecnorm.pkl"), make_vec_env(FeedEnv, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv))
    env.training, env.norm_reward = False, False
    # learning_starts=0: the BC policy plays from the first step, no random phase.
    # ent_coef starts at 0.01 (default 1.0): a large wiggle bonus would outweigh the task points (about 5 per step).
    model = SAC(LayerNormPolicy, env, buffer_size=1_000_000, batch_size=256, learning_rate=3e-4, gamma=0.99,
                learning_starts=0, train_freq=1, gradient_steps=N_ENVS, ent_coef="auto_0.01",
                policy_kwargs={"net_arch": [256, 256]}, replay_buffer_class=DemoMixBuffer,
                verbose=1, tensorboard_log=str(OUT / "tb"))
    model.actor.load_state_dict(SAC.load(BC / "sac_feed", device="cpu").actor.state_dict())
    model.actor.log_std.weight.data.zero_()                 # BC trained only the mean action; set the wiggle size
    model.actor.log_std.bias.data.fill_(math.log(NOISE))
    model.replay_buffer.demos = expert_demos(N_DEMOS)

    ckpt = CheckpointCallback(EVAL_EVERY // N_ENVS, str(OUT / "ckpt"), "sac_feed", save_vecnormalize=True)
    eval_env = VecNormalize(make_vec_env(FeedEnv, n_envs=4), training=False, norm_reward=False)
    evals = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=EVAL_EVERY // N_ENVS)
    model.learn(args.steps, callback=[FreezePolicy(), StopIfGuessDiverges(), ckpt, evals], tb_log_name="SAC_from_BC")
    model.save(OUT / "sac_feed")
    env.save(str(OUT / "vecnorm.pkl"))
    print("saved to", OUT)
