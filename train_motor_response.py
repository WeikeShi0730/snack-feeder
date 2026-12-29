"""Run 19: fine-tune Run 18 with physical actuator response and captured starts."""
import argparse
import json
from functools import partial
from pathlib import Path

import cv2
import gymnasium as gym
import mujoco
import numpy as np

from feed_env import ACTION_SCALE, FeedEnv
from motor_response import MeasuredResponse, RUNS, transitions
from ppo_pickup import Pickup, ROOT
from real_ppo import wrist_projection
from train_varied import VariedEnv

OUT = ROOT / "runs/v19"
BASE = ROOT / "runs/v18"
DECISIONS = 360  # 80 ms per policy decision; about 29 seconds in the model


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    errors, changes = transitions()
    poses, cookies, sources = [], [], []
    for path in sorted(RUNS.glob("*/start.json")):
        try:
            positions = json.loads(path.read_text())
            wrist = cv2.imread(str(path.with_name("start_wrist.png")))
            webcam = cv2.imread(str(path.with_name("start_webcam.png")))
            # Some early trials used different filenames or had no completed capture.
            if wrist is None or webcam is None:
                continue
            c = Pickup(positions,wrist,webcam,corrected_pose=True)
            view = wrist_projection(c.m,positions,c.camera)
            relative = c.centers[0] - view.site("tcp").xpos
            if -0.080 <= relative[2] <= -0.010:
                poses.append(view.ctrl.copy())
                cookies.append(c.centers[0][:2].copy())
                sources.append(path.parent.name)
            c.env.close()
        except ValueError as exc:
            print("Skip capture",path.parent.name,exc,flush=True)
    if not poses:
        raise RuntimeError("No valid captured viewing poses.")
    normalizer = np.load(BASE / "pickup_actor.npz")
    np.savez_compressed(folder/"motor_data.npz",errors=errors,changes=changes,poses=poses,cookies=cookies,
                        tracking_std=np.sqrt(normalizer["var"][12:17]))
    (folder/"motor_data.json").write_text(json.dumps(dict(intervals=len(errors),start_captures=sources),indent=2))
    print(f"Prepared {len(errors)} physical motor intervals and {len(poses)} starting poses.",flush=True)


class MotorEnv(VariedEnv):
    """The same observation and task, with lagged commands and varied starting poses."""
    def __init__(self, data, mode="mixed", pickup_only=False):
        super().__init__(layout="remeasured")
        with np.load(data) as saved:
            self.response = MeasuredResponse(saved["errors"], saved["changes"])
            self.poses = saved["poses"]
            self.cookies = saved["cookies"]
            self.tracking_std = saved["tracking_std"]
        self.mode = mode
        self.pickup_only = pickup_only

    def reset(self, *, seed=None, options=None):
        _, _ = super().reset(seed=seed,options=options)
        rng = self.np_random
        if self.mode == "ideal":
            self.severity = np.zeros(5)
        elif self.mode == "measured":
            self.severity = np.ones(5)
        else:
            # Mix nominal responses, intermediate responses and the measured extreme.
            severity = rng.choice([0.0, 1.0, rng.uniform(0.2,0.9)], p=[0.25,0.25,0.50])
            self.severity = np.clip(severity + rng.uniform(-0.1,0.1,5)*(0 < severity < 1),0,1)
        self.tracking_cap = 1.0 if self.mode == "measured" else float(rng.choice([1,3,10]))
        self.captured_start = False
        start_probability = 0.85 if self.pickup_only and self.mode == "mixed" else 0.60
        if rng.random() < start_probability:
            self._captured_pose(rng)
        self.logical = self.d.ctrl.copy()
        self.decisions = 0
        self.ever_lifted = False
        return self._motor_obs(), {}

    def _captured_pose(self, rng):
        m,d=self.m,self.d
        initial = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
        i=int(rng.integers(len(self.poses)))
        q=self.poses[i].copy()
        q[:5]+=rng.uniform(-0.025,0.025,5)
        q=np.clip(q,self.lo,self.hi)
        d.qpos[self.qadr]=q
        d.joint("gripper_follow").qpos[:]=q[-1]
        d.ctrl[:]=q
        d.qvel[:]=0
        d.qpos[self.snack_qadr:self.snack_qadr+2]=self.cookies[i]+rng.uniform(-0.008,0.008,2)
        mujoco.mj_forward(m,d)
        # Some real poses have simulated contact because of calibration uncertainty.
        # Do not train an episode that starts with a collision.
        bodies = m.geom_bodyid[d.contact.geom]
        in_robot = np.isin(bodies,self.robot)
        external = np.any(in_robot[:,0]!=in_robot[:,1])
        if external:
            d.qpos[:],d.qvel[:],d.ctrl[:]=initial
            mujoco.mj_forward(m,d)
        else:
            self.captured_start=True
            self.snack_z0=d.xpos[self.snack,2]

    def _motor_obs(self):
        obs=VariedEnv._obs(self)
        tracking=self.logical[:5]-self.d.qpos[self.qadr[:5]]
        cap=self.tracking_std*self.tracking_cap
        obs[12:17]=np.clip(tracking,-cap,cap)
        return obs

    def step(self, action):
        action=np.clip(action,-1,1)
        d=self.d
        q=d.qpos[self.qadr].copy()
        self.logical=np.clip(self.logical+ACTION_SCALE*action,self.lo,self.hi)
        # Match the physical control bounds, including the measured negative shoulder/elbow resistance.
        lower=np.deg2rad([2,4,4,2,2])
        self.logical[:5]=np.clip(self.logical[:5],q[:5]-lower,q[:5]+np.deg2rad(2))
        effective=self.logical.copy()
        if np.any(self.severity):
            ideal=self.logical[:5]-q[:5]
            measured=self.response.sample(ideal,self.np_random)
            effective[:5]=np.clip(q[:5]+(1-self.severity)*ideal+self.severity*measured,self.lo[:5],self.hi[:5])
        total=0.0
        # Two original 40 ms physics intervals approximate the 100 ms real command cadence.
        for _ in range(2):
            _,reward,terminated,_,info=FeedEnv.step(self,(effective-d.ctrl)/ACTION_SCALE)
            total+=reward
            self.ever_lifted|=bool(info["reward_terms"]["lift"])
            if terminated or (self.pickup_only and self.ever_lifted):
                break
        if self.grip_stop.hold is not None:
            self.logical[5]=d.ctrl[5]
        self.decisions+=1
        info.update(lifted=self.ever_lifted,held=self._held(),captured_start=self.captured_start,
                    motor_severity=float(np.mean(self.severity)))
        if self.pickup_only:
            # Pickup is a terminal stage. A time cost and a terminal reward avoid
            # encouraging the policy to remain near the snack without lifting it.
            held = info["held"]
            local = d.body("gripper").xmat.reshape(3,3).T @ (d.xpos[self.snack]-self._tcp())
            height = np.clip((d.xpos[self.snack,2]-self.snack_z0)/0.020,0,1)
            aligned = abs(local[0])<=0.008 and abs(local[1])<=0.012 and abs(local[2])<=0.006
            premature = max(0,self.m.geom("snack").size[0]+0.005-d.qpos[self.qadr[-1]])/0.025
            total = -0.05-0.2*min(np.linalg.norm(local)/0.1,2)+0.10*held+0.10*height
            if not held:
                total -= 0.05*(1-d.body("gripper").xmat.reshape(3,3)[2,2])
                if not aligned:total-=0.2*premature
            pickup_success = self.ever_lifted and not terminated
            if pickup_success:total+=20
            if terminated:total-=20
            info["feed_success"]=info["is_success"]
            info["is_success"]=pickup_success
            terminated=terminated or pickup_success
            return self._motor_obs(),float(total),terminated,self.decisions>=DECISIONS,info
        return self._motor_obs(), total/2, terminated, self.decisions>=DECISIONS, info


def reward_scale(env):
    return gym.wrappers.TransformReward(env,lambda reward:reward*0.01)


def train(folder,steps,n_envs,resume=None,smoke=False,pickup_only=False,initial_model=None,initial_norm=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback,CheckpointCallback,EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv,DummyVecEnv,VecNormalize

    torch.set_num_threads(4)
    data=folder/"motor_data.npz"
    factory=partial(MotorEnv,data=str(data),pickup_only=pickup_only)
    vec_cls=DummyVecEnv if smoke else SubprocVecEnv
    env=make_vec_env(factory,n_envs=n_envs,vec_env_cls=vec_cls,wrapper_class=reward_scale,seed=19000)
    model_path=Path(resume) if resume else Path(initial_model) if initial_model else BASE/"best/best_model.zip"
    if resume:
        checkpoint_norm=model_path.with_name(model_path.stem.replace("ppo_feed_","ppo_feed_vecnormalize_")+".pkl")
        norm_path=checkpoint_norm if checkpoint_norm.exists() else folder/"vecnorm.pkl"
    else:
        norm_path=Path(initial_norm) if initial_norm else BASE/"vecnorm.pkl"
    norm=VecNormalize.load(str(norm_path),env)
    norm.training=False
    callbacks=[]
    eval_env=None
    try:
        model=PPO.load(str(model_path),env=norm,device="cpu",n_steps=16 if smoke else 512,
                       batch_size=16 if smoke else 256,n_epochs=2 if smoke else 5,
                       learning_rate=3e-5,target_kl=0.02,seed=19,verbose=1,
                       tensorboard_log=str(folder/"tb"))
        if pickup_only and not resume:
            # The full-task critic predicts different returns. Retain actor weights,
            # initialize the new value estimate and warm it up before actor updates.
            for network in (model.policy.mlp_extractor.value_net,model.policy.value_net):
                network.apply(lambda module:model.policy.init_weights(module,gain=1.0))
            model.policy.optimizer=model.policy.optimizer_class(model.policy.parameters(),lr=3e-5,
                                                                 **model.policy.optimizer_kwargs)

            class WarmValue(BaseCallback):
                def _on_training_start(self):
                    self.parts=(self.model.policy.mlp_extractor.policy_net,self.model.policy.action_net)
                    for part in self.parts:part.requires_grad_(False)
                    self.model.policy.log_std.requires_grad_(False)

                def _on_step(self):
                    if self.num_timesteps >= (32 if smoke else 8192):
                        for part in self.parts:part.requires_grad_(True)
                        self.model.policy.log_std.requires_grad_(True)
                    return True
            callbacks.append(WarmValue())
        if not smoke:
            eval_factory=partial(MotorEnv,data=str(data),mode="measured",pickup_only=pickup_only)
            eval_env=VecNormalize.load(str(norm_path),make_vec_env(eval_factory,n_envs=4,seed=29000))
            eval_env.training=False;eval_env.norm_reward=False
            callbacks.extend([CheckpointCallback(max(1,32768//n_envs),str(folder/"ckpt"),"ppo_feed",save_vecnormalize=True),
                       EvalCallback(eval_env,n_eval_episodes=16,eval_freq=max(1,32768//n_envs),
                                    best_model_save_path=str(folder/"best"),log_path=str(folder))])
        model.learn(total_timesteps=steps,callback=callbacks,reset_num_timesteps=not bool(resume))
        model.save(str(folder/"ppo_feed"));norm.save(str(folder/"vecnorm.pkl"))
        print("Saved",folder,"steps",model.num_timesteps,flush=True)
    finally:
        norm.close()
        if eval_env is not None:eval_env.close()


def evaluate(folder,model_path,count,pickup_only=False,initial_norm=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize

    torch.set_num_threads(1)
    model=PPO.load(str(model_path),device="cpu")
    norm_path=folder/"vecnorm.pkl" if (folder/"vecnorm.pkl").exists() else Path(initial_norm) if initial_norm else BASE/"vecnorm.pkl"
    rows=[]
    for mode in ("ideal","mixed","measured"):
        env=MotorEnv(str(folder/"motor_data.npz"),mode,pickup_only)
        norm=VecNormalize.load(str(norm_path),DummyVecEnv([lambda:MotorEnv(str(folder/"motor_data.npz"),mode,pickup_only)]))
        norm.training=False
        try:
            for seed in range(31000,31000+count):
                obs,_=env.reset(seed=seed)
                for step in range(DECISIONS):
                    action=model.predict(norm.normalize_obs(obs),deterministic=True)[0]
                    obs,_,term,trunc,info=env.step(action)
                    if term or trunc:break
                rows.append(dict(mode=mode,seed=seed,lift=info["lifted"],clean=(not pickup_only and info["is_success"] and not info["hit_person"]),
                                 success=info["is_success"] and not info["hit_person"],
                                 hit=info["hit_person"],held=info["held"],captured_start=info["captured_start"],
                                 distance_mm=float(1000*info["dist"]),steps=step+1))
            group=[r for r in rows if r["mode"]==mode]
            print(mode,"lift",sum(r["lift"] for r in group),"pickup success" if pickup_only else "clean",sum(r["success"] for r in group),
                  "hit",sum(r["hit"] for r in group),"of",count,flush=True)
        finally:
            env.close();norm.close()
    resolved=Path(model_path).resolve()
    name=("baseline" if resolved.is_relative_to(BASE) else Path(model_path).stem
          if resolved.is_relative_to(folder.resolve()) else "initial_model")
    (folder/f"evaluation_{name}.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--steps",type=int,default=204800)
    parser.add_argument("--envs",type=int,default=8)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--evaluate",type=Path)
    parser.add_argument("--count",type=int,default=24)
    parser.add_argument("--pickup-only",action="store_true")
    parser.add_argument("--initial-model",type=Path)
    parser.add_argument("--initial-norm",type=Path)
    args=parser.parse_args()
    if args.prepare:prepare(args.out)
    if args.train:train(args.out,args.steps,args.envs,args.resume,args.smoke,args.pickup_only,args.initial_model,args.initial_norm)
    if args.evaluate:evaluate(args.out,args.evaluate,args.count,args.pickup_only,args.initial_norm)
