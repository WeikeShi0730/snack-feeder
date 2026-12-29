"""Offline replay of the physical PPO joint-response measurements."""
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ppo_pickup import Pickup, ACTION_FRACTION, ROOT
from evaluate_snacks import cookie_model
from feed_env import ACTION_SCALE, FeedEnv
from real_ppo import PLATE_HEIGHT, THICKNESS, wrist_projection

RUNS = ROOT / "runs/real/vision/ppo_pickup"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LEAD_EDGES = np.array([0, 0.15, 0.5, 1, 2, 3, 4.01])  # degrees, includes extended-lead captures


def transitions():
    errors, changes = [], []
    for path in sorted(RUNS.glob("*/report.json")):
        rows = json.loads(path.read_text())["steps"]
        for before, after in zip(rows, rows[1:]):
            error = [before["goal"][name] - before["positions"][name] for name in JOINTS]
            change = [after["positions"][name] - before["positions"][name] for name in JOINTS]
            errors.append(error)
            changes.append(change)
    return np.asarray(errors), np.asarray(changes)


class MeasuredResponse:
    """Sample observed encoder increments for similar command errors.

    This is a stress-test approximation, not a fitted rigid-body motor model.
    It uses only measured increments and the nearest populated error bin.
    """
    def __init__(self, errors, changes):
        self.bins = {}
        for j in range(5):
            for direction in (-1, 1):
                for k, (lo, hi) in enumerate(zip(LEAD_EDGES, LEAD_EDGES[1:])):
                    mask = (direction * errors[:, j] >= lo) & (direction * errors[:, j] < hi)
                    if np.any(mask):
                        self.bins[j, direction, k] = changes[mask, j]
        self.lookup = {}
        for j in range(5):
            for direction in (-1,1):
                available = [key for key in self.bins if key[:2] == (j,direction)]
                if available:
                    for k in range(len(LEAD_EDGES)-1):
                        nearest = min(available,key=lambda key:abs(key[2]-k))
                        self.lookup[j,direction,k] = self.bins[nearest]

    def sample(self, error_rad, rng):
        result = np.zeros(5)
        for j, error in enumerate(np.rad2deg(error_rad)):
            direction = 1 if error >= 0 else -1
            k = int(np.clip(np.searchsorted(LEAD_EDGES, abs(error), side="right") - 1, 0, len(LEAD_EDGES)-2))
            values = self.lookup.get((j,direction,k))
            if values is not None:
                result[j] = rng.choice(values)
        return np.deg2rad(result)


def replay(folder, response, seed, action_fraction=ACTION_FRACTION, physics_intervals=2, tracking_mode="bounded",
           extended_lead=False, grasp_plane_hold=False, actor_path=None, visual_lateral=False):
    positions = json.loads((folder / "start.json").read_text())
    actor_arg = {} if actor_path is None else {"actor_path": actor_path}
    controller = Pickup(positions, cv2.imread(str(folder / "start_wrist.png")),
                        cv2.imread(str(folder / "start_webcam.png")), corrected_pose=True,
                        bounded_arm_error=True, **actor_arg)
    env = FeedEnv(model=cookie_model(50, 8.5, "remeasured"))
    try:
        env.reset(seed=0)
        m, d = env.m, env.d
        view = wrist_projection(m, positions, controller.camera)
        d.qpos[env.qadr] = view.ctrl
        d.joint("gripper_follow").qpos[:] = view.ctrl[5]
        d.ctrl[:] = view.ctrl
        d.qvel[:] = 0
        m.body_pos[env.person] = env.person_pos0
        d.qpos[env.snack_qadr:env.snack_qadr+3] = [*controller.centers[0][:2], PLATE_HEIGHT + THICKNESS/2]
        mujoco.mj_forward(m, d)
        env.snack_z0 = d.xpos[env.snack, 2]
        logical = d.ctrl.copy()
        rng = np.random.default_rng(seed)
        limit = np.sqrt(controller.actor.p["var"][12:17])
        status = "no lift"
        grasp_hold = None
        acquired = False
        control_view = mujoco.MjData(controller.m)
        for step in range(600):
            q = d.qpos[env.qadr].copy()
            obs = env._obs()
            tracking = logical[:5]-q[:5]
            obs[12:17] = (np.clip(tracking, -limit, limit) if tracking_mode == "bounded"
                          else np.zeros(5) if tracking_mode == "zero" else tracking)
            obs[-3:] = controller.feed - d.xpos[env.snack]
            action = controller.actor(obs)
            if visual_lateral and grasp_hold is None and not acquired:
                control_view.qpos[controller.env.qadr] = q
                control_view.joint("gripper_follow").qpos[:] = q[-1]
                mujoco.mj_forward(controller.m,control_view)
                controller.extended_lead = extended_lead
                action = controller.lateral_action(control_view,action,obs[-6:-3])
            logical = np.clip(logical + ACTION_SCALE * action_fraction * action, env.lo, env.hi)
            lower = np.deg2rad([2,4,4,2,2] if extended_lead else [2]*5)
            logical[:5] = np.clip(logical[:5], q[:5] - lower, q[:5] + np.deg2rad(2))
            logical[5] = max(logical[5], 0.021)  # 50% of the nominal 42 mm per-jaw travel
            if grasp_plane_hold and not acquired:
                rotation = d.body("gripper").xmat.reshape(3,3)
                local = rotation.T@(d.xpos[env.snack]-d.site("tcp").xpos)
                if grasp_hold is None and abs(local[0])<=0.008 and abs(local[1])<=0.012 and -0.004<=local[2]<=0.003 and rotation[2,2]>=0.95:
                    grasp_hold = q[:5].copy()
                if grasp_hold is None:
                    logical[5] = max(logical[5],q[5])
                else:
                    logical[:5] = grasp_hold
                if env._held():
                    acquired = True
            effective = logical.copy()
            if response is not None:
                effective[:5] = np.clip(q[:5]+response.sample(logical[:5]-q[:5], rng), env.lo[:5], env.hi[:5])
            # Give the physical-rate command two physics control intervals (80 ms).
            for _ in range(physics_intervals):
                _, _, terminated, _, info = env.step((effective-d.ctrl)/ACTION_SCALE)
                if terminated or (env._held() and d.xpos[env.snack, 2]-env.snack_z0 > 0.020):
                    status = "hit" if info["hit_person"] else "lift" if env._held() else "dropped"
                    break
            if status != "no lift":
                break
            if np.linalg.norm((d.site("tcp").xpos - d.xpos[env.snack])[:2]) > 0.080:
                status = "left pickup region"
                break
        return dict(capture=folder.name, mode="measured response" if response else "ideal commands", seed=seed,
                    result=status, decisions=step+1, final_held=env._held())
    finally:
        env.close()


def main():
    errors, changes = transitions()
    response = MeasuredResponse(errors, changes)
    stats = []
    for j, name in enumerate(JOINTS):
        for direction in (-1, 1):
            for k, values in sorted((key[2], value) for key, value in response.bins.items()
                                      if key[:2] == (j, direction)):
                stats.append(dict(joint=name, direction=direction, lead_deg=LEAD_EDGES[k:k+2].tolist(),
                                  intervals=len(values), stationary=float(np.mean(abs(values)<0.05)),
                                  median_change_deg=float(np.median(values))))
    folders = [p.parent for p in sorted(RUNS.glob("*/start.json"))][-4:]
    results = []
    for folder in folders:
        for mode, seeds in ((None, (0,)), (response, (0,1,2))):
            for seed in seeds:
                row = replay(folder, mode, seed)
                results.append(row)
                print(row, flush=True)
    path = RUNS / "motor_response.json"
    path.write_text(json.dumps(dict(intervals=len(errors), stats=stats, replays=results), indent=2))
    print("Report", path, flush=True)


if __name__ == "__main__":
    main()
