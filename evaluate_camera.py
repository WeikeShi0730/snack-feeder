"""Run 14 with paired observations. Use --isolate to compare cookie, mouth and tracking errors."""
import csv
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from feed_env import ACTION_SCALE, FeedEnv
from test_feed_env import ARM, DOWN, GRIP_PREGRASP, LOOK, solve_ik
from vision import Eyes

OUT = Path(__file__).parent / "runs/v14"


def episode(env, eyes, predict, seed, variant, mode, estimates, continuous=False, diagnostics=None):
    env.reset(seed=seed)
    d = env.d
    first = None
    lifted = carrying = False
    cookie_mm = mouth_mm = np.nan
    camera_cookie = mode not in ("control", "mouth_camera")
    camera_mouth = mode not in ("control", "cookie_camera")
    grasped = False
    samples = []

    def result(status, contacts=""):
        if diagnostics is not None:
            diagnostics.update(lifted=lifted, final_held=env._held(),
                               fell_below_desk=d.xpos[env.snack, 2] < -0.05)
        row = mode, seed, status, first, env.steps, contacts, cookie_mm, mouth_mm
        return row + (samples,) if variant == "wrist" else row

    if camera_cookie or camera_mouth:
        eyes.reset(seed)
    if camera_mouth:
        if "feed" not in estimates:
            estimates["feed"] = eyes.feed()
        feed = estimates["feed"]
        if feed is None:
            return result("no face")
        mouth_mm = np.linalg.norm(feed - d.site("feed").xpos) * 1000
    else:
        feed = d.site("feed").xpos.copy()

    q = solve_ik(env, mujoco.MjData(env.m), d.ctrl[:ARM].copy(), LOOK, DOWN)
    goal = np.array([*q, GRIP_PREGRASP])
    home = d.ctrl.copy()
    while True:
        if camera_cookie and env.steps == 40:
            if "cookie" not in estimates:
                estimates["cookie"] = eyes.cookie()
            cookie = estimates["cookie"]
            if cookie is None:
                return result("no cookie")
            if mode in ("corrected", "both"):
                # Mean sideways bias at the fixed look pose, seeds 1000-1029.
                cookie = cookie + np.array([0.00233, 0.00105, 0])
            cookie_mm = np.linalg.norm((cookie - d.xpos[env.snack])[:2]) * 1000
            if diagnostics is not None:
                diagnostics["height_error_mm"] = (cookie[2] - d.xpos[env.snack, 2]) * 1000
                diagnostics["position_error_mm"] = np.linalg.norm(cookie - d.xpos[env.snack]) * 1000
        if env.steps < 40:
            action = (goal - d.ctrl) / max(1, 35 - env.steps) / ACTION_SCALE
        elif variant != "hover" and env.steps < 80:
            action = (home - d.ctrl) / max(1, 75 - env.steps) / ACTION_SCALE
        else:
            if mode != "control":
                # Estimate pickup from the jaw opening and the last image, without contact labels.
                tcp = env._tcp()
                joints = d.qpos[env.qadr]
                if mode == "true_after_grasp" and not grasped:
                    grasped = env._held()
                if not camera_cookie or grasped:
                    cookie = d.xpos[env.snack].copy()
                elif variant in ("track", "wrist"):
                    # A closing pad can push the cookie along the gripper's local x axis.
                    rotation = d.body("gripper").xmat.reshape(3, 3)
                    if not carrying and np.linalg.norm(cookie - tcp) < 0.012:
                        offset = rotation.T @ (cookie - tcp)
                        clearance = max(0, joints[-1] - eyes.cookie_diameter / 2)
                        offset[0] = np.clip(offset[0], -clearance, clearance)
                        cookie = tcp + rotation @ offset
                        carrying = clearance == 0
                    sample = env.steps >= 130 if continuous else env.steps in (140, 155, 175, 200, 250, 299)
                    reading = None
                    if sample and mode in ("wrist", "both") and (carrying or continuous):
                        reading = eyes.carried_offset()
                    if carrying:
                        if reading is not None:
                            offset = reading
                        cookie = tcp + rotation @ offset
                    if variant == "wrist" and sample:
                        # Scoring only. A missing reading keeps the previous offset.
                        used = carrying and mode in ("wrist", "both") and reading is not None
                        error = np.linalg.norm(cookie - d.xpos[env.snack]) * 1000
                        sample_row = (env.steps, carrying, used, env._held(), error)
                        if continuous:
                            image_error = np.nan if reading is None else np.linalg.norm(
                                tcp + rotation @ reading - d.xpos[env.snack]) * 1000
                            sample_row += (image_error,)
                        samples.append(sample_row)
                else:
                    if not carrying and 2 * joints[-1] <= eyes.cookie_diameter + 0.001:
                        carrying = np.linalg.norm(cookie - tcp) < 0.010
                    if carrying:
                        cookie = tcp.copy()
                obs = np.concatenate([joints, d.qvel[env.dadr], d.ctrl - joints,
                                      cookie - tcp, feed - cookie]).astype(np.float32)
            action = predict(obs)
        obs, _, terminated, truncated, info = env.step(action)
        lifted |= info["reward_terms"]["lift"] > 0
        if first is None and info["is_success"]:
            first = env.steps
        if terminated or truncated:
            break
    if info["hit_person"]:
        contacts = {"/".join(env.m.geom(g).name or env.m.body(env.m.geom_bodyid[g]).name for g in c.geom)
                    for c in d.contact if env.person in env.m.geom_bodyid[c.geom]}
        return result("hit", ";".join(sorted(contacts)))
    return result("clean" if info["is_success"] else "lost" if lifted else "no lift")


def test(start, variant, modes, count=75, continuous=False):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = FeedEnv()
    norm = VecNormalize.load(str(OUT / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    norm.training = False
    model = PPO.load(OUT / "ppo_feed", device="cpu")
    eyes = Eyes(env)

    def predict(obs):
        return model.predict(norm.normalize_obs(obs), deterministic=True)[0]

    try:
        rows = []
        for seed in range(start, start + count):
            # All modes follow the same path until both pictures have been taken.
            estimates = {}
            for mode in modes:
                rows.append(episode(env, eyes, predict, seed, variant, mode, estimates, continuous))
        return rows
    finally:
        for renderer in eyes.renderers.values():
            renderer.close()
        eyes.landmarker.close()
        norm.close()


if __name__ == "__main__":
    variant = "hover" if "--hover" in sys.argv else "static" if "--static" in sys.argv else "track"
    modes = ("control", "camera")
    output = variant
    start = 1000
    if "--wrist" in sys.argv:
        variant = output = "wrist"
        modes = ("camera", "corrected", "wrist", "both")
        start = 6000
    if "--isolate" in sys.argv:
        if variant != "track":
            sys.exit("--isolate requires the default tracker")
        modes += ("cookie_camera", "mouth_camera", "true_after_grasp")
        output = "isolate"
    continuous = "--continuous" in sys.argv
    if continuous:
        variant, output = "wrist", "continuous"
        modes = ("both",)
        rows = test(7000, variant, modes, count=10, continuous=True)
    else:
        with Pool(8) as pool:
            rows = sum(pool.starmap(test, [(s, variant, modes) for s in range(start, start + 600, 75)]), [])
    if variant == "wrist":
        with (OUT / ("wrist_continuous_samples.csv" if continuous else "wrist_samples.csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            header = ["mode", "seed", "step", "carrying", "updated", "held", "error_mm"]
            writer.writerow(header + (["image_error_mm"] if continuous else []))
            writer.writerows((row[0], row[1], *sample) for row in rows for sample in row[-1])
        rows = [row[:-1] for row in rows]
    with (OUT / f"camera_{output}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "seed", "status", "first_feed_step", "steps", "contacts", "cookie_mm", "mouth_mm"])
        writer.writerows(rows)
    for mode in modes:
        subset = [r for r in rows if r[0] == mode]
        print(mode, Counter(r[2] for r in subset), Counter(r[5] for r in subset if r[5]))
