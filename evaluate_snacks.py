"""Evaluate Run 14 with variable round cookies.

uv run evaluate_snacks.py           true positions
uv run evaluate_snacks.py --camera  camera positions with fixed and known dimensions
"""
import csv
import sys
from collections import Counter
from multiprocessing import Pool

import mujoco
import numpy as np

from evaluate_camera import OUT, episode
from feed_env import FeedEnv, XML
from vision import COOKIE_DIAMETER, COOKIE_Z, Eyes

DIAMETERS = (40, 45, 50, 55, 60)
THICKNESSES = (6, 10, 14)
START, COUNT = 8000, 40
REFERENCE = (44, 20)


def cookie_model(diameter_mm, thickness_mm, layout=False):
    spec = mujoco.MjSpec.from_file(str(XML))
    if layout:
        from side_layout import configure
        configure(spec, layout)
    geom = spec.geom("snack")
    diameter_scale = diameter_mm / REFERENCE[0]
    thickness_scale = thickness_mm / REFERENCE[1]
    geom.size[:2] *= [diameter_scale, thickness_scale]
    geom.mass *= diameter_scale**2 * thickness_scale
    spec.mesh("cookie").scale[:] *= [diameter_scale, diameter_scale, thickness_scale]
    spec.geom("snack_visual").pos[2] *= thickness_scale
    spec.body("snack").pos[2] += (thickness_mm - REFERENCE[1]) / 2000
    return spec.compile()


def test(diameter, thickness, start, camera, run=OUT, best=False):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(1)
    env = FeedEnv(model=cookie_model(diameter, thickness))
    norm = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([lambda: env]))
    norm.training = False
    model = PPO.load(run / ("best/best_model" if best else "ppo_feed"), device="cpu")
    eyes = Eyes(env) if camera else None
    reference = None if camera else FeedEnv()

    def predict(obs):
        return model.predict(norm.normalize_obs(obs), deterministic=True)[0]

    def run(current, mode, dimensions, seed, estimates):
        diagnostics = {}
        source = "corrected" if camera else "control"
        result = episode(current, eyes, predict, seed, "track", source, estimates,
                         diagnostics=diagnostics)
        mass_g = current.m.body("snack").mass[0] * 1000
        return (mode, seed, *dimensions, mass_g, *result[2:],
                diagnostics.get("height_error_mm", np.nan),
                diagnostics.get("position_error_mm", np.nan),
                diagnostics["lifted"], diagnostics["final_held"], diagnostics["fell_below_desk"])

    rows = []
    try:
        for seed in range(start, start + COUNT):
            if camera:
                estimates = {}
                eyes.cookie_diameter, eyes.cookie_z = COOKIE_DIAMETER, COOKIE_Z
                rows.append(run(env, "camera_fixed", (diameter, thickness), seed, estimates))
                # Supplied dimensions model a snack measured before the episode.
                # Reuse the mouth reading but detect the cookie again with the correct dimensions.
                eyes.cookie_diameter = diameter / 1000
                eyes.cookie_z = COOKIE_Z + (thickness - REFERENCE[1]) / 2000
                known = {"feed": estimates["feed"]}
                rows.append(run(env, "camera_known", (diameter, thickness), seed, known))
            else:
                rows.append(run(reference, "reference", REFERENCE, seed, {}))
                rows.append(run(env, "control", (diameter, thickness), seed, {}))
        print(diameter, thickness, Counter((r[0], r[5]) for r in rows), flush=True)
        return rows
    finally:
        if eyes:
            for renderer in eyes.renderers.values():
                renderer.close()
            eyes.landmarker.close()
        if reference:
            reference.close()
        norm.close()


if __name__ == "__main__":
    camera = "--camera" in sys.argv
    run = OUT.parent / "v15" if "--run15" in sys.argv else OUT
    best = "--best" in sys.argv
    start = 22000 if "--run15" in sys.argv else START
    cases = [(d, h) for d in DIAMETERS for h in THICKNESSES]
    jobs = [(d, h, start + i * COUNT, camera, run, best) for i, (d, h) in enumerate(cases)]
    with Pool(5) as pool:
        rows = sum(pool.starmap(test, jobs), [])
    kind = "camera" if camera else "control"
    path = run / f"snacks_{kind}{'_best' if best else ''}.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "seed", "diameter_mm", "thickness_mm", "mass_g",
                         "status", "first_feed_step", "steps", "contacts", "cookie_mm", "mouth_mm",
                         "height_error_mm", "position_error_mm", "lifted", "final_held", "fell_below_desk"])
        writer.writerows(rows)
    print(Counter((r[0], r[5]) for r in rows))
