"""Records what a trained policy does, to see how a run fails.

uv run watch_run.py runs/v4          writes runs/v4/watch.mp4 (needs ffmpeg)
Two episodes: a normal start, then a start with the cookie already grasped and lifted (expert step 100).
"""
import subprocess
import sys
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from feed_env import FeedEnv
from render_video import PhotoRenderer
from test_feed_env import run_expert

W, H = 960, 540


def find_policy(run):
    for algo in (SAC, PPO):
        name = algo.__name__.lower() + "_feed"
        if (run / f"{name}.zip").exists():
            return algo, run / name, run / "vecnorm.pkl"
    # a crashed run has no final model: take the last checkpoint
    last = max((run / "ckpt").glob("*_feed_*_steps.zip"), key=lambda p: int(p.stem.split("_")[2]))
    algo_name, _, steps, _ = last.stem.split("_")
    return {"sac": SAC, "ppo": PPO}[algo_name], last.with_suffix(""), \
        run / f"ckpt/{algo_name}_feed_vecnormalize_{steps}_steps.pkl"


if __name__ == "__main__":
    run = Path(sys.argv[1])
    algo, model_path, norm_path = find_policy(run)
    model = algo.load(model_path, device="cpu")
    norm = VecNormalize.load(str(norm_path), DummyVecEnv([FeedEnv]))
    norm.training = False
    env, photo = FeedEnv(), PhotoRenderer(W, H)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.13, 0.02, 0.17], 1.15, 150, -20
    font = ImageFont.load_default(26)
    out = run / "watch.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
         "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], stdin=subprocess.PIPE)

    def frame(text):
        img = Image.fromarray(photo.render(env.m, env.d, cam))
        ImageDraw.Draw(img).multiline_text((20, 15), text, font=font, fill="white", stroke_width=2, stroke_fill="black")
        ffmpeg.stdin.write(img.tobytes())

    for title, start in [("normal start", 0), ("start: cookie already lifted", 100)]:
        env.reset(seed=0)
        if start:
            run_expert(env, seed=0, stop=start)
            env.steps = 0
        label = sys.argv[2] if len(sys.argv) > 2 else algo.__name__     # e.g. "BC": a SAC network trained by copying
        obs, head = env._obs(), f"Run {run.name[1:]} ({label}) - {title}"
        for t in range(300):
            obs, _, terminated, _, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
            status = "SUCCESS" if info["is_success"] else ("held" if env._held() else "not held")
            frame(f"{head}\nstep {t + 1}   cookie to mouth {info['dist']:.2f} m   {status}")
            if terminated:
                for _ in range(25):        # 1 s pause on the end
                    frame(f"{head}\nstep {t + 1}   " + ("HIT THE PERSON" if info["hit_person"] else "DROPPED"))
                break
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print("written", out)
