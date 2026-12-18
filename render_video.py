"""Records the scripted feed with MuJoCo's Filament renderer (realistic lights and materials).

uv run render_video.py          writes feed.mp4 (needs ffmpeg)
"""
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer

from feed_env import XML, FeedEnv
from test_feed_env import run_expert

W, H = 1280, 720
ROUGHNESS = {  # 0 = mirror, 1 = matte; all other materials (the arm) use 0.42, like printed plastic
    "desk": 0.45, "floor": 0.5, "wall": 0.9, "chair": 0.6, "plate": 0.15, "mug": 0.18,
    "keyboard": 0.5, "mouse": 0.4, "cookie": 0.95, "monitor_plastic": 0.45, "lens": 0.05, "stand_metal": 0.3,
}


def photo_model():
    """The office scene with physical lights and materials. The physics stays the same."""
    s = mujoco.MjSpec.from_file(str(XML))
    for light in list(s.lights):
        s.delete(light)
    ibl = s.add_texture(name="ibl", type=mujoco.mjtTexture.mjTEXTURE_2D, content_type="image/ktx",
                        file=str(Path(mujoco.__file__).parent / "studio/assets/ibl.ktx"))
    T = mujoco.mjtLightType
    s.worldbody.add_light(type=T.mjLIGHT_IMAGE, texture=ibl.name, intensity=4500, diffuse=[1, 1, 1], castshadow=False)
    s.worldbody.add_light(type=T.mjLIGHT_SPOT, pos=[1.3, -0.5, 1.7], dir=[-0.75, 0.4, -1], cutoff=70, range=20,
                          intensity=110000, diffuse=[1, 0.93, 0.82], bulbradius=0.15)    # warm main light
    s.worldbody.add_light(type=T.mjLIGHT_SPOT, pos=[-0.9, -1.0, 1.9], dir=[0.5, 0.6, -1], cutoff=70, range=20,
                          intensity=9000, diffuse=[0.85, 0.92, 1], bulbradius=0.2)       # weak cool light
    for mat in s.materials:
        if mat.name.startswith("screen"):
            mat.emission = 0         # the environment light is enough to show the screens
        elif mat.name != "person":   # with a roughness, Filament draws a white patch on the shirt
            mat.roughness = ROUGHNESS.get(mat.name, 0.42)
            mat.metallic = 0.9 if mat.name == "stand_metal" else 0
    s.site("tcp").rgba[3] = 0        # hide the green marker
    s.add_text(name="filament.shadows.type", data="pcss")                                # soft shadows
    s.add_text(name="filament.cg.tone_mapping", data="aces")
    s.add_numeric(name="filament.cg.exposure", data=[0.9], size=1)
    s.add_numeric(name="filament.cg.contrast", data=[1.15], size=1)
    return s.compile()


class PhotoRenderer:
    def __init__(self, width=W, height=H):
        self.m = photo_model()
        self.d = mujoco.MjData(self.m)
        self.pixels = np.empty((height, width, 3), np.uint8)
        api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL    # the default backend crashes on this Windows build
        self.ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=api))
        self.r = renderer.Renderer(self.ctx)
        self.scene = model_scene.ModelScene(self.ctx, self.m, self.r.scene("scene"))
        self.r.target("image", self.pixels)

    def render(self, m, d, cam):
        """Draws the state of the simulation (m, d). Returns an RGB image that the next call overwrites."""
        self.m.body_pos[:] = m.body_pos               # the env moves the person
        self.d.qpos[:] = d.qpos
        mujoco.mj_forward(self.m, self.d)
        self.scene.update(self.d)
        self.r.render([renderer.View("scene", "image", camera=mujoco.mjv_camera2GLCamera(self.m, self.d, cam))])
        return self.pixels


if __name__ == "__main__":
    env, photo = FeedEnv(), PhotoRenderer()
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.13, 0.02, 0.17], 1.15, 150, -20
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
         "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", "feed.mp4"], stdin=subprocess.PIPE)
    env_step = env.step

    def step_and_record(action):
        out = env_step(action)
        ffmpeg.stdin.write(photo.render(env.m, env.d, cam).tobytes())
        return out

    env.step = step_and_record
    _, info = run_expert(env, seed=0)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print("feed.mp4 written, success:", info["is_success"])
