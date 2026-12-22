"""Gymnasium env: the SO-101 arm takes the cookie from the plate and holds it at the person's mouth.

Check it:  uv run test_feed_env.py          Watch it:  uv run test_feed_env.py --view
"""
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np

XML = Path(__file__).parent / "assets/so101_mj/office_scene.xml"
FRAME_SKIP = 8                       # physics steps per action: 8 * 5 ms = 40 ms, 25 actions per second
EPISODE_STEPS = 300                  # 12 s
ACTION_SCALE = 0.06                  # rad, largest change of a joint target per action (1.5 rad/s)
SUCCESS_DIST = 0.05                  # m, snack to the feed target 2 cm in front of the lips
LIFT_HEIGHT = 0.02                   # m, the snack counts as lifted above this height
HOLD_DIST = 0.01                     # m, jaw middle to snack center; closed jaws beside or on top of it are >= 14 mm
SNACK_RADIUS, MOUTH_RANGE, JOINT_RANGE = 0.03, 0.02, 0.05   # randomization at reset: m, m, rad


class FeedEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 25}

    def __init__(self, render_mode=None):
        self.render_mode, self.viewer = render_mode, None
        self.m = m = mujoco.MjModel.from_xml_path(str(XML))
        self.d = mujoco.MjData(m)
        self.lo, self.hi = m.actuator_ctrlrange.T
        jid = m.actuator_trnid[:, 0]
        self.qadr, self.dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.snack_qadr = m.jnt_qposadr[m.body("snack").jntadr[0]]
        self.tips = [m.geom("fixed_jaw_sph_tip2").id, m.geom("moving_jaw_sph_tip2").id]
        self.snack, self.person = m.body("snack").id, m.body("person").id
        self.fixed_jaw, self.moving_jaw = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
        self.robot = np.flatnonzero(m.body_rootid == m.body("base").id)
        self.person_pos0 = m.body_pos[self.person].copy()
        self.action_space = gym.spaces.Box(-1, 1, (m.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d, rng = self.m, self.d, self.np_random
        mujoco.mj_resetData(m, d)
        r, a = SNACK_RADIUS * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)   # uniform on a disc
        d.qpos[self.snack_qadr:self.snack_qadr + 2] += r * np.cos(a), r * np.sin(a)
        m.body_pos[self.person] = self.person_pos0 + rng.uniform(-MOUTH_RANGE, MOUTH_RANGE, 3)
        d.qpos[self.qadr] = np.clip(rng.uniform(-JOINT_RANGE, JOINT_RANGE, m.nu), self.lo, self.hi)
        d.ctrl[:] = d.qpos[self.qadr]
        mujoco.mj_step(m, d, 50)     # let the snack settle
        self.snack_z0 = d.xpos[self.snack, 2]
        self.steps = 0
        self.render()
        return self._obs(), {}

    def step(self, action):
        m, d = self.m, self.d
        action = np.clip(action, -1, 1)
        start = d.ctrl.copy()
        goal = np.clip(start + ACTION_SCALE * action, self.lo, self.hi)
        for k in range(1, FRAME_SKIP + 1):   # ramp: one 40 ms jump jerks the stiff servos and shakes the snack out
            d.ctrl[:] = start + (goal - start) * k / FRAME_SKIP
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)      # positions and contacts of the new state
        self.steps += 1

        reach = np.linalg.norm(self._tcp() - d.xpos[self.snack])
        dist = np.linalg.norm(d.site("feed").xpos - d.xpos[self.snack])   # closer than the target = fewer points
        held = self._held()
        lifted = held and d.xpos[self.snack, 2] - self.snack_z0 > LIFT_HEIGHT
        success = lifted and dist < SUCCESS_DIST
        hit = self._touch(self.person, self.robot) or self._touch(self.person, self.snack)   # cookie in the face too
        dropped = d.xpos[self.snack, 2] < -0.05    # below the desk top

        # Each stage pays more than the one before it, so the policy has no reason to stop early.
        # All terms but the costs are >= 0: an episode that ends early (hit, dropped) loses the rest.
        terms = {
            "reach": 1 - np.tanh(5 * reach),
            "hold": 0.5 * held,
            "lift": 1.0 * lifted,
            "feed": 4.0 * held * (1 - np.tanh(3 * dist)),   # held, not lifted: pays for each cm up, so lifting is found
            "success": 5.0 * success,
            "action": -0.01 * np.sum(action**2),
            "hit": -5.0 * hit,
        }
        self.render()
        info = {"is_success": bool(success), "hit_person": bool(hit), "dist": dist, "reward_terms": terms}
        return self._obs(), float(sum(terms.values())), bool(hit or dropped), self.steps >= EPISODE_STEPS, info

    def _tcp(self):                  # middle of the two finger tips
        return self.d.geom_xpos[self.tips].mean(axis=0)

    def _held(self):                 # both jaws touch the snack AND it is between them (real grasps: <= 5 mm)
        between = np.linalg.norm(self._tcp() - self.d.xpos[self.snack]) < HOLD_DIST
        return between and self._touch(self.snack, self.fixed_jaw) and self._touch(self.snack, self.moving_jaw)

    def _touch(self, body_a, body_b):
        b = self.m.geom_bodyid[self.d.contact.geom]
        a, c = np.isin(b, body_a), np.isin(b, body_b)
        return bool(np.any(a[:, 0] & c[:, 1] | a[:, 1] & c[:, 0]))

    def _obs(self):
        d, q, snack = self.d, self.d.qpos[self.qadr], self.d.xpos[self.snack]
        return np.concatenate([
            q,                                  # 6 joint angles
            d.qvel[self.dadr],                  # 6 joint speeds
            d.ctrl - q,                         # 6 target minus angle: shows the load, e.g. "jaws hold something"
            snack - self._tcp(),                # 3 gripper -> snack
            d.site("feed").xpos - snack,        # 3 snack -> feed target
        ]).astype(np.float32)

    def render(self):
        if self.render_mode != "human":
            return
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.m, self.d)
        self.viewer.sync()
        time.sleep(FRAME_SKIP * self.m.opt.timestep)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
