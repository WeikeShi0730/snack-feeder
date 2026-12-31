"""Gymnasium env: the SO-101 arm takes the cookie from the plate and holds it at the person's mouth.

Check it:  uv run test_feed_env.py          Watch it:  uv run test_feed_env.py --view
"""
import time
from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np

from grip_stop import GripStop

XML = Path(__file__).parent / "assets/so101_mj/office_scene.xml"
FRAME_SKIP = 8                       # physics steps per action: 8 * 5 ms = 40 ms, 25 actions per second
EPISODE_STEPS = 300                  # 12 s
ACTION_SCALE = np.array([0.06] * 5 + [0.00028])  # 40 ms at 1.5 rad/s and 14 mm/s total opening
SUCCESS_DIST = 0.05                  # m, snack to the feed target 2 cm in front of the lips
LIFT_HEIGHT = 0.02                   # m, the snack counts as lifted above this height
GRASP_STEPS = 5                      # 200 ms at 25 actions per second
GRASP_SLIP = 0.002                   # m, maximum relative movement during the grasp check
SNACK_RADIUS, MOUTH_RANGE, JOINT_RANGE = 0.03, 0.02, 0.05   # randomization at reset: m, m, rad
REFERENCE = (44, 20)  # diameter and thickness of the scene cookie in mm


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


class FeedEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 25}

    def __init__(self, render_mode=None, *, model=None):
        self.render_mode, self.viewer = render_mode, None
        self.m = m = mujoco.MjModel.from_xml_path(str(XML)) if model is None else model
        self.d = mujoco.MjData(m)
        self.lo, self.hi = m.actuator_ctrlrange.T
        jid = m.actuator_trnid[:, 0]
        self.qadr, self.dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.snack_qadr = m.jnt_qposadr[m.body("snack").jntadr[0]]
        self.snack, self.person = m.body("snack").id, m.body("person").id
        self.left_jaw, self.right_jaw = m.body("left_jaw").id, m.body("right_jaw").id
        self.grasp_history = deque(maxlen=GRASP_STEPS)
        self.robot = np.flatnonzero(m.body_rootid == m.body("base").id)
        self.person_pos0 = m.body_pos[self.person].copy()
        self.action_space = gym.spaces.Box(-1, 1, (m.nu,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (24,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        m, d, rng = self.m, self.d, self.np_random
        mujoco.mj_resetData(m, d)
        self.grip_stop = GripStop(m)
        r, a = SNACK_RADIUS * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)   # uniform on a disc
        d.qpos[self.snack_qadr:self.snack_qadr + 2] += r * np.cos(a), r * np.sin(a)
        m.body_pos[self.person] = self.person_pos0 + rng.uniform(-MOUTH_RANGE, MOUTH_RANGE, 3)
        d.qpos[self.qadr] = np.clip(rng.uniform(-JOINT_RANGE, JOINT_RANGE, m.nu), self.lo, self.hi)
        d.joint("gripper").qpos[:] = d.joint("gripper_follow").qpos[:] = 0.030
        d.ctrl[:] = d.qpos[self.qadr]
        mujoco.mj_step(m, d, 50)     # let the snack settle
        self.snack_z0 = d.xpos[self.snack, 2]
        self.steps = 0
        self.grasp_history.clear()
        self.render()
        return self._obs(), {}

    def step(self, action):
        m, d = self.m, self.d
        action = np.clip(action, -1, 1)
        start = d.ctrl.copy()
        goal = np.clip(start + ACTION_SCALE * action, self.lo, self.hi)
        for k in range(1, FRAME_SKIP + 1):   # ramp: one 40 ms jump jerks the stiff servos and shakes the snack out
            d.ctrl[:] = start + (goal - start) * k / FRAME_SKIP
            self.grip_stop.step(m, d)
        mujoco.mj_forward(m, d)      # positions and contacts of the new state
        self.steps += 1
        self._update_grasp()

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
        return self.d.site("tcp").xpos

    def _opposed_contacts(self):
        # Contact normals point from geom 0 to geom 1.
        bodies = self.m.geom_bodyid[self.d.contact.geom]
        snack_first = bodies[:, 0] == self.snack
        snack_second = bodies[:, 1] == self.snack
        axis = self.d.body("gripper").xmat.reshape(3, 3)[:, 0]
        normals = self.d.contact.frame[:, :3] @ axis
        # Orient normals as forces on the snack. Each jaw must press inward.
        inward = np.where(snack_second, normals, -normals)
        jaws = np.where(snack_first, bodies[:, 1], bodies[:, 0])
        snack_contact = snack_first | snack_second
        return (np.any(snack_contact & (jaws == self.left_jaw) & (inward > 0.5))
                and np.any(snack_contact & (jaws == self.right_jaw) & (inward < -0.5)))

    def _update_grasp(self):
        if not self._opposed_contacts():
            self.grasp_history.clear()
            return
        rot = self.d.body("gripper").xmat.reshape(3, 3)
        relative = rot.T @ (self.d.xpos[self.snack] - self._tcp())
        self.grasp_history.append(relative)

    def _held(self):
        if len(self.grasp_history) < GRASP_STEPS or not self._opposed_contacts():
            return False
        offsets = np.asarray(self.grasp_history)
        return bool(np.max(np.linalg.norm(offsets - offsets[0], axis=1)) <= GRASP_SLIP)

    def _touch(self, body_a, body_b):
        b = self.m.geom_bodyid[self.d.contact.geom]
        a, c = np.isin(b, body_a), np.isin(b, body_b)
        return bool(np.any(a[:, 0] & c[:, 1] | a[:, 1] & c[:, 0]))

    def _obs(self):
        d, q, snack = self.d, self.d.qpos[self.qadr], self.d.xpos[self.snack]
        return np.concatenate([
            q,                                  # 5 angles (rad) and one jaw displacement (m)
            d.qvel[self.dadr],                  # 6 joint speeds
            d.ctrl - q,                         # 6 target minus position: shows the load, e.g. "jaws hold something"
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
