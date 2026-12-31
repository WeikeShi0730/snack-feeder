"""Path from the lifted cookie to a fixed point in front of the mouth position. No motor commands."""
from itertools import product

import mujoco
import numpy as np

from mirror_arm import mirror
from real_ppo import wrist_projection
from real_vision import cookie_ellipse

RAISE_HEIGHT = 0.12  # metres above the desk; the cookie clears the plate before it turns
RAISE_PITCH = np.deg2rad(65)  # mostly down; above 75 degrees the wrist would pass its limit
STANDOFF = 0.10  # metres before the target
CLOSE = 0.03  # metres; the cookie edge stops about 2 cm before the mouth
MARGIN = 0.01  # metres; no point of the path may be closer to the target than the stop minus this
ROLL = -np.pi  # one jaw goes below the cookie; the same wrist angle for every pickup direction
TRACKING = 2.0  # degrees; the joint error at which the motion stops
SPACING = 3.0  # degrees of the largest joint between two path samples
COOKIE_SHIFT = 40  # pixels
NEAR = 0.15  # metres between the jaw center and the mouth; inside it the arm is slow
NEAR_SPEED = 0.028  # metres per second, the largest speed near the mouth in the first runs
LIFT_SPEED = dict(shoulder_lift=15, elbow_flex=10)  # degrees per second upward (negative); for the shoulder also downward
FAST = dict(elbow_flex=25)  # degrees per second downward; the elbow reached 28
TURN = 32  # degrees per second for the other joints; the arm slows down by itself if a joint falls behind
FREE_SPEED = 0.10  # metres per second near the mouth, when no face is there or the arm moves away
SAMPLES = 41


def cookie_held(image, reference):
    """The cookie is still at its place between the jaws, in the wrist image."""
    now, before = (cookie_ellipse(i, max_area_fraction=0.30) for i in (image, reference))
    return bool(now and before and np.linalg.norm(np.subtract(now[0], before[0])) <= COOKIE_SHIFT)


def solve(geometry, q, target, pitch):
    """Joint angles for a TCP position and finger pitch (0 = horizontal, 90 degrees = down). Roll stays."""
    m, env = geometry.m, geometry.env
    q, d = q.copy(), mujoco.MjData(m)
    jac = np.zeros((3, m.nv))
    for _ in range(300):
        d.qpos[env.qadr] = q
        mujoco.mj_forward(m, d)
        tcp = d.site("tcp").xpos
        error = np.r_[target - tcp, 0.2 * (pitch - q[1:4].sum())]
        if np.linalg.norm(error) < 1e-4:
            return q
        mujoco.mj_jac(m, d, jac, None, tcp, m.body("gripper").id)
        J = np.vstack([jac[:, env.dadr[:4]], [0, 0.2, 0.2, 0.2]])
        step = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(4), error)
        q[:4] = np.clip(q[:4] + step * min(1, 0.1 / abs(step).max()), env.lo[:4], env.hi[:4])
    if np.linalg.norm(target - tcp) > 0.002:
        raise ValueError(f"The arm cannot reach the delivery path. IK error {np.linalg.norm(target - tcp) * 1000:.0f} mm.")
    return q


def check(geometry, start, goal, target, growing, standoff, empty=False):
    """Reject external contact of the arm or the held cookie, with joint error in every direction. empty: no cookie."""
    m, env = geometry.m, geometry.env
    d = mujoco.MjData(m)
    held = set(env.robot) | {env.snack}
    travel = np.rad2deg(abs(goal - start).max())
    for t in np.linspace(0, 1, int(np.ceil(travel / SPACING)) + 1):
        # The raise starts at the measured pose close to the plate, so its error grows from zero.
        error = np.deg2rad(min(TRACKING, t * travel) if growing else TRACKING)
        for signs in [(0,) * 5, *product((-1, 1), repeat=5)]:
            q = start + t * (goal - start) + error * np.r_[signs, 0]
            if empty:  # the folded arm rests at a joint limit and cannot go past it
                q[:5] = np.clip(q[:5], env.lo[:5], env.hi[:5])
            if np.any((q < env.lo)[:5] | (q > env.hi)[:5]):
                raise ValueError("The delivery path comes too close to a joint limit.")
            d.qpos[env.qadr] = q
            d.joint("gripper_follow").qpos[:] = d.qpos[env.qadr[-1]]
            mujoco.mj_kinematics(m, d)
            tcp = d.site("tcp").xpos
            if not any(signs) and np.linalg.norm(tcp - target) < standoff - MARGIN:
                raise ValueError("The delivery path goes too close to the target.")
            d.qpos[env.snack_qadr:env.snack_qadr + 3] = tcp
            mujoco.mju_mat2Quat(d.qpos[env.snack_qadr + 3:env.snack_qadr + 7], d.body("gripper").xmat)
            mujoco.mj_forward(m, d)
            for contact in d.contact:
                a, b = contact.geom
                if empty and env.snack in m.geom_bodyid[contact.geom]:
                    continue
                if (m.geom_bodyid[a] in held) != (m.geom_bodyid[b] in held):
                    raise ValueError(f"Delivery path contact: {m.geom(a).name} and {m.geom(b).name}.")


def speed_limits(geometry, start, goal, mouth, near_speed=NEAR_SPEED):
    """Largest speed at equal steps along the joint path, in parts of the path per second."""
    poses = [{n: start[n] + s * (goal[n] - start[n]) for n in start} for s in np.linspace(0, 1, SAMPLES)]
    points = np.array([wrist_projection(geometry.m, p, geometry.camera).site("tcp").xpos.copy() for p in poses])
    fastest = min([(LIFT_SPEED if goal[n] < start[n] or n == "shoulder_lift" else FAST).get(n, TURN) / abs(goal[n] - start[n])
                   for n in start if n != "gripper" and abs(goal[n] - start[n]) > 0.1], default=1.0)
    travel = np.linalg.norm(np.gradient(points, axis=0), axis=1) * (SAMPLES - 1)  # metres for the whole path
    near = np.linalg.norm(points - mouth, axis=1) < NEAR
    near |= np.r_[near[1:], False] | np.r_[False, near[:-1]]  # one more step, so the arm is slow when it enters
    return np.where(near, np.minimum(fastest, near_speed / np.maximum(travel, 1e-6)), fastest)


def plan_delivery(geometry, positions, marker=None, standoff=STANDOFF):
    """Measured joint angles of the path: [lifted, raised, delivered]. The marker replaces the mouth position."""
    m, env = geometry.m, geometry.env
    if marker is not None:
        mujoco.mj_forward(m, env.d)
        person, old = m.body("person"), m.body("person").pos.copy()
        try:
            person.pos[:] = old + marker - env.d.site("mouth").xpos
            return plan_delivery(geometry, positions, standoff=standoff)
        finally:
            person.pos[:] = old
            mujoco.mj_forward(m, env.d)
    corrected, raw = wrist_projection(m, positions, geometry.camera), mujoco.MjData(m)
    mirror(m, raw, positions)
    mujoco.mj_forward(m, env.d)
    target = env.d.site("feed").xpos.copy()
    away = (env.d.body("base").xpos - target) * [1, 1, 0]
    q = corrected.ctrl.copy()
    raised = solve(geometry, q, np.r_[corrected.site("tcp").xpos[:2], RAISE_HEIGHT], RAISE_PITCH)
    delivered = solve(geometry, np.r_[raised[:4], ROLL, raised[5]], target + standoff * away / np.linalg.norm(away), 0)
    for view in (corrected, raw):
        path = [view.ctrl + pose - q for pose in (q, raised, delivered)]
        check(geometry, path[0], path[1], target, True, standoff)
        check(geometry, path[1], path[2], target, False, standoff)
    names = [m.actuator(i).name for i in range(5)]
    return [dict(positions, **{n: positions[n] + float(np.rad2deg(pose[i] - q[i])) for i, n in enumerate(names)})
            for pose in (q, raised, delivered)]
