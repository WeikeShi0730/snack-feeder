"""Checks for feed_env.py. The expert is scripted_feed.py again, but it acts only through env.step()."""
import sys

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from feed_env import ACTION_SCALE, GRASP_STEPS, FeedEnv

ARM = 5
GRIP_PREGRASP, GRIP_CLOSED = 0.030, 0.020         # the values of scripted_feed.py
DOWN = np.array([0, 0, -1.0])
LOOK = np.array([0.28, 0.16, 0.079])            # m, tcp 6 cm above the plate middle: the wrist camera sees the plate


def solve_ik(env, ik, q, pos, axis, iters=100, tol=1e-3):
    """The IK of scripted_feed.py, with the tcp in the middle of the jaw gap at GRIP_PREGRASP."""
    m, b = env.m, env.m.body("gripper").id
    ik.qpos[:] = env.d.qpos
    ik.qpos[env.qadr] = [*q, GRIP_PREGRASP]
    lo, hi = env.lo[:ARM], env.hi[:ARM]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, ik)
        tcp = ik.site("tcp").xpos
        e_pos, e_rot = pos - tcp, np.cross(-ik.xmat[b].reshape(3, 3)[:, 2], axis)
        if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 1e-2:
            break
        mujoco.mj_jac(m, ik, jp, jr, tcp, b)
        J = np.vstack([jp, 0.3 * jr])[:, env.dadr[:ARM]]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([e_pos, 0.3 * e_rot]))
        dq *= min(1.0, 0.2 / max(np.abs(dq).max(), 1e-12))
        ik.qpos[env.qadr[:ARM]] = np.clip(ik.qpos[env.qadr[:ARM]] + dq, lo, hi)
    return ik.qpos[env.qadr[:ARM]].copy()


def run_expert(env, seed, stop=None, eyes=None):     # stop: return after this many steps. eyes: see vision.py
    env.reset(seed=seed)
    d, ik = env.d, mujoco.MjData(env.m)
    if eyes is None:
        snack, feed = d.xpos[env.snack].copy(), d.site("feed").xpos.copy()
    else:                            # the simulator's positions are not used below
        eyes.reset(seed)
        feed = eyes.feed()
        if feed is None:             # no face, no movement
            return 0.0, {"is_success": False, "hit_person": False}
    to_person = (feed - d.body("base").xpos) * [1, 1, 0]
    to_person /= np.linalg.norm(to_person)
    up = np.array([0, 0, 0.020])

    def plan(snack):                 # tcp target, finger direction, gripper, number of actions
        above, hold = 45, 94
        if eyes is not None:         # look at the plate from above first, 300 actions in total as before
            yield LOOK, DOWN, GRIP_PREGRASP, 35
            yield None, None, GRIP_PREGRASP, 5
            snack = eyes.cookie()
            if snack is None:        # no cookie, no grasp
                return
            above, hold = 15, 84
        yield snack + up, DOWN, GRIP_PREGRASP, above
        yield snack, DOWN, GRIP_PREGRASP, 25
        yield None, None, GRIP_CLOSED, 36
        yield snack + up, DOWN, GRIP_CLOSED, 30
        yield feed - 0.10 * to_person, to_person, GRIP_CLOSED, 70
        yield feed - 0.02 * to_person, to_person, GRIP_CLOSED, hold    # 2 cm short: at the target the wrist camera can touch the head

    q, total, info, steps = d.ctrl[:ARM].copy(), 0.0, {}, 0
    for pos, axis, grip, n in plan(None if eyes else snack):
        if pos is not None:
            q = solve_ik(env, ik, q, pos, axis)
        goal = np.array([*q, grip])
        for k in range(n):           # even steps to the goal, no pause at the end: a pause gives one state two actions
            action = (goal - d.ctrl) / (n - k) / ACTION_SCALE    # ("wait" and "go on"), and BC then learns to wait forever
            _, r, terminated, truncated, info = env.step(action)
            total, steps = total + r, steps + 1
            if terminated or truncated or steps == stop:
                return total, info
    return total, info


def run_random(env, seed):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    total, done = 0.0, False
    while not done:
        _, r, terminated, truncated, info = env.step(env.action_space.sample())
        total, done = total + r, terminated or truncated
    return total, info


if __name__ == "__main__":
    if "--view" in sys.argv:
        env = FeedEnv(render_mode="human")
        for seed in range(5):
            total, info = run_expert(env, seed)
            print(f"seed {seed}: return {total:.0f}, success {info['is_success']}")
        env.close()
        sys.exit()

    env = FeedEnv()
    check_env(env, skip_render_check=True)
    print("gymnasium check_env: OK")

    # Move only the actuator. The second jaw must follow without shifting the center.
    env.reset(seed=0)
    for width in (0.084, 0.020):
        env.d.ctrl[ARM] = width / 2
        mujoco.mj_step(env.m, env.d, 100)
        mujoco.mj_forward(env.m, env.d)
        pads = [env.d.geom(name).xpos for name in ("left_pad", "right_pad")]
        gap = np.linalg.norm(pads[1] - pads[0]) - 0.003
        assert abs(gap - width) < 0.0002
        axis = env.d.body("gripper").xmat.reshape(3, 3)[:, 0]
        assert abs((np.mean(pads, axis=0) - env._tcp()) @ axis) < 0.0001
    print("parallel jaw travel: OK")

    # An off-center pinch needs a stable contact history before it counts.
    env.reset(seed=0)
    d = env.d
    d.joint("gripper").qpos[:] = d.joint("gripper_follow").qpos[:] = 0.0219
    mujoco.mj_forward(env.m, d)
    rot = d.body("gripper").xmat.reshape(3, 3)
    d.qpos[env.snack_qadr:env.snack_qadr+3] = env._tcp() + 0.012 * rot[:, 2]
    mujoco.mju_mat2Quat(d.qpos[env.snack_qadr+3:env.snack_qadr+7], rot.ravel())
    mujoco.mj_forward(env.m, d)
    assert env._touch(env.snack, env.left_jaw) and env._touch(env.snack, env.right_jaw)
    assert not env._held(), "a single contact sample must not count as held"
    for _ in range(GRASP_STEPS):
        env._update_grasp()
    assert env._held(), "a stable off-center pinch must count as held"
    # Shift the cookie by 3 mm while both pads still touch it.
    d.qpos[env.snack_qadr:env.snack_qadr+3] += 0.003 * rot[:, 2]
    mujoco.mj_forward(env.m, d)
    env._update_grasp()
    assert env._opposed_contacts() and not env._held(), "slipping grasp must fail"
    d.qpos[env.snack_qadr:env.snack_qadr+3] += 0.1 * rot[:, 2]
    mujoco.mj_forward(env.m, d)
    env._update_grasp()
    assert not env._held() and not env.grasp_history
    print("stable off-center grasp, slipping and release: OK")
    N = 50
    for name, policy in [("random", run_random), ("expert", run_expert)]:
        res = [policy(env, s) for s in range(N)]
        ret = np.array([r for r, _ in res])
        ok = np.array([i["is_success"] for _, i in res])
        print(f"{name}: return {ret.mean():6.1f} +- {ret.std():5.1f}, success {ok.sum()}/{N},"
              f" hit the person {sum(i['hit_person'] for _, i in res)}/{N}")
    assert ok.mean() >= 0.9, f"the expert must solve the task, failed seeds: {np.flatnonzero(~ok).tolist()}"

    # Starts where the shoulder hit the forearm (1010, 1208, 1277) or the wrist camera hit the head (153).
    hits = [s for s in (153, 1010, 1208, 1277) if run_expert(env, s)[1]["hit_person"]]
    assert not hits, f"the expert must not touch the person, seeds {hits}"
    print("old hit starts are clear: OK")

    # The cookie crept out of the jaws when the grasp was 2-3 mm off (fixed with noslip_iterations in so101.xml).
    # Random pushes on every action move the grasp off center; the expert must still feed.
    rng, env_step = np.random.default_rng(0), env.step
    env.step = lambda a: env_step(a + rng.normal(0, 0.1, a.shape))
    ok = sum(run_expert(env, seed=s)[1]["is_success"] for s in range(20))
    env.step = env_step
    print(f"expert with random pushes: success {ok}/20")
    assert ok >= 18, "the grasp must survive small errors"
