"""Checks for feed_env.py. The expert is scripted_feed.py again, but it acts only through env.step()."""
import sys

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from feed_env import ACTION_SCALE, FeedEnv

ARM = 5
GRIP_PREGRASP, GRIP_CLOSED = 0.55, 0.25         # the values of scripted_feed.py
DOWN = np.array([0, 0, -1.0])
LOOK = np.array([0.28, 0.16, 0.079])            # m, tcp 6 cm above the plate middle: the wrist camera sees the plate


def solve_ik(env, ik, q, pos, axis, iters=100):
    """The IK of scripted_feed.py, with the tcp in the middle of the jaw gap at GRIP_PREGRASP."""
    m, b = env.m, env.fixed_jaw
    ik.qpos[:] = env.d.qpos
    ik.qpos[env.qadr] = [*q, GRIP_PREGRASP]
    lo, hi = env.lo[:ARM], env.hi[:ARM]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, ik)
        tcp = ik.geom_xpos[env.tips].mean(axis=0)
        e_pos, e_rot = pos - tcp, np.cross(-ik.xmat[b].reshape(3, 3)[:, 2], axis)
        if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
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
    up = np.array([0, 0, 0.06])

    def plan(snack):                 # tcp target, finger direction, gripper, number of actions
        above, hold = 45, 110
        if eyes is not None:         # look at the plate from above first, 300 actions in total as before
            yield LOOK, DOWN, GRIP_PREGRASP, 35
            yield None, None, GRIP_PREGRASP, 5
            snack = eyes.cookie()
            if snack is None:        # no cookie, no grasp
                return
            above, hold = 15, 100
        yield snack + up, DOWN, GRIP_PREGRASP, above
        yield snack, DOWN, GRIP_PREGRASP, 25
        yield None, None, GRIP_CLOSED, 20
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

    # Fake grasp found by PPO run 2: closed jaws press the cookie against the keyboard from the side.
    env.reset(seed=0)
    env.d.qpos[:] = [0.039, -0.2618, 0.8453, 1.2439, -2.7181, -0.1744, 0.242, 0.0524, 0.0123, 0.5281, 0.0098, -0.0251, -0.8488]
    mujoco.mj_forward(env.m, env.d)
    assert env._touch(env.snack, env.fixed_jaw) and env._touch(env.snack, env.moving_jaw), "test state lost its contacts"
    assert not env._held(), "closed jaws beside the cookie must not count as held"
    print("fake grasp rejected: OK")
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
