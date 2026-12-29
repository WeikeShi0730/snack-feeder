"""Read-only IK plan from a completed pickup_check capture. Plan a hover only."""
import json
import sys
from pathlib import Path
from itertools import product

import mujoco
import numpy as np

from arm_limits import WRIST_OFFSET_DEG
from evaluate_snacks import cookie_model
from feed_env import FeedEnv
from real_ppo import (CALIBRATION, DESK_FIT, PLATE_HEIGHT, THICKNESS, cookie_center,
                      cookie_center_from_diameter, mirror, wrist_projection)
from test_feed_env import DOWN, solve_ik

HOVER = 0.050  # metres above the cookie center


def path_check(env, start, goal, cookie, tracking_deg=0, lag_only=False):
    """Check external contacts and pad clearance along joint interpolation."""
    m = env.m
    d = mujoco.MjData(m)
    d.qpos[:] = env.d.qpos
    d.qpos[env.snack_qadr:env.snack_qadr + 3] = cookie
    count = max(2, int(np.ceil(np.rad2deg(np.max(abs(goal - start))))) * 2 + 1)
    minimum = np.inf
    contacts = set()
    robot = set(env.robot)
    for t in np.linspace(0, 1, count):
        offsets = [np.zeros(m.nu)]
        if lag_only:
            # The lift starts at the measured pose. Sample asynchronous lag
            # toward that pose, plus a small 0.25 degree overshoot allowance.
            lag = np.sign(start - goal) * np.minimum(abs(t * (goal - start)), np.deg2rad(tracking_deg))
            margin = np.deg2rad(0.25)
            low, high = np.minimum(lag, 0) - margin, np.maximum(lag, 0) + margin
            offsets += [np.r_[[low[i] if sign < 0 else high[i] for i, sign in enumerate(signs)], 0]
                        for signs in product((-1, 1), repeat=5)]
        elif tracking_deg:
            offsets += [np.r_[np.deg2rad(tracking_deg) * np.array(signs), 0]
                        for signs in product((-1, 1), repeat=5)]
        for offset in offsets:
            d.qpos[env.qadr] = start + t * (goal - start) + offset
            d.joint("gripper_follow").qpos[:] = d.qpos[env.qadr[-1]]
            mujoco.mj_forward(m, d)
            for name in ("left_pad", "right_pad"):
                pad = d.geom(name)
                bottom = pad.xpos[2] - abs(pad.xmat.reshape(3, 3)[2]) @ m.geom(name).size
                minimum = min(minimum, bottom)
            for contact in d.contact:
                a, b = contact.geom
                if (m.geom_bodyid[a] in robot) != (m.geom_bodyid[b] in robot):
                    contacts.add((m.geom(a).name, m.geom(b).name))
    return dict(minimum_pad_height_mm=float(minimum * 1000), contacts=sorted(contacts))


def plan(folder):
    report = json.loads((folder / "report.json").read_text())
    rows = [r for r in report["views"] if r["projection"] == "desk fit"]
    if len(rows) != 3 or any(r["checks"] for r in rows):
        raise ValueError("Need three valid corrected camera estimates.")
    inputs = [(r["view"], json.loads((folder / f"{r['view']}.json").read_text())) for r in rows]
    return plan_views(folder, np.mean([r["cookie_xyz_mm"] for r in rows], axis=0), inputs)


def plan_views(folder, cookie_mm, inputs, high_hover=False, approach=False):
    fit = json.loads(DESK_FIT.read_text())
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    env = FeedEnv(model=cookie_model(50, 8.5, "remeasured"))
    m, d = env.m, env.d
    mujoco.mj_forward(m, d)
    pivot = d.joint("shoulder_pan").xanchor * [1, 1, 0]
    cookie = pivot + np.asarray(cookie_mm) / 1000
    height = 0.100 if high_hover else 0.060 if approach else HOVER
    target = cookie + [0, 0, height]
    radial = (cookie - pivot) * [1, 1, 0]
    tilt = np.deg2rad(6)  # Same pickup tilt as Run 18.
    axis = DOWN * np.cos(tilt) + radial / np.linalg.norm(radial) * np.sin(tilt)
    offset = np.zeros(m.nu)
    offset[m.actuator("elbow_flex").id] = np.deg2rad(fit["offset_deg"])
    candidates = []
    for name, positions in inputs:
        if positions["gripper"] < 90:
            continue  # The hover does not change gripper opening.
        view = wrist_projection(m, positions, camera)
        start = view.ctrl.copy()
        d.qpos[:] = view.qpos
        d.qpos[env.snack_qadr:env.snack_qadr + 3] = cookie
        mujoco.mj_forward(m, d)
        ik = mujoco.MjData(m)
        direction = -view.body("gripper").xmat.reshape(3, 3)[:, 2] if high_hover else axis
        q = solve_ik(env, ik, start[:5], target, direction, iters=250)
        if not high_hover:
            q[4] = -np.pi / 2
        goal = np.r_[q, start[5]]
        ik.qpos[env.qadr] = goal
        ik.joint("gripper_follow").qpos[:] = goal[5]
        mujoco.mj_forward(m, ik)
        error = float(np.linalg.norm(ik.site("tcp").xpos - target) * 1000)
        physical = goal - offset
        raw_start = start - offset
        limits = m.actuator_ctrlrange
        if (error > 2 or np.any(physical < limits[:, 0]) or np.any(physical > limits[:, 1])
                or np.any(raw_start < limits[:, 0]) or np.any(raw_start > limits[:, 1])):
            continue
        envelope = 3.0 if high_hover or approach else 0
        checks = {"original": path_check(env, raw_start, physical, cookie, envelope),
                  "desk fit": path_check(env, start, goal, cookie, envelope)}
        # The 30 mm minimum pad height is a simulated clearance for the hover test.
        if any(c["contacts"] or c["minimum_pad_height_mm"] < 30 for c in checks.values()):
            continue
        angles = np.rad2deg(physical[:5])
        angles[4] += WRIST_OFFSET_DEG
        motor_goal = {m.actuator(i).name: float(angles[i]) for i in range(5)}
        motor_goal["gripper"] = positions["gripper"]
        travel = float(np.max(np.rad2deg(abs(goal[:5] - start[:5]))))
        candidates.append(dict(view=name, start=positions, goal=motor_goal, error_mm=error,
                               maximum_joint_travel_deg=travel, path_checks=checks))
    if not candidates:
        raise ValueError("No contact-free hover plan from the saved views.")
    chosen = min(candidates, key=lambda c: c["maximum_joint_travel_deg"])
    result = dict(cookie_xyz_mm=((cookie - pivot) * 1000).tolist(),
                  hover_xyz_mm=((target - pivot) * 1000).tolist(),
                  elbow_offset_deg=fit["offset_deg"], height_above_cookie_mm=height * 1000,
                  tracking_envelope_deg=3.0 if high_hover or approach else 0,
                  chosen=chosen, candidates=candidates)
    path = folder / "hover_plan.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Read-only hover plan saved to", path)
    env.close()
    return result


def plan_live(folder, high_hover=False, approach=False):
    import cv2
    from real_vision import cookie_ellipse

    positions = json.loads((folder / "start.json").read_text())
    image = cv2.imread(str(folder / "start.png"))
    ellipse = cookie_ellipse(image)
    if ellipse is None:
        raise ValueError("Cookie missing from current wrist image.")
    m = cookie_model(50, 8.5, "remeasured")
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    view = wrist_projection(m, positions, camera)
    issues = []
    cookie = cookie_center(ellipse, camera, view, issues)
    if issues:
        raise ValueError(" | ".join(issues))
    pivot = view.joint("shoulder_pan").xanchor * [1, 1, 0]
    return plan_views(folder, (cookie - pivot) * 1000, [("start", positions)], high_hover, approach)


def plan_local_approach(folder):
    """Short move from a near-vertical viewing pose to 20 mm above the cookie."""
    import cv2
    from real_vision import cookie_ellipse

    positions = json.loads((folder / "start.json").read_text())
    ellipse = cookie_ellipse(cv2.imread(str(folder / "start.png")))
    if ellipse is None or positions["gripper"] < 90:
        raise ValueError("Need a visible cookie and open jaws.")
    m = cookie_model(50, 8.5, "remeasured")
    env = FeedEnv(model=m)
    d = env.d
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    view = wrist_projection(m, positions, camera)
    cookie = cookie_center_from_diameter(ellipse, camera, view)
    mirror(m, d, positions)
    raw_cookie = cookie_center_from_diameter(ellipse, camera, d)
    pivot = view.joint("shoulder_pan").xanchor * [1, 1, 0]
    axis = -view.body("gripper").xmat.reshape(3, 3)[:, 2]
    if axis @ DOWN < 0.95:
        raise ValueError("Aim the open jaws nearly straight down first.")
    height = 0.020
    target = cookie + [0, 0, height]
    start = view.ctrl.copy()
    offset = view.ctrl - d.ctrl
    d.qpos[:] = view.qpos
    mujoco.mj_forward(m, d)
    ik = mujoco.MjData(m)
    q = solve_ik(env, ik, start[:5], target, axis, iters=200)
    q[4] = start[4]
    goal = np.r_[q, start[5]]
    physical = goal - offset
    ik.qpos[env.qadr] = goal
    ik.joint("gripper_follow").qpos[:] = goal[5]
    mujoco.mj_forward(m, ik)
    error = float(np.linalg.norm(ik.site("tcp").xpos - target) * 1000)
    if error > 2 or np.any(physical < m.actuator_ctrlrange[:, 0]) or np.any(physical > m.actuator_ctrlrange[:, 1]):
        raise ValueError("Approach IK exceeds position tolerance or joint limits.")
    checks = {}
    desk_z, plate_z = m.body("desk").pos[2], m.body("plate").pos[2]
    for name, a, b, center in (("desk fit", start, goal, cookie),
                                ("original", start - offset, physical, raw_cookie)):
        surface = center[2] - THICKNESS / 2
        shift = surface - PLATE_HEIGHT
        # This is a local plane inferred from the known cookie size in each FK frame.
        m.body("desk").pos[2] = desk_z + shift
        m.body("plate").pos[2] = plate_z + shift
        check = path_check(env, a, b, center, tracking_deg=2)
        check["estimated_plate_height_mm"] = float(surface * 1000)
        check["minimum_pad_clearance_mm"] = float(check["minimum_pad_height_mm"] - surface * 1000)
        checks[name] = check
    m.body("desk").pos[2], m.body("plate").pos[2] = desk_z, plate_z
    if any(c["contacts"] or c["minimum_pad_clearance_mm"] < 5 for c in checks.values()):
        raise ValueError("The local approach has insufficient modeled plate clearance.")
    motor_angles = np.rad2deg(physical[:5])
    motor_angles[4] += WRIST_OFFSET_DEG
    motor_goal = {m.actuator(i).name: float(motor_angles[i]) for i in range(5)}
    motor_goal["gripper"] = positions["gripper"]
    result = dict(cookie_xyz_mm=((cookie - pivot) * 1000).tolist(),
                  hover_xyz_mm=((target - pivot) * 1000).tolist(),
                  height_above_cookie_mm=height * 1000, tracking_envelope_deg=2.0,
                  required_plate_clearance_mm=5,
                  chosen=dict(view="start", start=positions, goal=motor_goal, error_mm=error,
                              maximum_joint_travel_deg=float(np.max(np.rad2deg(abs(goal[:5] - start[:5])))),
                              path_checks=checks))
    (folder / "hover_plan.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    env.close()
    return result


def plan_grasp_lift(folder, allow_partial=False):
    """Plan a short vertical lift from a manually confirmed, open-jaw grasp pose."""
    import cv2
    from real_vision import cookie_ellipse

    positions = json.loads((folder / "start.json").read_text())
    # Isolate the tan cookie from the red jaw edges when the jaws are partly closed.
    if allow_partial:
        ellipse = cookie_ellipse(cv2.imread(str(folder / "start.png")), 0.30,
                                 ((10, 25, 65), (35, 180, 255)))
    else:
        ellipse = cookie_ellipse(cv2.imread(str(folder / "start.png")), max_area_fraction=0.30)
    if ellipse is None or (positions["gripper"] < 90 and not allow_partial):
        raise ValueError("Need open jaws and a visible cookie.")
    m = cookie_model(50, 8.5, "remeasured")
    env = FeedEnv(model=m)
    d = env.d
    camera = json.loads(CALIBRATION.read_text())["wrist"]
    view = wrist_projection(m, positions, camera)
    cookie = cookie_center_from_diameter(ellipse, camera, view)
    mirror(m, d, positions)
    raw_cookie = cookie_center_from_diameter(ellipse, camera, d, max_radius_cv=0.15)
    rot = view.body("gripper").xmat.reshape(3, 3)
    axis = -rot[:, 2]
    relative = rot.T @ (cookie - view.site("tcp").xpos)
    print("Cookie relative to jaw center (mm)", (relative * 1000).round(1), flush=True)
    # X is the squeeze axis; Z is along the fingers. These are generous
    # acceptance bounds for operator confirmation, not a grasp guarantee.
    if (axis @ DOWN < 0.95 or abs(relative[0]) > 0.010 or abs(relative[1]) > 0.014
            or not -0.008 <= relative[2] <= 0.009):
        raise ValueError("Jaws are not in the close range. Align them beside the cookie.")
    start, offset = view.ctrl.copy(), view.ctrl - d.ctrl
    d.qpos[:] = view.qpos
    mujoco.mj_forward(m, d)
    target = view.site("tcp").xpos + [0, 0, 0.035]
    ik = mujoco.MjData(m)
    q = solve_ik(env, ik, start[:5], target, axis, iters=250)
    q[4] = start[4]
    goal = np.r_[q, start[5]]
    physical = goal - offset
    ik.qpos[env.qadr] = goal
    ik.joint("gripper_follow").qpos[:] = goal[5]
    mujoco.mj_forward(m, ik)
    error = float(np.linalg.norm(ik.site("tcp").xpos - target) * 1000)
    if error > 2 or np.any(physical < m.actuator_ctrlrange[:, 0]) or np.any(physical > m.actuator_ctrlrange[:, 1]):
        raise ValueError("Lift IK exceeds position tolerance or joint limits.")
    checks = {}
    desk_z, plate_z = m.body("desk").pos[2], m.body("plate").pos[2]
    for name, a, b, center in (("desk fit", start, goal, cookie),
                                ("original", start - offset, physical, raw_cookie)):
        surface = center[2] - THICKNESS / 2
        shift = surface - PLATE_HEIGHT
        m.body("desk").pos[2] = desk_z + shift
        m.body("plate").pos[2] = plate_z + shift
        # The cookie is expected to be held during a lift. Exclude its own
        # contact from this arm-clearance check by placing it outside the scene.
        check = path_check(env, a, b, [3, 3, 1], tracking_deg=2, lag_only=True)
        check["estimated_plate_height_mm"] = float(surface * 1000)
        check["minimum_pad_clearance_mm"] = float(check["minimum_pad_height_mm"] - surface * 1000)
        checks[name] = check
    m.body("desk").pos[2], m.body("plate").pos[2] = desk_z, plate_z
    method = "vertical_ik"
    if any(c["contacts"] or c["minimum_pad_clearance_mm"] < 0 for c in checks.values()):
        # Near the plate the two FK models can disagree on the initial contact.
        # For this first lift, use a single shoulder joint moving away from the
        # plate. Require both pads to rise monotonically in both models.
        method = "shoulder_only"
        goal = start.copy()
        goal[m.actuator("shoulder_lift").id] -= np.deg2rad(8)
        physical = goal - offset
        if np.any(physical < m.actuator_ctrlrange[:, 0]) or np.any(physical > m.actuator_ctrlrange[:, 1]):
            raise ValueError("Short lift exceeds motor limits.")
        checks = {}
        robot = set(env.robot)
        allowed = {frozenset((surface, pad)) for surface in ("plate", "desk_top")
                   for pad in ("left_pad", "right_pad")}
        for name, a, b, center in (("desk fit", start, goal, cookie),
                                    ("original", start - offset, physical, raw_cookie)):
            surface = center[2] - THICKNESS / 2
            shift = surface - PLATE_HEIGHT
            m.body("desk").pos[2], m.body("plate").pos[2] = desk_z + shift, plate_z + shift
            x = mujoco.MjData(m)
            x.qpos[env.snack_qadr:env.snack_qadr + 3] = [3, 3, 1]
            clearances, heights = [], []
            initial = None
            for t in np.linspace(0, 1, 65):
                x.qpos[env.qadr] = a + t * (b - a)
                x.joint("gripper_follow").qpos[:] = x.qpos[env.qadr[-1]]
                mujoco.mj_forward(m, x)
                clearances.append([x.geom(n).xpos[2] - abs(x.geom(n).xmat.reshape(3, 3)[2])
                                   @ m.geom(n).size - surface for n in ("left_pad", "right_pad")])
                heights.append(x.site("tcp").xpos[2])
                pairs = set()
                for cc in x.contact:
                    i, j = cc.geom
                    if (m.geom_bodyid[i] in robot) != (m.geom_bodyid[j] in robot):
                        pairs.add(frozenset((m.geom(i).name, m.geom(j).name)))
                if initial is None:
                    initial = pairs
                if pairs - (initial & allowed):
                    raise ValueError("Short lift creates a new modeled contact.")
            if (np.min(np.diff(clearances, axis=0)) < -1e-6 or min(clearances[-1]) < 0.006
                    or heights[-1] - heights[0] < 0.015 or pairs):
                raise ValueError("Short lift does not clear the plate in both models.")
            checks[name] = dict(initial_pad_clearance_mm=(np.array(clearances[0]) * 1000).tolist(),
                                final_pad_clearance_mm=(np.array(clearances[-1]) * 1000).tolist(),
                                tcp_rise_mm=float((heights[-1] - heights[0]) * 1000), contacts=[])
        m.body("desk").pos[2], m.body("plate").pos[2] = desk_z, plate_z
    angles = np.rad2deg(physical[:5])
    angles[4] += WRIST_OFFSET_DEG
    motor_goal = {m.actuator(i).name: float(angles[i]) for i in range(5)}
    motor_goal["gripper"] = positions["gripper"]
    result = dict(cookie_local_mm=(relative * 1000).tolist(), lift_method=method,
                  lift_mm=35 if method == "vertical_ik" else checks["desk fit"]["tcp_rise_mm"],
                  tracking_envelope_deg=2,
                  chosen=dict(start=positions, goal=motor_goal, error_mm=error,
                              maximum_joint_travel_deg=float(np.max(np.rad2deg(abs(goal[:5] - start[:5])))),
                              path_checks=checks))
    (folder / "lift_plan.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))
    env.close()
    return result


if __name__ == "__main__":
    if "--grasp-lift" in sys.argv:
        plan_grasp_lift(Path(sys.argv[1]), "--extra-close" in sys.argv)
    elif "--local" in sys.argv:
        plan_local_approach(Path(sys.argv[1]))
    elif "--live" in sys.argv:
        plan_live(Path(sys.argv[1]), "--high-hover" in sys.argv, "--approach" in sys.argv)
    else:
        plan(Path(sys.argv[1]))
