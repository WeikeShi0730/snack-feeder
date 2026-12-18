import time
import numpy as np
import mujoco
import mujoco.viewer

XML = "assets/so101_mj/office_scene.xml"
ARM = 5                              # actuators 0-4 = arm, 5 = gripper
GRIP_OPEN, GRIP_CLOSED = 1.75, 0.25   # set to your values from 5a
GRIP_PREGRASP = 0.55                 # rad, jaw gap ~50 mm: a bit wider than the cookie, both tips at one height
GRASP_DZ = 0.0                       # m, tcp height above the cookie center for the grasp
APPROACH = 2                         # tcp axis along the fingers: 0=x, 1=y, 2=z
FINGER_SIGN = -1                     # fingers point along -z of the tcp site (site pos is 0 0 -0.1)
MAX_STEP = 0.2                       # rad, largest joint change per IK iteration (stops overshoot)
DOWN = np.array([0, 0, -1.0])

m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
ik = mujoco.MjData(m)                # scratch data for IK, never stepped
jid = m.actuator_trnid[:ARM, 0]
qadr, dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
jlo, jhi = m.jnt_range[jid].T
tcp = m.site("tcp").id
# The tcp site in so101.xml is on the fixed jaw. Move it to the middle of the jaw gap at GRIP_PREGRASP,
# so that "tcp at the cookie" puts the cookie between the jaws.
ik.qpos[m.jnt_qposadr[m.joint("gripper").id]] = GRIP_PREGRASP
mujoco.mj_forward(m, ik)
gap_mid = (ik.geom_xpos[m.geom("fixed_jaw_sph_tip2").id] + ik.geom_xpos[m.geom("moving_jaw_sph_tip2").id]) / 2
b = m.site_bodyid[tcp]
m.site_pos[tcp] = ik.xmat[b].reshape(3, 3).T @ (gap_mid - ik.xpos[b])
names = [m.joint(j).name for j in jid]
MM_PER_DEG = 1000 * np.pi / 180      # converts the Jacobian from m/rad to mm/deg


def fmt(v, n=3):
    return "(" + ", ".join(f"{x:+.{n}f}" for x in v) + ")"


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


def solve_ik(q0, pos, axis, iters=200, damp=1e-3, w_rot=0.3, show_jac=False):
    ik.qpos[:] = d.qpos
    ik.qpos[qadr] = q0
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    print("    iter | tcp now (m)               | distance to target mm | finger angle error deg | largest joint step deg")
    for i in range(iters):
        mujoco.mj_forward(m, ik)     # forward kinematics: joint angles -> tcp position
        e_pos = pos - ik.site_xpos[tcp]
        a = FINGER_SIGN * ik.site_xmat[tcp].reshape(3, 3)[:, APPROACH]   # finger direction now
        e_rot = np.cross(a, axis)
        if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 1e-2:
            break
        mujoco.mj_jacSite(m, ik, jp, jr, tcp)
        if show_jac and i == 0:
            print("    Jacobian (position part): tcp movement in mm for +1 deg of ONE joint")
            for k, nm in enumerate(names):
                print(f"      {nm:14s} dx,dy,dz = {fmt(jp[:, dadr[k]] * MM_PER_DEG, 1)} mm")
        J = np.vstack([jp, w_rot * jr])[:, dadr]
        err = np.concatenate([e_pos, w_rot * e_rot])
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), err)
        dq *= min(1.0, MAX_STEP / max(np.abs(dq).max(), 1e-12))  # same direction, shorter step
        if i < 5 or i % 25 == 0:
            print(f"    {i:4d} | {fmt(ik.site_xpos[tcp])} | {np.linalg.norm(e_pos) * 1000:21.1f} |"
                  f" {angle_deg(a, axis):22.1f} | {np.degrees(np.abs(dq).max()):10.2f}")
        ik.qpos[qadr] = np.clip(ik.qpos[qadr] + dq, jlo, jhi)
    print(f"    stop after {i + 1} iterations: distance {np.linalg.norm(e_pos) * 1000:.1f} mm,"
          f" finger angle error {angle_deg(a, axis):.1f} deg")
    at_limit = [nm for nm, q, lo, hi in zip(names, ik.qpos[qadr], jlo, jhi) if q <= lo + 1e-6 or q >= hi - 1e-6]
    if at_limit:
        print(f"    joints at their limit: {at_limit} (the IK cannot turn them more)")
    return ik.qpos[qadr].copy(), np.linalg.norm(e_pos)


def move(v, q_goal, grip, sec):
    q0 = d.ctrl[:ARM].copy()
    n = int(sec / m.opt.timestep)
    for k in range(1, n + 1):
        s = k / n
        s = s * s * (3 - 2 * s)      # smooth start and stop
        d.ctrl[:ARM] = q0 + s * (q_goal - q0)
        d.ctrl[ARM] = grip
        mujoco.mj_step(m, d)
        if k % 10 == 0:
            v.sync()
            time.sleep(10 * m.opt.timestep)  # ponytail: approx real time, ignores compute time


for _ in range(250):                 # let the snack settle
    mujoco.mj_step(m, d)
snack = d.body("snack").xpos.copy()
mouth = d.site("mouth").xpos.copy()
# The arm stands beside the person, so it reaches the mouth from its own side: level, from the base to the mouth.
TO_PERSON = mouth - d.body("base").xpos
TO_PERSON[2] = 0
TO_PERSON /= np.linalg.norm(TO_PERSON)

print("World frame: +x = person's right, +y = toward the monitors, +z = up. Units: m.")
print("Arm joints and limits (deg):")
for nm, lo, hi, q in zip(names, jlo, jhi, d.qpos[qadr]):
    print(f"  {nm:14s} {np.degrees(lo):+7.1f} .. {np.degrees(hi):+7.1f}   now {np.degrees(q):+7.1f}")
print(f"tcp   at {fmt(d.site_xpos[tcp])}")
print(f"snack at {fmt(snack)}")
print(f"mouth at {fmt(mouth)}")

plan = [  # (name, tcp target, approach axis, gripper, seconds); None = stay
    ("above snack",       snack + [0, 0, 0.06], DOWN, GRIP_PREGRASP, 2.0),
    ("down to snack",     snack + [0, 0, GRASP_DZ], DOWN, GRIP_PREGRASP, 1.0),
    ("grasp",             None,                 None, GRIP_CLOSED, 0.8),
    ("lift",              snack + [0, 0, 0.06], DOWN, GRIP_CLOSED, 1.5),   # 10 cm is out of reach with fingers down
    ("in front of mouth", mouth - 0.10 * TO_PERSON, TO_PERSON, GRIP_CLOSED, 2.0),
    ("at mouth",          mouth - 0.03 * TO_PERSON, TO_PERSON, GRIP_CLOSED, 1.5),
    ("hold",              None,                 None, GRIP_CLOSED, 1.0),
]

q = d.qpos[qadr].copy()
d.ctrl[:ARM] = q
with mujoco.viewer.launch_passive(m, d) as v:
    for step, (name, pos, axis, grip, sec) in enumerate(plan):
        print(f"\n=== step {step + 1}: {name} ===")
        print(f"  gripper command {grip:+.3f} ({'open' if grip > GRIP_CLOSED else 'closed'}), {sec} s")
        if pos is not None:
            print(f"  IK: find joint angles that put the tcp at {fmt(pos)}, fingers along {fmt(axis, 2)}")
            q_old = q
            q, e = solve_ik(q, pos, axis, show_jac=(step == 0))
            print("  joint angles (deg): old -> new")
            for nm, a0, a1 in zip(names, np.degrees(q_old), np.degrees(q)):
                print(f"    {nm:14s} {a0:+7.1f} -> {a1:+7.1f}   (change {a1 - a0:+6.1f})")
        else:
            print("  no IK: the arm stays, only the gripper changes")
        move(v, q, grip, sec)
        mujoco.mj_kinematics(m, d)
        print(f"  after the move: tcp at {fmt(d.site_xpos[tcp])}", end="")
        if pos is not None:
            print(f", {np.linalg.norm(pos - d.site_xpos[tcp]) * 1000:.1f} mm from the target", end="")
        print(f"\n  snack at {fmt(d.body('snack').xpos)},"
              f" {np.linalg.norm(d.body('snack').xpos - d.site_xpos[tcp]) * 1000:.0f} mm from the tcp")

    dist = np.linalg.norm(d.body("snack").xpos - mouth)
    print(f"\nsnack to mouth: {dist * 100:.1f} cm ->", "SUCCESS" if dist < 0.05 else "FAIL")
    while v.is_running():
        v.sync()
        time.sleep(0.02)
