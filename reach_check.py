import numpy as np
import mujoco

m = mujoco.MjModel.from_xml_path("assets/so101_mj/office_scene.xml")
d = mujoco.MjData(m)
jid = m.actuator_trnid[:5, 0]
qadr = m.jnt_qposadr[jid]
lo, hi = m.jnt_range[jid].T
tcp = m.site("tcp").id

rng = np.random.default_rng(0)
pts = np.empty((20000, 3))
for i in range(len(pts)):            # random joint angles -> TCP positions
    d.qpos[qadr] = rng.uniform(lo, hi)
    mujoco.mj_kinematics(m, d)
    pts[i] = d.site_xpos[tcp]

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)
base = d.body("base").xpos
print(f"max reach from base: {np.linalg.norm(pts - base, axis=1).max():.3f} m")
for name, p in [("snack", d.body("snack").xpos), ("mouth", d.site("mouth").xpos)]:
    gap = np.linalg.norm(pts - p, axis=1).min()
    print(f"{name} {np.round(p, 3)}: nearest reachable TCP point is {gap * 1000:.0f} mm away")