import time
import numpy as np
import mujoco
import mujoco.viewer

from grip_stop import GripStop

m = mujoco.MjModel.from_xml_path("assets/so101_mj/office_scene.xml")
d = mujoco.MjData(m)
grip_stop = GripStop(m)

# qpos address of the joint that each actuator drives
qadr = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
lo, hi = m.actuator_ctrlrange.T
print("actuators:", [m.actuator(i).name for i in range(m.nu)])

step = 0
with mujoco.viewer.launch_passive(m, d) as v:
    t0 = time.time()
    while v.is_running():
        target = np.zeros(m.nu)
        target[0] = 0.5 * np.sin(d.time)        # shoulder pan
        target[1] = 0.3 * np.sin(0.5 * d.time)  # shoulder lift
        d.ctrl[:] = np.clip(target, lo, hi)

        grip_stop.step(m, d)
        step += 1
        if step % 250 == 0:
            err = d.ctrl - d.qpos[qadr]
            print(f"t={d.time:5.2f} err={np.round(err, 3)} tcp={np.round(d.site('tcp').xpos, 3)}")

        v.sync()
        ahead = d.time - (time.time() - t0)  # keep real-time speed
        if ahead > 0:
            time.sleep(ahead)
