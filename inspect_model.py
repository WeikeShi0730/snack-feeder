import mujoco

m = mujoco.MjModel.from_xml_path("assets/so101_mj/office_scene.xml")
print("timestep:", m.opt.timestep)
for i in range(m.njnt):
    j = m.joint(i)
    print(f"joint {i}: {j.name:15s} type={m.jnt_type[i]} range={m.jnt_range[i]}")
for i in range(m.nu):
    print("actuator", i, m.actuator(i).name, "ctrlrange", m.actuator_ctrlrange[i])