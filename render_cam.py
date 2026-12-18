import mujoco
from PIL import Image

m = mujoco.MjModel.from_xml_path("assets/so101_mj/office_scene.xml")
d = mujoco.MjData(m)
for _ in range(500):          # 1 s of sim: the snack settles
    mujoco.mj_step(m, d)

r = mujoco.Renderer(m, height=480, width=640)
r.update_scene(d, camera="wrist_cam")
Image.fromarray(r.render()).save("wrist_view.png")
print("snack z:", d.body("snack").xpos[2])