The link5_1, clamp_1 and clamp_2 STL files are unmodified copies from [Robonine](https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper/tree/42b4e72ffc3777820dc9d307787ade6a4e7b5bab/simulation/so_arm_101_description/meshes/visual).
See LICENSE.md and NOTICE for the source and license of each mesh.

The model rotates the CAD axes into the wrist frame and converts millimeters to meters.
The two clamps use a 0.44 mm offset to center their closed faces.
The model uses the advertised 84 mm opening. The upstream URDF limits the primary slide to 37 mm.
Each slide moves 42 mm in this model. The sixth control sets one slide position in meters.
The model assumes the specified 14 mm/s applies to the full gap during scripted motion.
The 170 g total mass comes from the design specifications. The mass distribution, inertia,
contact shapes and actuator gains are estimates.

The link5_frame, link5_motor and link5_rods meshes contain subsets of the original
link5_1.stl triangles. These separate meshes assign red, dark gray and metallic
gray to the printed frame, servo hardware and guide rods. The frame excludes the old holder.

The usb_holder, usb_camera and usb_screws meshes come from Robonine's
[RB9.01.062.000 Gripper.STEP](https://github.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper/tree/42b4e72ffc3777820dc9d307787ade6a4e7b5bab/models).
Copyright 2025 Robonine. CERN-OHL-P-2.0. See HARDWARE-LICENSE.txt.
On 2026-12-25 we converted the holder, spacer, USB module and screws to STL.
The wrist frame maps STEP coordinates in mm to (-x - 0.002077, y - 0.002077, -z - 53.3).
The holder seats 1.3 mm below the wrist origin. The simulated camera looks
along the barrel axis from the center of the front rim. The 100 degree
vertical field of view is an estimate.
