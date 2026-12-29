"""Stop advancing the parallel gripper target at the closing force limit."""

import mujoco


class GripStop:
    def __init__(self, model):
        self.index = model.actuator("gripper").id
        self.limit = model.actuator_forcerange[self.index, 0]
        self.preload = -self.limit / model.actuator_gainprm[self.index, 0]
        self.pads = {model.geom(name).id for name in
                     ("left_pad", "left_finger", "right_pad", "right_finger")}
        self.hold = None

    def step(self, model, data):
        i = self.index
        if self.hold is not None:
            if data.ctrl[i] > self.hold:
                self.hold = None
            else:
                data.ctrl[i] = self.hold
        mujoco.mj_step(model, data)
        if self.hold is None and data.actuator_force[i] <= self.limit:
            if any(c.geom1 in self.pads or c.geom2 in self.pads for c in data.contact):
                # Keep the preload, but discard any distant closing goal.
                self.hold = max(data.ctrl[i], data.joint("gripper").qpos[0] - self.preload)
                data.ctrl[i] = self.hold
