"""Run 18 on the real SO-101, supervised, stopping at the pickup stage."""
import ctypes
import json
import sys
import time
from itertools import product
from pathlib import Path

import cv2
import mujoco
import numpy as np

from align_pickup import ReferenceAlign
from calibrate_real import CameraStream
from feed_env import ACTION_SCALE
from hover_arm import ARM_LOAD_STOP
from mirror_arm import GRIP_LIMIT, GripMonitor, engage, mirror, hold_grip, torque_state
from real_ppo import board_points, cookie_center_from_diameter, stationary_capture, wrist_projection
from real_vision import cookie_ellipse
from arm_limits import WRIST_OFFSET_DEG

ROOT = Path(__file__).parent
EXPORT = ROOT / "runs/v18/pickup_actor.npz"
PERIOD = 0.10  # seconds per physical policy decision
ACTION_FRACTION = 0.5  # slow the trained increments for the physical servos
MIN_GRIP = 50.0  # previous successful physical grasp, percent open
GRASP_MAX_OPEN = 65.0  # 50 mm cookie in the 84 mm nominal jaw range, with margin
GRASP_MAX_DISTANCE = 0.018  # metres from jaw center before accepting a grasp
GRASP_STOPS = {"Hardware load limit", "Closing load limit", "Load stop", "Closing travel limit"}


def export_actor(run=None, checkpoint=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from feed_env import FeedEnv

    torch.set_num_threads(1)
    run = Path(run) if run is not None else ROOT / "runs/v18"
    model = PPO.load(Path(checkpoint) if checkpoint is not None else run / "best/best_model", device="cpu")
    norm = VecNormalize.load(str(run / "vecnorm.pkl"), DummyVecEnv([FeedEnv]))
    layers = [layer for layer in model.policy.mlp_extractor.policy_net if isinstance(layer, torch.nn.Linear)]
    layers.append(model.policy.action_net)
    weights = {f"{key}{i}": getattr(layer, key).detach().numpy()
               for i, layer in enumerate(layers) for key in ("weight", "bias")}
    output = run / "pickup_actor.npz"
    np.savez(output, **weights, mean=norm.obs_rms.mean, var=norm.obs_rms.var,
             clip=norm.clip_obs, epsilon=norm.epsilon)
    actor = Actor(output)
    observations = np.load(ROOT / "runs/v18/demonstrations.npz")["obs"][::100][:2000]
    expected = model.predict(norm.normalize_obs(observations), deterministic=True)[0]
    actual = np.array([actor(obs) for obs in observations])
    error = float(np.max(abs(actual - expected)))
    assert error < 1e-4, error
    print(f"Export verified against SB3: {len(observations)} observations, max action error {error:.8f}")
    norm.close()


class Actor:
    def __init__(self, path=EXPORT):
        with np.load(path) as saved:
            self.p = dict(saved)

    def __call__(self, obs):
        p = self.p
        x = np.clip((np.asarray(obs, np.float32) - p["mean"]) / np.sqrt(p["var"] + p["epsilon"]),
                    -p["clip"], p["clip"]).astype(np.float32)
        for i in range(3):
            x = p[f"weight{i}"] @ x + p[f"bias{i}"]
            if i < 2:
                x = np.maximum(x, 0)
        return np.clip(x, -1, 1)


class Pickup:
    def __init__(self, positions, wrist, webcam, zero_arm_error=False, corrected_pose=False, bounded_arm_error=False,
                 extended_lead=False, grasp_plane_hold=False, actor_path=EXPORT, visual_lateral=False):
        self.geometry = ReferenceAlign()
        self.m, self.env = self.geometry.m, self.geometry.env
        self.camera = self.geometry.camera
        views = self.geometry.views(positions, wrist)
        self.centers = [c.copy() for _, c in views]
        self.initial_centers = [c.copy() for c in self.centers]
        self.start_cookie = self.centers[1].copy()
        raw = views[1][0]
        calibration = json.loads((ROOT / "runs/real/calibration/calibration.json").read_text())
        mouth = board_points(webcam, calibration["webcam"], raw, "webcam")[0]
        self.feed = mouth + raw.site("feed").xpos - raw.site("mouth").xpos
        if np.linalg.norm(self.centers[0][:2] - raw.geom("plate").xpos[:2]) > 0.030:
            raise ValueError("Cookie outside the 30 mm trained placement radius.")
        if np.linalg.norm(mouth - raw.site("mouth").xpos) > 0.080:
            raise ValueError("Board more than 80 mm from the nominal target.")
        print("Board minus nominal target (mm):", ((mouth - raw.site("mouth").xpos)*1000).round(1), flush=True)
        print("Cookie relative to TCP (mm):", ((self.start_cookie - raw.site("tcp").xpos)*1000).round(1), flush=True)
        self.actor = Actor(actor_path)
        self.zero_arm_error = zero_arm_error
        self.corrected_pose = corrected_pose
        self.bounded_arm_error = bounded_arm_error
        self.extended_lead = extended_lead
        self.grasp_plane_hold = grasp_plane_hold
        self.visual_lateral = visual_lateral
        self.grasp_hold = None
        self.hold_goal = None
        self.hold_stable = 0
        self.q = raw.ctrl.copy()
        self.control = self.q.copy()
        self.last_time = time.monotonic()
        self.grip_monitor = GripMonitor()
        self.grip_stop = None
        self.peak_grip = 0
        self.carried = None
        self.grasp_tcp = None
        self.rows = []

    def observe(self, positions, image):
        raw = mujoco.MjData(self.m)
        mirror(self.m, raw, positions)
        corrected = wrist_projection(self.m, positions, self.camera)
        tcp = raw.site("tcp").xpos.copy()
        fresh_cookie = False
        if self.carried is not None:
            cookie = tcp + raw.body("gripper").xmat.reshape(3,3) @ self.carried
        else:
            try:
                ellipse = (cookie_ellipse(image, max_area_fraction=0.30) if positions["gripper"] > 75
                           else cookie_ellipse(image, 0.30, ((10,25,65),(35,180,255))))
                if ellipse is None:
                    raise ValueError("Lost cookie before grasp.")
                estimates = [cookie_center_from_diameter(ellipse, self.camera, d) for d in (corrected, raw)]
                if max(np.linalg.norm(a-b) for a,b in zip(estimates,self.initial_centers)) >= 0.015:
                    raise ValueError("Cookie estimate shifted more than 15 mm from the stationary capture.")
                self.centers = estimates
                fresh_cookie = True
            except ValueError:
                if positions["gripper"] > 75:
                    raise
            cookie = self.centers[1].copy()
            # The closing jaws can move the cookie sideways, as in evaluate_camera.py.
            if not fresh_cookie and np.linalg.norm(cookie-tcp) < 0.018:
                rot = raw.body("gripper").xmat.reshape(3,3)
                local = rot.T @ (cookie-tcp)
                gap = max(0, raw.ctrl[5] - 0.025)
                local[0] = np.clip(local[0], -gap, gap)
                cookie = tcp + rot @ local
        now = time.monotonic()
        q = raw.ctrl.copy()
        velocity = (q - self.q) / max(now - self.last_time, 0.04)
        self.q, self.last_time = q, now
        tracking = self.control - q
        if self.zero_arm_error:
            tracking[:5] = 0
        elif self.bounded_arm_error:
            # Real servos can lag by degrees, while the policy learned errors
            # with standard deviations around 0.03–0.15 degrees.
            limit = np.sqrt(self.actor.p["var"][12:17])
            tracking[:5] = np.clip(tracking[:5], -limit, limit)
        if self.corrected_pose:
            # The elbow desk fit changes world coordinates. Apply it consistently
            # to the joint observation and cookie vector; motor commands remain raw.
            if fresh_cookie:
                policy_cookie = self.centers[0]
            else:
                rot = raw.body("gripper").xmat.reshape(3,3)
                corrected_rot = corrected.body("gripper").xmat.reshape(3,3)
                policy_cookie = corrected.site("tcp").xpos + corrected_rot @ rot.T @ (cookie-tcp)
            relative = policy_cookie - corrected.site("tcp").xpos
            obs = np.r_[corrected.ctrl, velocity, tracking, relative, self.feed-policy_cookie].astype(np.float32)
        else:
            obs = np.r_[q, velocity, tracking, cookie-tcp, self.feed-cookie].astype(np.float32)
        self.fresh_cookie = fresh_cookie
        return raw, corrected, cookie, obs

    def lateral_action(self, view, action, relative):
        """Correct camera-referenced lateral motion while retaining PPO's other actions."""
        rotation = view.body("gripper").xmat.reshape(3,3)
        error = relative - rotation @ self.geometry.target_local
        jp,jr = np.zeros((3,self.m.nv)),np.zeros((3,self.m.nv))
        mujoco.mj_jac(self.m,view,jp,jr,view.site("tcp").xpos,self.m.body("gripper").id)
        jac = jp[:,self.env.dadr[:5]]
        angular = jr[:,self.env.dadr[:5]]
        axis_jac = np.cross(angular.T, rotation[:,2]).T
        scale = ACTION_SCALE[:5] * (1.0 if self.extended_lead else ACTION_FRACTION)
        delta = scale * action[:5]
        motion = jac @ delta
        desired = motion.copy()
        lateral = np.linalg.norm(error[:2])
        desired[:2] = error[:2] * min(0.30, 0.0025/max(lateral,1e-9))
        if lateral > 0.006 and error[2] > -0.010:
            # Keep room to align the open fingers sideways before lowering them.
            desired[2] = max(0.0,min(0.002,error[2]+0.010),min(motion[2],0.002))
        else:
            desired[2] = max(motion[2],min(error[2],0.002))
        # Least-norm correction, keeping the tool's direction close to PPO's.
        task = np.vstack([jac,0.10*axis_jac])
        residual = task.T @ np.linalg.solve(task @ task.T+1e-4*np.eye(6),np.r_[desired-motion,np.zeros(3)])
        adjusted = (delta+residual)/scale
        adjusted /= max(1.0,float(np.max(abs(adjusted))))
        return np.r_[adjusted,action[5]].astype(np.float32)

    def goal(self, raw, action, visual_active=False):
        delta = ACTION_SCALE * action * (1.0 if self.extended_lead else ACTION_FRACTION)
        start = self.control.copy()
        if visual_active:
            # Cancel an outstanding opposing target when the image correction reverses direction.
            lead = start[:5] - raw.ctrl[:5]
            reverse = (lead*delta[:5]<0) & (abs(lead)>np.deg2rad(0.25))
            start[:5][reverse] = raw.ctrl[:5][reverse]
        goal = np.clip(start + delta, self.env.lo, self.env.hi)
        # Bound outstanding commands relative to the encoder readings. PPO still chooses direction.
        lower = np.full(5, np.deg2rad(2))
        if self.extended_lead:
            lower[[self.m.actuator("shoulder_lift").id, self.m.actuator("elbow_flex").id]] = np.deg2rad(4)
        goal[:5] = np.clip(goal[:5], raw.ctrl[:5] - lower, raw.ctrl[:5] + np.deg2rad(2))
        goal[5] = np.clip(goal[5], max(self.env.lo[5], raw.ctrl[5] - 0.000336), raw.ctrl[5]+0.000336)
        if self.grip_stop is not None:
            goal[5] = self.control[5]
        return goal

    def check(self, raw, corrected, goal, asynchronous=False):
        """Reject motion outside the pickup region and below the verified pad height."""
        m, env = self.m, self.env
        delta = goal - raw.ctrl
        samples = [delta*t for t in (0,0.5,1)]
        if asynchronous:
            # A larger command lead needs a check of independently lagging joints.
            margin = np.r_[np.full(5,np.deg2rad(0.25)),0.0]
            low,high = np.minimum(delta,0)-margin,np.maximum(delta,0)+margin
            samples.extend(np.where(signs,high,low) for signs in product((0,1),repeat=6))
        robot = set(env.robot)
        desk_z, plate_z = m.body("desk").pos[2], m.body("plate").pos[2]
        try:
            for i, view in enumerate((corrected, raw)):
                center = self.centers[i]
                shift = center[2] - 0.0085/2 - 0.008
                m.body("desk").pos[2], m.body("plate").pos[2] = desk_z + shift, plate_z + shift
                d = mujoco.MjData(m)
                # Cookie contact is intended during grip; the observed pose and load govern closing.
                d.qpos[env.snack_qadr:env.snack_qadr+3] = [3,3,1]
                for sample in samples:
                    q = view.ctrl + sample
                    if np.any(q < env.lo) or np.any(q > env.hi):
                        raise ValueError("PPO would exceed calibrated joint limits.")
                    d.qpos[env.qadr] = q
                    d.joint("gripper_follow").qpos[:] = q[-1]
                    mujoco.mj_forward(m,d)
                    offset = d.site("tcp").xpos - center
                    if np.linalg.norm(offset[:2]) > 0.080 or offset[2] > 0.100:
                        raise ValueError("PPO would leave the pickup region.")
                    if np.any(self.geometry.pad_clearance(d, center) < self.geometry.floor[i]):
                        raise ValueError("PPO would lower a pad below the verified grasp reference.")
                    for contact in d.contact:
                        a,b = contact.geom
                        if (m.geom_bodyid[a] in robot) != (m.geom_bodyid[b] in robot):
                            names = {m.geom(a).name,m.geom(b).name}
                            if not (names & {"left_pad","right_pad"} and names & {"desk_top","plate"}):
                                raise ValueError(f"PPO modeled contact: {names}")
        finally:
            m.body("desk").pos[2], m.body("plate").pos[2] = desk_z, plate_z

    def latch(self, bus, positions, reason):
        hold_grip(bus, positions.copy())
        self.control[5] = np.interp(positions["gripper"], [0,100], self.m.joint("gripper").range)
        self.grip_stop = reason
        print("GRIP STOP:", reason, "jaw", round(positions["gripper"],2), "peak load", self.peak_grip, flush=True)

    def grasp_ready(self, positions, relative):
        return (self.grip_stop in GRASP_STOPS and positions["gripper"] <= GRASP_MAX_OPEN
                and np.linalg.norm(relative) <= GRASP_MAX_DISTANCE)

    def near_grasp_plane(self, raw, corrected=None):
        view = corrected if self.corrected_pose and corrected is not None else raw
        center = self.centers[0] if view is corrected else self.centers[1]
        rotation = view.body("gripper").xmat.reshape(3,3)
        local = rotation.T @ (center-view.site("tcp").xpos)
        return (abs(local[0]) <= 0.008 and abs(local[1]) <= 0.012
                and -0.004 <= local[2] <= 0.003 and rotation[2,2] >= 0.95)

    def begin_grasp_hold(self, raw, corrected):
        self.check(raw, corrected, raw.ctrl.copy())
        self.grasp_hold = raw.ctrl[:5].copy()
        self.hold_goal = self.grasp_hold.copy()
        self.hold_stable = 0
        print("CAMERA GRASP PLANE: settling before PPO close",flush=True)

    def tick(self, bus, positions, frame):
        if any(v != 1 for v in torque_state(bus).values()):
            raise RuntimeError("Motor torque changed.")
        loads = bus.sync_read("Present_Load", normalize=False)
        if any(abs(v) >= ARM_LOAD_STOP for n,v in loads.items() if n != "gripper"):
            raise RuntimeError("Arm load cutoff.")
        limit = bus.read("Torque_Limit", "gripper", normalize=False)
        if not 0 < limit <= GRIP_LIMIT:
            raise RuntimeError("Gripper torque limit invalid.")
        self.peak_grip = max(self.peak_grip, abs(loads["gripper"]))
        if self.grip_stop is not None and abs(loads["gripper"]) >= limit:
            hold_grip(bus, positions.copy())
            raise RuntimeError("Gripper load reached cutoff during lift.")
        raw, corrected, cookie, obs = self.observe(positions, frame)
        if self.carried is not None and raw.site("tcp").xpos[2]-self.grasp_tcp[2] >= 0.020:
            return "Lift reached 20 mm. Inspect the physical grasp."
        policy_action = self.actor(obs)
        visual_active = (self.visual_lateral and self.carried is None and self.grasp_hold is None and self.fresh_cookie
                         and np.linalg.norm(obs[-6:-3]) < 0.080)
        action = self.lateral_action(corrected if self.corrected_pose else raw, policy_action, obs[-6:-3]) if visual_active else policy_action
        goal = self.goal(raw, action, visual_active)
        if self.grasp_plane_hold and self.carried is None:
            if self.grasp_hold is None and self.fresh_cookie and self.near_grasp_plane(raw, corrected) and action[5] < 0:
                self.begin_grasp_hold(raw, corrected)
            if self.grasp_hold is not None:
                error = self.grasp_hold - raw.ctrl[:5]
                if not self.near_grasp_plane(raw, corrected) or np.max(abs(error)) > np.deg2rad(1.5):
                    if positions["gripper"] < 90:
                        raise ValueError("Arm drifted outside the camera grasp plane during closing.")
                    # A transient alignment is not a grasp. Reacquire while still open.
                    self.grasp_hold = self.hold_goal = None
                    self.hold_stable = 0
                    print("Grasp plane moved before closing; reacquire with open jaws.",flush=True)
                else:
                    # Counter small encoder drift with a bounded holding correction.
                    increment = np.clip(0.5*error,-np.deg2rad(0.25),np.deg2rad(0.25))
                    self.hold_goal = np.clip(self.hold_goal+increment,self.grasp_hold-np.deg2rad(1.5),
                                             self.grasp_hold+np.deg2rad(1.5))
                    goal[:5] = self.hold_goal
                    stable = np.max(abs(error)) <= np.deg2rad(0.5) and np.max(abs(obs[6:11])) <= np.deg2rad(2)
                    self.hold_stable = self.hold_stable+1 if stable else 0
                    if self.hold_stable < 3 and positions["gripper"] >= 90:
                        goal[5] = max(goal[5],raw.ctrl[5])
                    else:
                        # Once closing is enabled, positive policy noise does not reopen the jaws.
                        goal[5] = min(goal[5],raw.ctrl[5])
            if self.grasp_hold is None:
                # Do not let premature closing change the policy's pickup state.
                # The actor still controls the approach and can open the jaws.
                goal[5] = max(goal[5], raw.ctrl[5])
        jaw = float(np.interp(goal[5], self.m.joint("gripper").range, [0,100]))
        if self.grip_stop is None:
            reason = None
            if abs(loads["gripper"]) >= limit:
                reason = "Hardware load limit"
            elif jaw < positions["gripper"] and positions["gripper"] <= MIN_GRIP + 0.4:
                reason = "Closing travel limit"
            elif jaw < positions["gripper"]:
                # Check the actual outstanding goal, not the entire remaining closing travel.
                reason = self.grip_monitor.check(bus, positions["gripper"], max(MIN_GRIP,jaw), time.monotonic(), limit)
            else:
                self.grip_monitor.direction = 0
            if reason:
                self.latch(bus, positions, reason)
                grasp_relative = (self.centers[0]-corrected.site("tcp").xpos if self.corrected_pose
                                  else cookie-raw.site("tcp").xpos)
                if not self.grasp_ready(positions, grasp_relative):
                    raise RuntimeError(f"Gripper stopped before a valid grasp: {reason}")
                return "Inspect the cookie between the jaws. Confirm grasp before PPO lift."
            jaw = max(MIN_GRIP, jaw)
            goal[5] = np.interp(jaw,[0,100],self.m.joint("gripper").range)
            if jaw < 70 and np.linalg.norm(cookie - raw.site("tcp").xpos) > 0.025:
                raise ValueError("PPO is closing away from the cookie.")
        extended = np.any(raw.ctrl[:5]-goal[:5] > np.deg2rad(2.01))
        if extended:
            try:
                self.check(raw, corrected, goal, asynchronous=True)
            except ValueError:
                # If any larger-lead sample is unsafe, revert to the original bound.
                goal[:5] = np.clip(goal[:5],raw.ctrl[:5]-np.deg2rad(2),raw.ctrl[:5]+np.deg2rad(2))
                self.check(raw, corrected, goal)
                extended = False
        else:
            try:
                self.check(raw, corrected, goal)
            except ValueError as exc:
                if (not self.grasp_plane_hold or self.grasp_hold is not None or self.carried is not None
                        or not self.fresh_cookie or not self.near_grasp_plane(raw, corrected)
                        or str(exc) != "PPO would lower a pad below the verified grasp reference."):
                    raise
                # At the verified plane, reject further descent and settle before a close.
                self.begin_grasp_hold(raw,corrected)
                goal[:5] = self.grasp_hold
                goal[5] = max(goal[5],raw.ctrl[5])
                jaw = float(np.interp(goal[5], self.m.joint("gripper").range, [0,100]))
                self.check(raw,corrected,goal)
        motor = {self.m.actuator(i).name:float(np.rad2deg(goal[i])) for i in range(5)}
        motor["wrist_roll"] += WRIST_OFFSET_DEG
        if self.grip_stop is None:
            motor["gripper"] = jaw
        bus.sync_write("Goal_Position",motor)
        self.control = goal
        self.rows.append(dict(positions=positions, observation=obs.tolist(), action=policy_action.tolist(),
                              applied_action=action.tolist(),visual_lateral=bool(visual_active),goal=motor, load=loads,
                              fresh_cookie=self.fresh_cookie,extended_lead=bool(extended),grasp_hold=self.grasp_hold is not None,
                              cookie_relative_mm=(obs[-6:-3]*1000).tolist()))
        return None

    def confirm(self, positions):
        d = mujoco.MjData(self.m)
        mirror(self.m,d,positions)
        view = wrist_projection(self.m,positions,self.camera) if self.corrected_pose else d
        relative = self.centers[0 if self.corrected_pose else 1] - view.site("tcp").xpos
        if not self.grasp_ready(positions, relative):
            raise ValueError("Cannot confirm grasp: closing stop, jaw opening or cookie distance invalid.")
        self.grasp_tcp = d.site("tcp").xpos.copy()
        self.carried = view.body("gripper").xmat.reshape(3,3).T @ relative
        self.grasp_hold = None
        self.hold_goal = None
        self.q = d.ctrl.copy()
        self.control[:5] = self.q[:5]
        self.last_time = time.monotonic()


def run(folder, zero_arm_error=False, corrected_pose=False, bounded_arm_error=False, extended_lead=False,
        grasp_plane_hold=False, actor_path=EXPORT, visual_lateral=False):
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    folder.mkdir(parents=True, exist_ok=False)
    bus = SO101Follower(SO101FollowerConfig(port="COM5",id="snack_feeder",use_degrees=True,
                                            disable_torque_on_disconnect=False)).bus
    bus.connect()
    streams=[]
    controller=None
    engaged=moving=done=False
    fault=None
    last=0.0
    try:
        if not bus.is_calibrated or any(torque_state(bus).values()):
            raise RuntimeError("Check calibration and release existing torque first.")
        streams=[CameraStream(0),CameraStream(1)]
        root=tk.Tk(); root.title(f"{Path(actor_path).parent.name} | supervised PPO pickup")
        status=tk.StringVar(value="Open jaws above cookie. Keep everyone clear. Capture first.")
        tk.Label(root,textvariable=status,wraplength=660,font=("Arial",12)).pack(pady=6)
        image=tk.Label(root); image.pack()
        controls=tk.Frame(root); controls.pack(pady=6)

        def hold():
            nonlocal moving
            moving=False
            if engaged:
                raw=bus.sync_read("Present_Position",normalize=False)
                bus.sync_write("Goal_Position",raw,normalize=False)
                p=bus.sync_read("Present_Position")
                d=mujoco.MjData(controller.m); mirror(controller.m,d,p)
                controller.control=d.ctrl.copy()
                controller.q=d.ctrl.copy()
                controller.grip_monitor.direction=0

        def stop(exc):
            nonlocal fault,done
            fault=str(exc); done=True; hold()
            status.set("STOP: "+fault+" | Support arm, then release torque.")
            print("STOP:",fault,flush=True)
            for button in (capture_button,move_button,confirm_button): button.config(state="disabled")

        def capture():
            nonlocal controller,engaged
            try:
                positions,(web,wrist)=stationary_capture(bus,streams)
                if positions["gripper"] < 90:
                    raise ValueError("Open jaws before capture.")
                controller=Pickup(positions,wrist,web,zero_arm_error,corrected_pose,bounded_arm_error,extended_lead,grasp_plane_hold,actor_path,visual_lateral)
                (folder/"start.json").write_text(json.dumps(positions))
                cv2.imwrite(str(folder/"start_webcam.png"),web); cv2.imwrite(str(folder/"start_wrist.png"),wrist)
                current=bus.sync_read("Present_Position")
                if any(abs(current[n]-positions[n])>0.4 for n in positions):
                    raise RuntimeError("Arm moved since capture. Hold still and recapture.")
                reason=engage(bus)
                if reason: raise RuntimeError(reason)
                engaged=True
                controller.last_time=time.monotonic()
                capture_button.config(state="disabled"); move_button.config(state="normal")
                status.set("Hold PPO PICKUP to run the loaded actor. Release to stop.")
            except Exception as exc: stop(exc)

        def press(_):
            nonlocal moving,last
            if engaged and not done and move_button["state"]=="normal":
                moving=True; last=time.monotonic(); controller.last_time=last

        def release(_=None):
            if moving:
                hold(); status.set("Paused. Hold the PPO button to continue.")

        def confirm():
            try:
                if controller.grip_stop is None: return
                controller.confirm(bus.sync_read("Present_Position"))
                confirm_button.config(state="disabled"); move_button.config(state="normal",text="HOLD PPO LIFT")
                status.set("Grasp confirmed. Hold PPO LIFT. Stops at 20 mm rise.")
            except Exception as exc: stop(exc)

        def finish():
            nonlocal engaged
            if engaged:
                hold(); bus.disable_torque(num_retry=2)
                if any(torque_state(bus).values()):
                    status.set("Torque release failed. Support the arm."); return
                engaged=False
            root.destroy()

        capture_button=tk.Button(controls,text="CAPTURE & HOLD",command=capture); capture_button.pack(side="left",padx=4)
        move_button=tk.Button(controls,text="HOLD PPO PICKUP",state="disabled",bg="#166534",fg="white"); move_button.pack(side="left",padx=4)
        confirm_button=tk.Button(controls,text="CONFIRM GRASP",state="disabled",command=confirm); confirm_button.pack(side="left",padx=4)
        move_button.bind("<ButtonPress-1>",press); move_button.bind("<ButtonRelease-1>",release)
        tk.Button(root,text="SUPPORT ARM AND COOKIE, THEN RELEASE TORQUE",command=finish).pack(pady=6)
        root.bind("<Escape>",release)
        root.protocol("WM_DELETE_WINDOW",lambda: status.set("Support arm and release torque.") if engaged else root.destroy())

        def update():
            nonlocal last,done
            now=time.monotonic()
            try:
                latest=streams[1].latest
                if latest is not None:
                    picture=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(latest[1],cv2.COLOR_BGR2RGB)))
                    image.config(image=picture); image.image=picture
                if moving:
                    if (root.focus_displayof() is None or not ctypes.windll.user32.GetAsyncKeyState(1)&0x8000
                            or now-last>0.5 or latest is None or now-latest[0]>0.25):
                        release()
                    elif now-last>=PERIOD:
                        positions=bus.sync_read("Present_Position")
                        result=controller.tick(bus,positions,latest[1]); last=now
                        if result:
                            hold(); move_button.config(state="disabled"); status.set(result)
                            if controller.carried is None:
                                cv2.imwrite(str(folder/"closed.png"),latest[1]); confirm_button.config(state="normal")
                            else:
                                done=True; cv2.imwrite(str(folder/"lifted.png"),latest[1]); print(result,flush=True)
                        elif len(controller.rows)>=600:
                            raise RuntimeError("Pickup exceeded 600 physical decisions.")
                        elif len(controller.rows)%10==0:
                            row=controller.rows[-1]
                            if len(controller.rows)%20==0:
                                cv2.imwrite(str(folder/f"step_{len(controller.rows):03d}.png"),latest[1])
                            print("PPO",len(controller.rows), "jaw",round(positions["gripper"],1),
                                  "cookie relative mm",np.round(row["cookie_relative_mm"],1),flush=True)
            except Exception as exc: stop(exc)
            root.after(25,update)

        root.after(25,update); print("Direct PPO window ready.",flush=True); root.mainloop()
    finally:
        for s in streams: s.close()
        if engaged:
            try: hold()
            except Exception: pass
            print("Arm may still have torque. Support it before release.",flush=True)
        bus.disconnect(disable_torque=False)
        (folder/"report.json").write_text(json.dumps(dict(actor=str(actor_path),zero_arm_error=zero_arm_error,corrected_pose=corrected_pose,bounded_arm_error=bounded_arm_error,extended_lead=extended_lead,grasp_plane_hold=grasp_plane_hold,visual_lateral=visual_lateral,fault=fault,grip_stop=controller.grip_stop if controller else None,
            peak_grip=controller.peak_grip if controller else 0,steps=controller.rows if controller else [],
            lift_reached=bool(done and not fault and controller and controller.carried is not None)),indent=2))


if __name__=="__main__":
    if "--export" in sys.argv:
        export_actor(Path(sys.argv[sys.argv.index("--run")+1]) if "--run" in sys.argv else None,
                     Path(sys.argv[sys.argv.index("--checkpoint")+1]) if "--checkpoint" in sys.argv else None)
    else: run(Path(sys.argv[1]), "--zero-arm-error" in sys.argv, "--corrected-pose" in sys.argv,
              "--bounded-arm-error" in sys.argv, "--extended-lead" in sys.argv, "--grasp-plane-hold" in sys.argv,
              Path(sys.argv[sys.argv.index("--actor")+1]) if "--actor" in sys.argv else EXPORT,"--visual-lateral" in sys.argv)
