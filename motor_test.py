"""Supervised four-degree joint response test, well above the plate. --corrected tests JointCorrection."""
import ctypes
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from align_pickup import ReferenceAlign
from calibrate_real import CameraStream
from hover_arm import ARM_JOINTS, ARM_LOAD_STOP, STEP_DEG, TRACK_TOLERANCE, JointCorrection
from mirror_arm import GRIP_LIMIT, GRIP_STOP_LOAD, engage, torque_state
from real_ppo import stationary_capture

OFFSETS = (-1, -2, -3, -4)  # degrees relative to the measured starting angle
DWELL = 0.8  # seconds at each command
SETTLE = 3.0  # seconds after the corrected target arrives, before the measurement
HOLD = 10.0  # seconds of measurement
PASS_DEG = 0.5  # largest allowed error during the measurement


def run(folder, corrected=False):
    import tkinter as tk
    from PIL import Image, ImageTk
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    folder.mkdir(parents=True, exist_ok=False)
    bus = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False)).bus
    bus.connect()
    stream = None
    engaged = False
    active = None
    rows = []
    results = []
    fault = None
    correction = None
    try:
        if not bus.is_calibrated or any(torque_state(bus).values()):
            raise RuntimeError("Check calibration and release existing torque first.")
        geometry = ReferenceAlign()
        stream = CameraStream(1)
        root = tk.Tk()
        root.title("SO-101 | joint response above plate")
        status = tk.StringVar(value="Open jaws at least 10 cm above plate. Capture and hold.")
        tk.Label(root,textvariable=status,wraplength=650,font=("Arial",12)).pack(pady=6)
        image = tk.Label(root); image.pack()
        controls = tk.Frame(root); controls.pack(pady=5)

        def hold():
            if engaged:
                bus.sync_write("Goal_Position",bus.sync_read("Present_Position",normalize=False,num_retry=2),normalize=False)

        def stop(exc):
            nonlocal active,fault,correction
            active=None;correction=None;fault=str(exc);traceback.print_exc();hold()
            status.set("STOP: "+fault+" | Support arm and release torque.")
            print("STOP:",fault,flush=True)
            for button in (capture_button,shoulder_button,elbow_button):button.config(state="disabled")

        def capture():
            nonlocal engaged,correction
            try:
                p,(frame,) = stationary_capture(bus,[stream])
                if p["gripper"]<90:raise ValueError("Open jaws before this test.")
                views=geometry.views(p,frame)
                if min(np.min(geometry.pad_clearance(d,c)) for d,c in views)<0.065:
                    raise ValueError("Raise the jaws farther above the plate.")
                reason=engage(bus)
                if reason:raise RuntimeError(reason)
                engaged=True
                if corrected:correction=JointCorrection(bus,bus.sync_read("Present_Position",num_retry=2))
                capture_button.config(state="disabled")
                for button in (shoulder_button,elbow_button):button.config(state="normal")
                status.set("Hold a joint test button. Release at any time to stop.")
            except Exception as exc:stop(exc)

        def press(name):
            nonlocal active
            if not engaged or fault or active is not None:return
            try:
                p,(frame,) = stationary_capture(bus,[stream])
                views=geometry.views(p,frame)
                delta=np.zeros(5);delta[geometry.m.actuator(name).id]=np.deg2rad(-7 if corrected else -4)
                # Corrected: -4 target, -5 correction limit, +2 for all other motion.
                clearance=geometry.check_move(views,delta,2.0 if corrected else 1.0)
                if clearance is None or clearance<50:
                    raise ValueError("The full checked test interval is too close to the plate or another object.")
                print(name,"checked clearance above reference (mm)",round(clearance,1),"start",round(p[name],2),flush=True)
                cv2.imwrite(str(folder/f"{name}_start.png"),frame)
                active=dict(name=name,start=p,index=-1,sent=0.0,peak=0,clearance_mm=clearance)
                if correction is not None:
                    active.update(base=correction.target[name],index=0,arrived=None,worst=0.0)
                    status.set(f"Hold {name} test for about 30 seconds. Four degrees up, then back.")
                else:status.set(f"Hold {name} test. Four steps, 1–4 degrees negative.")
            except Exception as exc:stop(exc)

        def release(_=None):
            nonlocal active
            if active is not None:
                if correction is not None:correction.hold(bus.sync_read("Present_Position",num_retry=2))
                else:hold()
                active=None;status.set("Paused. Hold either test button to measure from a new pose.")

        def finish():
            nonlocal engaged,active,correction
            active=None;correction=None
            if engaged:
                hold();bus.disable_torque(num_retry=2)
                if any(torque_state(bus).values()):status.set("Torque release failed. Support arm.");return
                engaged=False
            root.destroy()

        capture_button=tk.Button(controls,text="CAPTURE & HOLD",command=capture);capture_button.pack(side="left",padx=4)
        shoulder_button=tk.Button(controls,text="HOLD SHOULDER TEST",state="disabled");shoulder_button.pack(side="left",padx=4)
        elbow_button=tk.Button(controls,text="HOLD ELBOW TEST",state="disabled");elbow_button.pack(side="left",padx=4)
        for button,name in ((shoulder_button,"shoulder_lift"),(elbow_button,"elbow_flex")):
            button.bind("<ButtonPress-1>",lambda _,n=name:press(n));button.bind("<ButtonRelease-1>",release)
        tk.Button(root,text="SUPPORT ARM, THEN RELEASE TORQUE",command=finish).pack(pady=5)
        root.bind("<Escape>",release)
        root.protocol("WM_DELETE_WINDOW",lambda:status.set("Support arm and use RELEASE TORQUE.") if engaged else root.destroy())

        def corrected_tick(now):
            """Run the correction at every tick, also while no button is held."""
            nonlocal active
            measured=bus.sync_read("Present_Position",num_retry=2)
            loads=bus.sync_read("Present_Load",normalize=False,num_retry=2)
            if any(v!=1 for v in torque_state(bus).values()):raise RuntimeError("Torque changed.")
            if abs(loads["gripper"])>=GRIP_STOP_LOAD:raise RuntimeError("Gripper load cutoff.")
            if not 0<bus.read("Torque_Limit","gripper",normalize=False,num_retry=2)<=GRIP_LIMIT:
                raise RuntimeError("Invalid gripper limit.")
            target=correction.target
            if active is not None:
                name,p=active["name"],active["start"]
                if any(abs(measured[n]-p[n])>1 for n in p if n!=name):raise RuntimeError("A stationary joint moved.")
                command=(-4,0)[active["index"]]
                end=active["base"]+command
                if abs(target[name]-measured[name])<=TRACK_TOLERANCE:
                    target[name]+=float(np.clip(end-target[name],-STEP_DEG,STEP_DEG))
                if abs(target[name]-end)<1e-6:
                    if active["arrived"] is None:active["arrived"]=now
                    if now-active["arrived"]>=SETTLE:
                        active["worst"]=max(active["worst"],abs(measured[name]-end))
            correction.update(now,measured,loads)
            rows.append(dict(joint=active["name"] if active else None,time=now,target=target.copy(),
                             lead=correction.lead.copy(),load={n:loads[n] for n in ARM_JOINTS},positions=measured))
            if active is not None and active["arrived"] is not None and now-active["arrived"]>=SETTLE+HOLD:
                row=dict(joint=name,command_deg=command,largest_error_deg=round(active["worst"],2),
                         passed=active["worst"]<=PASS_DEG)
                results.append(row);print(row,flush=True)
                active.update(index=active["index"]+1,arrived=None,worst=0.0)
                if active["index"]==2:
                    active=None
                    verdict="PASS" if all(r["passed"] for r in results[-2:]) else "FAIL"
                    status.set(f"{name} {verdict}. Test the other joint or release torque.")

        def update():
            nonlocal active
            now=time.monotonic()
            try:
                latest=stream.latest
                if latest is not None:
                    picture=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(latest[1],cv2.COLOR_BGR2RGB)))
                    image.config(image=picture);image.image=picture
                if active is not None:
                    if root.focus_displayof() is None or not ctypes.windll.user32.GetAsyncKeyState(1)&0x8000:
                        release()
                    elif correction is None:
                        name,p=active["name"],active["start"]
                        measured=bus.sync_read("Present_Position",num_retry=2)
                        loads=bus.sync_read("Present_Load",normalize=False,num_retry=2)
                        if any(v!=1 for v in torque_state(bus).values()):raise RuntimeError("Torque changed.")
                        if not 0<bus.read("Torque_Limit","gripper",normalize=False,num_retry=2)<=GRIP_LIMIT:
                            raise RuntimeError("Invalid gripper limit.")
                        if abs(loads["gripper"])>=GRIP_STOP_LOAD or any(abs(v)>=ARM_LOAD_STOP for n,v in loads.items() if n!="gripper"):
                            raise RuntimeError("Motor load cutoff.")
                        if any(abs(measured[n]-p[n])>1 for n in p if n!=name):raise RuntimeError("A stationary joint moved.")
                        actual=measured[name]-p[name]
                        if not -5<=actual<=1:raise RuntimeError("Test joint left its checked interval.")
                        active["peak"]=max(active["peak"],abs(loads[name]))
                        i=active["index"]
                        rows.append(dict(joint=name,time=now,command=OFFSETS[i] if i>=0 else 0,
                                         measured_delta_deg=actual,load=loads[name],positions=measured))
                        if i<0 or now-active["sent"]>=DWELL:
                            if i>=0:
                                row=dict(joint=name,command_deg=OFFSETS[i],measured_deg=actual,peak_load=active["peak"])
                                results.append(row);print(row,flush=True)
                            if i==len(OFFSETS)-1:
                                hold();active=None;status.set(f"{name} finished. Test the other joint or release torque.")
                            else:
                                i+=1;bus.write("Goal_Position",name,p[name]+OFFSETS[i]);active["index"]=i;active["sent"]=now;active["peak"]=0
                if correction is not None:corrected_tick(now)
            except Exception as exc:stop(exc)
            root.after(50,update)

        root.after(50,update);print("Joint-response window ready.",flush=True);root.mainloop()
    finally:
        if stream is not None:stream.close()
        if engaged:
            try:hold()
            except Exception:pass
            print("Arm may still have torque. Support before release.",flush=True)
        bus.disconnect(disable_torque=False)
        (folder/"report.json").write_text(json.dumps(dict(results=results,samples=rows,fault=fault),indent=2))


if __name__=="__main__":run(Path(sys.argv[1]),"--corrected" in sys.argv)
