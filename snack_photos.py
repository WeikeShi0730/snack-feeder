"""Save wrist photos of real snacks with the joint angles. It only reads the motors. Hold the arm by hand.

SPACE saves, Q ends:  snack_photos.py runs/real/vision/snacks/almond
"""
import json
import sys
import time
from pathlib import Path

import cv2

from calibrate_real import CameraStream
from real_ppo import stationary_capture


def main(folder):
    import tkinter as tk  # The robot environment has OpenCV without windows.
    from PIL import Image, ImageTk
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    folder.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    root.title("Snack photos | Space saves | Q ends")
    feed, status = tk.Label(root), tk.Label(root, text="Starting the camera", font=("Segoe UI", 14))
    feed.pack()
    status.pack()
    bus = SO101Follower(SO101FollowerConfig(port="COM5", id="snack_feeder", use_degrees=True,
                                            disable_torque_on_disconnect=False)).bus
    stream = failure = None
    count = len(list(folder.glob("*.png")))

    def update():
        nonlocal failure
        if stream.error is not None:
            failure = stream.error
            root.quit()
            return
        if stream.latest is not None:
            feed.image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(stream.latest[1], cv2.COLOR_BGR2RGB)))
            feed.configure(image=feed.image)
            if status["text"] == "Starting the camera":
                status["text"] = f"{folder.name}: {count} photos. Space saves, Q ends"
        root.after(30, update)

    def save(_):
        nonlocal count
        if stream.latest is None:
            return
        try:
            positions, (photo,) = stationary_capture(bus, [stream])
        except Exception as exc:  # A bus or camera fault must be visible in the window.
            status["text"] = f"NOT saved: {exc}"
            return
        cv2.imwrite(str(folder / f"{count:02d}.png"), photo)
        (folder / f"{count:02d}.json").write_text(json.dumps(positions), encoding="utf-8")
        count += 1
        status["text"] = f"{folder.name}: {count} photos. Saved {time.strftime('%H:%M:%S')}"

    try:
        bus.connect()
        if not bus.is_calibrated:
            raise RuntimeError("Motor calibration mismatch.")
        stream = CameraStream(1)
        root.bind("<space>", save)
        root.bind("<KeyPress-q>", lambda _: root.quit())
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.after(30, update)
        root.focus_force()
        root.mainloop()
        if failure is not None:
            raise RuntimeError(str(failure))
    finally:
        if stream is not None:
            stream.close()
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        root.destroy()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
