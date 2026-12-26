"""DRIVEGUARD AI live engine: webcam + detector running in a background thread."""
import queue
import threading
import time

import cv2
import numpy as np

import config as C
from detector import DriverAnalyzer


class DetectionEngine:
    """Runs the camera and all detection in its own thread. The window only reads the results."""

    def __init__(self):
        self.frames = queue.Queue(maxsize=1)   # holds only the newest result
        self.events = queue.Queue()            # state messages: starting, running, stopped, error
        self.display_size = (640, 480)         # the window tells us how big the picture should be
        self._commands = queue.Queue()
        self._stop = threading.Event()
        self._thread = None

    # ---------- called by the window ----------
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def stop(self, wait=False):
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=4)

    def calibrate(self):
        self._commands.put("calibrate")

    # ---------- inside the background thread ----------
    def _publish(self, result):
        try:
            self.frames.get_nowait()           # throw away an old result nobody picked up
        except queue.Empty:
            pass
        self.frames.put_nowait(result)

    def _run(self):
        cap = analyzer = None
        failed = False
        try:
            self.events.put(("state", "starting", "Loading AI models and opening the camera..."))
            analyzer = DriverAnalyzer()
            cap = cv2.VideoCapture(C.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                raise RuntimeError("Could not open the webcam. Close other apps that use it and try again.")
            # ask the camera for a wide HD picture (falls back to its own size if unsupported)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.CAMERA_HEIGHT)
            self.events.put(("state", "running", "Monitoring started."))
            self._loop(cap, analyzer)
        except Exception as error:
            failed = True
            self.events.put(("state", "error", str(error)))
        finally:
            if cap is not None:
                cap.release()
            if analyzer is not None:
                analyzer.close()
            if not failed:
                self.events.put(("state", "stopped", "Monitoring stopped."))

    def _fit_to_panel(self, frame):
        """Scales the picture to fill the panel, cropping only a little at the edges."""
        height, width = frame.shape[:2]
        shown = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        dw, dh = max(self.display_size[0], 50), max(self.display_size[1], 50)
        fit_scale = min(dw / width, dh / height)
        cover_scale = max(dw / width, dh / height)
        scale = cover_scale if cover_scale <= fit_scale * 1.25 else fit_scale
        new_w, new_h = int(width * scale), int(height * scale)
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        shown = cv2.resize(shown, (new_w, new_h), interpolation=interp)
        if new_w > dw or new_h > dh:               # crop the extra evenly from both sides
            x_off, y_off = max((new_w - dw) // 2, 0), max((new_h - dh) // 2, 0)
            shown = shown[y_off:y_off + min(new_h, dh), x_off:x_off + min(new_w, dw)]
        return np.ascontiguousarray(shown)

    def _loop(self, cap, analyzer):
        fps, last_time = 0.0, time.time()
        while not self._stop.is_set():
            success, frame = cap.read()
            if not success:
                raise RuntimeError("Lost the connection to the webcam.")
            frame = cv2.flip(frame, 1)

            # --- commands from the window (calibration) ---
            while True:
                try:
                    command = self._commands.get_nowait()
                except queue.Empty:
                    break
                if command == "calibrate":
                    if analyzer.calibrate():
                        print(f"[engine] calibrated: head=({analyzer.yaw_center:.2f}, {analyzer.pitch_center:.2f}) "
                              f"eyes=({analyzer.gaze_center_x:.2f}, {analyzer.gaze_center_y:.2f})")
                        self.events.put(("calibrated", True, "Calibrated. This is now your straight-ahead position."))
                    else:
                        self.events.put(("calibrated", False, "Calibration failed: no face found. Look at the camera."))

            frame, result = analyzer.process(frame, time.time())

            now = time.time()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 / dt

            result.update(image=self._fit_to_panel(frame), fps=fps)
            self._publish(result)