"""DRIVEGUARD AI - analyses a video file. Used by the dashboard (VIDEO button) and analyze_video.py."""
import csv
import json
import os
import queue
import threading
import time

import cv2
import numpy as np

import config as C
from detector import DriverAnalyzer
from score import load_events, score_system, write_csv, write_html

# detection type -> (alert flag, how long the behaviour has lasted)
TYPES = {
    "drowsiness": ("drowsy", "closed_secs"),
    "yawning": ("yawning", "yawn_secs"),
    "head_distraction": ("distracted", "away_secs"),
    "gaze_distraction": ("gaze_distracted", "gaze_secs"),
    "phone_usage": ("phone_alert", "phone_secs"),
}

SETTINGS = ["DROWSY_SECONDS", "DISTRACTION_SECONDS", "GAZE_SECONDS", "YAWN_SECONDS", "EAR_THRESHOLD",
            "MAR_THRESHOLD", "YAW_LIMIT", "PITCH_LIMIT", "GAZE_X_LIMIT", "GAZE_Y_LIMIT",
            "PHONE_SCORE", "DETECT_EVERY", "PHONE_SECONDS", "PHONE_GAP_SECONDS"]


def fit_to_panel(frame, size):
    """Scales the picture to fill the panel, cropping only a little at the edges (returns RGB)."""
    height, width = frame.shape[:2]
    shown = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    dw, dh = max(size[0], 50), max(size[1], 50)
    fit_scale = min(dw / width, dh / height)
    cover_scale = max(dw / width, dh / height)
    scale = cover_scale if cover_scale <= fit_scale * 1.25 else fit_scale
    new_w, new_h = int(width * scale), int(height * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    shown = cv2.resize(shown, (new_w, new_h), interpolation=interp)
    if new_w > dw or new_h > dh:
        x_off, y_off = max((new_w - dw) // 2, 0), max((new_h - dh) // 2, 0)
        shown = shown[y_off:y_off + min(new_h, dh), x_off:x_off + min(new_w, dw)]
    return np.ascontiguousarray(shown)


def run_analysis(video_path, analyzer, calibrate_seconds=3.0, mirror=False, on_frame=None):
    """Runs the detector over a whole video and saves the result files.
    on_frame(t, frame, result, progress) is called for every frame; return True from it to stop early.
    Returns a summary dictionary."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        print("Warning: the video does not report its frame rate. Assuming 30 FPS.")
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_dir = os.path.join(C.BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(video_path))[0]
    events_path = os.path.join(out_dir, f"{name}_events.csv")
    frames_path = os.path.join(out_dir, f"{name}_frames.csv")
    run_path = os.path.join(out_dir, f"{name}_run.json")

    print(f"Video: {video_path}")
    print(f"  {fps:.2f} FPS, about {total_frames} frames.")

    frames_file = open(frames_path, "w", newline="")
    frames_csv = csv.writer(frames_file)
    frames_csv.writerow(["time_s", "calibrating", "face", "ear", "mar", "head_dir", "gaze_dir",
                         "eyes_closed", "mouth_open", "head_away", "gaze_away", "phone_present",
                         "drowsy", "yawning", "distracted", "gaze_distracted", "phone_alert"])

    events, open_events = [], {}          # events: (type, start_s, end_s, alert_s)
    calibrating = calibrate_seconds > 0
    head_samples, gaze_samples = [], []
    centers = "default"
    frame_index, t = 0, 0.0
    stopped_early = False
    started = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_index / fps
            if mirror:
                frame = cv2.flip(frame, 1)

            # finish the calibration once the calibration window is over
            if calibrating and t >= calibrate_seconds:
                calibrating = False
                if len(head_samples) >= 5:
                    head = tuple(np.median(np.array(head_samples), axis=0))
                    gaze = tuple(np.median(np.array(gaze_samples), axis=0)) if gaze_samples else None
                    analyzer.set_center(head, gaze)
                    centers = f"calibrated on the first {calibrate_seconds:g} s"
                else:
                    print("Warning: no face found in the calibration window, using default centres.")
                analyzer.reset_timers()

            frame, r = analyzer.process(frame, t)

            if calibrating:
                head, gaze = analyzer.pose()
                if r["face"] and head is not None and gaze is not None:
                    head_samples.append(head)
                    gaze_samples.append(gaze)
            else:
                for etype, (flag, duration) in TYPES.items():
                    if r[flag] and etype not in open_events:
                        open_events[etype] = (max(t - r[duration], 0.0), t)
                    elif not r[flag] and etype in open_events:
                        start, alert = open_events.pop(etype)
                        events.append((etype, start, t, alert))

            frames_csv.writerow([
                f"{t:.3f}", int(calibrating), int(r["face"]),
                "" if r["ear"] is None else f"{r['ear']:.3f}",
                "" if r["mar"] is None else f"{r['mar']:.3f}",
                r["head_dir"] or "", r["gaze_dir"] or "",
                int(r["eyes_closed"]), int(r["mouth_open"]), int(r["head_away"]), int(r["gaze_away"]),
                int(r["phone_present"]), int(r["drowsy"]), int(r["yawning"]), int(r["distracted"]),
                int(r["gaze_distracted"]), int(r["phone_alert"])])

            frame_index += 1
            if frame_index % 100 == 0:
                print(f"  {frame_index} frames ({t:.0f} s of video)", end="\r")

            if on_frame is not None:
                progress = min(frame_index / total_frames, 1.0) if total_frames > 0 else 0.0
                r["t"], r["calibrating"], r["progress"] = t, calibrating, progress
                if on_frame(t, frame, r, progress):
                    stopped_early = True
                    break
    finally:
        cap.release()
        frames_file.close()

    for etype, (start, alert) in open_events.items():       # events still open at the end
        events.append((etype, start, t, alert))
    events.sort(key=lambda e: e[1])

    with open(events_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["event_type", "start_s", "end_s", "alert_s"])
        for etype, start, end, alert in events:
            writer.writerow([etype, f"{start:.2f}", f"{end:.2f}", f"{alert:.2f}"])

    elapsed = max(time.time() - started, 1e-6)
    summary = dict(name=name, video=os.path.abspath(video_path), fps=fps, frames=frame_index,
                   video_seconds=t, processing_seconds=elapsed, processing_fps=frame_index / elapsed,
                   calibration=centers, stopped_early=stopped_early, events=events,
                   events_path=events_path, frames_path=frames_path, run_path=run_path)
    with open(run_path, "w") as f:
        json.dump(dict(video=summary["video"], video_fps=fps, frames_processed=frame_index,
                       video_seconds=round(t, 2), processing_seconds=round(elapsed, 1),
                       processing_fps=round(summary["processing_fps"], 1), calibration=centers,
                       mirror=mirror, stopped_early=stopped_early,
                       settings={k: getattr(C, k, None) for k in SETTINGS}), f, indent=2)
    return summary


class VideoJob:
    """Analyses a video in a background thread for the dashboard (same style as the webcam engine)."""

    def __init__(self):
        self.frames = queue.Queue(maxsize=1)    # newest picture + numbers
        self.events = queue.Queue()             # state messages and the final summary
        self.display_size = (640, 480)
        self._stop = threading.Event()
        self._thread = None

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self, video_path, truth_path=None, calibrate_seconds=3.0):
        if self.is_running():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(video_path, truth_path, calibrate_seconds),
                                        daemon=True)
        self._thread.start()
        return True

    def stop(self, wait=False):
        self._stop.set()
        if wait and self._thread is not None:
            self._thread.join(timeout=4)

    def _publish(self, result):
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait(result)

    def _run(self, video_path, truth_path, calibrate_seconds):
        analyzer = None
        failed = False
        try:
            self.events.put(("state", "starting", "Loading the AI models..."))
            analyzer = DriverAnalyzer()
            self.events.put(("state", "running", f"Analysing {os.path.basename(video_path)}"))
            speed = dict(last=time.time(), fps=0.0)

            def on_frame(t, frame, r, progress):
                now = time.time()
                dt = now - speed["last"]
                speed["last"] = now
                if dt > 0:
                    speed["fps"] = 1.0 / dt if speed["fps"] == 0 else 0.9 * speed["fps"] + 0.1 / dt
                r.update(image=fit_to_panel(frame, self.display_size), fps=speed["fps"])
                self._publish(r)
                return self._stop.is_set()

            summary = run_analysis(video_path, analyzer, calibrate_seconds, False, on_frame)
            self._score(summary, truth_path)
            self.events.put(("video_done", summary, "Video analysis complete."))
        except Exception as error:
            failed = True
            self.events.put(("state", "error", str(error)))
        finally:
            if analyzer is not None:
                analyzer.close()
            if not failed:
                self.events.put(("state", "stopped", "Video analysis finished."))

    @staticmethod
    def _score(summary, truth_path):
        summary.update(rows=None, report_path=None, score_error=None)
        if not truth_path:
            return
        try:
            truth = load_events(truth_path)
            if not truth:
                raise ValueError("The ground-truth file has no valid rows (needs event_type,start_s,end_s).")
            pred = [dict(type=e[0], start=e[1], end=e[2], alert=e[3]) for e in summary["events"]]
            rows = score_system(truth, pred, 0.3)
            out_dir = os.path.join(C.BASE_DIR, "results")
            csv_path = os.path.join(out_dir, f"{summary['name']}_scores.csv")
            html_path = os.path.join(out_dir, f"{summary['name']}_report.html")
            write_csv(csv_path, [("Ours", rows)])
            write_html(html_path, truth_path, [("Ours", rows)], 0.3)
            summary.update(rows=rows, report_path=html_path)
        except Exception as error:
            summary["score_error"] = str(error)