"""DRIVEGUARD AI - the detection brain.
The same code runs live (webcam) and offline (video benchmark), so the results are comparable."""
import os

import cv2
import numpy as np

import config as C

# MediaPipe is loaded only when needed, so the window opens quickly
mp = None
mp_python = None
vision = None


def load_mediapipe():
    global mp, mp_python, vision
    if mp is None:
        import mediapipe as _mp
        from mediapipe.tasks import python as _python
        from mediapipe.tasks.python import vision as _vision
        mp, mp_python, vision = _mp, _python, _vision


# --- Landmark numbers (unchanged) ---
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_LEFT_CORNER = 78
MOUTH_RIGHT_CORNER = 308
MOUTH_PAIRS = [(81, 178), (13, 14), (311, 402)]
MOUTH_POINTS = [78, 308, 81, 178, 13, 14, 311, 402]
NOSE_TIP, FACE_LEFT, FACE_RIGHT, FOREHEAD, CHIN = 1, 234, 454, 10, 152
RIGHT_IRIS, LEFT_IRIS = 468, 473
RIGHT_EYE_BOX = (33, 133, 159, 145)
LEFT_EYE_BOX = (362, 263, 386, 374)
IRIS_POINTS = [468, 473]


def get_point(landmarks, index, width, height):
    return np.array([landmarks[index].x * width, landmarks[index].y * height])


def eye_aspect_ratio(landmarks, eye_indices, width, height):
    p1, p2, p3, p4, p5, p6 = [get_point(landmarks, i, width, height) for i in eye_indices]
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks, width, height):
    left = get_point(landmarks, MOUTH_LEFT_CORNER, width, height)
    right = get_point(landmarks, MOUTH_RIGHT_CORNER, width, height)
    horizontal = np.linalg.norm(left - right)
    vertical_total = 0
    for top_index, bottom_index in MOUTH_PAIRS:
        top = get_point(landmarks, top_index, width, height)
        bottom = get_point(landmarks, bottom_index, width, height)
        vertical_total += np.linalg.norm(top - bottom)
    return vertical_total / (3.0 * horizontal)


def head_ratios(landmarks):
    nose, left, right = landmarks[NOSE_TIP], landmarks[FACE_LEFT], landmarks[FACE_RIGHT]
    top, bottom = landmarks[FOREHEAD], landmarks[CHIN]
    yaw_ratio = (nose.x - left.x) / (right.x - left.x)
    pitch_ratio = (nose.y - top.y) / (bottom.y - top.y)
    return yaw_ratio, pitch_ratio


def one_eye_gaze(landmarks, iris_index, box):
    corner_a, corner_b, top_lid, bottom_lid = box
    iris = landmarks[iris_index]
    x_min = min(landmarks[corner_a].x, landmarks[corner_b].x)
    x_max = max(landmarks[corner_a].x, landmarks[corner_b].x)
    gaze_x = (iris.x - x_min) / max(x_max - x_min, 1e-6)
    top_y, bottom_y = landmarks[top_lid].y, landmarks[bottom_lid].y
    gaze_y = (iris.y - top_y) / max(bottom_y - top_y, 1e-6)
    return gaze_x, gaze_y


def gaze_ratios(landmarks):
    rx, ry = one_eye_gaze(landmarks, RIGHT_IRIS, RIGHT_EYE_BOX)
    lx, ly = one_eye_gaze(landmarks, LEFT_IRIS, LEFT_EYE_BOX)
    return (rx + lx) / 2.0, (ry + ly) / 2.0


def draw_landmarks(frame, landmarks, width, height):
    """The same landmark dots as before: eyes green, mouth blue, iris red."""
    for index in LEFT_EYE + RIGHT_EYE:
        cv2.circle(frame, (int(landmarks[index].x * width), int(landmarks[index].y * height)), 2, (0, 255, 0), -1)
    for index in MOUTH_POINTS:
        cv2.circle(frame, (int(landmarks[index].x * width), int(landmarks[index].y * height)), 2, (255, 0, 0), -1)
    for index in IRIS_POINTS:
        cv2.circle(frame, (int(landmarks[index].x * width), int(landmarks[index].y * height)), 3, (0, 0, 255), -1)


class DriverAnalyzer:
    """Analyses one frame at a time. Keeps its own timers and calibration."""

    def __init__(self):
        if not os.path.exists(C.MODEL_FILE):
            raise RuntimeError("Model file efficientdet_lite0.tflite was not found in the project folder.")
        load_mediapipe()
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)
        with open(C.MODEL_FILE, "rb") as model_file:
            model_bytes = model_file.read()
        self.phone_detector = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            score_threshold=C.PHONE_SCORE, category_allowlist=["cell phone"], max_results=3))
        self.reset()

    def reset(self):
        self.timers = {}
        self.yawn_count = 0
        self.yawn_counted = False
        self.phone_first_seen = None
        self.phone_last_seen = 0.0
        self.phone_boxes = []
        self.frame_number = 0
        self.yaw_center, self.pitch_center = 0.5, 0.55
        self.gaze_center_x, self.gaze_center_y = 0.5, 0.5
        self.smooth_gaze = None
        self.last_head = None

    def reset_timers(self):
        self.timers = {}
        self.yawn_counted = False
        self.phone_first_seen = None

    def close(self):
        self.face_mesh.close()
        self.phone_detector.close()

    # ---------- calibration ----------
    def pose(self):
        """The latest head ratios and smoothed gaze (used to calibrate)."""
        return self.last_head, self.smooth_gaze

    def set_center(self, head, gaze):
        self.yaw_center, self.pitch_center = head
        if gaze is not None:
            self.gaze_center_x, self.gaze_center_y = gaze

    def calibrate(self):
        """Saves the current head and eye position as 'straight ahead'. Needs a face in view."""
        if self.last_head is None:
            return False
        self.set_center(self.last_head, self.smooth_gaze)
        return True

    # ---------- timers ----------
    def held_for(self, name, condition, now):
        """How many seconds 'condition' has been True in a row (using the time 'now')."""
        if condition:
            self.timers.setdefault(name, now)
            return now - self.timers[name]
        self.timers.pop(name, None)
        return 0.0

    # ---------- the analysis ----------
    def process(self, frame, now):
        """Analyses one frame. 'now' is the time in seconds (clock time live, video time offline).
        Returns (frame with drawings, result dictionary)."""
        height, width = frame.shape[:2]
        self.frame_number += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # --- phone detection (every few frames) ---
        if self.frame_number % C.DETECT_EVERY == 0:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = self.phone_detector.detect(mp_image)
            self.phone_boxes = []
            for detection in detection_result.detections:
                box = detection.bounding_box
                self.phone_boxes.append((box.origin_x, box.origin_y, box.width, box.height,
                                         detection.categories[0].score))
            if self.phone_boxes:
                if self.phone_first_seen is None:
                    self.phone_first_seen = now
                self.phone_last_seen = now
            elif self.phone_first_seen is not None and now - self.phone_last_seen > C.PHONE_GAP_SECONDS:
                self.phone_first_seen = None          # the phone has really gone
        phone_secs = 0.0 if self.phone_first_seen is None else now - self.phone_first_seen
        phone_alert = (self.phone_first_seen is not None and self.phone_last_seen - self.phone_first_seen >= C.PHONE_SECONDS)
        phone_conf = max((b[4] for b in self.phone_boxes), default=None)
        for (x, y, w, h, score) in self.phone_boxes:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(frame, f"Phone {score:.2f}", (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # --- face analysis ---
        face_found = False
        ear = mar = gx = gy = None
        direction = gaze_dir = None
        closed_secs = away_secs = gaze_secs = yawn_secs = 0.0
        eyes_closed = mouth_open = head_away = gaze_away = False
        drowsy = yawning = distracted = gaze_distracted = False

        results = self.face_mesh.process(rgb_frame)
        if results.multi_face_landmarks:
            face_found = True
            landmarks = results.multi_face_landmarks[0].landmark

            ear = (eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
                   + eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)) / 2.0
            eyes_closed = ear < C.EAR_THRESHOLD
            closed_secs = self.held_for("closed", eyes_closed, now)
            drowsy = closed_secs >= C.DROWSY_SECONDS

            mar = mouth_aspect_ratio(landmarks, width, height)
            mouth_open = mar > C.MAR_THRESHOLD
            yawn_secs = self.held_for("yawn", mouth_open, now)
            yawning = yawn_secs >= C.YAWN_SECONDS
            if not mouth_open:
                self.yawn_counted = False
            if yawning and not self.yawn_counted:
                self.yawn_count += 1
                self.yawn_counted = True

            self.last_head = head_ratios(landmarks)
            yaw_offset = self.last_head[0] - self.yaw_center
            pitch_offset = self.last_head[1] - self.pitch_center
            direction = "Forward"
            if abs(yaw_offset) > C.YAW_LIMIT:
                direction = "Looking LEFT" if yaw_offset < 0 else "Looking RIGHT"
            elif abs(pitch_offset) > C.PITCH_LIMIT:
                direction = "Head DOWN" if pitch_offset > 0 else "Head UP"
            head_away = direction != "Forward"
            away_secs = self.held_for("head", head_away, now)
            distracted = away_secs >= C.DISTRACTION_SECONDS

            if not eyes_closed:
                raw_x, raw_y = gaze_ratios(landmarks)
                if self.smooth_gaze is None:
                    self.smooth_gaze = (raw_x, raw_y)
                else:
                    self.smooth_gaze = (0.7 * self.smooth_gaze[0] + 0.3 * raw_x,
                                        0.7 * self.smooth_gaze[1] + 0.3 * raw_y)
            gx, gy = (0.5, 0.5) if self.smooth_gaze is None else self.smooth_gaze
            gaze_dir = "Forward"
            if abs(gx - self.gaze_center_x) > C.GAZE_X_LIMIT:
                gaze_dir = "Eyes LEFT" if gx - self.gaze_center_x < 0 else "Eyes RIGHT"
            elif abs(gy - self.gaze_center_y) > C.GAZE_Y_LIMIT:
                gaze_dir = "Eyes UP" if gy - self.gaze_center_y < 0 else "Eyes DOWN"

            gaze_away = direction == "Forward" and not eyes_closed and gaze_dir != "Forward"
            gaze_secs = self.held_for("gaze", gaze_away, now)
            gaze_distracted = gaze_secs >= C.GAZE_SECONDS

            draw_landmarks(frame, landmarks, width, height)
        else:
            self.last_head = None
            self.yawn_counted = False
            for name in ("closed", "yawn", "head", "gaze"):
                self.held_for(name, False, now)

        result = dict(
            face=face_found, ear=ear, mar=mar, head_dir=direction, gaze_dir=gaze_dir, gaze_x=gx, gaze_y=gy,
            closed_secs=closed_secs, away_secs=away_secs, gaze_secs=gaze_secs, yawn_secs=yawn_secs,
            yawn_count=self.yawn_count, phone_conf=phone_conf, phone_secs=phone_secs,
            eyes_closed=eyes_closed, mouth_open=mouth_open, head_away=head_away, gaze_away=gaze_away,
            phone_present=bool(self.phone_boxes),
            drowsy=drowsy, yawning=yawning, distracted=distracted,
            gaze_distracted=gaze_distracted, phone_alert=phone_alert)
        return frame, result