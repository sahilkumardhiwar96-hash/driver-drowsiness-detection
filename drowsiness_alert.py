"""
Real-Time Driver Drowsiness Detection & Alert System using Image Processing
B.Tech (ET&T), 5th Semester Minor Project

Pipeline:
    Webcam frame -> MediaPipe Face Mesh -> 6 landmarks per eye
    -> Eye Aspect Ratio (EAR) -> median filter -> closure timer -> alarm

Everything runs locally. No frame is saved or sent anywhere.

Keys:
    +  /  -   raise / lower EAR threshold
    ]  /  [   longer / shorter alert delay
    c         auto-calibrate (keep eyes open, look ahead, 3 seconds)
    l         low-light enhancement on/off
    r         reset timer and stop alarm
    f         full screen on/off
    g         live EAR graph on/off
    q / Esc   quit
"""

import argparse
import os
import sys
import tempfile
import time
import wave
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound  # built into Python on Windows
except ImportError:
    winsound = None  # other operating systems: terminal bell instead


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Face Mesh landmark indices, ordered p1..p6:
# p1, p4 = eye corners; p2, p3 = upper lid; p6, p5 = lower lid
RIGHT_EYE = [33, 160, 158, 133, 153, 144]    # driver's right eye
LEFT_EYE = [362, 385, 387, 263, 373, 380]    # driver's left eye

DEFAULT_THRESHOLD = 0.21   # eyes count as closed below this EAR
DEFAULT_ALERT_SECONDS = 2.0
CLOSING_DELAY = 0.3        # shorter closures (normal blinks) still show AWAKE
CALIBRATION_SECONDS = 3.0
CALIBRATION_RATIO = 0.75   # threshold = 75% of your open-eye EAR
MAX_FRAME_GAP = 0.5        # if the video stalls, do not count that time
WINDOW = "Driver Drowsiness Detection"
GRAPH_SECONDS = 10.0       # time span shown by the live EAR graph
GRAPH_MAX_EAR = 0.45       # top of the graph

GREEN, YELLOW, RED = (0, 220, 0), (0, 220, 255), (0, 0, 255)
WHITE, GREY = (255, 255, 255), (180, 180, 180)


# ---------------------------------------------------------------------------
# Alarm: a fast tune that loops in the background, so the video never freezes
# ---------------------------------------------------------------------------
# (frequency in Hz, length in seconds). Edit these to change the tune.
NOTE = 0.07
TUNE = [(f, NOTE) for f in (
    988, 1319, 1568, 1976, 1568, 1319,     # rising and falling
    1047, 1319, 1568, 2093, 1568, 1319,
    2093, 1568, 2093, 1568,                # siren-like ending
)]


def make_tune_file(path, rate=22050):
    """Create the tune as a small WAV file."""
    notes = []
    for freq, seconds in TUNE:
        t = np.arange(int(rate * seconds)) / rate
        tone = np.sign(np.sin(2 * np.pi * freq * t))   # sharp, loud tone
        fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.004)  # no clicks
        notes.append(tone * fade)
    samples = (np.concatenate(notes) * 0.7 * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())


class Alarm:
    def __init__(self):
        self.playing = False
        self.path = os.path.join(tempfile.gettempdir(), "drowsy_alarm.wav")
        make_tune_file(self.path)

    def start(self):
        if self.playing:
            return                     # already looping, do not restart
        self.playing = True
        if winsound:
            winsound.PlaySound(self.path, winsound.SND_FILENAME |
                               winsound.SND_ASYNC | winsound.SND_LOOP)
        else:
            print("\a", end="", flush=True)

    def stop(self):
        if not self.playing:
            return
        self.playing = False
        if winsound:
            winsound.PlaySound(None, 0)

    def close(self):
        self.stop()


# ---------------------------------------------------------------------------
# Eye Aspect Ratio
# ---------------------------------------------------------------------------
def eye_aspect_ratio(pts):
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|), pts has shape (6, 2)."""
    vertical_1 = np.linalg.norm(pts[1] - pts[5])
    vertical_2 = np.linalg.norm(pts[2] - pts[4])
    horizontal = np.linalg.norm(pts[0] - pts[3])
    if horizontal < 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def get_eye_points(landmarks, indices, width, height):
    """Convert normalised landmarks (0..1) to pixel coordinates."""
    return np.array(
        [(landmarks[i].x * width, landmarks[i].y * height) for i in indices],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Time-window filter and decision logic
# ---------------------------------------------------------------------------
class DrowsinessMonitor:
    def __init__(self, threshold, alert_seconds):
        self.threshold = threshold
        self.alert_seconds = alert_seconds
        self.reset()

    def reset(self):
        self.history = deque(maxlen=3)   # removes single-frame glitches
        self.closed_since = None
        self.last_time = None
        self.closed_for = 0.0
        self.ear = None
        self.status = "AWAKE"

    def update(self, ear, now):
        """ear is None when no face is visible."""
        if self.last_time is not None and now - self.last_time > MAX_FRAME_GAP:
            self.reset()
        self.last_time = now

        if ear is None:
            # If the face vanishes while the eyes were closed (head dropping),
            # keep the timer running. Otherwise there is nothing to measure.
            self.history.clear()
            self.ear = None
            closed = self.closed_since is not None
        else:
            self.history.append(ear)
            self.ear = float(np.median(self.history))
            closed = self.ear < self.threshold

        if closed:
            if self.closed_since is None:
                self.closed_since = now
            self.closed_for = now - self.closed_since
        else:
            self.closed_since = None
            self.closed_for = 0.0

        if self.closed_for >= self.alert_seconds:
            self.status = "DROWSY ALERT!"
        elif self.closed_for >= CLOSING_DELAY:
            self.status = "EYES CLOSING"
        else:
            self.status = "AWAKE"
        return self.status


# ---------------------------------------------------------------------------
# Image helpers and HUD
# ---------------------------------------------------------------------------
def enhance_low_light(frame, clahe):
    """Boost local contrast on the brightness channel only."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    lab = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def put_text(img, text, pos, colour, scale=0.6, thickness=1):
    """Positions and sizes are given for a 480-pixel-high picture and are
    scaled up, so text is drawn sharp at the screen's own resolution."""
    k = img.shape[0] / 480
    org = (int(pos[0] * k), int(pos[1] * k))
    thick = max(1, round(thickness * k))
    # Dark outline first so text stays readable on any background
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale * k,
                (0, 0, 0), thick + max(2, round(2 * k)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale * k,
                colour, thick, cv2.LINE_AA)


def draw_hud(frame, monitor, face_found, fps, low_light, message):
    k = frame.shape[0] / 480
    w, h = int(frame.shape[1] / k), 480       # size in 480-pixel units
    colour = {"AWAKE": GREEN, "EYES CLOSING": YELLOW,
              "DROWSY ALERT!": RED}[monitor.status]

    def box(x1, y1, x2, y2, col, thick):
        cv2.rectangle(frame, (int(x1 * k), int(y1 * k)),
                      (int(x2 * k), int(y2 * k)), col,
                      -1 if thick < 0 else max(1, round(thick * k)))

    put_text(frame, f"Status: {monitor.status}", (15, 30), colour, 0.8, 1)
    ear_text = "--" if monitor.ear is None else f"{monitor.ear:.3f}"
    put_text(frame, f"EAR: {ear_text}   Threshold: {monitor.threshold:.2f}",
             (15, 60), WHITE, 0.55)
    put_text(frame, f"Closed: {monitor.closed_for:.1f}s / "
                    f"{monitor.alert_seconds:.1f}s", (15, 85), WHITE, 0.55)
    put_text(frame, f"FPS: {fps:.1f}", (w - 120, 30), WHITE, 0.55)

    # Progress bar towards the alert
    ratio = min(monitor.closed_for / monitor.alert_seconds, 1.0)
    box(15, 97, 215, 109, GREY, 1)
    if ratio > 0:
        box(15, 97, 15 + 200 * ratio, 109, colour, -1)

    if not face_found:
        put_text(frame, "NO FACE DETECTED", (15, 135), YELLOW)
    if low_light:
        put_text(frame, "Low-light mode ON", (w - 200, 55), YELLOW, 0.5)
    if message:
        put_text(frame, message, (15, h - 40), YELLOW)
    put_text(frame, "+/- thresh  [/] delay  c calibrate  l light  r reset  "
                    "f full  g graph  q quit", (15, h - 14), WHITE, 0.4)

    if monitor.status == "DROWSY ALERT!":
        box(0, 0, w, h, RED, 16)
        put_text(frame, "WAKE UP!", (w // 2 - 100, h // 2), RED, 1.5, 3)


def draw_graph(frame, history, threshold, now):
    """Live EAR-versus-time graph, top right. history holds (time, ear)."""
    k = frame.shape[0] / 480
    w = frame.shape[1] / k
    x1, y1, x2, y2 = w - 275, 70, w - 15, 180

    def point(t, value):
        x = x2 - (now - t) / GRAPH_SECONDS * (x2 - x1)
        value = min(max(value, 0.0), GRAPH_MAX_EAR)
        y = y2 - value / GRAPH_MAX_EAR * (y2 - y1)
        return int(x * k), int(y * k)

    # Darkened background so the trace is easy to see
    ax, ay = max(int(x1 * k), 0), int(y1 * k)
    area = frame[ay:int(y2 * k), ax:int(x2 * k)]
    area[:] = (area * 0.3).astype(np.uint8)

    thick = max(1, round(1.5 * k))
    cv2.line(frame, point(now - GRAPH_SECONDS, threshold),
             point(now, threshold), YELLOW, max(1, round(k)), cv2.LINE_AA)
    for (t0, v0), (t1, v1) in zip(history, list(history)[1:]):
        if v0 is None or v1 is None or t1 - t0 > MAX_FRAME_GAP:
            continue                   # gap: no face or video stalled
        colour = RED if v1 < threshold else GREEN
        cv2.line(frame, point(t0, v0), point(t1, v1), colour, thick,
                 cv2.LINE_AA)
    put_text(frame, f"Live EAR ({GRAPH_SECONDS:.0f} s)", (x1, y2 + 16),
             WHITE, 0.45)
    put_text(frame, "threshold", (x2 - 75, y2 + 16), YELLOW, 0.45)


def screen_size():
    """Real screen size in pixels (1920x1080 if it cannot be read)."""
    if sys.platform == "win32":
        import ctypes
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()     # stop Windows from blurring the window
        w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return w, h
    return 1920, 1080


def crop_to_aspect(frame, aspect):
    """Centre-crop so the picture fills the screen without stretching."""
    h, w = frame.shape[:2]
    if w / h < aspect:
        new_h = int(w / aspect)
        top = (h - new_h) // 2
        return frame[top:top + new_h, :].copy()
    new_w = int(h * aspect)
    left = (w - new_w) // 2
    return frame[:, left:left + new_w].copy()


def set_fullscreen(on):
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def focus_window():
    """Give the video window keyboard focus (otherwise keys go to CMD)."""
    if sys.platform == "win32":
        import ctypes
        user32 = ctypes.windll.user32
        handle = user32.FindWindowW(None, WINDOW)
        if handle:
            user32.SetForegroundWindow(handle)


def read_key():
    """Return the pressed key in lower case, so Caps Lock does not matter."""
    code = cv2.waitKey(1) & 0xFF
    if code == 255:
        return 0
    return ord(chr(code).lower())


def open_camera(index):
    # DirectShow opens faster and more reliably on most Windows laptops
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)    # 640x480 is light on an i3
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Driver drowsiness detector")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--seconds", type=float, default=DEFAULT_ALERT_SECONDS)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be greater than 0")

    cap = open_camera(args.camera)
    if not cap.isOpened():
        sys.exit("Cannot open webcam. Check camera permissions or try --camera 1")

    monitor = DrowsinessMonitor(args.threshold, args.seconds)
    alarm = Alarm()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    low_light = False
    calib_start, calib_values = None, []
    message, message_until = "", 0.0
    fps, previous = 0.0, time.monotonic()
    failed_reads = 0
    ear_history = deque()
    focused = False
    show_graph = True
    screen_w, screen_h = screen_size()
    fullscreen = True
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
    set_fullscreen(fullscreen)

    try:
        with mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,        # more accurate eye contours
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            while True:
                ok, frame = cap.read()
                if not ok:
                    alarm.stop()
                    failed_reads += 1
                    if failed_reads > 50:
                        print("Webcam stopped sending frames.")
                        break
                    time.sleep(0.05)
                    continue
                failed_reads = 0

                frame = cv2.flip(frame, 1)   # mirror view
                if low_light:
                    frame = enhance_low_light(frame, clahe)
                h, w = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = face_mesh.process(rgb)

                ear, eyes = None, []
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    eyes = [get_eye_points(lm, idx, w, h)
                            for idx in (RIGHT_EYE, LEFT_EYE)]
                    ear = sum(eye_aspect_ratio(e) for e in eyes) / 2.0

                now = time.monotonic()

                # Calibration: collect open-eye EAR values
                if calib_start is not None:
                    if ear is not None:
                        calib_values.append(ear)
                    monitor.reset()
                    message, message_until = "Calibrating: keep eyes OPEN", now + 0.5
                    if now - calib_start >= CALIBRATION_SECONDS:
                        if len(calib_values) >= 15:
                            value = float(np.median(calib_values)) * CALIBRATION_RATIO
                            monitor.threshold = float(np.clip(value, 0.12, 0.35))
                            message = f"Threshold set to {monitor.threshold:.2f}"
                        else:
                            message = "Calibration failed: face not visible"
                        message_until = now + 2.5
                        calib_start = None
                else:
                    monitor.update(ear, now)

                if monitor.status == "DROWSY ALERT!":
                    alarm.start()
                else:
                    alarm.stop()

                # Eye landmarks and outline
                for eye in eyes:
                    pts = eye.astype(np.int32)
                    cv2.polylines(frame, [pts], True, GREEN, 1, cv2.LINE_AA)
                    for x, y in pts:
                        cv2.circle(frame, (int(x), int(y)), 2, YELLOW, -1)

                # Smoothed FPS
                instant = 1.0 / max(now - previous, 1e-6)
                previous = now
                fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant

                if fullscreen:
                    frame = crop_to_aspect(frame, screen_w / screen_h)
                    frame = cv2.resize(frame, (screen_w, screen_h),
                                       interpolation=cv2.INTER_LINEAR)
                draw_hud(frame, monitor, results.multi_face_landmarks is not None,
                         fps, low_light, message if now < message_until else "")
                ear_history.append((now, monitor.ear))
                while now - ear_history[0][0] > GRAPH_SECONDS:
                    ear_history.popleft()
                if show_graph:
                    draw_graph(frame, ear_history, monitor.threshold, now)
                cv2.imshow(WINDOW, frame)

                key = read_key()
                if not focused:
                    focus_window()
                    focused = True
                if key in (ord("q"), 27):
                    break
                elif key in (ord("+"), ord("=")):
                    monitor.threshold = min(monitor.threshold + 0.01, 0.40)
                elif key in (ord("-"), ord("_")):
                    monitor.threshold = max(monitor.threshold - 0.01, 0.10)
                elif key == ord("]"):
                    monitor.alert_seconds = min(monitor.alert_seconds + 0.5, 5.0)
                elif key == ord("["):
                    monitor.alert_seconds = max(monitor.alert_seconds - 0.5, 1.0)
                elif key == ord("c"):
                    calib_start, calib_values = time.monotonic(), []
                    alarm.stop()
                elif key == ord("g"):
                    show_graph = not show_graph
                elif key == ord("f"):
                    fullscreen = not fullscreen
                    set_fullscreen(fullscreen)
                elif key == ord("l"):
                    low_light = not low_light
                elif key == ord("r"):
                    monitor.reset()
                    alarm.stop()

                # Confirm on screen that the key was received
                feedback = {
                    ord("+"): f"Threshold {monitor.threshold:.2f}",
                    ord("="): f"Threshold {monitor.threshold:.2f}",
                    ord("-"): f"Threshold {monitor.threshold:.2f}",
                    ord("_"): f"Threshold {monitor.threshold:.2f}",
                    ord("]"): f"Alert delay {monitor.alert_seconds:.1f} s",
                    ord("["): f"Alert delay {monitor.alert_seconds:.1f} s",
                    ord("l"): f"Low light {'ON' if low_light else 'OFF'}",
                    ord("g"): f"Graph {'ON' if show_graph else 'OFF'}",
                    ord("f"): f"Full screen {'ON' if fullscreen else 'OFF'}",
                    ord("r"): "Reset done",
                }.get(key)
                if feedback:
                    message, message_until = feedback, time.monotonic() + 1.5

                # Window closed with the X button
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        alarm.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
