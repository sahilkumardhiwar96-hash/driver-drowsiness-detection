# Real-Time Driver Drowsiness Detection & Alert System using Image Processing

A **zero-hardware, real-time, offline** drowsiness detection and alert system developed for the **5th-Semester B.Tech (ET&T) Minor Project** at **Chhattisgarh Institute of Technology (CGIT), Jagdalpur**.

All video processing runs strictly locally on a standard laptop webcam—no frames are recorded, stored, or sent over the internet.

---

## Student Details
- **Name:** Sahil Kumar Dhiwar
- **Roll No.:** 30082824034
- **Department:** Electronics & Telecommunication Engineering (ET&T), 5th Semester
- **Institution:** Chhattisgarh Institute of Technology (CGIT), Jagdalpur
- **Academic Session:** 2026–27

---

## Signal Processing Pipeline

```text
Webcam Frame (Optical Sensor)
        │
        ▼
[Optional] CLAHE Low-Light Enhancement (LAB colour space)
        │
        ▼
MediaPipe Face Mesh (6 Landmarks per Eye)
        │
        ▼
Eye Aspect Ratio (EAR) Calculation
        │
        ▼
3-Sample Median Filter (Noise / Glitch Removal)
        │
        ▼
Closure Timer (Ignores Normal Blinks < 0.3s)
        │
        ▼
Visual HUD Warning + Synthesized WAV Alarm
```

### Eye Aspect Ratio (EAR) Formula
For 6 landmarks per eye (`p1, p4` = corners; `p2, p3` = upper lid; `p6, p5` = lower lid):

$$\text{EAR} = \frac{\Vert{}p_2 - p_6\Vert{} + \Vert{}p_3 - p_5\Vert{}}{2 \cdot \Vert{}p_1 - p_4\Vert{}}$$

When eyes are open, EAR stays higher; when closed, it drops sharply below the threshold (default `0.21`).

---

## Key Features
- **Zero External Hardware:** Uses the laptop's built-in webcam as an optical sensor (optimized at `640×480` for smooth CPU performance).
- **Normal Blink Filtering:** Ignores short closures under `0.3s`; triggers `DROWSY ALERT!` only after sustained eye closure (default `2.0s`).
- **3-Sample Median Filter:** Removes single-frame landmark glitches and jitter.
- **Auto-Calibration (`c`):** Samples open-eye EAR for 3 seconds and sets the threshold to 75% of the median open-eye value.
- **Low-Light Enhancement (`l`):** Applies CLAHE contrast enhancement on the brightness channel (`L` in LAB space).
- **Head-Drop Handling:** Keeps the closure timer running if the face temporarily leaves view while eyes were already closed.
- **Non-Blocking Audio Alarm:** Generates a faded square-wave siren (22.05 kHz, 16-bit PCM WAV) and plays it asynchronously via `winsound` on Windows so the video feed never freezes.
- **DPI-Aware Fullscreen HUD:** Displays live status (`AWAKE`, `EYES CLOSING`, `DROWSY ALERT!`), EAR value, threshold, closure progress bar, and FPS.

---

## Installation & Setup

### Requirements
- Python 3.x
- Built-in webcam
- Windows (for `winsound` audio alarm; falls back to terminal bell on other OS)

### Install Dependencies
```bash
pip install opencv-python mediapipe numpy
```

### Run the Project
```bash
python drowsiness_alert.py
```

### Optional Command-Line Arguments
```bash
python drowsiness_alert.py --camera 0 --threshold 0.21 --seconds 2.0
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--camera` | `0` | Webcam index (try `1` for external camera) |
| `--threshold` | `0.21` | EAR threshold below which eyes count as closed |
| `--seconds` | `2.0` | Continuous closure duration before alarm triggers |

---

## Keyboard Controls

| Key | Action |
| :--- | :--- |
| `+` / `-` | Raise / lower EAR threshold (`0.10` – `0.40`) |
| `]` / `[` | Increase / decrease alert delay (`1.0s` – `5.0s`) |
| `c` | Auto-calibrate (keep eyes open, look ahead for 3s) |
| `l` | Toggle CLAHE low-light enhancement |
| `r` | Reset timer and stop alarm |
| `f` | Toggle fullscreen mode |
| `q` / `Esc` | Quit application |

---

## ET&T Relevance
- **Digital Image Processing:** Treats webcam frames as 2D digital signals with contrast preprocessing (CLAHE) and geometric feature extraction (EAR).
- **Digital Filtering & Debouncing:** Uses a median filter and time-window hysteresis to reduce false alarms.
- **Audio Signal Synthesis:** Generates a click-free square-wave siren WAV file programmatically using NumPy.
- **Safety System Design:** Real-time local monitoring without cloud latency or privacy risks.

---

## Demo Tips
1. Ensure moderate front lighting before starting (or press `l` to enable low-light mode).
2. Press `c` once while looking normally at the screen to calibrate for your eyes or spectacles.
3. Close your eyes continuously for ~2 seconds to trigger the `DROWSY ALERT!` banner and alarm.
