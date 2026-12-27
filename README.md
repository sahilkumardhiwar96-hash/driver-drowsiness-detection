# Real-Time Driver Drowsiness Detection & Alert System using Image Processing

A **zero-hardware, real-time, offline** drowsiness detection and alert system developed for the **5th-Semester B.Tech (ET&T) Minor Project** at **Chhattisgarh Institute of Technology (CGIT), Jagdalpur**.

All video processing runs strictly locally on a standard laptop webcam—no frames are recorded, stored, or sent over the internet.

---

## Project Details
- **Students:**
  - Sahil Kumar Dhiwar (`300802824034`)
  - Abhishek Dewangan (`300802824002`)
- **Department:** Electronics & Telecommunication Engineering (ET&T), 5th Semester
- **Institution:** Chhattisgarh Institute of Technology (CGIT), Jagdalpur
- **Academic Session:** 2026–27
- **Synopsis:** `DDD_Project-I_Synopsis.pdf`

---

## Signal Processing Pipeline

```text
Webcam Frame (Optical Sensor, 640x480)
        │
        ▼
[Optional] CLAHE Low-Light Enhancement (LAB colour space)
        │
        ▼
MediaPipe Face Mesh (6 Landmarks per Eye, Pre-trained)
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
HUD + Live 10s EAR Graph + Synthesized WAV Alarm
```

### Eye Aspect Ratio (EAR) Formula
For 6 landmarks per eye (`p1, p4` = corners; `p2, p3` = upper lid; `p6, p5` = lower lid):

EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

When eyes are open, EAR stays higher; when closed, it drops sharply below the threshold (default `0.21`).

---

## Key Features
- **Zero External Hardware:** Uses the laptop's built-in webcam as an optical sensor (optimized at `640×480` for smooth CPU performance).
- **Live 10-Second EAR Graph (`g`):** Real-time time-domain plot of filtered EAR (green above threshold, red below, with a yellow threshold reference line).
- **Normal Blink Filtering:** Ignores short closures under `0.3s`; triggers `DROWSY ALERT!` only after sustained eye closure (default `2.0s`).
- **3-Sample Median Filter:** Removes single-frame landmark glitches and jitter.
- **Auto-Calibration (`c`):** Samples open-eye EAR for `3.0s` and sets the threshold to `75%` of the median open-eye value (clipped to `0.12–0.35`).
- **Low-Light Enhancement (`l`):** Applies CLAHE contrast enhancement on the luminance (`L`) channel in LAB colour space.
- **Head-Drop Handling:** Keeps the closure timer running if the face temporarily leaves view while eyes were already closed.
- **Non-Blocking Audio Alarm:** Generates a faded square-wave siren (`22.05 kHz`, 16-bit mono PCM WAV) via NumPy and loops it asynchronously using `winsound` on Windows so the video feed never freezes.
- **Auto-Focus & On-Screen Feedback:** Brings the video window to focus on Windows, accepts case-insensitive keys, and shows brief confirmation messages for every key press.

---

## Installation & Setup

### Requirements
- Python 3.x (tested on Python 3.11)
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
| `g` | Toggle live 10s EAR graph |
| `r` | Reset timer and stop alarm |
| `f` | Toggle fullscreen mode |
| `q` / `Esc` | Quit application |

---

## ET&T Relevance
- **Digital Image Processing (DIP):** Treats webcam frames as 2D digital signals with LAB colour-space preprocessing (`CLAHE`) and geometric feature extraction (`EAR`).
- **Digital Signal Processing (DSP):** Applies a 3-sample median filter and time-window debouncing to the 1D EAR time-series signal, plus live plotting.
- **Audio Signal Synthesis:** Generates a click-free square-wave siren WAV file programmatically using NumPy.
- **Privacy-First Local System:** Uses Google's pre-trained MediaPipe Face Mesh only for landmark extraction; decision logic is deterministic math/DSP running fully offline.

---

## Demo Tips
1. Ensure moderate front lighting before starting (or press `l` to enable low-light mode).
2. Press `c` once while looking normally at the screen to calibrate for your eyes or spectacles.
3. Close your eyes continuously for ~2 seconds to trigger the `DROWSY ALERT!` banner, red border, and siren.

