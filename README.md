# Real-Time Sign Language Recognition System — Working MVP

A local, webcam-based prototype for recognizing **static American Sign Language (ASL) alphabet signs**. It uses the same MediaPipe hand-landmark format as the supplied `VideoCap.py`, trains a Scikit-learn Random Forest, and runs recognition in an OpenCV desktop window.

**There is no website, server, or cloud upload.** Webcam frames are processed locally on your computer.

## What this version does

- Detects one hand at a time with MediaPipe.
- Extracts 21 hand landmarks (x, y, z), normalizes them relative to the wrist, and adds handedness as one feature.
- Trains a Random Forest from the JSON files saved by the collector.
- Recognizes the static letters **A–I and K–Y** (24 static classes).
- Waits for a stable prediction before adding a letter.
- Uses a one-second insertion cooldown and requires a short no-hand pause before entering the same letter again.
- Supports text editing, clipboard copy, and TXT export from the OpenCV window.

## Not included in this MVP

- **J and Z are not recognized yet.** In ASL fingerspelling they contain movement. The supplied `VideoCap.py` saves separate still frames, not ordered gesture sequences. Your report correctly describes a separate sequence collector and LSTM model for J/Z. This MVP does not pretend a single-frame Random Forest can recognize those movements.
- The Kaggle ASL image dataset is not automatically downloaded or converted in this first version. The model trains from the landmark JSON samples collected with `collect_data.py`.
- This is an initial prototype, not a validated production translator. It recognizes isolated alphabet letters, not complete ASL words, grammar, facial expressions, or two-handed signs.

---

## 1. Requirements

- Windows 10/11, Linux, or macOS (Windows is the easiest environment for the supplied workflow).
- **Python 3.11, 64-bit** recommended.
- A working webcam.
- VS Code (or another Python IDE).

MediaPipe 0.10.21 is pinned to match the collector version described in your report. It supplies the OpenCV dependency used by this project. Avoid installing a separate `opencv-python` package into the same environment because mixing OpenCV wheel variants can cause import conflicts.

## 2. Setup in VS Code

Extract the ZIP, open the `ASL_Sign_Recognition_MVP` folder in VS Code, and open a terminal in that folder.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use Command Prompt instead:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

You can also run `install_windows.bat` by double-clicking it.

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Collect training samples

Run:

```bash
python collect_data.py
```

A camera window opens. Show **one hand** at a time.

| Key | Action |
|---|---|
| `A`–`I`, `K`–`Y` | Select the static letter label |
| `SPACE` | Manually save the current hand pose |
| `R` | Reset the duplicate-pose lock |
| `Q` | Quit the collector |

The collector can automatically save a new, stable pose. You can also press `SPACE` to save manually. Change the hand position or pose between samples; do not just save dozens of identical frames.

**Recommended collection target:** aim for 30–50 varied samples per letter to start. Vary hand position, slight rotation, camera distance, lighting, and background. Collect samples from both left and right hands if you intend to demonstrate both. More varied samples are better than many near-identical frames.

Data is stored like this:

```text
dataset/
  images/
    A/ ...
    B/ ...
  landmarks/
    A/ ...
    B/ ...
```

Each landmark JSON file contains the label, timestamp, handedness, and the 21 normalized landmarks. Keep this folder when you retrain the model.

> If you press `J` or `Z`, the collector will explain that those labels need motion-sequence capture and are not part of this MVP.

## 4. Train the Random Forest

After collecting samples, run:

```bash
python train_model.py
```

The training script:

1. Loads the landmark JSON files from `dataset/landmarks/`.
2. Skips malformed samples and classes with fewer than two samples.
3. Creates a stratified train/test split.
4. Trains a 300-tree Random Forest classifier.
5. Saves the trained model and initial evaluation files.

Generated files:

```text
models/static_random_forest.joblib
outputs/training_metrics.json
outputs/confusion_matrix.csv
```

At least **two classes with two samples each** are required to train a demo model. For a useful demonstration, collect substantially more data for each letter you want to show. The live model can only predict labels present in the training data.

The printed accuracy is only a preliminary sample-level result. If similar samples from the same person/session appear in both training and test splits, the score can be optimistic. Do not present it as final research accuracy in your report; evaluate with separate people or recording sessions for that.

## 5. Run live recognition

Run:

```bash
python run_recognition.py
```

A webcam window opens and displays the current prediction, confidence, and accumulated text. Hold one sign steadily; the letter is added only after it remains stable.

| Key | Action |
|---|---|
| `SPACE` | Add a space to the text |
| `BACKSPACE` | Delete the last character |
| `C` | Clear the text |
| `P` | Copy text to the clipboard |
| `D` | Save text as a `.txt` file in `outputs/` |
| `Q` | Quit |

To enter the same letter twice, briefly remove your hand from the camera view so the recognizer can re-arm, then show the sign again. Different letters can be entered by changing the gesture and holding it steady.

If the webcam does not open, close apps such as Teams/Zoom/Camera and try again. If your camera is not camera index `0`, change `CAMERA_INDEX` near the top of `collect_data.py` and `run_recognition.py` to `1` or another available index.

---

## Project files

```text
ASL_Sign_Recognition_MVP/
  asl/
    features.py          # Shared landmark normalization and feature vector
    text_buffer.py       # Output text editing helper
  dataset/
    images/              # Collected hand crops
    landmarks/           # Collected landmark JSON files
  models/                # Trained Random Forest model is saved here
  outputs/               # Metrics, confusion matrix, and exported text
  collect_data.py        # Webcam collector based on supplied VideoCap.py
  train_model.py         # Static-letter model training
  run_recognition.py     # Local live webcam recognition
  requirements.txt
  README.md
```

## How this maps to the project report

- **OpenCV + MediaPipe:** webcam frames, hand detection, 21 landmark extraction.
- **Random Forest:** static alphabet classifier, matching the report's Section 3.5.
- **Stability + cooldown + text building:** implements the basic behavior described in Section 3.7.
- **Local processing:** no Gradio/web interface in this MVP, as requested.
- **J/Z LSTM:** intentionally deferred until the collector records ordered sequences as described in Section 3.6 and Appendix 1.5.

The report draft says implementation results are pending. Replace that status only after you run this code, record your actual dataset counts, and evaluate the model. Do not invent accuracy or performance numbers.

## Troubleshooting

**`No module named mediapipe`** — activate the project's `.venv` and run `pip install -r requirements.txt`.

**`No training samples found`** — run `collect_data.py` first. Check that JSON files exist under `dataset/landmarks/<LETTER>/`.

**The model misses signs or shows `Uncertain`** — collect more varied samples for that letter, use a well-lit background, keep the full hand visible, and avoid extreme camera angles. You can lower `CONFIDENCE_THRESHOLD` in `run_recognition.py` slightly for experimentation, but this may increase false predictions.

**Camera opens but preview is black** — close other apps using the webcam, check Windows camera permissions, and try another `CAMERA_INDEX`.
