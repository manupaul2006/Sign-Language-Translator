# Sign-Lang-Translator

A Python-based static American Sign Language (ASL) recognition system that captures hand landmark data, trains a Random Forest classifier, and translates signs into buffered text in real time.

## Features

- **Custom Dataset Collection:** Captures paired hand images (`.jpg`) and extracted hand landmarks (`.json`) organized by sign label.
- **Landmark-Based Classification:** Extracts features via `asl/features.py` and trains a serialized Random Forest model (`models/static_random_forest.joblib`).
- **Evaluation Reporting:** Exports training metrics (`outputs/training_metrics.json`) and a confusion matrix (`outputs/confusion_matrix.csv`).
- **Buffered Text Output:** Uses `asl/text_buffer.py` during live inference to stabilize predictions into readable text.
- **Windows One-Click Scripts:** Includes `.bat` launchers for installation, data collection, training, and live recognition.

## Project Structure

```text
Sign-Lang-Translator/
├── asl/
│   ├── __init__.py
│   ├── features.py                  # Feature extraction from hand landmarks
│   └── text_buffer.py               # Text buffering logic for live predictions
├── dataset/
│   ├── images/                      # Captured training images grouped by label (e.g., A/, B/, C/)
│   └── landmarks/                   # Paired landmark JSON files grouped by label
├── models/
│   └── static_random_forest.joblib  # Trained static sign Random Forest classifier
├── outputs/
│   ├── confusion_matrix.csv         # Model evaluation confusion matrix
│   └── training_metrics.json        # Training and evaluation metrics
├── collect_data.py                  # Interactive data collection script
├── train_model.py                   # Model training and evaluation script
├── run_recognition.py               # Real-time sign recognition script
├── install_windows.bat              # Windows environment and dependency setup
├── collect_windows.bat              # Windows launcher for data collection
├── train_windows.bat                # Windows launcher for model training
├── run_windows.bat                  # Windows launcher for live recognition
├── requirements.txt                 # Python package dependencies
└── .gitignore
```

## Prerequisites

- **Python 3.12** (recommended; matches the project's compiled environment)
- A working **webcam** for data collection and real-time sign recognition

## Installation

### Windows (Quick Setup)

Run the included setup script to create the virtual environment and install dependencies:

```bat
install_windows.bat
```

### Manual Setup (Windows / macOS / Linux)

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   - **Windows (Command Prompt):** `.venv\Scripts\activate`
   - **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
   - **macOS / Linux:** `source .venv/bin/activate`

   #### if you are getting any security issues while running the above windows commands then paste this in terminal
   ```bash
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Collect Training Data

Capture new hand samples for each ASL sign class:

- **Windows:**
  ```bat
  collect_windows.bat
  ```
- **Manual:**
  ```bash
  python collect_data.py
  ```

Samples are saved with matching timestamps under `dataset/images/<LABEL>/` (`.jpg`) and `dataset/landmarks/<LABEL>/` (`.json`) using the format `0001_YYYYMMDD_HHMMSS_ffffff.*`.

> **Starter Dataset:** The repository currently includes starter samples for classes `A` (8 samples), `B` (4 samples), and `C` (5 samples). Collect additional samples per class before retraining for higher accuracy.

<!-- TODO: Document interactive keyboard shortcuts or CLI arguments supported by collect_data.py -->

### 2. Train the Model

Train the Random Forest classifier on the collected landmark dataset:

- **Windows:**
  ```bat
  train_windows.bat
  ```
- **Manual:**
  ```bash
  python train_model.py
  ```

This generates or updates:
- `models/static_random_forest.joblib` — trained model file
- `outputs/training_metrics.json` — model performance summary
- `outputs/confusion_matrix.csv` — per-class prediction matrix

### 3. Run Real-Time Recognition

Start live webcam translation using the trained model:

- **Windows:**
  ```bat
  run_windows.bat
  ```
- **Manual:**
  ```bash
  python run_recognition.py
  ```

<!-- TODO: Document live window controls (e.g., clear text buffer, add space, backspace, quit) -->

## Maintenance Tips

- Avoid committing local virtual environments (`.venv/`) or Python bytecode caches (`asl/__pycache__/`) to version control.
- Whenever you add new sign classes or collect more samples, re-run `train_model.py` so `models/static_random_forest.joblib` reflects the updated dataset.