"""Webcam dataset collector for all 26 ASL alphabet letters.

Static letters (A-I, K-Y):
  - Automatically save a stable hand pose.
  - Press SPACE to manually save the current pose.

Dynamic letters (J and Z):
  - Select J or Z with the keyboard.
  - Press SPACE to start recording the movement.
  - Perform the complete gesture, then press SPACE again to save the sequence.
  - Sequences are saved as ordered landmark frames under dataset/sequences/J or Z.

Other controls:
  A-Z       Select any alphabet label, including Q and R.
  BACKSPACE Reset the duplicate-pose lock; also discard an active J/Z recording.
  ESC       Close the camera window.

The script keeps the static JSON format expected by the existing MVP pipeline.
J/Z sequence JSON is a separate format and requires a sequence/LSTM training stage.
"""

from __future__ import annotations

import json
import math
import os
import platform
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

from asl.features import normalize_hand


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
IMAGE_DIR = DATASET_DIR / "images"
LANDMARK_DIR = DATASET_DIR / "landmarks"
SEQUENCE_DIR = DATASET_DIR / "sequences"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
STABILITY_FRAMES = 8
CAPTURE_COOLDOWN_FRAMES = 10
MIN_HAND_SIZE = 0.08
POSE_SIMILARITY_THRESHOLD = 0.055
PADDING = 35

LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
DYNAMIC_LABELS = {"J", "Z"}
STATIC_LABELS = set(LETTERS) - DYNAMIC_LABELS

# J/Z recording settings.
MIN_SEQUENCE_FRAMES = 12
MAX_SEQUENCE_FRAMES = 120
MAX_MISSED_FRAMES = 8

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

try:
    import winsound
except ImportError:  # Non-Windows platforms
    winsound = None


def beep() -> None:
    if winsound is not None:
        try:
            winsound.Beep(1400, 90)
        except RuntimeError:
            pass


def sample_count(label: str) -> int:
    folder = IMAGE_DIR / label
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if path.suffix.lower() == ".jpg")


def sequence_count(label: str) -> int:
    folder = SEQUENCE_DIR / label
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if path.suffix.lower() == ".json")


def get_bbox(hand_landmarks: Any, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    xs = [int(lm.x * width) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * height) for lm in hand_landmarks.landmark]
    x_min = max(0, min(xs) - PADDING)
    y_min = max(0, min(ys) - PADDING)
    x_max = min(width, max(xs) + PADDING)
    y_max = min(height, max(ys) + PADDING)
    return x_min, y_min, x_max, y_max


def hand_is_large_enough(hand_landmarks: Any) -> bool:
    xs = [lm.x for lm in hand_landmarks.landmark]
    ys = [lm.y for lm in hand_landmarks.landmark]
    return (max(xs) - min(xs) >= MIN_HAND_SIZE) and (max(ys) - min(ys) >= MIN_HAND_SIZE)


def pose_distance(a: list[list[float]] | None, b: list[list[float]] | None) -> float:
    """Mean 3D landmark distance, matching the original collector."""
    if a is None or b is None or len(a) != len(b):
        return float("inf")

    total = 0.0
    count = 0
    for point_a, point_b in zip(a, b):
        total += math.sqrt(sum((x - y) ** 2 for x, y in zip(point_a, point_b)))
        count += 1
    return total / max(count, 1)


def save_static_sample(
    frame: Any,
    hand_landmarks: Any,
    handedness: str,
    confidence: float,
    label: str,
) -> Path | None:
    """Save one still pose using the same layout as the original MVP collector."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_folder = IMAGE_DIR / label
    landmark_folder = LANDMARK_DIR / label
    image_folder.mkdir(parents=True, exist_ok=True)
    landmark_folder.mkdir(parents=True, exist_ok=True)

    x_min, y_min, x_max, y_max = get_bbox(hand_landmarks, frame.shape)
    crop = frame[y_min:y_max, x_min:x_max]
    if crop.size == 0:
        return None

    base_name = f"{sample_count(label) + 1:04d}_{timestamp}"
    image_path = image_folder / f"{base_name}.jpg"
    json_path = landmark_folder / f"{base_name}.json"

    if not cv2.imwrite(str(image_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        return None

    data = {
        "label": label,
        "timestamp": timestamp,
        "handedness": handedness,
        "confidence": round(float(confidence), 4),
        "image": os.path.relpath(image_path, ROOT),
        "image_bbox": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        },
        "hands": [
            {
                "handedness": handedness,
                "confidence": round(float(confidence), 4),
                "landmarks_normalized": normalize_hand(hand_landmarks),
            }
        ],
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    return image_path


def save_dynamic_sequence(label: str, frames: list[dict[str, Any]]) -> Path:
    """Save an ordered J/Z sequence. Every frame contains one normalized hand pose."""
    output_folder = SEQUENCE_DIR / label
    output_folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    sequence_id = f"{sequence_count(label) + 1:04d}_{timestamp}"
    output_path = output_folder / f"{sequence_id}.json"

    sequence_data = {
        "label": label,
        "sequence_id": sequence_id,
        "timestamp": timestamp,
        "frame_count": len(frames),
        "frames": [
            {
                "frame_index": index,
                "handedness": frame["handedness"],
                "confidence": round(float(frame["confidence"]), 4),
                "landmarks_normalized": frame["landmarks_normalized"],
            }
            for index, frame in enumerate(frames)
        ],
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(sequence_data, file, indent=2)
    return output_path


def open_camera() -> cv2.VideoCapture:
    if platform.system().lower() == "windows":
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return camera


def main() -> None:
    # Create all alphabet folders up front, including J and Z.
    for letter in LETTERS:
        (IMAGE_DIR / letter).mkdir(parents=True, exist_ok=True)
        (LANDMARK_DIR / letter).mkdir(parents=True, exist_ok=True)
    for letter in DYNAMIC_LABELS:
        (SEQUENCE_DIR / letter).mkdir(parents=True, exist_ok=True)

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Close other camera apps and try again.")

    label = "A"
    stable_frames = 0
    cooldown = 0
    previous_pose: list[list[float]] | None = None
    last_saved_pose: list[list[float]] | None = None
    status = "Show one hand. Hold steady or press SPACE."
    flash_frames = 0

    recording = False
    sequence_frames: list[dict[str, Any]] = []
    missed_frames = 0
    recording_hand_side: str | None = None

    print("\n=== ASL A-Z Dataset Collector ===")
    print("A-Z = select label | SPACE = capture pose / start-stop J-Z recording")
    print("BACKSPACE = reset duplicate lock (or discard active sequence) | ESC = quit")
    print("J/Z: select the letter, press SPACE, perform the full motion, press SPACE again.\n")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    status = "Camera frame unavailable"
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)

                display = frame.copy()
                current_hand = None
                current_side = "Unknown"
                current_side_confidence = 0.0
                current_pose: list[list[float]] | None = None
                valid_hand = False

                if results.multi_hand_landmarks:
                    current_hand = results.multi_hand_landmarks[0]
                    handedness_info = results.multi_handedness[0].classification[0]
                    current_side = handedness_info.label
                    current_side_confidence = float(handedness_info.score)
                    mp_drawing.draw_landmarks(display, current_hand, mp_hands.HAND_CONNECTIONS)
                    valid_hand = hand_is_large_enough(current_hand)
                    if valid_hand:
                        current_pose = normalize_hand(current_hand)

                if label in DYNAMIC_LABELS:
                    # J and Z are motion gestures: never auto-save one still frame.
                    stable_frames = 0
                    previous_pose = None

                    if recording:
                        if valid_hand and current_hand is not None:
                            if recording_hand_side is None:
                                recording_hand_side = current_side
                            if current_side != recording_hand_side:
                                sequence_frames.clear()
                                recording = False
                                missed_frames = 0
                                recording_hand_side = None
                                status = "Hand side changed; sequence discarded. Start again."
                            else:
                                sequence_frames.append(
                                    {
                                        "handedness": current_side,
                                        "confidence": current_side_confidence,
                                        "landmarks_normalized": current_pose,
                                    }
                                )
                                missed_frames = 0
                                status = f"RECORDING {label}: {len(sequence_frames)} frames - SPACE to finish"
                        else:
                            missed_frames += 1
                            status = f"Recording {label}: hand not detected ({missed_frames}/{MAX_MISSED_FRAMES})"
                            if missed_frames > MAX_MISSED_FRAMES:
                                sequence_frames.clear()
                                recording = False
                                missed_frames = 0
                                recording_hand_side = None
                                status = "Hand lost; incomplete sequence discarded. Start again."

                        if recording and len(sequence_frames) >= MAX_SEQUENCE_FRAMES:
                            if len(sequence_frames) >= MIN_SEQUENCE_FRAMES:
                                saved_path = save_dynamic_sequence(label, sequence_frames)
                                status = f"AUTO-SAVED {label} sequence | {sequence_count(label)} total"
                                threading.Thread(target=beep, daemon=True).start()
                                flash_frames = 6
                            else:
                                status = "Sequence too short; discarded. Try again."
                            sequence_frames.clear()
                            recording = False
                            missed_frames = 0
                            recording_hand_side = None
                    else:
                        status = f"{label}: press SPACE to record the full moving gesture"
                else:
                    # Existing stable-pose capture for static letters.
                    if valid_hand and current_pose is not None and current_hand is not None:
                        if previous_pose is not None and pose_distance(previous_pose, current_pose) < POSE_SIMILARITY_THRESHOLD:
                            stable_frames += 1
                        else:
                            stable_frames = 1
                        previous_pose = current_pose

                        if cooldown > 0:
                            cooldown -= 1
                        status = "Stable hand detected - SPACE to save or wait for auto-save"

                        if (
                            not recording
                            and stable_frames >= STABILITY_FRAMES
                            and cooldown == 0
                            and pose_distance(last_saved_pose, current_pose) >= POSE_SIMILARITY_THRESHOLD
                        ):
                            saved = save_static_sample(
                                frame, current_hand, current_side, current_side_confidence, label
                            )
                            if saved is not None:
                                last_saved_pose = current_pose
                                cooldown = CAPTURE_COOLDOWN_FRAMES
                                flash_frames = 5
                                status = f"AUTO-SAVED {label} | {sample_count(label)} samples"
                                threading.Thread(target=beep, daemon=True).start()
                    else:
                        stable_frames = 0
                        previous_pose = None
                        status = "Move closer - your hand is too small" if current_hand is not None else "No hand detected - show one hand"

                if flash_frames > 0:
                    flash_frames -= 1
                    cv2.rectangle(
                        display,
                        (0, 0),
                        (display.shape[1] - 1, display.shape[0] - 1),
                        (0, 220, 0),
                        7,
                    )

                if label in DYNAMIC_LABELS:
                    count_text = f"SEQUENCES: {sequence_count(label)}"
                    progress_text = f"RECORDING FRAMES: {len(sequence_frames)}/{MAX_SEQUENCE_FRAMES}"
                else:
                    count_text = f"SAMPLES: {sample_count(label)}"
                    progress_text = f"STABILITY: {stable_frames}/{STABILITY_FRAMES}"

                cv2.rectangle(display, (0, 0), (display.shape[1], 112), (0, 0, 0), cv2.FILLED)
                cv2.putText(display, f"LABEL: {label}   {count_text}", (12, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                cv2.putText(display, f"{progress_text}   HAND: {current_side}", (12, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
                cv2.putText(display, status[:88], (12, 84),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 240, 255), 1)
                cv2.putText(display, "A-Z: label | SPACE: capture/record | BACKSPACE: reset | ESC: quit",
                            (12, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
                cv2.imshow("ASL A-Z Dataset Collector", display)

                key = cv2.waitKey(1) & 0xFF

                # ESC closes the app. Every A-Z key (including Q and R) selects a label.
                if key == 27:
                    break

                # Backspace is not an alphabet key, so it can safely reset the lock.
                if key in (8, 127):
                    if recording:
                        sequence_frames.clear()
                        recording = False
                        missed_frames = 0
                        recording_hand_side = None
                        status = "Active sequence discarded"
                    last_saved_pose = None
                    if label not in DYNAMIC_LABELS:
                        status = "Duplicate-pose lock reset"

                elif key == 32:  # SPACE
                    if label in DYNAMIC_LABELS:
                        if not recording:
                            recording = True
                            sequence_frames = []
                            missed_frames = 0
                            recording_hand_side = None
                            status = f"Recording {label}: perform the full movement, then press SPACE"
                        else:
                            if len(sequence_frames) >= MIN_SEQUENCE_FRAMES:
                                saved_path = save_dynamic_sequence(label, sequence_frames)
                                status = f"SAVED {label} sequence | {sequence_count(label)} total"
                                print(f"Saved sequence: {saved_path}")
                                threading.Thread(target=beep, daemon=True).start()
                                flash_frames = 6
                            else:
                                status = f"Only {len(sequence_frames)} frames; need at least {MIN_SEQUENCE_FRAMES}. Sequence discarded."
                            sequence_frames.clear()
                            recording = False
                            missed_frames = 0
                            recording_hand_side = None
                    else:
                        if current_hand is not None and valid_hand:
                            saved = save_static_sample(
                                frame, current_hand, current_side, current_side_confidence, label
                            )
                            if saved is not None:
                                last_saved_pose = current_pose
                                cooldown = CAPTURE_COOLDOWN_FRAMES
                                flash_frames = 5
                                status = f"MANUAL-SAVED {label} | {sample_count(label)} samples"
                                threading.Thread(target=beep, daemon=True).start()
                        else:
                            status = "Cannot save: no sufficiently large hand detected"

                elif key != 255 and (65 <= key <= 90 or 97 <= key <= 122):
                    pressed = chr(key).upper()
                    if pressed in LETTERS:
                        if recording:
                            sequence_frames.clear()
                            recording = False
                            missed_frames = 0
                            recording_hand_side = None
                            status = "Sequence discarded because label changed"
                        label = pressed
                        last_saved_pose = None
                        stable_frames = 0
                        previous_pose = None
                        status = (
                            f"Selected {label}. SPACE starts a motion recording"
                            if label in DYNAMIC_LABELS
                            else f"Selected label {label}"
                        )

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
