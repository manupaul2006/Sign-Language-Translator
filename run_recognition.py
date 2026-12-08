"""Run fast, confidence-smoothed static ASL alphabet recognition with a webcam."""

from __future__ import annotations

from collections import deque
import platform
from datetime import datetime
from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from asl.features import FEATURE_COUNT, make_feature_vector, normalize_hand
from asl.text_buffer import TextBuffer


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "static_random_forest.joblib"
OUTPUT_DIR = ROOT / "outputs"
CAMERA_INDEX = 0

# Fast response settings. The three-frame probability average helps suppress flicker.
CONFIDENCE_THRESHOLD = 0.62
MIN_CONFIDENCE_MARGIN = 0.08
STABILITY_SECONDS = 0.14
COOLDOWN_SECONDS = 0.08
NEUTRAL_REARM_SECONDS = 0.12
PROBABILITY_HISTORY_SIZE = 3

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def open_camera():
    if platform.system().lower() == "windows":
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


def save_text(text: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"recognized_text_{timestamp}.txt"
    output_path.write_text(text, encoding="utf-8")
    return output_path


def draw_wrapped_text(frame, text: str, x: int, y: int, max_chars: int = 40) -> None:
    display_text = text if text else "(empty)"
    lines = [display_text[i:i + max_chars] for i in range(0, len(display_text), max_chars)]
    lines = lines[-2:]
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + index * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "External-data model not found. Put a labelled public dataset in external_dataset/<LETTER>/, "
            "run prepare_external_dataset.py, then run train_model.py."
        )

    bundle = joblib.load(MODEL_PATH)
    if bundle.get("training_source") != "external_image_dataset_only":
        raise RuntimeError(
            "This model is not verified as external-dataset-only. Rebuild it by running "
            "prepare_external_dataset.py followed by train_model.py. The recognizer will not load "
            "legacy models with unknown training provenance."
        )

    model = bundle["model"]
    supported = set(bundle.get("supported_letters", model.classes_))
    model_feature_count = bundle.get("feature_count", FEATURE_COUNT)
    if model_feature_count != FEATURE_COUNT:
        raise RuntimeError(
            f"This model expects {model_feature_count} features, but the current feature code "
            f"creates {FEATURE_COUNT}. Retrain the model using this project's asl.features module."
        )

    print("Model classes:", ", ".join(sorted(supported)))
    print("Model training source: external image dataset ONLY")
    if "R" not in supported:
        raise RuntimeError(
            "R is missing from this external-only model. Add at least 2 correctly labelled images "
            "to external_dataset/R/, run prepare_external_dataset.py, then run train_model.py again."
        )

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Close other camera apps and try again.")

    text_buffer = TextBuffer()
    candidate_label: str | None = None
    candidate_since = 0.0
    last_accepted_label: str | None = None
    last_insert_time = 0.0
    neutral_since: float | None = None
    armed = True
    prediction_text = "Show one hand"
    confidence = 0.0
    status = "Ready"
    probability_history: deque[np.ndarray] = deque(maxlen=PROBABILITY_HISTORY_SIZE)

    print("\n=== ASL Live Recognition ===")
    print("SPACE = space | BACKSPACE = delete | C = clear | P = copy | D = save TXT | Q = quit")
    print("Recognition is tuned for a quick response. Remove your hand briefly to repeat the same letter.\n")

    try:
        # model_complexity=0 keeps inference lightweight for a faster webcam loop.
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
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                now = time.monotonic()
                current_label: str | None = None
                confidence = 0.0
                confidence_margin = 0.0

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    side = results.multi_handedness[0].classification[0].label
                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    normalized = normalize_hand(hand)
                    feature = make_feature_vector(normalized, side).reshape(1, -1)
                    frame_probabilities = model.predict_proba(feature)[0]
                    probability_history.append(frame_probabilities)
                    averaged_probabilities = np.mean(np.stack(probability_history), axis=0)

                    best_index = int(np.argmax(averaged_probabilities))
                    confidence = float(averaged_probabilities[best_index])
                    if len(averaged_probabilities) > 1:
                        second_best = float(np.partition(averaged_probabilities, -2)[-2])
                        confidence_margin = confidence - second_best
                    else:
                        confidence_margin = confidence

                    predicted_label = str(model.classes_[best_index])
                    if (
                        confidence < CONFIDENCE_THRESHOLD
                        or confidence_margin < MIN_CONFIDENCE_MARGIN
                        or predicted_label not in supported
                    ):
                        prediction_text = "Uncertain - adjust hand / lighting"
                        candidate_label = None
                        candidate_since = 0.0
                    else:
                        current_label = predicted_label
                        prediction_text = current_label
                        if current_label != candidate_label:
                            candidate_label = current_label
                            candidate_since = now

                        stable = (now - candidate_since) >= STABILITY_SECONDS
                        cooldown_finished = (now - last_insert_time) >= COOLDOWN_SECONDS

                        # A different stable sign can follow immediately. Repeating the
                        # same letter still requires a brief hand-removal/neutral pause.
                        if (
                            not armed
                            and stable
                            and current_label != last_accepted_label
                            and cooldown_finished
                        ):
                            armed = True

                        if armed and stable and cooldown_finished:
                            text_buffer.append_letter(current_label)
                            last_accepted_label = current_label
                            last_insert_time = now
                            armed = False
                            status = f"Added {current_label}"

                    neutral_since = None
                else:
                    prediction_text = "No hand detected"
                    candidate_label = None
                    candidate_since = 0.0
                    probability_history.clear()
                    if neutral_since is None:
                        neutral_since = now
                    elif (now - neutral_since) >= NEUTRAL_REARM_SECONDS:
                        armed = True

                # Overlay
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, f"PREDICTION: {prediction_text}", (12, 29),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(frame, f"CONFIDENCE: {confidence:.2f}   STATUS: {status}", (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 240, 255), 1)

                cv2.rectangle(frame, (0, frame.shape[0] - 105), (frame.shape[1], frame.shape[0]), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, "TEXT:", (12, frame.shape[0] - 78),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 230, 150), 1)
                draw_wrapped_text(frame, text_buffer.value, 12, frame.shape[0] - 48)
                cv2.putText(frame, "SPACE add-space | BACKSPACE delete | C clear | P copy | D save | Q quit",
                            (12, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

                cv2.imshow("ASL Sign Recognition - MVP", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    break
                elif key == 32:
                    text_buffer.add_space()
                    status = "Space added"
                elif key in (8, 127):
                    text_buffer.backspace()
                    status = "Last character deleted"
                elif key in (ord("c"), ord("C")):
                    text_buffer.clear()
                    status = "Text cleared"
                elif key in (ord("p"), ord("P")):
                    try:
                        import pyperclip
                        pyperclip.copy(text_buffer.value)
                        status = "Text copied to clipboard"
                    except Exception as error:  # Clipboard availability varies by OS/session.
                        status = f"Clipboard unavailable: {type(error).__name__}"
                elif key in (ord("d"), ord("D")):
                    output_path = save_text(text_buffer.value)
                    status = f"Saved: {output_path.name}"
                    print(f"Saved text to {output_path}")

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
