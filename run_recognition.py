"""Run real-time static ASL alphabet recognition with a webcam."""

from __future__ import annotations

import platform
from datetime import datetime
from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from asl.features import make_feature_vector, normalize_hand
from asl.text_buffer import TextBuffer


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "static_random_forest.joblib"
OUTPUT_DIR = ROOT / "outputs"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.60
STABILITY_SECONDS = 0.45
COOLDOWN_SECONDS = 1.0
NEUTRAL_REARM_SECONDS = 0.20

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
            "Trained model not found. First collect samples with collect_data.py, "
            "then run train_model.py."
        )

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    supported = set(bundle["supported_letters"])
    print("Model classes:", ", ".join(sorted(supported)))

    camera = open_camera()
    if not camera.isOpened():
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

    print("\n=== ASL Live Recognition ===")
    print("SPACE = space | BACKSPACE = delete | C = clear | P = copy | D = save TXT | Q = quit")
    print("Hold a sign steadily. To repeat the same letter, remove your hand briefly first.\n")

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
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)
                now = time.monotonic()
                current_label: str | None = None
                confidence = 0.0

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    side = results.multi_handedness[0].classification[0].label
                    mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    normalized = normalize_hand(hand)
                    feature = make_feature_vector(normalized, side).reshape(1, -1)
                    probabilities = model.predict_proba(feature)[0]
                    best_index = int(np.argmax(probabilities))
                    current_label = str(model.classes_[best_index])
                    confidence = float(probabilities[best_index])

                    if confidence < CONFIDENCE_THRESHOLD or current_label not in supported:
                        current_label = None
                        prediction_text = "Uncertain - adjust hand / lighting"
                        candidate_label = None
                        candidate_since = 0.0
                    else:
                        prediction_text = current_label
                        if current_label != candidate_label:
                            candidate_label = current_label
                            candidate_since = now

                        stable = (now - candidate_since) >= STABILITY_SECONDS
                        cooldown_finished = (now - last_insert_time) >= COOLDOWN_SECONDS

                        # A stable different sign can re-arm the recognizer. The same
                        # letter requires a short no-hand/neutral pause before it repeats.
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
