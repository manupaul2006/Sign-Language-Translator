"""Run fast, confidence-smoothed static ASL sign recognition with a webcam."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path
import platform
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from asl.features import (
    FEATURE_COUNT,
    MAX_HANDS,
    make_dual_feature_vectors,
    make_two_hand_feature_vector,
    normalize_hands_scene,
)
from asl.text_buffer import TextBuffer
from asl.tts import SpeechEngine, WordSpeechTracker


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "static_random_forest.joblib"
OUTPUT_DIR = ROOT / "outputs"
CAMERA_INDEX = 0

# Tuned from Leave-One-Subject-Out calibration on geometric features.
CONFIDENCE_THRESHOLD = 0.55
MIN_CONFIDENCE_MARGIN = 0.08
STABILITY_SECONDS = 0.14
COOLDOWN_SECONDS = 0.08
NEUTRAL_REARM_SECONDS = 0.12
PROBABILITY_HISTORY_SIZE = 3
TRACKING_DROP_GRACE_FRAMES = 2
TTS_IDLE_SECONDS = 1.0

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def _configure_camera(camera: cv2.VideoCapture) -> cv2.VideoCapture:
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


def open_camera() -> cv2.VideoCapture:
    if platform.system().lower() == "windows":
        camera = _configure_camera(cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW))
        if camera.isOpened():
            ok, _ = camera.read()
            if ok:
                return camera
        camera.release()
    return _configure_camera(cv2.VideoCapture(CAMERA_INDEX))


def _enhance_for_detection(frame_bgr: np.ndarray, clahe: cv2.CLAHE) -> np.ndarray:
    """Apply lightweight contrast enhancement when low light hides the hand."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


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


def _set_single_thread_inference(estimator: object) -> None:
    """Avoid joblib threadpool dispatch overhead on single-frame predict_proba calls."""
    if hasattr(estimator, "n_jobs"):
        setattr(estimator, "n_jobs", 1)
    for attr in ("estimators_", "named_estimators_"):
        sub = getattr(estimator, attr, None)
        if isinstance(sub, dict):
            for child in sub.values():
                _set_single_thread_inference(child)
        elif isinstance(sub, list):
            for child in sub:
                _set_single_thread_inference(child)


def _predict_probabilities(
    model: object,
    scene_hands: list[list[list[float]]],
    mirror_invariant: bool,
) -> np.ndarray:
    """Score either both mirror orientations (for Left/Right invariance) or single orientation."""
    if mirror_invariant:
        batch = make_dual_feature_vectors(scene_hands)
        probs_pair = model.predict_proba(batch)  # type: ignore[attr-defined]
        return probs_pair[0] if float(np.max(probs_pair[0])) >= float(np.max(probs_pair[1])) else probs_pair[1]

    feature = make_two_hand_feature_vector(scene_hands).reshape(1, -1)
    return model.predict_proba(feature)[0]  # type: ignore[attr-defined]


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "External-data model not found. Put a labelled dataset in isl_ds/<CLASS>/, "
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
    _set_single_thread_inference(model)
    supported = set(bundle.get("supported_letters", model.classes_))
    mirror_invariant = bool(bundle.get("mirror_invariant", False))
    max_hands = min(MAX_HANDS, int(bundle.get("max_hands", MAX_HANDS)))
    model_feature_count = bundle.get("feature_count", FEATURE_COUNT)
    if model_feature_count != FEATURE_COUNT:
        raise RuntimeError(
            f"This model expects {model_feature_count} features, but the current feature code "
            f"creates {FEATURE_COUNT}. Retrain the model by running train_model.py."
        )

    print("Model classes:", ", ".join(sorted(supported)))
    print("Model type:", bundle.get("model_type", type(model).__name__))
    print(f"Max hands supported: {max_hands}")
    print("Model training source: external image dataset ONLY")
    if len(supported) < 2:
        raise RuntimeError("Trained model needs at least 2 classes. Re-run prepare_external_dataset.py and train_model.py.")

    camera = open_camera()
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Close other camera apps and try again.")

    text_buffer = TextBuffer()
    tts = SpeechEngine()
    speech_tracker = WordSpeechTracker(idle_seconds=TTS_IDLE_SECONDS, enabled=tts.is_available)
    candidate_label: str | None = None
    candidate_since = 0.0
    last_accepted_label: str | None = None
    last_insert_time = 0.0
    neutral_since: float | None = None
    armed = True
    prediction_text = "Show hand(s)"
    confidence = 0.0
    status = "Ready"
    missed_hand_frames = 0
    failed_reads = 0
    probability_history: deque[np.ndarray] = deque(maxlen=PROBABILITY_HISTORY_SIZE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    print("\n=== Sign Language Live Recognition ===")
    print("SPACE = space | BACKSPACE = delete | C = clear | P = copy | D = save TXT | ENTER = say all | T = toggle TTS | Q = quit")
    print(f"TTS backend: {tts.backend_name} (speaks word {TTS_IDLE_SECONDS:.1f}s after typing stops)")
    print("Supports 1-hand and 2-hand signs (Left or Right dominant). Remove hands briefly to repeat a sign.\n")

    try:
        # model_complexity=0 catches interacting 2-hand signs reliably and runs at higher webcam FPS.
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=0,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.40,
        ) as hands:
            while True:
                ok, frame = camera.read()
                if not ok:
                    failed_reads += 1
                    if failed_reads > 50:
                        raise RuntimeError("Webcam stopped returning frames.")
                    time.sleep(0.01)
                    continue
                failed_reads = 0

                frame = cv2.flip(frame, 1)
                frame_height, frame_width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands.process(rgb)

                if not results.multi_hand_landmarks:
                    # Fallback contrast boost on missed frames for dim lighting.
                    enhanced_bgr = _enhance_for_detection(frame, clahe)
                    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
                    enhanced_rgb.flags.writeable = False
                    results = hands.process(enhanced_rgb)

                now = time.monotonic()
                current_label: str | None = None
                confidence_margin = 0.0

                if results.multi_hand_landmarks:
                    missed_hand_frames = 0
                    detected_hands = list(results.multi_hand_landmarks)[:max_hands]
                    for hand in detected_hands:
                        mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    scene_hands = normalize_hands_scene(detected_hands, frame_width, frame_height)
                    frame_probabilities = _predict_probabilities(model, scene_hands, mirror_invariant)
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
                        prediction_text = f"Uncertain ({predicted_label}? {confidence:.2f})"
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
                        # same sign still requires a brief hand-removal/neutral pause.
                        if (
                            not armed
                            and stable
                            and current_label != last_accepted_label
                            and cooldown_finished
                        ):
                            armed = True

                        if armed and stable and cooldown_finished:
                            text_buffer.append_letter(current_label)
                            speech_tracker.notify_text_changed(text_buffer.value, now)
                            last_accepted_label = current_label
                            last_insert_time = now
                            armed = False
                            status = f"Added {current_label}"

                    neutral_since = None
                else:
                    missed_hand_frames += 1
                    if missed_hand_frames > TRACKING_DROP_GRACE_FRAMES:
                        prediction_text = "No hand detected"
                        confidence = 0.0
                        candidate_label = None
                        candidate_since = 0.0
                        probability_history.clear()
                    if neutral_since is None:
                        neutral_since = now
                    elif (now - neutral_since) >= NEUTRAL_REARM_SECONDS:
                        armed = True

                # Speak the completed word automatically after 1s of no further typing.
                forming_next_sign = candidate_label is not None and candidate_label != last_accepted_label
                ready_word = speech_tracker.poll_ready_word(
                    text_buffer.value,
                    now,
                    pause_blocked=forming_next_sign,
                )
                if ready_word and tts.speak(ready_word):
                    status = f"Spoke: {ready_word}"

                # Overlay
                tts_state = "ON" if speech_tracker.enabled else "OFF"
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 80), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, f"PREDICTION: {prediction_text}", (12, 29),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(frame, f"CONF: {confidence:.2f}  TTS: {tts_state}  STATUS: {status}", (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 240, 255), 1)

                cv2.rectangle(frame, (0, frame.shape[0] - 105), (frame.shape[1], frame.shape[0]), (0, 0, 0), cv2.FILLED)
                cv2.putText(frame, "TEXT:", (12, frame.shape[0] - 78),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 230, 150), 1)
                draw_wrapped_text(frame, text_buffer.value, 12, frame.shape[0] - 48)
                cv2.putText(frame, "SPACE space | BKSP del | C clr | P copy | D save | T tts | ENTER say | Q quit",
                            (12, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1)

                cv2.imshow("Sign Language Recognition - MVP", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    break
                elif key == 32:
                    text_buffer.add_space()
                    speech_tracker.notify_text_changed(text_buffer.value, time.monotonic())
                    status = "Space added"
                elif key in (8, 127):
                    text_buffer.backspace()
                    speech_tracker.notify_text_changed(text_buffer.value, time.monotonic())
                    status = "Last character deleted"
                elif key in (ord("c"), ord("C")):
                    text_buffer.clear()
                    speech_tracker.notify_text_changed(text_buffer.value, time.monotonic())
                    status = "Text cleared"
                elif key in (ord("t"), ord("T")):
                    if tts.is_available:
                        speech_tracker.enabled = not speech_tracker.enabled
                        status = f"Auto-TTS {'ON' if speech_tracker.enabled else 'OFF'}"
                    else:
                        status = "TTS unavailable on this system"
                elif key in (10, 13):
                    if text_buffer.value.strip():
                        if tts.speak(text_buffer.value):
                            speech_tracker.mark_spoken(text_buffer.value)
                            status = "Speaking buffered text"
                        else:
                            status = "TTS unavailable on this system"
                    else:
                        status = "Nothing to speak"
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
        tts.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
