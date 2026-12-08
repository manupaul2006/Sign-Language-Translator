"""Convert a labelled public/external ASL image dataset to hand landmarks.

The imported landmarks are the ONLY training source used by train_model.py.
Expected layout:
    external_dataset/0/*.jpg ... external_dataset/9/*.jpg
    external_dataset/A/*.jpg ... external_dataset/Z/*.jpg

Nested folders are supported; the nearest 0-9 or A-Z parent folder provides
the label. J and Z are skipped because they are motion-based signs and need
sequence data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from asl.features import normalize_hand


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT / "asl_dataset"
DEFAULT_OUTPUT_DIR = ROOT / "dataset" / "landmarks"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DIGIT_LABELS = set("0123456789")
ALL_LETTERS = {chr(code) for code in range(ord("A"), ord("Z") + 1)}
DYNAMIC_LABELS = {"J", "Z"}
STATIC_LETTER_LABELS = ALL_LETTERS - DYNAMIC_LABELS
STATIC_LABELS = DIGIT_LABELS | STATIC_LETTER_LABELS
ALL_DATASET_LABELS = DIGIT_LABELS | ALL_LETTERS
MAX_IMAGE_SIDE = 1280

mp_hands = mp.solutions.hands


def find_label(image_path: Path, input_root: Path) -> str | None:
    """Return the nearest 0-9 or A-Z parent directory inside the dataset root."""
    root = input_root.resolve()
    current = image_path.parent.resolve()
    while current == root or root in current.parents:
        label = current.name.strip().upper()
        if label in ALL_DATASET_LABELS:
            return label
        if current == root:
            break
        current = current.parent
    return None


def read_image(image_path: Path) -> np.ndarray | None:
    """Read common image formats and composite transparency against white."""
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        image = np.clip(bgr * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    elif image.ndim != 3 or image.shape[2] != 3:
        return None

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(longest_side)
        image = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def discover_images(input_root: Path) -> tuple[list[tuple[Path, str]], Counter]:
    """Find labelled external images; no webcam or local capture files are read."""
    if not input_root.is_dir():
        raise FileNotFoundError(
            f"External dataset folder not found: {input_root}\n"
            "Create external_dataset/0, external_dataset/1, ... external_dataset/9 and/or "
            "external_dataset/A, external_dataset/B, ... and place labelled images inside."
        )

    found: list[tuple[Path, str]] = []
    skipped: Counter = Counter()
    for path in sorted(input_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = find_label(path, input_root)
        if label is None:
            skipped["no_0_to_9_or_A_to_Z_label_folder"] += 1
        elif label in DYNAMIC_LABELS:
            skipped[f"dynamic_letter_{label}_needs_sequences"] += 1
        else:
            found.append((path, label))
    return found, skipped


def stable_output_name(image_path: Path, input_root: Path) -> str:
    relative = image_path.resolve().relative_to(input_root.resolve()).as_posix()
    digest = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:16]
    return f"external_{digest}.json"


def clear_previous_imports(output_root: Path) -> int:
    """Remove only files created by this importer, preventing stale training data."""
    removed = 0
    if not output_root.exists():
        return removed
    for path in output_root.glob("*/external_*.json"):
        path.unlink()
        removed += 1
    return removed


def prepare_dataset(input_root: Path, output_root: Path) -> None:
    images, discovery_skips = discover_images(input_root)
    if not images:
        raise RuntimeError(
            "No labelled static ASL images were found. Expected folders such as "
            "external_dataset/0/image1.jpg, external_dataset/9/image1.jpg, "
            "external_dataset/A/image1.jpg and external_dataset/R/image1.jpg."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    removed = clear_previous_imports(output_root)
    print(f"Removed {removed} previous external import(s).")
    print(f"Found {len(images)} labelled external images. Extracting hand landmarks...")

    converted: Counter = Counter()
    failed: Counter = Counter()

    # Static image mode is appropriate because every external file is one still image.
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.45,
    ) as hands:
        for index, (image_path, label) in enumerate(images, start=1):
            image = read_image(image_path)
            if image is None:
                failed["unreadable_image"] += 1
                continue

            # Live recognition mirrors the webcam frame before MediaPipe processing.
            image = cv2.flip(image, 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            if not result.multi_hand_landmarks:
                failed["hand_not_detected"] += 1
                continue

            hand_landmarks = result.multi_hand_landmarks[0]
            side = "Unknown"
            side_confidence = 0.0
            if result.multi_handedness and result.multi_handedness[0].classification:
                classification = result.multi_handedness[0].classification[0]
                side = str(classification.label)
                side_confidence = float(classification.score)

            try:
                normalized = normalize_hand(hand_landmarks)
                values = np.asarray(normalized, dtype=np.float32)
                if values.size == 0 or not np.isfinite(values).all():
                    failed["invalid_landmarks"] += 1
                    continue

                destination = output_root / label
                destination.mkdir(parents=True, exist_ok=True)
                output_path = destination / stable_output_name(image_path, input_root)
                relative_image = image_path.resolve().relative_to(input_root.resolve()).as_posix()
                record: dict[str, Any] = {
                    "label": label,
                    "source": "external_image_dataset_only",
                    "source_image": relative_image,
                    "handedness": side,
                    "confidence": round(side_confidence, 4),
                    "hands": [{
                        "handedness": side,
                        "confidence": round(side_confidence, 4),
                        "landmarks_normalized": values.tolist(),
                    }],
                }
                with output_path.open("w", encoding="utf-8") as file:
                    json.dump(record, file, indent=2)
                converted[label] += 1
            except (TypeError, ValueError, OSError):
                failed["landmark_or_write_error"] += 1

            if index % 250 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} images...")

    print("\n=== EXTERNAL DATASET IMPORT SUMMARY ===")
    print("Digit classes:")
    for label in sorted(DIGIT_LABELS):
        print(f"  {label}: {converted.get(label, 0)}")
    print("Static letter classes:")
    for label in sorted(STATIC_LETTER_LABELS):
        count = converted.get(label, 0)
        if count:
            print(f"  {label}: {count}")
    print(f"Successfully converted: {sum(converted.values())}/{len(images)}")
    if discovery_skips:
        print("Skipped during discovery:")
        for reason, count in sorted(discovery_skips.items()):
            print(f"  {reason}: {count}")
    if failed:
        print("Skipped during image processing:")
        for reason, count in sorted(failed.items()):
            print(f"  {reason}: {count}")

    if sum(converted.values()) == 0:
        raise RuntimeError("MediaPipe could not extract any hands. Check image quality and hand visibility.")
    missing_digits = sorted(label for label in DIGIT_LABELS if converted.get(label, 0) < 2)
    if missing_digits:
        print(
            "WARNING: These digit classes have fewer than 2 successfully processed images: "
            + ", ".join(missing_digits)
        )

    print(f"\nExternal-only landmarks saved to: {output_root}")
    print("Next step: py train_model.py")
    print("No webcam-captured samples are imported or used.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import labelled external ASL digit (0-9) and letter (A-Z) images; "
            "webcam-collected samples are never used."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"External dataset root (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Generated landmark output (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    prepare_dataset(arguments.input.resolve(), arguments.output.resolve())
