"""Convert a labelled external sign image dataset (1-hand or 2-hand) to hand landmarks.

The imported landmarks are the ONLY training source used by train_model.py.
Expected layout:
    isl_ds/.../1/*.jpg ... isl_ds/.../9/*.jpg
    isl_ds/.../A/*.jpg ... isl_ds/.../Z/*.jpg

Nested folders are supported; the nearest 0-9 or A-Z parent folder provides the label.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from isl.features import MAX_HANDS, normalize_hands_scene


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT / "isl_ds"
DEFAULT_OUTPUT_DIR = ROOT / "dataset" / "landmarks"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DIGIT_LABELS = set("0123456789")
ALL_LETTERS = {chr(code) for code in range(ord("A"), ord("Z") + 1)}
DYNAMIC_ASL_LABELS = {"J", "Z"}
ALL_DATASET_LABELS = DIGIT_LABELS | ALL_LETTERS
MAX_IMAGE_SIDE = 1280
MIN_IMAGE_SIDE = 384
DEFAULT_MAX_PER_CLASS = 100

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
    height, width = image.shape[:2]
    shortest_side = min(height, width)
    if shortest_side < MIN_IMAGE_SIDE:
        scale = MIN_IMAGE_SIDE / float(shortest_side)
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    return image


def _neutral_background_pad(mirrored: np.ndarray) -> np.ndarray | None:
    """Replace pure-black cutout exterior pixels with neutral gray and pad around the hands."""
    height, width = mirrored.shape[:2]
    corners = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
    black_corners = sum(1 for cx, cy in corners if np.all(mirrored[cy, cx] < 10))
    if black_corners < 3:
        return None

    flooded = mirrored.copy()
    ff_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE
    seeds = corners + [(width // 2, 0), (0, height // 2), (width - 1, height // 2), (width // 2, height - 1)]
    for sx, sy in seeds:
        if np.all(flooded[sy, sx] < 10):
            cv2.floodFill(
                flooded, ff_mask, (sx, sy), (165, 165, 165),
                loDiff=(14, 14, 14), upDiff=(14, 14, 14), flags=flags,
            )

    border_y = max(32, int(height * 0.22))
    border_x = max(32, int(width * 0.22))
    return cv2.copyMakeBorder(
        flooded, border_y, border_y, border_x, border_x,
        borderType=cv2.BORDER_CONSTANT, value=(165, 165, 165),
    )


def make_detection_variants(bgr_image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Create named preprocessing variants for cutout, tight-crop, dark, or blurred photos."""
    mirrored = cv2.flip(bgr_image, 1)  # Match the mirrored webcam pipeline.
    variants: list[tuple[str, np.ndarray]] = []

    neutral_padded = _neutral_background_pad(mirrored)
    if neutral_padded is not None:
        variants.append(("neutral_pad", neutral_padded))

    variants.append(("mirrored", mirrored))

    border_y = max(32, int(mirrored.shape[0] * 0.22))
    border_x = max(32, int(mirrored.shape[1] * 0.22))
    padded = cv2.copyMakeBorder(
        mirrored, border_y, border_y, border_x, border_x,
        borderType=cv2.BORDER_CONSTANT, value=(128, 128, 128),
    )
    variants.append(("gray_border_pad", padded))

    lab = cv2.cvtColor(mirrored, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(
        cv2.merge((clahe.apply(lightness), a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )
    variants.append(("clahe_contrast", enhanced))

    gamma = 1.35
    lookup = np.array(
        [min(255, int(((v / 255.0) ** (1.0 / gamma)) * 255.0)) for v in range(256)],
        dtype=np.uint8,
    )
    variants.append(("gamma_brightness", cv2.LUT(mirrored, lookup)))

    blurred = cv2.GaussianBlur(mirrored, (0, 0), 1.2)
    variants.append(("sharpening", cv2.addWeighted(mirrored, 1.6, blurred, -0.6, 0)))
    return variants


def detect_hands(hands_primary: Any, hands_fallback: Any, bgr_image: np.ndarray):
    """Detect up to 2 hands, preferring detections that capture both hands cleanly."""
    variants = make_detection_variants(bgr_image)
    best: tuple[Any, int, bool, str, int, int] | None = None

    for variant_index, (variant_name, variant) in enumerate(variants):
        rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        for detector_tag, hands in (("c1", hands_primary), ("c0_fallback", hands_fallback)):
            result = hands.process(rgb)
            hand_count = len(result.multi_hand_landmarks) if result.multi_hand_landmarks else 0
            if hand_count == 0:
                continue

            used_fallback = variant_index > 0 or detector_tag != "c1"
            tag = variant_name if detector_tag == "c1" else f"{detector_tag}:{variant_name}"
            candidate = (result, hand_count, used_fallback, tag, variant.shape[1], variant.shape[0])

            if hand_count >= MAX_HANDS:
                return candidate
            if best is None:
                best = candidate

        # If the primary variant already found 1 hand (common for single-hand signs) and
        # neither c1 nor c0 found a 2nd hand on it, avoid wasting 4 more variants.
        if best is not None:
            return best

    return None


def discover_images(
    input_root: Path,
    *,
    skip_jz: bool = False,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
) -> tuple[list[tuple[Path, str]], Counter]:
    """Find labelled external images; optionally downsample evenly per class for huge datasets."""
    if not input_root.is_dir():
        raise FileNotFoundError(
            f"External dataset folder not found: {input_root}\n"
            "Place labelled class folders (0-9, A-Z) inside this directory."
        )

    grouped: dict[str, list[Path]] = defaultdict(list)
    skipped: Counter = Counter()
    for path in sorted(input_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = find_label(path, input_root)
        if label is None:
            skipped["no_0_to_9_or_A_to_Z_label_folder"] += 1
        elif skip_jz and label in DYNAMIC_ASL_LABELS:
            skipped[f"dynamic_letter_{label}_skipped"] += 1
        else:
            grouped[label].append(path)

    found: list[tuple[Path, str]] = []
    for label in sorted(grouped):
        paths = grouped[label]
        if max_per_class > 0 and len(paths) > max_per_class:
            indices = np.linspace(0, len(paths) - 1, max_per_class, dtype=int)
            skipped[f"subsampled_above_{max_per_class}_per_class"] += len(paths) - len(indices)
            paths = [paths[int(i)] for i in indices]
        for path in paths:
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


def prepare_dataset(
    input_root: Path,
    output_root: Path,
    debug_failed: bool = False,
    skip_jz: bool = False,
    max_per_class: int = DEFAULT_MAX_PER_CLASS,
) -> None:
    images, discovery_skips = discover_images(
        input_root, skip_jz=skip_jz, max_per_class=max_per_class
    )
    if not images:
        raise RuntimeError(
            "No labelled static sign images were found. Expected folders such as "
            f"{input_root}/A/image1.jpg or {input_root}/Indian/A/0.jpg."
        )

    output_root.mkdir(parents=True, exist_ok=True)
    removed = clear_previous_imports(output_root)
    print(f"Removed {removed} previous external import(s).")
    print(f"Selected {len(images)} labelled external images. Extracting up to 2 hands per image...")

    converted: Counter = Counter()
    hand_count_stats: Counter = Counter()
    failed: Counter = Counter()
    fallback_hits: Counter = Counter()

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=MAX_HANDS,
        model_complexity=1,
        min_detection_confidence=0.30,
        min_tracking_confidence=0.30,
    ) as hands_primary, mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=MAX_HANDS,
        model_complexity=0,
        min_detection_confidence=0.25,
        min_tracking_confidence=0.25,
    ) as hands_fallback:
        for index, (image_path, label) in enumerate(images, start=1):
            image = read_image(image_path)
            if image is None:
                failed["unreadable_image"] += 1
                continue

            detection = detect_hands(hands_primary, hands_fallback, image)
            if detection is None:
                failed["hand_not_detected_after_fallbacks"] += 1
                if debug_failed:
                    failed_dir = output_root.parent / "failed_detection_samples"
                    failed_dir.mkdir(parents=True, exist_ok=True)
                    debug_name = f"{label}_{image_path.stem}{image_path.suffix.lower()}"
                    cv2.imwrite(str(failed_dir / debug_name), image)
                continue

            result, _, used_fallback, variant_tag, det_width, det_height = detection
            if used_fallback:
                fallback_hits[variant_tag] += 1

            try:
                detected_landmarks = list(result.multi_hand_landmarks)[:MAX_HANDS]
                scene_hands = normalize_hands_scene(detected_landmarks, det_width, det_height)

                hands_payload: list[dict[str, Any]] = []
                for hand_idx, normalized_pts in enumerate(scene_hands):
                    values = np.asarray(normalized_pts, dtype=np.float32)
                    if values.size == 0 or not np.isfinite(values).all():
                        raise ValueError("Non-finite landmark coordinates")

                    side = "Unknown"
                    side_conf = 0.0
                    if (
                        result.multi_handedness
                        and hand_idx < len(result.multi_handedness)
                        and result.multi_handedness[hand_idx].classification
                    ):
                        classification = result.multi_handedness[hand_idx].classification[0]
                        side = str(classification.label)
                        side_conf = float(classification.score)

                    hands_payload.append({
                        "handedness": side,
                        "confidence": round(side_conf, 4),
                        "landmarks_normalized": values.tolist(),
                    })

                destination = output_root / label
                destination.mkdir(parents=True, exist_ok=True)
                output_path = destination / stable_output_name(image_path, input_root)
                relative_image = image_path.resolve().relative_to(input_root.resolve()).as_posix()
                record: dict[str, Any] = {
                    "label": label,
                    "source": "external_image_dataset_only",
                    "source_image": relative_image,
                    "hand_count": len(hands_payload),
                    "handedness": hands_payload[0]["handedness"],
                    "confidence": hands_payload[0]["confidence"],
                    "hands": hands_payload,
                }
                with output_path.open("w", encoding="utf-8") as file:
                    json.dump(record, file, indent=2)
                converted[label] += 1
                hand_count_stats[len(hands_payload)] += 1
            except (TypeError, ValueError, OSError):
                failed["landmark_or_write_error"] += 1

            if index % 250 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} images...", flush=True)

    print("\n=== EXTERNAL DATASET IMPORT SUMMARY ===")
    print("Digit classes:")
    for label in sorted(DIGIT_LABELS):
        count = converted.get(label, 0)
        if count:
            print(f"  {label}: {count}")
    print("Letter classes:")
    for label in sorted(ALL_LETTERS):
        count = converted.get(label, 0)
        if count:
            print(f"  {label}: {count}")
    successful_total = sum(converted.values())
    print(f"Successfully converted: {successful_total}/{len(images)}")
    print("Detected hands per image:", dict(sorted(hand_count_stats.items())))
    if fallback_hits:
        print("Recovered / upgraded via preprocessing or c0 fallback:")
        for variant_tag, count in sorted(fallback_hits.items()):
            print(f"  {variant_tag}: {count}")
    if discovery_skips:
        print("Discovery notes:")
        for reason, count in sorted(discovery_skips.items()):
            print(f"  {reason}: {count}")
    if failed:
        print("Skipped during image processing:")
        for reason, count in sorted(failed.items()):
            print(f"  {reason}: {count}")

    if successful_total == 0:
        raise RuntimeError(
            "MediaPipe could not detect a hand in any image. Run with --debug-failed to inspect failed samples."
        )

    print(f"\nExternal-only landmarks saved to: {output_root}")
    print("Next step: py train_model.py")
    print("No webcam-captured samples are imported or used.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import labelled external sign digit (0-9) and letter (A-Z) images (1 or 2 hands)."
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
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help=f"Evenly sample at most N images per class (0 = all, default: {DEFAULT_MAX_PER_CLASS})",
    )
    parser.add_argument(
        "--skip-jz",
        action="store_true",
        help="Skip J and Z folders (for dynamic-only ASL datasets).",
    )
    parser.add_argument(
        "--debug-failed",
        action="store_true",
        help="Save images where no hand was detected to failed_detection_samples/.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    prepare_dataset(
        arguments.input.resolve(),
        arguments.output.resolve(),
        debug_failed=arguments.debug_failed,
        skip_jz=arguments.skip_jz,
        max_per_class=arguments.max_per_class,
    )
