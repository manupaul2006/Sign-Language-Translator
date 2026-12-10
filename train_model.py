"""Train the 1/2-hand static sign recognition model from external image datasets ONLY."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from isl.features import (
    FEATURE_COUNT,
    MAX_HANDS,
    make_two_hand_feature_vector,
    rotate_scene_landmarks,
)


ROOT = Path(__file__).resolve().parent
EXTERNAL_LANDMARK_DIR = ROOT / "dataset" / "landmarks"
EXTERNAL_IMAGE_DIR = ROOT / "isl_ds"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
ALL_LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
DIGIT_LABELS = [str(digit) for digit in range(10)]
DYNAMIC_ASL_LABELS = {"J", "Z"}
EXTERNAL_SOURCE_MARKER = "external_image_dataset_only"
MIN_SAMPLES_PER_CLASS = 2
RECOMMENDED_SAMPLES_PER_CLASS = 50
MAX_CV_SAMPLES_PER_CLASS = 500
TRAIN_ROTATION_ANGLES = (-8.0, 0.0, 8.0)


def _extract_subject_group(source_image: str) -> str:
    match = re.search(r"(hand\d+)", source_image.lower())
    return match.group(1) if match else "unknown"


def load_external_dataset(
    allowed_labels: list[str],
) -> tuple[list[list[np.ndarray]], np.ndarray, np.ndarray, Counter, Counter]:
    """Read only landmarks explicitly marked as imported external images."""
    if not EXTERNAL_LANDMARK_DIR.is_dir():
        raise FileNotFoundError(
            "External landmarks are missing. Put a labelled public dataset in isl_ds/<CLASS>/ "
            "and run: py prepare_external_dataset.py"
        )

    allowed_set = set(allowed_labels)
    samples: list[list[np.ndarray]] = []
    labels: list[str] = []
    groups: list[str] = []
    counts: Counter = Counter()
    hand_count_stats: Counter = Counter()
    skipped_unmarked = 0
    skipped_invalid = 0

    for label_folder in sorted(EXTERNAL_LANDMARK_DIR.iterdir()):
        if not label_folder.is_dir():
            continue
        label = label_folder.name.strip().upper()
        if label not in allowed_set:
            continue

        for json_path in sorted(label_folder.glob("external_*.json")):
            try:
                with json_path.open("r", encoding="utf-8") as file:
                    sample = json.load(file)

                if sample.get("source") != EXTERNAL_SOURCE_MARKER:
                    skipped_unmarked += 1
                    continue
                if str(sample.get("label", "")).strip().upper() != label:
                    skipped_invalid += 1
                    continue

                hands = sample.get("hands") or []
                if not hands:
                    skipped_invalid += 1
                    continue

                hand_arrays = [
                    np.asarray(hand.get("landmarks_normalized"), dtype=np.float32)
                    for hand in hands[:MAX_HANDS]
                ]
                vector = make_two_hand_feature_vector(hand_arrays)
                if vector.shape != (FEATURE_COUNT,) or not np.isfinite(vector).all():
                    skipped_invalid += 1
                    continue

                samples.append(hand_arrays)
                labels.append(label)
                groups.append(_extract_subject_group(str(sample.get("source_image", ""))))
                counts[label] += 1
                hand_count_stats[len(hand_arrays)] += 1
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                skipped_invalid += 1

    if skipped_unmarked:
        print(f"Ignored {skipped_unmarked} file(s) without the external-only source marker.")
    if skipped_invalid:
        print(f"Ignored {skipped_invalid} malformed or invalid external landmark file(s).")

    if not samples:
        raw_images_exist = EXTERNAL_IMAGE_DIR.exists() and any(
            path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
            for path in EXTERNAL_IMAGE_DIR.rglob("*")
        )
        if raw_images_exist:
            raise RuntimeError(
                "External image files exist, but no imported external landmarks were found. "
                "Run py prepare_external_dataset.py first."
            )
        raise RuntimeError(
            "No external dataset samples found. Place dataset images under isl_ds/<CLASS>/ "
            "and run py prepare_external_dataset.py."
        )

    return samples, np.asarray(labels), np.asarray(groups), counts, hand_count_stats


def _precompute_augmented_views(
    samples: list[list[np.ndarray]],
    angles: tuple[float, ...] = TRAIN_ROTATION_ANGLES,
) -> dict[float, np.ndarray]:
    """Compute geometric feature matrices once per rotation angle to speed up CV folds."""
    views: dict[float, np.ndarray] = {}
    for deg in angles:
        rows = [
            make_two_hand_feature_vector(rotate_scene_landmarks(hand_arrays, deg) if deg != 0.0 else hand_arrays)
            for hand_arrays in samples
        ]
        views[deg] = np.vstack(rows)
    return views


def _slice_augmented_split(
    views: dict[float, np.ndarray],
    labels: np.ndarray,
    indices: np.ndarray,
    angles: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    X_parts = [views[deg][indices] for deg in angles]
    y_part = labels[indices]
    return np.vstack(X_parts), np.concatenate([y_part] * len(angles))


def build_candidates() -> dict[str, object]:
    """Return fast, well-calibrated classifiers for 1-hand and 2-hand landmarks."""
    et = ExtraTreesClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=0.01,
            max_iter=200,
            early_stopping=True,
            random_state=42,
        ),
    )
    ensemble = VotingClassifier(
        estimators=[("et", clone(et)), ("rf", clone(rf)), ("mlp", clone(mlp))],
        voting="soft",
        weights=[1, 2, 2],
        n_jobs=1,
    )
    return {
        "ExtraTreesClassifier": et,
        "RandomForestClassifier": rf,
        "MLPClassifier": mlp,
        "SoftVoteEnsemble": ensemble,
    }


def _evaluate_splits(
    estimator: object,
    views: dict[float, np.ndarray],
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Evaluate a classifier on precomputed splits, augmenting ONLY training folds."""
    oof_true: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []

    for train_idx, test_idx in splits:
        X_train, y_train = _slice_augmented_split(views, labels, train_idx, TRAIN_ROTATION_ANGLES)
        X_test = views[0.0][test_idx]
        y_test = labels[test_idx]
        fitted = clone(estimator)
        fitted.fit(X_train, y_train)
        oof_true.append(y_test)
        oof_pred.append(fitted.predict(X_test))

    y_true_all = np.concatenate(oof_true)
    y_pred_all = np.concatenate(oof_pred)
    metrics = {
        "macro_precision": float(precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true_all, y_pred_all)),
    }
    return y_true_all, y_pred_all, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train static sign classifier from external landmarks.")
    parser.add_argument(
        "--letters-only",
        action="store_true",
        help="Train only on letter classes (A-Z) and ignore digits 0-9.",
    )
    parser.add_argument(
        "--skip-jz",
        action="store_true",
        help="Exclude J and Z (use for dynamic-only ASL datasets).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    letter_labels = [l for l in ALL_LETTERS if not (args.skip_jz and l in DYNAMIC_ASL_LABELS)]
    allowed_labels = letter_labels if args.letters_only else (DIGIT_LABELS + letter_labels)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples, y, groups, counts, hand_count_stats = load_external_dataset(allowed_labels)
    usable_labels = sorted(label for label, count in counts.items() if count >= MIN_SAMPLES_PER_CLASS)
    excluded = sorted(label for label, count in counts.items() if count < MIN_SAMPLES_PER_CLASS)

    print("\n=== EXTERNAL DATASET ONLY ===")
    print(f"Training images converted to landmarks: {len(y)}")
    print("Detected hands breakdown:", dict(sorted(hand_count_stats.items())))
    for label in allowed_labels:
        number = counts.get(label, 0)
        if number:
            print(f"{label}: {number}")
    if excluded:
        print("Excluded classes with fewer than 2 samples:", ", ".join(excluded))

    usable_set = set(usable_labels)
    keep_indices = [idx for idx, lbl in enumerate(y) if lbl in usable_set]
    samples = [samples[idx] for idx in keep_indices]
    y = y[keep_indices]
    groups = groups[keep_indices]
    class_counts = Counter(y)

    if len(usable_labels) < 2:
        raise RuntimeError("At least two static sign classes need 2 or more external samples each.")

    smallest_class = min(class_counts.values())
    n_splits = min(5, smallest_class)

    rng = np.random.default_rng(42)
    selected: list[int] = []
    for label in usable_labels:
        class_indices = np.flatnonzero(y == label)
        take = min(len(class_indices), MAX_CV_SAMPLES_PER_CLASS)
        selected.extend(rng.choice(class_indices, size=take, replace=False).tolist())
    eval_idx = np.asarray(selected, dtype=np.int64)
    samples_eval = [samples[int(i)] for i in eval_idx]
    y_eval = y[eval_idx]
    groups_eval = groups[eval_idx]

    low_classes = [label for label in usable_labels if class_counts[label] < RECOMMENDED_SAMPLES_PER_CLASS]
    if low_classes:
        print(
            "\nFor better generalization, aim for at least "
            f"{RECOMMENDED_SAMPLES_PER_CLASS} varied external images per class. Low-count classes: "
            + ", ".join(f"{label} ({class_counts[label]})" for label in low_classes)
        )

    known_groups = sorted(g for g in set(groups_eval) if g != "unknown")
    use_group_cv = len(known_groups) >= 3 and np.all(groups_eval != "unknown")
    if use_group_cv:
        cv = GroupKFold(n_splits=len(known_groups))
        splits = list(cv.split(np.zeros(len(y_eval)), y_eval, groups_eval))
        cv_mode = f"{len(known_groups)}-subject Leave-One-Subject-Out (GroupKFold)"
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = list(cv.split(np.zeros(len(y_eval)), y_eval))
        cv_mode = f"{n_splits}-fold StratifiedKFold"

    print("\nPrecomputing geometric features and rotation views...", flush=True)
    eval_views = _precompute_augmented_views(samples_eval, TRAIN_ROTATION_ANGLES)

    candidates = build_candidates()
    candidate_results: dict[str, dict[str, float]] = {}
    best_name: str | None = None
    best_key = (-1.0, -1.0, -1.0)
    best_oof: tuple[np.ndarray, np.ndarray, dict[str, float]] | None = None

    print(f"Comparing classifiers using {cv_mode} (with {TRAIN_ROTATION_ANGLES} deg train augmentation)...", flush=True)
    for name, estimator in candidates.items():
        y_true_oof, y_pred_oof, result = _evaluate_splits(estimator, eval_views, y_eval, splits)
        candidate_results[name] = result
        print(
            f"{name}: precision={result['macro_precision']:.3f}, "
            f"macro-F1={result['macro_f1']:.3f}, accuracy={result['accuracy']:.3f}",
            flush=True,
        )
        key = (result["macro_f1"], result["macro_precision"], result["accuracy"])
        if key > best_key:
            best_key = key
            best_name = name
            best_oof = (y_true_oof, y_pred_oof, result)

    if best_name is None or best_oof is None:
        raise RuntimeError("Could not select a classifier from the external dataset.")

    print(f"\nSelected classifier: {best_name}")
    y_true_oof, y_pred_oof, best_metrics = best_oof
    cv_accuracy = best_metrics["accuracy"]
    cv_precision = best_metrics["macro_precision"]
    cv_f1 = best_metrics["macro_f1"]
    report = classification_report(y_true_oof, y_pred_oof, labels=usable_labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true_oof, y_pred_oof, labels=usable_labels)

    full_views = eval_views if len(eval_idx) == len(y) else _precompute_augmented_views(samples, TRAIN_ROTATION_ANGLES)
    full_indices = np.arange(len(y), dtype=np.int64)
    X_full, y_full = _slice_augmented_split(full_views, y, full_indices, TRAIN_ROTATION_ANGLES)
    final_model = clone(candidates[best_name])
    final_model.fit(X_full, y_full)
    if hasattr(final_model, "n_jobs"):
        final_model.n_jobs = 1
    for sub in getattr(final_model, "estimators_", []) or []:
        if hasattr(sub, "n_jobs"):
            sub.n_jobs = 1

    model_path = MODEL_DIR / "static_random_forest.joblib"
    joblib.dump(
        {
            "model": final_model,
            "classes": list(final_model.classes_),
            "feature_count": FEATURE_COUNT,
            "feature_version": "two_hand_geometric_v1",
            "max_hands": MAX_HANDS,
            "mirror_invariant": True,
            "model_type": best_name,
            "supported_letters": usable_labels,
            "training_source": EXTERNAL_SOURCE_MARKER,
            "training_sample_count": int(len(y)),
            "augmented_training_sample_count": int(len(y_full)),
            "cross_validation_mode": cv_mode,
            "cross_validation_folds": len(splits),
        },
        model_path,
    )

    metrics = {
        "model": best_name,
        "training_source": EXTERNAL_SOURCE_MARKER,
        "feature_count": FEATURE_COUNT,
        "feature_version": "two_hand_geometric_v1",
        "max_hands": MAX_HANDS,
        "mirror_invariant": True,
        "supported_letters": usable_labels,
        "total_external_samples_used": int(len(y)),
        "augmented_training_samples_used": int(len(y_full)),
        "detected_hands_breakdown": {str(k): int(v) for k, v in sorted(hand_count_stats.items())},
        "external_class_counts": dict(class_counts),
        "cross_validation_mode": cv_mode,
        "cross_validation_folds": len(splits),
        "cross_validation_samples": int(len(y_eval)),
        "max_cv_samples_per_class": MAX_CV_SAMPLES_PER_CLASS,
        "cross_validation_accuracy": cv_accuracy,
        "cross_validation_macro_precision": cv_precision,
        "cross_validation_macro_f1": cv_f1,
        "candidate_comparison": candidate_results,
        "classification_report_out_of_fold": report,
        "note": (
            "Training data came exclusively from the external image dataset with mild tilt augmentation "
            "applied inside training folds only."
        ),
    }
    with (OUTPUT_DIR / "training_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with (OUTPUT_DIR / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        file.write("," + ",".join(usable_labels) + "\n")
        for label, row in zip(usable_labels, matrix):
            file.write(label + "," + ",".join(str(int(value)) for value in row) + "\n")

    print(f"\nModel saved: {model_path}")
    print(f"External training samples used: {len(y)} (augmented fit: {len(y_full)})")
    print(f"Validation ({cv_mode}) accuracy: {cv_accuracy:.3f}")
    print(f"Validation macro precision: {cv_precision:.3f}")
    print(f"Validation macro F1: {cv_f1:.3f}")
    print("Training source: EXTERNAL DATASET ONLY")


if __name__ == "__main__":
    main()
