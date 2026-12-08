"""Train the ASL static-letter model from external image datasets ONLY."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from asl.features import FEATURE_COUNT, make_feature_vector


ROOT = Path(__file__).resolve().parent
EXTERNAL_LANDMARK_DIR = ROOT / "dataset" / "external_landmarks"
EXTERNAL_IMAGE_DIR = ROOT / "external_dataset"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
STATIC_LABELS = [letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if letter not in {"J", "Z"}]
EXTERNAL_SOURCE_MARKER = "external_image_dataset_only"
MIN_SAMPLES_PER_CLASS = 2
MIN_R_SAMPLES = 2
RECOMMENDED_SAMPLES_PER_CLASS = 50
MAX_CV_SAMPLES_PER_CLASS = 500


def load_external_dataset() -> tuple[np.ndarray, np.ndarray, Counter]:
    """Read only landmarks explicitly marked as imported external images.

    This function never checks dataset/landmarks, webcam captures, or any
    other personal/local collection folder.
    """
    if not EXTERNAL_LANDMARK_DIR.is_dir():
        raise FileNotFoundError(
            "External landmarks are missing. Put a labelled public dataset in external_dataset/<LETTER>/ "
            "and run: py prepare_external_dataset.py"
        )

    features: list[np.ndarray] = []
    labels: list[str] = []
    counts: Counter = Counter()
    skipped_unmarked = 0
    skipped_invalid = 0

    for label_folder in sorted(EXTERNAL_LANDMARK_DIR.iterdir()):
        if not label_folder.is_dir():
            continue
        label = label_folder.name.strip().upper()
        if label not in STATIC_LABELS:
            continue

        for json_path in sorted(label_folder.glob("external_*.json")):
            try:
                with json_path.open("r", encoding="utf-8") as file:
                    sample = json.load(file)

                # Provenance gate: even files copied into this folder are ignored
                # unless created by the external-image importer.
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
                hand = hands[0]
                normalized = hand.get("landmarks_normalized")
                side = hand.get("handedness", sample.get("handedness", "Unknown"))
                vector = make_feature_vector(normalized, side)
                if vector.shape != (FEATURE_COUNT,) or not np.isfinite(vector).all():
                    skipped_invalid += 1
                    continue

                features.append(vector)
                labels.append(label)
                counts[label] += 1
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                skipped_invalid += 1

    if skipped_unmarked:
        print(f"Ignored {skipped_unmarked} file(s) without the external-only source marker.")
    if skipped_invalid:
        print(f"Ignored {skipped_invalid} malformed or invalid external landmark file(s).")

    if not features:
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
            "No external dataset samples found. Add public dataset images under external_dataset/<LETTER>/ "
            "and run py prepare_external_dataset.py. Webcam-collected files are deliberately not supported."
        )

    if counts.get("R", 0) < MIN_R_SAMPLES:
        raise RuntimeError(
            "The external dataset must contain at least 2 valid R images. "
            "Add more correctly labelled samples to external_dataset/R/ and re-run the importer."
        )

    return np.vstack(features), np.asarray(labels), counts


def build_candidates() -> dict[str, object]:
    return {
        "ExtraTreesClassifier": ExtraTreesClassifier(
            n_estimators=350,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=350,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, counts = load_external_dataset()
    usable_labels = sorted(label for label, count in counts.items() if count >= MIN_SAMPLES_PER_CLASS)
    excluded = sorted(label for label, count in counts.items() if count < MIN_SAMPLES_PER_CLASS)

    print("\n=== EXTERNAL DATASET ONLY ===")
    print(f"Training images converted to landmarks: {len(y)}")
    for label in STATIC_LABELS:
        number = counts.get(label, 0)
        if number:
            print(f"{label}: {number}")
    if excluded:
        print("Excluded classes with fewer than 2 samples:", ", ".join(excluded))

    keep = np.isin(y, usable_labels)
    X = X[keep]
    y = y[keep]
    class_counts = Counter(y)
    if len(usable_labels) < 2:
        raise RuntimeError("At least two static ASL letter classes need 2 or more external samples each.")
    if "R" not in usable_labels:
        raise RuntimeError("R is not present in the external dataset with enough valid samples.")

    smallest_class = min(class_counts.values())
    n_splits = min(5, smallest_class)

    # Balanced deterministic evaluation subset bounds training/evaluation cost
    # for very large public datasets. Final model still uses every valid sample.
    rng = np.random.default_rng(42)
    selected: list[int] = []
    for label in usable_labels:
        class_indices = np.flatnonzero(y == label)
        take = min(len(class_indices), MAX_CV_SAMPLES_PER_CLASS)
        selected.extend(rng.choice(class_indices, size=take, replace=False).tolist())
    evaluation_indices = np.asarray(selected, dtype=np.int64)
    X_eval = X[evaluation_indices]
    y_eval = y[evaluation_indices]

    low_classes = [label for label in usable_labels if class_counts[label] < RECOMMENDED_SAMPLES_PER_CLASS]
    if low_classes:
        print(
            "\nFor better generalization, aim for at least "
            f"{RECOMMENDED_SAMPLES_PER_CLASS} varied external images per letter. Low-count classes: "
            + ", ".join(f"{label} ({class_counts[label]})" for label in low_classes)
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {"macro_precision": "precision_macro", "macro_f1": "f1_macro", "accuracy": "accuracy"}
    candidates = build_candidates()
    candidate_results: dict[str, dict[str, float]] = {}
    best_name: str | None = None
    best_key = (-1.0, -1.0)

    print(f"\nComparing classifiers using {n_splits}-fold stratified cross-validation...")
    for name, estimator in candidates.items():
        scores = cross_validate(estimator, X_eval, y_eval, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        result = {
            "macro_precision": float(np.mean(scores["test_macro_precision"])),
            "macro_f1": float(np.mean(scores["test_macro_f1"])),
            "accuracy": float(np.mean(scores["test_accuracy"])),
        }
        candidate_results[name] = result
        print(
            f"{name}: precision={result['macro_precision']:.3f}, "
            f"macro-F1={result['macro_f1']:.3f}, accuracy={result['accuracy']:.3f}"
        )
        key = (result["macro_precision"], result["macro_f1"])
        if key > best_key:
            best_key = key
            best_name = name

    if best_name is None:
        raise RuntimeError("Could not select a classifier from the external dataset.")

    print(f"\nSelected classifier: {best_name}")
    final_model = candidates[best_name]
    oof = cross_val_predict(clone(final_model), X_eval, y_eval, cv=cv, n_jobs=1, method="predict")
    cv_accuracy = float(accuracy_score(y_eval, oof))
    cv_precision = float(precision_score(y_eval, oof, average="macro", zero_division=0))
    cv_f1 = float(f1_score(y_eval, oof, average="macro", zero_division=0))
    report = classification_report(y_eval, oof, labels=usable_labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_eval, oof, labels=usable_labels)

    # The production estimator is fitted ONLY on converted external images.
    final_model.fit(X, y)
    model_path = MODEL_DIR / "static_random_forest.joblib"
    joblib.dump(
        {
            "model": final_model,
            "classes": list(final_model.classes_),
            "feature_count": FEATURE_COUNT,
            "model_type": best_name,
            "supported_letters": usable_labels,
            "training_source": EXTERNAL_SOURCE_MARKER,
            "training_sample_count": int(len(y)),
            "cross_validation_folds": n_splits,
        },
        model_path,
    )

    metrics = {
        "model": best_name,
        "training_source": EXTERNAL_SOURCE_MARKER,
        "feature_count": FEATURE_COUNT,
        "supported_letters": usable_labels,
        "total_external_samples_used": int(len(y)),
        "external_class_counts": dict(class_counts),
        "cross_validation_folds": n_splits,
        "cross_validation_samples": int(len(y_eval)),
        "max_cv_samples_per_class": MAX_CV_SAMPLES_PER_CLASS,
        "cross_validation_accuracy": cv_accuracy,
        "cross_validation_macro_precision": cv_precision,
        "cross_validation_macro_f1": cv_f1,
        "candidate_comparison": candidate_results,
        "classification_report_out_of_fold": report,
        "note": (
            "Training data came exclusively from the external image dataset. The final model was fitted "
            "on all valid imported external samples. Cross-validation is an internal estimate; similar "
            "images or signers may occur across folds. Keep a separate untouched test split for a true "
            "generalization estimate."
        ),
    }
    with (OUTPUT_DIR / "training_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    with (OUTPUT_DIR / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        file.write("," + ",".join(usable_labels) + "\n")
        for label, row in zip(usable_labels, matrix):
            file.write(label + "," + ",".join(str(int(value)) for value in row) + "\n")

    print(f"\nModel saved: {model_path}")
    print(f"External training samples used: {len(y)}")
    print(f"Cross-validation accuracy: {cv_accuracy:.3f}")
    print(f"Cross-validation macro precision: {cv_precision:.3f}")
    print(f"Cross-validation macro F1: {cv_f1:.3f}")
    print("Training source: EXTERNAL DATASET ONLY")
    print("J and Z are movement-based and require a separate sequence model.")


if __name__ == "__main__":
    main()
