"""Train and compare static ASL landmark classifiers from collector JSON files."""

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
LANDMARK_DIR = ROOT / "dataset" / "landmarks"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
STATIC_LABELS = [chr(code) for code in range(ord("A"), ord("Z") + 1) if chr(code) not in {"J", "Z"}]
MIN_SAMPLES_PER_CLASS = 2
RECOMMENDED_SAMPLES_PER_CLASS = 30
R_LABEL = "R"
R_MIN_SAMPLES = 2


def load_dataset() -> tuple[np.ndarray, np.ndarray, Counter]:
    features: list[np.ndarray] = []
    labels: list[str] = []
    counts: Counter = Counter()
    skipped = 0

    for label in STATIC_LABELS:
        label_folder = LANDMARK_DIR / label
        if not label_folder.exists():
            continue

        for json_path in sorted(label_folder.glob("*.json")):
            try:
                with json_path.open("r", encoding="utf-8") as file:
                    sample = json.load(file)

                hands = sample.get("hands") or []
                if not hands:
                    skipped += 1
                    continue

                hand = hands[0]
                normalized = hand.get("landmarks_normalized")
                side = hand.get("handedness", sample.get("handedness", "Unknown"))
                vector = make_feature_vector(normalized, side)
                if vector.shape != (FEATURE_COUNT,) or not np.isfinite(vector).all():
                    skipped += 1
                    continue

                features.append(vector)
                labels.append(label)
                counts[label] += 1
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                skipped += 1

    if skipped:
        print(f"Skipped {skipped} missing, malformed, or invalid sample file(s).")

    if not features:
        raise RuntimeError(
            "No training samples found. Run collect_data.py first and capture static letters."
        )

    return np.vstack(features), np.asarray(labels), counts


def build_candidates() -> dict[str, object]:
    """Return two robust tree models; CV chooses which works better on this dataset."""
    return {
        "ExtraTreesClassifier": ExtraTreesClassifier(
            n_estimators=450,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=450,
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

    X, y, counts = load_dataset()

    print("\n=== Dataset summary ===")
    for label in STATIC_LABELS:
        count = counts.get(label, 0)
        suffix = "  <-- R (required)" if label == R_LABEL else ""
        print(f"{label}: {count}{suffix}")

    if counts.get(R_LABEL, 0) < R_MIN_SAMPLES:
        raise RuntimeError(
            "R cannot be trained yet because fewer than 2 valid R samples were found. "
            "Run collect_data.py, press R to select the R label, collect at least 2 samples "
            "(30-50 varied samples are recommended), then train again."
        )

    usable_labels = sorted(label for label, count in counts.items() if count >= MIN_SAMPLES_PER_CLASS)
    excluded = sorted(label for label, count in counts.items() if count < MIN_SAMPLES_PER_CLASS)
    if excluded:
        print("\nExcluded classes with fewer than 2 samples:", ", ".join(excluded))

    keep = np.asarray([label in usable_labels for label in y])
    X = X[keep]
    y = y[keep]
    class_counts = Counter(y)

    if len(usable_labels) < 2:
        raise RuntimeError("At least 2 static letter classes with 2 or more samples each are required.")

    smallest_class = min(class_counts.values())
    n_splits = min(5, smallest_class)
    if n_splits < 2:
        raise RuntimeError("Every included class needs at least 2 samples for evaluation.")

    low_sample_classes = [label for label, count in class_counts.items() if count < RECOMMENDED_SAMPLES_PER_CLASS]
    if low_sample_classes:
        print(
            "\nAccuracy may be unstable. Aim for at least "
            f"{RECOMMENDED_SAMPLES_PER_CLASS} varied samples per letter. Low-sample classes: "
            + ", ".join(f"{label} ({class_counts[label]})" for label in low_sample_classes)
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "macro_precision": "precision_macro",
        "macro_f1": "f1_macro",
        "accuracy": "accuracy",
    }

    print(f"\nComparing models with {n_splits}-fold stratified cross-validation...")
    candidate_results: dict[str, dict[str, float]] = {}
    candidates = build_candidates()
    best_name: str | None = None
    best_score = -1.0
    best_f1 = -1.0

    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        mean_precision = float(np.mean(scores["test_macro_precision"]))
        mean_f1 = float(np.mean(scores["test_macro_f1"]))
        mean_accuracy = float(np.mean(scores["test_accuracy"]))
        candidate_results[name] = {
            "macro_precision": mean_precision,
            "macro_f1": mean_f1,
            "accuracy": mean_accuracy,
        }
        print(
            f"{name}: macro precision={mean_precision:.3f}, "
            f"macro F1={mean_f1:.3f}, accuracy={mean_accuracy:.3f}"
        )

        # Prefer precision (fewer wrong letters); use macro F1 as a tie-breaker.
        if (mean_precision, mean_f1) > (best_score, best_f1):
            best_name = name
            best_score = mean_precision
            best_f1 = mean_f1

    if best_name is None:
        raise RuntimeError("Model comparison failed; no valid classifier was selected.")

    final_model = candidates[best_name]
    print(f"\nSelected model: {best_name}")

    # Out-of-fold predictions give a fairer diagnostic than testing on training samples.
    oof_predictions = cross_val_predict(
        clone(final_model),
        X,
        y,
        cv=cv,
        n_jobs=1,
        method="predict",
    )
    cv_accuracy = float(accuracy_score(y, oof_predictions))
    cv_precision = float(precision_score(y, oof_predictions, average="macro", zero_division=0))
    cv_f1 = float(f1_score(y, oof_predictions, average="macro", zero_division=0))
    report = classification_report(
        y,
        oof_predictions,
        labels=usable_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y, oof_predictions, labels=usable_labels)

    # Final production model is fitted on every valid collected sample.
    final_model.fit(X, y)
    model_path = MODEL_DIR / "static_random_forest.joblib"
    joblib.dump(
        {
            "model": final_model,
            "classes": list(final_model.classes_),
            "feature_count": FEATURE_COUNT,
            "model_type": best_name,
            "supported_letters": usable_labels,
            "cross_validation_folds": n_splits,
        },
        model_path,
    )

    metrics = {
        "model": best_name,
        "feature_count": FEATURE_COUNT,
        "supported_letters": usable_labels,
        "r_samples": int(counts.get(R_LABEL, 0)),
        "total_samples_used": int(len(y)),
        "class_counts": dict(class_counts),
        "cross_validation_folds": n_splits,
        "cross_validation_accuracy": cv_accuracy,
        "cross_validation_macro_precision": cv_precision,
        "cross_validation_macro_f1": cv_f1,
        "candidate_comparison": candidate_results,
        "classification_report_out_of_fold": report,
        "note": (
            "Metrics use stratified out-of-fold predictions. Samples from the same signer or "
            "recording session can still be similar, so this is not a final test of performance "
            "on new people. Collect varied samples from different sessions, distances, angles, "
            "lighting conditions, and both hands where appropriate."
        ),
    }
    metrics_path = OUTPUT_DIR / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    matrix_path = OUTPUT_DIR / "confusion_matrix.csv"
    with matrix_path.open("w", encoding="utf-8", newline="") as file:
        file.write("," + ",".join(usable_labels) + "\n")
        for label, row in zip(usable_labels, matrix):
            file.write(label + "," + ",".join(str(int(value)) for value in row) + "\n")

    print(f"\nTraining complete. Model saved to: {model_path}")
    print(f"Cross-validation accuracy: {cv_accuracy:.3f}")
    print(f"Cross-validation macro precision: {cv_precision:.3f}")
    print(f"Cross-validation macro F1: {cv_f1:.3f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {matrix_path}")
    print("\nR is included in the trained static-letter model.")
    print("J and Z remain dynamic gestures and still need a separate sequence model.\n")


if __name__ == "__main__":
    main()
