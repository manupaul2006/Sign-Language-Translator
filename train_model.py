"""Train the static-letter Random Forest from collector landmark JSON files."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from asl.features import FEATURE_COUNT, make_feature_vector


ROOT = Path(__file__).resolve().parent
LANDMARK_DIR = ROOT / "dataset" / "landmarks"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
STATIC_LABELS = [chr(code) for code in range(ord("A"), ord("Z") + 1) if chr(code) not in {"J", "Z"}]
MIN_SAMPLES_PER_CLASS = 2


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


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, counts = load_dataset()
    usable_labels = sorted(label for label, count in counts.items() if count >= MIN_SAMPLES_PER_CLASS)
    excluded = sorted(label for label, count in counts.items() if count < MIN_SAMPLES_PER_CLASS)

    print("\n=== Dataset summary ===")
    for label in STATIC_LABELS:
        print(f"{label}: {counts.get(label, 0)}")

    if excluded:
        print("\nThese labels have fewer than 2 samples and will be excluded:", ", ".join(excluded))

    keep = np.asarray([label in usable_labels for label in y])
    X = X[keep]
    y = y[keep]
    if len(usable_labels) < 2:
        raise RuntimeError(
            "At least 2 static letter classes with 2 or more samples each are required. "
            "For a useful model, aim for 30-50 varied samples per letter."
        )

    class_counts = Counter(y)
    if min(class_counts.values()) < 2:
        raise RuntimeError("Each included class must have at least 2 samples.")

    # Keep at least one sample of every class in both partitions.
    test_count = max(len(usable_labels), int(np.ceil(0.20 * len(y))))
    test_count = min(test_count, len(y) - len(usable_labels))
    if test_count < len(usable_labels):
        raise RuntimeError("Not enough samples for a stratified evaluation split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_count,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(
        y_test,
        predictions,
        labels=usable_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=usable_labels)

    model_path = MODEL_DIR / "static_random_forest.joblib"
    joblib.dump(
        {
            "model": model,
            "classes": list(model.classes_),
            "feature_count": FEATURE_COUNT,
            "model_type": "RandomForestClassifier",
            "supported_letters": usable_labels,
        },
        model_path,
    )

    metrics = {
        "model": "RandomForestClassifier",
        "feature_count": FEATURE_COUNT,
        "supported_letters": usable_labels,
        "total_samples_used": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "class_counts": dict(class_counts),
        "accuracy": accuracy,
        "classification_report": report,
        "note": (
            "Random sample-level split for an initial prototype. Samples from the same signer "
            "or recording session may be similar, so this is not a final generalization estimate."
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
    print(f"Evaluation accuracy on this split: {accuracy:.3f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {matrix_path}")
    print("\nImportant: this is an initial sample-level evaluation, not a final project result.")
    print("J and Z are not included; they need sequence data and a separate temporal model.\n")


if __name__ == "__main__":
    main()
