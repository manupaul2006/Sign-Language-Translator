"""Landmark preprocessing shared by the collector and live recognizer."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


LANDMARK_COUNT = 21
COORDINATES_PER_LANDMARK = 3
FEATURE_COUNT = LANDMARK_COUNT * COORDINATES_PER_LANDMARK + 1


def normalize_hand(hand_landmarks: object) -> list[list[float]]:
    """Convert MediaPipe's 21 landmarks to wrist-relative, scale-normalized XYZ."""
    raw_points = [
        (float(lm.x), float(lm.y), float(lm.z))
        for lm in hand_landmarks.landmark  # type: ignore[attr-defined]
    ]
    if len(raw_points) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} landmarks, got {len(raw_points)}")

    wrist_x, wrist_y, wrist_z = raw_points[0]
    translated = [
        (x - wrist_x, y - wrist_y, z - wrist_z)
        for x, y, z in raw_points
    ]

    scale = max(
        math.sqrt(x * x + y * y + z * z)
        for x, y, z in translated
    )
    if scale < 1e-6:
        scale = 1.0

    return [[x / scale, y / scale, z / scale] for x, y, z in translated]


def make_feature_vector(
    normalized_landmarks: Sequence[Sequence[float]],
    handedness: str,
) -> np.ndarray:
    """Create the 64-value feature vector used for both training and inference.

    The first 63 values are the normalized XYZ coordinates of 21 landmarks.
    The final value encodes handedness: Left=0, Right=1, Unknown=-1.
    """
    points = np.asarray(normalized_landmarks, dtype=np.float32)
    expected_shape = (LANDMARK_COUNT, COORDINATES_PER_LANDMARK)
    if points.shape != expected_shape:
        raise ValueError(
            f"Expected landmark shape {expected_shape}, got {points.shape}"
        )

    side = handedness.strip().lower()
    hand_value = 0.0 if side == "left" else 1.0 if side == "right" else -1.0
    return np.concatenate((points.reshape(-1), np.asarray([hand_value], dtype=np.float32)))
