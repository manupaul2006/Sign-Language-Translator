"""Landmark preprocessing and 1/2-hand geometric features for training and live inference."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


LANDMARK_COUNT = 21
COORDINATES_PER_LANDMARK = 3
MAX_HANDS = 2

_FINGER_CHAINS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 1, 2, 3, 4),      # Thumb
    (0, 5, 6, 7, 8),      # Index
    (0, 9, 10, 11, 12),   # Middle
    (0, 13, 14, 15, 16),  # Ring
    (0, 17, 18, 19, 20),  # Pinky
)
_TIPS: tuple[int, ...] = (4, 8, 12, 16, 20)
_MCPS: tuple[int, ...] = (2, 5, 9, 13, 17)
_THUMB_TARGET_JOINTS: tuple[int, ...] = (5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)
_INDEX_TARGET_JOINTS: tuple[int, ...] = (6, 7, 9, 10, 11)
_INTER_KEY_LANDMARKS: tuple[int, ...] = (0, 4, 8, 9, 12, 16, 20)


def normalize_hands_scene(
    hand_landmarks_list: Sequence[object],
    image_width: float = 1.0,
    image_height: float = 1.0,
) -> list[list[list[float]]]:
    """Normalize 1 or 2 hands into a shared, aspect-corrected, wrist-midpoint-centered frame.

    Preserves the relative spatial layout and relative scale between two interacting hands
    while ensuring identical proportions across 1:1, 4:3, and 16:9 image resolutions.
    """
    if not hand_landmarks_list:
        raise ValueError("Expected at least 1 hand landmarks object")

    width = float(image_width) if image_width > 0 else 1.0
    height = float(image_height) if image_height > 0 else width

    all_hands: list[list[tuple[float, float, float]]] = []
    for hand_landmarks in hand_landmarks_list[:MAX_HANDS]:
        raw_points = [
            (float(lm.x) * width, float(lm.y) * height, float(lm.z) * width)
            for lm in hand_landmarks.landmark  # type: ignore[attr-defined]
        ]
        if len(raw_points) != LANDMARK_COUNT:
            raise ValueError(f"Expected {LANDMARK_COUNT} landmarks, got {len(raw_points)}")
        all_hands.append(raw_points)

    origin_x = sum(hand[0][0] for hand in all_hands) / len(all_hands)
    origin_y = sum(hand[0][1] for hand in all_hands) / len(all_hands)
    origin_z = sum(hand[0][2] for hand in all_hands) / len(all_hands)

    translated_hands = [
        [(x - origin_x, y - origin_y, z - origin_z) for x, y, z in hand]
        for hand in all_hands
    ]

    scale = max(
        math.sqrt(x * x + y * y + z * z)
        for hand in translated_hands
        for x, y, z in hand
    )
    if scale < 1e-6:
        scale = 1.0

    return [
        [[x / scale, y / scale, z / scale] for x, y, z in hand]
        for hand in translated_hands
    ]


def normalize_hand(
    hand_landmarks: object,
    image_width: float = 1.0,
    image_height: float = 1.0,
) -> list[list[float]]:
    """Convert MediaPipe's 21 landmarks for a single hand to wrist-relative, scale-normalized XYZ."""
    return normalize_hands_scene([hand_landmarks], image_width, image_height)[0]


def rotate_scene_landmarks(
    hands_landmarks: Sequence[Sequence[Sequence[float]]],
    angle_degrees: float,
) -> list[np.ndarray]:
    """Rotate 1 or 2 hands jointly in-plane around their shared origin for tilt augmentation."""
    arrays = [np.asarray(hand, dtype=np.float32).copy() for hand in hands_landmarks[:MAX_HANDS]]
    for arr in arrays:
        if arr.shape[0] != LANDMARK_COUNT or arr.shape[1] < 2:
            raise ValueError(f"Expected landmark shape (21, 2+), got {arr.shape}")
    if angle_degrees == 0.0:
        return arrays

    radians = math.radians(angle_degrees)
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    for arr in arrays:
        x = arr[:, 0].copy()
        y = arr[:, 1].copy()
        arr[:, 0] = x * cos_a - y * sin_a
        arr[:, 1] = x * sin_a + y * cos_a
    return arrays


def rotate_landmarks(
    normalized_landmarks: Sequence[Sequence[float]],
    angle_degrees: float,
) -> np.ndarray:
    """Apply an in-plane 2D rotation around the wrist for a single hand."""
    return rotate_scene_landmarks([normalized_landmarks], angle_degrees)[0]


def _cosine_2d(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 1.0
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def _coerce_hand_xy(hand_landmarks: Sequence[Sequence[float]], mirror_x: bool) -> np.ndarray:
    points = np.asarray(hand_landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] != LANDMARK_COUNT or points.shape[1] not in (2, 3):
        raise ValueError(
            f"Expected landmark shape ({LANDMARK_COUNT}, 2) or ({LANDMARK_COUNT}, 3), got {points.shape}"
        )
    xy = points[:, :2].copy()
    if mirror_x:
        xy[:, 0] = -xy[:, 0]
    return xy


def _build_single_hand_features(xy: np.ndarray) -> np.ndarray:
    """Build a 2D-isotropic, depth-noise-free geometric feature vector for one hand."""
    centered = xy - xy[0]
    xy_scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if xy_scale < 1e-6:
        xy_scale = 1.0
    xy_n = centered / xy_scale

    palm_len = float(np.linalg.norm(xy_n[9]))
    if palm_len < 1e-6:
        palm_len = 1.0

    geom: list[float] = []

    for chain in _FINGER_CHAINS:
        for idx in range(len(chain) - 1):
            bone = xy_n[chain[idx + 1]] - xy_n[chain[idx]]
            bone_len = float(np.linalg.norm(bone))
            unit = bone / bone_len if bone_len >= 1e-6 else np.zeros(2, dtype=np.float32)
            geom.extend((float(unit[0]), float(unit[1]), bone_len / palm_len))

        for idx in range(len(chain) - 2):
            v1 = xy_n[chain[idx + 1]] - xy_n[chain[idx]]
            v2 = xy_n[chain[idx + 2]] - xy_n[chain[idx + 1]]
            geom.append(_cosine_2d(v1, v2))

        tip, pip, mcp = chain[4], chain[2], chain[1]
        d_tip = float(np.linalg.norm(xy_n[tip]))
        d_pip = float(np.linalg.norm(xy_n[pip])) + 1e-6
        d_mcp = float(np.linalg.norm(xy_n[mcp])) + 1e-6
        geom.extend((
            d_tip / d_pip,
            d_tip / d_mcp,
            float(xy_n[tip, 1] - xy_n[mcp, 1]),
            float(xy_n[tip, 0] - xy_n[mcp, 0]),
        ))

    for tip, mcp in zip(_TIPS, _MCPS):
        diff = xy_n[tip] - xy_n[mcp]
        geom.extend((
            float(np.linalg.norm(xy_n[tip])),
            float(np.linalg.norm(diff)),
            float(diff[0]),
            float(diff[1]),
        ))

    for i, tip_a in enumerate(_TIPS):
        for tip_b in _TIPS[i + 1:]:
            diff = xy_n[tip_a] - xy_n[tip_b]
            geom.extend((float(np.linalg.norm(diff)), float(diff[0]), float(diff[1])))

    for joint in _THUMB_TARGET_JOINTS:
        diff = xy_n[4] - xy_n[joint]
        geom.extend((float(np.linalg.norm(diff)), float(diff[0]), float(diff[1])))

    for joint in _INDEX_TARGET_JOINTS:
        diff = xy_n[8] - xy_n[joint]
        geom.extend((float(diff[0]), float(diff[1])))

    geom.append(float(xy_n[8, 0] - xy_n[12, 0]))
    geom.append(float(xy_n[5, 0] * xy_n[17, 1] - xy_n[5, 1] * xy_n[17, 0]))

    return np.concatenate((xy_n.reshape(-1), np.asarray(geom, dtype=np.float32)))


SINGLE_HAND_FEATURE_COUNT = int(
    _build_single_hand_features(np.zeros((LANDMARK_COUNT, 2), dtype=np.float32)).shape[0]
)
INTER_HAND_FEATURE_COUNT = len(_INTER_KEY_LANDMARKS) * len(_INTER_KEY_LANDMARKS) * 3 + 1
FEATURE_COUNT = SINGLE_HAND_FEATURE_COUNT * MAX_HANDS + INTER_HAND_FEATURE_COUNT


def _build_inter_hand_features(hand0_xy: np.ndarray, hand1_xy: np.ndarray) -> np.ndarray:
    """Encode normalized relative offsets and distances between two hands."""
    origin = 0.5 * (hand0_xy[0] + hand1_xy[0])
    combined = np.vstack((hand0_xy, hand1_xy)) - origin
    combined_scale = float(np.max(np.linalg.norm(combined, axis=1)))
    if combined_scale < 1e-6:
        combined_scale = 1.0

    h0_n = (hand0_xy - origin) / combined_scale
    h1_n = (hand1_xy - origin) / combined_scale

    values: list[float] = [1.0]  # Indicates two hands are present.
    for idx_a in _INTER_KEY_LANDMARKS:
        for idx_b in _INTER_KEY_LANDMARKS:
            diff = h1_n[idx_b] - h0_n[idx_a]
            values.extend((float(diff[0]), float(diff[1]), float(np.linalg.norm(diff))))
    return np.asarray(values, dtype=np.float32)


def make_two_hand_feature_vector(
    hands_landmarks: Sequence[Sequence[Sequence[float]]],
    *,
    mirror_x: bool = False,
) -> np.ndarray:
    """Create the 618-value unified feature vector supporting both 1-hand and 2-hand signs."""
    if not hands_landmarks:
        raise ValueError("Expected landmarks for at least 1 hand")

    xy_hands = [_coerce_hand_xy(hand, mirror_x=mirror_x) for hand in hands_landmarks[:MAX_HANDS]]
    # Deterministic left-to-right image slot order avoids noisy MediaPipe Left/Right flips.
    xy_hands.sort(key=lambda hand: float(np.mean(hand[:, 0])))

    slot0 = _build_single_hand_features(xy_hands[0])
    if len(xy_hands) == 1:
        slot1 = np.zeros(SINGLE_HAND_FEATURE_COUNT, dtype=np.float32)
        inter = np.zeros(INTER_HAND_FEATURE_COUNT, dtype=np.float32)
        return np.concatenate((slot0, slot1, inter))

    slot1 = _build_single_hand_features(xy_hands[1])
    inter = _build_inter_hand_features(xy_hands[0], xy_hands[1])
    return np.concatenate((slot0, slot1, inter))


def make_feature_vector(
    normalized_landmarks: Sequence[Sequence[float]],
    handedness: str = "Right",
    *,
    mirror_x: bool = False,
) -> np.ndarray:
    """Create the feature vector for a single hand (padded into the 2-hand schema)."""
    _ = handedness
    return make_two_hand_feature_vector([normalized_landmarks], mirror_x=mirror_x)


def make_dual_feature_vectors(
    landmarks_or_hands: Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]],
) -> np.ndarray:
    """Return [original, horizontally_mirrored] feature vectors for 1 or 2 hands."""
    arr = np.asarray(landmarks_or_hands[0], dtype=np.float32)
    # Distinguish single hand (21, 2/3) from sequence of hands [(21, 2/3), ...].
    if arr.ndim == 1:
        hands: Sequence[Sequence[Sequence[float]]] = [landmarks_or_hands]  # type: ignore[list-item]
    else:
        hands = landmarks_or_hands  # type: ignore[assignment]

    return np.vstack((
        make_two_hand_feature_vector(hands, mirror_x=False),
        make_two_hand_feature_vector(hands, mirror_x=True),
    ))
