"""CPU reference rendering for the stereo shadow profile."""

import cv2
import numpy as np

from .color_processing import finish


def render(lab, factor, chroma=None, saturation=1.125):
    # Preserve the display-domain and 8-bit rounding used to fit the lab profile.
    lab = lab.copy()
    lab[..., 1:] *= saturation
    current = finish(lab, 1.0)
    base = cv2.bilateralFilter(lab[..., 0].copy(), 13, 2.5, 3) / 100
    weight = np.clip((0.95 - current.max(axis=2)) / 0.4, 0, 1)
    lifted = lab.copy()
    lift = 100 * (factor * base / (1 + (factor - 1) * base) - base)
    lifted[..., 0] = np.clip(lab[..., 0] + lift * weight**2 * (3 - 2 * weight), 0, 100)
    strength = np.clip((factor - 2.5) / 0.4, 0, 1)
    if chroma is not None and strength > 0:
        ab = lifted[..., 1:].copy()
        smooth = np.stack([cv2.bilateralFilter(ab[..., i], 7, 3, 2) for i in range(2)], axis=2)
        matrix = np.asarray(chroma, dtype=np.float32).reshape(3, 2)
        offset = smooth @ (matrix[:2] - np.eye(2, dtype=np.float32)) + matrix[2]
        limit = np.minimum(1, 16 / np.maximum(np.linalg.norm(offset, axis=2), 0.001))
        luma = lifted[..., 0].copy()
        w = strength * np.clip((90 - luma) / 20, 0, 1) * np.clip(luma / 8, 0, 1)
        # The fitted a/b coefficients apply after the profile saturation.
        lifted[..., 1:] += w[..., None] * (limit[..., None] * offset + 0.85 * (smooth - ab))
        lifted[..., 0] += strength * (cv2.bilateralFilter(luma, 7, 0.65, 2) - luma)
    delta = finish(lifted, 1.0) - current
    room = np.maximum(254 / 255 - current, 0)
    scale = np.min(np.where(delta > 0, room / np.maximum(delta, 1e-8), 1), axis=2)
    rgb8 = np.rint(255 * np.clip(current + delta * np.minimum(1, scale)[..., None], 0, 1))
    rgb8[current.max(axis=2) >= 0.95] = np.rint(255 * current[current.max(axis=2) >= 0.95])
    return rgb8.astype(np.uint8)


def pair_intensity(labs):
    median = np.mean([np.median(lab[..., 0]) for lab in labs.values()]) / 100
    return np.clip(0.36 * (1 - median) / (0.64 * max(median, 1e-6)), 1, 3.8)
