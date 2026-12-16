"""Shared OpenCV image helpers (CLAHE enhancement and epipolar line overlays)."""

import cv2
import numpy as np

CLAHE_MODES = ("Lab L", "YCrCb Y", "HSV V", "HLS L", "RGB channels", "Grayscale")


def apply_clahe(
    image: np.ndarray, mode: str = "Lab L", clip: float = 2.0, grid: int = 8
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization in the requested color space."""
    if mode not in CLAHE_MODES:
        raise ValueError(f"Unknown CLAHE mode: {mode}")
    if not np.isfinite(clip) or clip <= 0 or not 1 <= grid <= 64:
        raise ValueError("CLAHE needs clip > 0 and a grid between 1 and 64.")

    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid)))
    if mode == "Grayscale":
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    if mode == "RGB channels":
        return cv2.merge([clahe.apply(channel) for channel in cv2.split(image)])

    forward, backward, channel = {
        "Lab L": (cv2.COLOR_BGR2LAB, cv2.COLOR_LAB2BGR, 0),
        "YCrCb Y": (cv2.COLOR_BGR2YCrCb, cv2.COLOR_YCrCb2BGR, 0),
        "HSV V": (cv2.COLOR_BGR2HSV, cv2.COLOR_HSV2BGR, 2),
        "HLS L": (cv2.COLOR_BGR2HLS, cv2.COLOR_HLS2BGR, 1),
    }[mode]
    converted = cv2.cvtColor(image, forward)
    converted[:, :, channel] = clahe.apply(converted[:, :, channel])
    return cv2.cvtColor(converted, backward)


def draw_epipolar_lines(
    img: np.ndarray,
    n_lines: int = 14,
    color: tuple[int, int, int] = (0, 220, 0),
    thickness: int = 1,
) -> np.ndarray:
    """Draw evenly spaced horizontal epipolar lines onto a BGR or grayscale image."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    step = max(1, h // (n_lines + 1))
    for i in range(1, n_lines + 1):
        y = i * step
        cv2.line(out, (0, y), (w, y), color, thickness, cv2.LINE_AA)
    return out
