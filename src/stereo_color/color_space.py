"""Shared color-space conversions (linear RGB, sRGB, CIE XYZ, CIELAB, Delta E76)."""

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
# Patches 19-23 (indices 18..22); black patch 24 is too sensitive to flare/offset.
NEUTRAL_PATCHES = np.arange(18, 23)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to linear-light RGB."""
    c = np.asarray(rgb, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Convert linear-light RGB values to sRGB in [0, 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def rgb_to_xyz(rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB [0, 1] to CIE XYZ (D65 illuminant). Accepts (3, N) or (N, 3)."""
    transposed = False
    if rgb.shape[0] != 3 and rgb.shape[1] == 3:
        rgb = rgb.T
        transposed = True

    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = M @ rgb
    return xyz.T if transposed else xyz


def xyz_to_lab(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ (3, N) to CIELAB using D65 reference white."""
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    x = xyz[0] / Xn
    y = xyz[1] / Yn
    z = xyz[2] / Zn

    delta = 6.0 / 29.0

    def f(t):
        return np.where(t > delta**3, np.cbrt(t), t / (3 * delta**2) + 4.0 / 29.0)

    fx = f(x)
    fy = f(y)
    fz = f(z)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.vstack([L, a, b])


def calculate_delta_e76(rgb1: np.ndarray, rgb2: np.ndarray, max_val: float = 255.0) -> np.ndarray:
    """Compute CIE 1976 Delta E between two sRGB arrays of shape (3, N)."""
    rgb1_norm = np.clip(rgb1 / max_val, 0.0, 1.0)
    rgb2_norm = np.clip(rgb2 / max_val, 0.0, 1.0)
    lab1 = xyz_to_lab(rgb_to_xyz(srgb_to_linear(rgb1_norm)))
    lab2 = xyz_to_lab(rgb_to_xyz(srgb_to_linear(rgb2_norm)))
    return np.sqrt(np.sum((lab1 - lab2) ** 2, axis=0))
