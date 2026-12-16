"""Shared Lab denoise/chroma processing; exposure gain is always one."""

import cv2
import numpy as np

from .color_space import linear_to_srgb


def linear_display(rgb):
    return linear_to_srgb(rgb).astype(np.float32)[..., ::-1].copy()


def validate_controls(strength, saturation):
    if not np.isfinite(strength) or not 0 <= strength <= 10:
        raise ValueError("Noise reduction must be between 0 and 10 Lab units.")
    if not np.isfinite(saturation) or not 0 <= saturation <= 2:
        raise ValueError("Saturation must be between 0 and 2.")


def denoise_lab(lab, strength):
    if strength:
        lab = lab.copy()
        for channel, sigma in ((0, strength * 0.4), (1, strength), (2, strength)):
            lab[..., channel] = cv2.bilateralFilter(lab[..., channel].copy(), 7, sigma, 1.5)
    return lab


def filtered_lab(rgb, wb, matrix, strength):
    lab = cv2.cvtColor(linear_display((rgb * wb) @ matrix.T), cv2.COLOR_BGR2LAB)
    return denoise_lab(lab, strength)


def finish(lab, saturation):
    value = lab.copy()
    value[..., 1:] *= saturation
    return cv2.cvtColor(value, cv2.COLOR_LAB2BGR)


def process(rgb, config):
    strength, saturation = config["denoise_lab_sigma"], config["saturation"]
    validate_controls(strength, saturation)
    lab = filtered_lab(rgb, np.asarray(config["wb"]), np.asarray(config["ccm"]), strength)
    return np.rint(np.clip(finish(lab, saturation), 0, 1) * 255).astype(np.uint8)


def postprocess_bgr(value, domain, strength, saturation):
    """Apply the same processing to corrected floating BGR without 8-bit intermediates."""
    validate_controls(strength, saturation)
    display = (
        linear_display(value[..., ::-1])
        if domain == "linear"
        else np.clip(value, 0, 1).astype(np.float32)
    )
    if strength == 0 and saturation == 1:
        return np.rint(display * 255).astype(np.uint8)
    lab = denoise_lab(cv2.cvtColor(display, cv2.COLOR_BGR2LAB), strength)
    return np.rint(np.clip(finish(lab, saturation), 0, 1) * 255).astype(np.uint8)
