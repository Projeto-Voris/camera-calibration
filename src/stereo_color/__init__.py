"""Stereo RAW color calibration, Macbeth chart detection/tracking, and preview tools."""

from importlib import import_module
from .color_space import (
    LUMA,
    NEUTRAL_PATCHES,
    calculate_delta_e76,
    linear_to_srgb,
    rgb_to_xyz,
    srgb_to_linear,
    xyz_to_lab,
)


def launch_gui():
    from .calibration_preview_gui import main

    return main()


__all__ = [
    "ColorCalibration",
    "LUMA",
    "NEUTRAL_PATCHES",
    "calculate_delta_e76",
    "launch_gui",
    "linear_to_srgb",
    "rgb_to_xyz",
    "simulate_synthetic_chart_image",
    "srgb_to_linear",
    "xyz_to_lab",
]


def __getattr__(name):
    """Load calibration and plotting dependencies only for calibration APIs."""
    if name not in ("ColorCalibration", "simulate_synthetic_chart_image"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".color_calibration", __name__), name)
    globals()[name] = value
    return value
