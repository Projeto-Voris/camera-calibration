"""Geometric calibration APIs, loaded only when requested.

Importing the package does not initialize Qt or select a Matplotlib backend.
"""

from importlib import import_module

_EXPORTS = {
    "CharucoCalibration": ".charuco_calibration",
    "DistortionVisualizer": ".distortion",
    "ExtrinsicCalib": ".extrinsic_calibration",
    "ExtrinsicTransform": ".extrinsic_transform",
    "compute_distortion_field": ".distortion",
    "launch_calibration_gui": ".stereo_calib_gui",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    """Resolve and cache public APIs while keeping GUI dependencies optional."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
