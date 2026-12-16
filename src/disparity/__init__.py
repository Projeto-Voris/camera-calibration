"""Stereo disparity computation, rectification, and evaluation."""

from .disparity_core import (
    availability,
    compute_disparity,
    evaluate,
    load_calibration,
    read_pair,
    rectify_pair,
)


def launch_disparity_gui():
    """Open the disparity tuner, importing Qt only when the GUI is requested."""
    from .disparity_gui import launch_disparity_gui as launch

    return launch()


__all__ = [
    "availability",
    "compute_disparity",
    "evaluate",
    "launch_disparity_gui",
    "load_calibration",
    "read_pair",
    "rectify_pair",
]
