"""Launch the color calibration and processing visualizer."""

if __package__:
    from .stereo_color.color_calibration_gui import launch_gui
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.stereo_color.color_calibration_gui import launch_gui

if __name__ == "__main__":
    launch_gui()
