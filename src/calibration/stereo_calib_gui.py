"""
stereo_calib_gui.py — src/calibration/
======================================
Interactive PyQt5 GUI for stereo camera calibration:
  • Load ChArUco / Chessboard / ArUco images, detect corners, initial calibration
  • Per-image reprojection error review; threshold filter; re-calibrate
  • Interactive 3D visualization of the stereo cameras and calibration patterns
  • Stereo rectification preview with alpha slider (cv2.stereoRectify)
  • Export — Custom, ROS2 CameraInfo, passive stereo (metres), and ORB-SLAM3 YAML

Launch:
    python -m src.calibration.stereo_calib_gui
"""

from __future__ import annotations

import sys

from PyQt5.QtWidgets import QApplication, QMainWindow, QTabWidget

from ..common.qt_utils import configure_qt_plugins
from .state import CalibState
from .workers import CalibWorker, DetectWorker

from .review_tab import ImageReviewTab as ImageReviewTab
from .result_tabs import (
    fmt_mat as fmt_mat,
    fmt_vec as fmt_vec,
    ResultsTab as ResultsTab,
    RectTab as RectTab,
    ExportTab as ExportTab,
)
from .analysis_tabs import (
    DistortionTab as DistortionTab,
    HistogramTab as HistogramTab,
    CLAHETab as CLAHETab,
    ExtrinsicsTab as ExtrinsicsTab,
)


__all__ = [
    "CalibGUI",
    "CalibState",
    "CalibWorker",
    "DetectWorker",
    "launch_calibration_gui",
    "fmt_mat",
    "fmt_vec",
    "ImageReviewTab",
    "ResultsTab",
    "RectTab",
    "ExportTab",
    "DistortionTab",
    "HistogramTab",
    "CLAHETab",
    "ExtrinsicsTab",
]


class CalibGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera Calibration GUI")
        self.resize(1380, 840)

        state = CalibState()
        self._tabs = QTabWidget()

        self.t_review = ImageReviewTab(state, self._status)
        self.t_results = ResultsTab(state)
        self.t_rect = RectTab(state, self._status)
        self.t_export = ExportTab(state, self._status)
        self.t_distort = DistortionTab(state, self._status)
        self.t_hist = HistogramTab(state, self._status)
        self.t_clahe = CLAHETab(state, self._status)
        self.t_extrinsics = ExtrinsicsTab(state)

        self._tabs.addTab(self.t_review, "📷  Image Review")
        self._tabs.addTab(self.t_results, "📊  Results")
        self._tabs.addTab(self.t_rect, "↔  Rectification")
        self._tabs.addTab(self.t_export, "💾  Export")
        self._tabs.addTab(self.t_distort, "🔍  Distortion")
        self._tabs.addTab(self.t_hist, "📊  Histogram")
        self._tabs.addTab(self.t_clahe, "🎨  CLAHE")
        self._tabs.addTab(self.t_extrinsics, "3D Extrinsics")

        self.t_review.sig_calib_done.connect(self._on_calib_done)
        self._tabs.currentChanged.connect(self._on_tab)

        self.setCentralWidget(self._tabs)
        self.statusBar().showMessage(
            "Ready — select a folder with left/ and right/ sub-dirs, then click Detect & Calibrate"
        )

    def _status(self, msg: str):
        self.statusBar().showMessage(msg)

    def _on_calib_done(self):
        self.t_extrinsics.refresh()
        self.t_results.refresh()
        self.t_export.refresh()
        self.t_hist.refresh()
        self.t_clahe.refresh()

    def _on_tab(self, idx: int):
        {
            1: self.t_results.refresh,
            2: self.t_rect.refresh,
            3: self.t_export.refresh,
            4: self.t_distort.refresh,
            5: self.t_hist.refresh,
            6: self.t_clahe.refresh,
        }.get(idx, lambda: None)()


def launch_calibration_gui():
    configure_qt_plugins()
    app = QApplication.instance() or QApplication(sys.argv)
    win = CalibGUI()
    win.show()
    app.exec_()


if __name__ == "__main__":
    launch_calibration_gui()
