"""Regression checks for calibration formats, numerical APIs, and GUI boundaries.

Run from src with: PYTHONPATH=.. python -m unittest discover -s tests -v
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

from src.calibration.state import CalibState
from src.calibration.yaml_export import build_custom_yaml, build_passive_stereo_yaml
from src.common.image_utils import apply_clahe
from src.common.transforms import (
    average_transform_quaternion,
    average_transform_svd,
    calculate_relative_pose,
    filter_translations_mad,
)
from src.common.yaml_io import load_stereo_calibration, read_yaml
from src.stereo_color.calibration_image_io import unpack_bayer12p
from src.stereo_color.color_processing import process
from src.stereo_color.color_space import linear_to_srgb, srgb_to_linear


class CalibrationRegressionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def stereo_state(self):
        state = CalibState()
        state.img_size = (640, 480)
        state.Kl = state.Kr = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
        state.Dl = state.Dr = np.zeros(5)
        state.rv_l = state.rv_r = [np.zeros(3)]
        state.tv_l = state.tv_r = [np.array([0.0, 0.0, 1000.0])]
        state.R = np.eye(3)
        state.T = np.array([-120.0, 0.0, 0.0])
        state.calibrated = True
        return state

    def test_export_formats_preserve_intrinsics_and_translation_units(self):
        state = self.stereo_state()
        for filename, text, baseline in (
            ("custom.yaml", build_custom_yaml(state, False), 120.0),
            ("passive.yaml", build_passive_stereo_yaml(state), 0.12),
        ):
            with self.subTest(filename=filename):
                path = self.root / filename
                path.write_text(text)
                calibration = load_stereo_calibration(path)
                np.testing.assert_allclose(calibration["K1"], state.Kl)
                self.assertAlmostEqual(np.linalg.norm(calibration["T"]), baseline)

    def test_reads_opencv_header_and_matrix_tag(self):
        path = self.root / "opencv.yaml"
        path.write_text(
            "%YAML:1.0\n---\nK: !!opencv-matrix\n  rows: 2\n  cols: 2\n  dt: d\n  data: [1, 2, 3, 4]\n"
        )
        np.testing.assert_array_equal(read_yaml(path)["K"], [[1, 2], [3, 4]])

    def test_rejects_missing_intrinsics_and_nonfinite_parameters(self):
        for data in ({}, {"K1": [[float("nan")]]}):
            path = self.root / "invalid.yaml"
            path.write_text(yaml.safe_dump(data))
            with self.assertRaises(ValueError):
                load_stereo_calibration(path)

    def test_detection_aligns_only_common_image_pairs(self):
        state = CalibState()
        state.apply_detection(
            {
                "L": {"idx": [3, 1], "corners": ["left3", "left1"], "ids": [30, 10]},
                "R": {"idx": [2, 3], "corners": ["right2", "right3"], "ids": [20, 30]},
            }
        )
        self.assertEqual(state.det_orig, [3])
        self.assertEqual(state.det_cl, ["left3"])
        self.assertEqual(state.det_cr, ["right3"])

    def test_rectification_preserves_image_dimensions(self):
        state = self.stereo_state()
        state.imgs_l = [np.zeros((480, 640, 3), np.uint8)]
        state.imgs_r = [np.full((480, 640, 3), 100, np.uint8)]
        state.det_orig = [0]
        self.assertTrue(state.rectify(0.0))
        left, right = state.get_rect_sample()
        self.assertEqual(left.shape, (480, 640, 3))
        self.assertEqual(right.shape, left.shape)

    def test_transform_averages_remain_rigid_and_filter_outliers(self):
        transforms = [np.eye(4) for _ in range(3)]
        for value, transform in zip((1.0, 1.0, 100.0), transforms):
            transform[0, 3] = value
        self.assertEqual(filter_translations_mad([t[:3, 3] for t in transforms]), [0, 1])
        for average in (average_transform_svd, average_transform_quaternion):
            result = average(transforms[:2])
            np.testing.assert_allclose(result[:3, :3].T @ result[:3, :3], np.eye(3))
            np.testing.assert_allclose(result[:3, 3], [1, 0, 0])
        np.testing.assert_allclose(calculate_relative_pose(transforms[0], transforms[1]), np.eye(4))

    def test_color_encoding_round_trip(self):
        rgb = np.linspace(0, 1, 60).reshape(20, 3)
        np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(rgb)), rgb, atol=1e-7)

    def test_identity_color_pipeline_preserves_display_pixels(self):
        pixels = np.array([[[0, 128, 255], [10, 20, 30]]], dtype=np.uint8)
        linear = srgb_to_linear(pixels[..., ::-1] / 255.0)
        result = process(
            linear, dict(wb=[1, 1, 1], ccm=np.eye(3), denoise_lab_sigma=0, saturation=1)
        )
        np.testing.assert_allclose(result.astype(float), pixels, atol=1)

    def test_clahe_matches_direct_opencv_processing(self):
        image = np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        np.testing.assert_array_equal(apply_clahe(image), cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))

    def test_bayer12p_decodes_known_pixels_and_row_padding(self):
        # Two pixels 0xABC and 0x123 packed as BC 3A 12, followed by padding.
        packed = bytes([0xBC, 0x3A, 0x12, 0, 0xFF, 0x0F, 0, 0])
        np.testing.assert_array_equal(unpack_bayer12p(packed, 2, 2, 4), [[0xABC, 0x123], [4095, 0]])

    def test_numerical_imports_do_not_initialize_gui(self):
        code = """
import sys
import src.calibration
import src.disparity
import src.stereo_color
from src.calibration.distortion import compute_distortion_field
assert 'PyQt5' not in sys.modules
assert 'matplotlib.pyplot' not in sys.modules
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_qt_windows_initialize_without_camera(self):
        code = """
from src.common.qt_utils import configure_qt_plugins
configure_qt_plugins()
from PyQt5.QtWidgets import QApplication
from src.calibration.stereo_calib_gui import CalibGUI
from src.disparity.disparity_gui import DisparityWindow
from src.stereo_color.calibration_preview_gui import PreviewWindow
app = QApplication([])
for cls in (CalibGUI, DisparityWindow, PreviewWindow):
    window = cls()
    window.show()
    app.processEvents()
    window.close()
    app.processEvents()
"""
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", MPLBACKEND="Agg")
        subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=45)


if __name__ == "__main__":
    unittest.main()
