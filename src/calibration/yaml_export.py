"""YAML export builders for custom stereo, passive stereo, ROS2 CameraInfo, and ORB-SLAM3."""

from datetime import datetime
import io

import cv2
import numpy as np


def _yaml_float(value) -> str:
    return f"{float(value):.6f}"


def _row_str(row) -> str:
    return "  - [ " + ", ".join(_yaml_float(v) for v in row) + " ]"


def _mat_block(mat, key: str) -> str:
    rows = "\n".join(_row_str(row) for row in np.atleast_2d(mat))
    return f"\n{key}:\n{rows}\n"


def _vec_inline(vec, key: str) -> str:
    vals = ", ".join(_yaml_float(v) for v in np.ravel(vec))
    return f"\n{key}: [ {vals} ]\n"


def _flat(arr) -> str:
    return ", ".join(_yaml_float(v) for v in np.ravel(arr))


def build_custom_yaml(state, include_rect: bool) -> str:
    """Build project-format YAML string with both cameras and optional rectification matrices."""
    Rl_mat, _ = cv2.Rodrigues(state.rv_l[0])
    Rr_mat, _ = cv2.Rodrigues(state.rv_r[0])
    buf = io.StringIO()
    buf.write(f"# Camera calibration — exported {datetime.now():%Y-%m-%d %H:%M}\n")
    buf.write(_mat_block(state.Kl, "camera_matrix_left"))
    buf.write(_mat_block(state.Kr, "camera_matrix_right"))
    buf.write(_vec_inline(state.Dl, "dist_coeffs_left"))
    buf.write(_vec_inline(state.Dr, "dist_coeffs_right"))
    buf.write(_mat_block(Rl_mat, "rot_matrix_left"))
    buf.write(_mat_block(Rr_mat, "rot_matrix_right"))
    buf.write(_vec_inline(state.tv_l[0], "t_left"))
    buf.write(_vec_inline(state.tv_r[0], "t_right"))
    buf.write(_mat_block(state.R, "R"))
    buf.write(_vec_inline(state.T, "T"))
    if include_rect and state.rectified:
        buf.write(_mat_block(state.Rl, "rect_matrix_left"))
        buf.write(_mat_block(state.Rr, "rect_matrix_right"))
        buf.write(_mat_block(state.Pl, "proj_matrix_left"))
        buf.write(_mat_block(state.Pr, "proj_matrix_right"))
    return buf.getvalue()


def build_passive_stereo_yaml(state) -> str:
    """OpenCV stereo calibration at calibration resolution, with T in metres."""
    if not state.calibrated:
        raise ValueError("Run calibration first.")
    w, h = state.img_size
    if w <= 0 or h <= 0:
        raise ValueError("Calibration image resolution is unavailable.")
    buf = io.StringIO()
    buf.write("%YAML:1.0\n---\n")
    buf.write("# Stereo Calibration — passive_stereo_capture\n")
    buf.write("# OpenCV FileStorage format. Use native, uncropped calibration images.\n")
    buf.write("# image_width/image_height match the calibration images; use binning=1.\n")
    buf.write("# K1/D1: LEFT camera; K2/D2: RIGHT camera.\n")
    buf.write("# R/T are cv::stereoCalibrate outputs (X_right = R * X_left + T).\n")
    buf.write("# T units: METRES (converted from calibration millimetres).\n")
    buf.write("# The capture node computes rectification and remap maps at startup.\n\n")
    buf.write(f"image_width: {w}\nimage_height: {h}\n")
    for key, matrix, description in (
        ("K1", state.Kl, "Left camera intrinsic matrix"),
        ("D1", np.asarray(state.Dl).reshape(1, -1), "Left distortion coefficients"),
        ("K2", state.Kr, "Right camera intrinsic matrix"),
        ("D2", np.asarray(state.Dr).reshape(1, -1), "Right distortion coefficients"),
        ("R", state.R, "Rotation from LEFT to RIGHT camera"),
        (
            "T",
            np.asarray(state.T).reshape(3, 1) / 1000.0,
            "Translation from LEFT to RIGHT camera (METRES)",
        ),
    ):
        matrix = np.asarray(matrix, dtype=np.float64)
        buf.write(f"\n# {description}\n{key}: !!opencv-matrix\n")
        buf.write(f"  rows: {matrix.shape[0]}\n  cols: {matrix.shape[1]}\n")
        buf.write(f"  dt: d\n  data: [ {_flat(matrix)} ]\n")
    return buf.getvalue()


def build_camerainfo_yaml(state, side: str, cam_name: str, w: int, h: int, use_rect: bool) -> str:
    """Build ROS2 CameraInfo YAML string."""
    K = state.Kl if side == "left" else state.Kr
    D = state.Dl if side == "left" else state.Dr
    if use_rect and state.rectified:
        Rect = state.Rl if side == "left" else state.Rr
        P = state.Pl if side == "left" else state.Pr
    else:
        Rect = np.eye(3)
        P = np.hstack([K, np.zeros((3, 1))])
    nc = int(np.ravel(D).size)
    buf = io.StringIO()
    buf.write(f"image_width: {w}\n")
    buf.write(f"image_height: {h}\n")
    buf.write(f"camera_name: {cam_name}\n")
    buf.write("distortion_model: plumb_bob\n")
    buf.write(f"camera_matrix:\n  rows: 3\n  cols: 3\n  data: [{_flat(K)}]\n")
    buf.write(f"distortion_coefficients:\n  rows: 1\n  cols: {nc}\n  data: [{_flat(D)}]\n")
    buf.write(f"rectification_matrix:\n  rows: 3\n  cols: 3\n  data: [{_flat(Rect)}]\n")
    buf.write(f"projection_matrix:\n  rows: 3\n  cols: 4\n  data: [{_flat(P)}]\n")
    return buf.getvalue()


def build_orbslam_yaml(state, cam_type: str, scale: float) -> str:
    """Build ORB-SLAM3 stereo configuration YAML."""
    if not state.calibrated:
        return "Not calibrated."

    w = int(state.img_size[0] * scale)
    h = int(state.img_size[1] * scale)

    if cam_type == "PinHole":
        Kl, Dl = state.Kl.copy(), state.Dl.copy()
        Kr, Dr = state.Kr.copy(), state.Dr.copy()
        Kl[:2, :] *= scale
        Kr[:2, :] *= scale

        fx1, fy1, cx1, cy1 = Kl[0, 0], Kl[1, 1], Kl[0, 2], Kl[1, 2]
        fx2, fy2, cx2, cy2 = Kr[0, 0], Kr[1, 1], Kr[0, 2], Kr[1, 2]

        k1_1, k2_1, p1_1, p2_1, k3_1 = (
            Dl.flatten()[:5] if Dl is not None and len(Dl.flatten()) >= 5 else (0, 0, 0, 0, 0)
        )
        k1_2, k2_2, p1_2, p2_2, k3_2 = (
            Dr.flatten()[:5] if Dr is not None and len(Dr.flatten()) >= 5 else (0, 0, 0, 0, 0)
        )

        T_c1_c2 = np.eye(4)
        if state.R is not None:
            T_c1_c2[:3, :3] = state.R
            T_c1_c2[:3, 3] = state.T.flatten() / 1000.0
        b = (np.linalg.norm(state.T) / 1000.0) * fx1 if state.T is not None else 0.0
    else:
        if not state.rectified:
            return "Rectification not computed yet (go to Rectification tab and set Alpha)."

        Pl, Pr = state.Pl.copy(), state.Pr.copy()
        Pl[:2, :] *= scale
        Pr[:2, :] *= scale

        fx1, fy1, cx1, cy1 = Pl[0, 0], Pl[1, 1], Pl[0, 2], Pl[1, 2]
        fx2, fy2, cx2, cy2 = Pr[0, 0], Pr[1, 1], Pr[0, 2], Pr[1, 2]

        k1_1 = k2_1 = p1_1 = p2_1 = k3_1 = 0.0
        k1_2 = k2_2 = p1_2 = p2_2 = k3_2 = 0.0

        T_c1_c2 = np.eye(4)
        Tx = (Pr[0, 3] / Pr[0, 0]) / 1000.0 if Pr[0, 0] != 0 else 0.0
        T_c1_c2[0, 3] = Tx
        b = abs(Tx) * fx1

    return f"""%YAML:1.0
---
File.version: "1.0"

Camera.type: "{cam_type}"

# --- Câmera 1 ---
Camera1.fx: {_yaml_float(fx1)}
Camera1.fy: {_yaml_float(fy1)}
Camera1.cx: {_yaml_float(cx1)}
Camera1.cy: {_yaml_float(cy1)}
Camera1.k1: {_yaml_float(k1_1)}
Camera1.k2: {_yaml_float(k2_1)}
Camera1.k3: {_yaml_float(k3_1)}
Camera1.p1: {_yaml_float(p1_1)}
Camera1.p2: {_yaml_float(p2_1)}

# --- Câmera 2 ---
Camera2.fx: {_yaml_float(fx2)}
Camera2.fy: {_yaml_float(fy2)}
Camera2.cx: {_yaml_float(cx2)}
Camera2.cy: {_yaml_float(cy2)}
Camera2.k1: {_yaml_float(k1_2)}
Camera2.k2: {_yaml_float(k2_2)}
Camera2.k3: {_yaml_float(k3_2)}
Camera2.p1: {_yaml_float(p1_2)}
Camera2.p2: {_yaml_float(p2_2)}

Camera.width: {w}
Camera.height: {h}

Camera.fps: 30
Camera.RGB: 1

Stereo.ThDepth: 40.0
Stereo.b: {_yaml_float(b)}

Stereo.T_c1_c2: !!opencv-matrix
  rows: 4
  cols: 4
  dt: f
  data: [{_flat(T_c1_c2)}]

#--------------------------------------------------------------------------------------------
# ORB Parameters
#--------------------------------------------------------------------------------------------

ORBextractor.nFeatures: 1500
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

#--------------------------------------------------------------------------------------------
# Viewer Parameters
#--------------------------------------------------------------------------------------------
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""
