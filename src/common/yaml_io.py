"""Shared YAML readers and writers for OpenCV, ROS2, and project stereo formats."""

from pathlib import Path
import re

import numpy as np
import yaml


class CalibrationLoader(yaml.SafeLoader):
    """YAML SafeLoader extended with OpenCV matrix tag support."""


def _opencv_matrix(loader, node):
    value = loader.construct_mapping(node, deep=True)
    return np.asarray(value["data"], dtype=np.float64).reshape(value["rows"], value["cols"])


CalibrationLoader.add_constructor("tag:yaml.org,2002:opencv-matrix", _opencv_matrix)


def read_yaml(path) -> dict:
    """Load a YAML file, stripping optional OpenCV %YAML:1.0 headers."""
    text = re.sub(r"^%YAML:1\.0\s*", "", Path(path).read_text(encoding="utf-8-sig"))
    data = yaml.load(text, Loader=CalibrationLoader)
    if not isinstance(data, dict):
        raise ValueError("YAML must contain a mapping.")
    return data


def matrix(value, shape, name: str) -> np.ndarray:
    """Convert a list or OpenCV-style {data: [...]} dict into a finite array."""
    if isinstance(value, dict):
        value = value["data"]
    result = np.asarray(value, dtype=np.float64)
    if result.size != int(np.prod(shape)) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {int(np.prod(shape))} finite values.")
    return result.reshape(shape)


def load_stereo_calibration(path) -> dict:
    """Load stereo calibration parameters from OpenCV, project, or ROS-like YAML."""
    data = read_yaml(path)
    aliases = {
        "K1": ("K1", "camera_matrix_left", "M1"),
        "K2": ("K2", "camera_matrix_right", "M2"),
        "D1": ("D1", "dist_coeffs_left"),
        "D2": ("D2", "dist_coeffs_right"),
        "R": ("R",),
        "T": ("T",),
        "R1": ("R1", "rect_matrix_left", "rot_matrix_left"),
        "R2": ("R2", "rect_matrix_right", "rot_matrix_right"),
        "P1": ("P1", "proj_matrix_left"),
        "P2": ("P2", "proj_matrix_right"),
    }
    result = {}
    for key, names in aliases.items():
        for name in names:
            if name in data:
                value = data[name]
                if isinstance(value, dict):
                    value = np.asarray(value["data"]).reshape(value["rows"], value["cols"])
                result[key] = np.asarray(value, dtype=np.float64)
                if not np.isfinite(result[key]).all():
                    raise ValueError(f"{name} contains nonfinite values.")
                break

    for key in ("K1", "K2", "D1", "D2"):
        if key not in result:
            raise ValueError(f"Missing {key}; supported keys include {aliases[key]}.")
    for key in ("K1", "K2", "R", "R1", "R2"):
        if key in result and result[key].shape != (3, 3):
            raise ValueError(f"{key} must be 3 × 3.")
    for key in ("P1", "P2"):
        if key in result and result[key].shape != (3, 4):
            raise ValueError(f"{key} must be 3 × 4.")
    if "T" in result and (result["T"].size != 3 or np.linalg.norm(result["T"]) == 0):
        raise ValueError("T must contain three values and a nonzero stereo baseline.")
    for key in ("K1", "K2"):
        if result[key][0, 0] <= 0 or result[key][1, 1] <= 0:
            raise ValueError(f"{key} must have positive focal lengths.")
    for key in ("D1", "D2"):
        if result[key].size not in (4, 5, 8, 12, 14):
            raise ValueError(f"{key} has an unsupported distortion coefficient count.")
    for key in ("image_width", "image_height", "distortion_model"):
        if key in data:
            result[key] = data[key]
    return result


def load_project_stereo_params(yaml_path) -> dict:
    """Load project-format stereo YAML into left/right/stereo parameter dicts."""
    params = read_yaml(yaml_path)
    return {
        "left": {
            "kk": np.array(params["camera_matrix_left"], dtype=np.float64),
            "kc": np.array(params["dist_coeffs_left"], dtype=np.float64),
            "r": np.array(params["rot_matrix_left"], dtype=np.float64),
            "t": np.array(params["t_left"], dtype=np.float64),
        },
        "right": {
            "kk": np.array(params["camera_matrix_right"], dtype=np.float64),
            "kc": np.array(params["dist_coeffs_right"], dtype=np.float64),
            "r": np.array(params["rot_matrix_right"], dtype=np.float64),
            "t": np.array(params["t_right"], dtype=np.float64),
        },
        "stereo": {
            "R": np.array(params["R"], dtype=np.float64),
            "T": np.array(params["T"], dtype=np.float64),
        },
    }


def load_ros2_calibration(yaml_path):
    """Load single-camera ROS2 CameraInfo YAML into (K, D, R, P)."""
    calib_data = read_yaml(yaml_path)
    K = matrix(calib_data["camera_matrix"], (3, 3), "camera_matrix")
    D_raw = calib_data["distortion_coefficients"]
    if isinstance(D_raw, dict):
        D_raw = D_raw["data"]
    D = np.asarray(D_raw, dtype=np.float64)
    R = matrix(calib_data["rectification_matrix"], (3, 3), "rectification_matrix")
    P = matrix(calib_data["projection_matrix"], (3, 4), "projection_matrix")
    return K, D, R, P


def save_stereo_yaml(
    file_path,
    camera_matrix_left,
    dist_coeffs_left,
    rot_matrix_left,
    proj_matrix_left,
    camera_matrix_right,
    dist_coeffs_right,
    rot_matrix_right,
    proj_matrix_right,
    R,
    T,
) -> None:
    """Save rectified stereo camera parameters to a project-format YAML file."""
    data = {
        "camera_matrix_left": np.asarray(camera_matrix_left).tolist(),
        "dist_coeffs_left": np.asarray(dist_coeffs_left).tolist(),
        "proj_matrix_left": np.asarray(proj_matrix_left).tolist(),
        "rot_matrix_left": np.asarray(rot_matrix_left).tolist(),
        "camera_matrix_right": np.asarray(camera_matrix_right).tolist(),
        "dist_coeffs_right": np.asarray(dist_coeffs_right).tolist(),
        "rot_matrix_right": np.asarray(rot_matrix_right).tolist(),
        "proj_matrix_right": np.asarray(proj_matrix_right).tolist(),
        "R": np.asarray(R).tolist(),
        "T": np.asarray(T).tolist(),
    }
    with open(file_path, "w", encoding="utf-8") as file:
        yaml.dump(data, file)
