"""Shared SE(3) rigid-body transform averaging, relative pose, and MAD filtering."""

from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation


def calculate_relative_pose(T_0_2: np.ndarray, T_1_2: np.ndarray) -> np.ndarray | None:
    """Return T_0_1 = T_0_2 @ inv(T_1_2) for two 4x4 homogeneous transforms."""
    if T_0_2 is None or T_1_2 is None:
        return None
    try:
        return T_0_2 @ np.linalg.inv(T_1_2)
    except np.linalg.LinAlgError:
        return None


def average_transform_svd(transform_list: Sequence[np.ndarray]) -> np.ndarray:
    """Average 4x4 homogeneous transforms using SVD for SO(3) rotation and mean translation."""
    if len(transform_list) == 0:
        raise ValueError("No transforms provided.")

    M = np.zeros((3, 3), dtype=np.float64)
    t_sum = np.zeros(3, dtype=np.float64)
    for T_i in transform_list:
        M += T_i[:3, :3]
        t_sum += T_i[:3, 3]
    M /= len(transform_list)

    U, _, Vt = np.linalg.svd(M)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt

    T_avg = np.eye(4, dtype=np.float64)
    T_avg[:3, :3] = R_avg
    T_avg[:3, 3] = t_sum / len(transform_list)
    return T_avg


def average_transform_quaternion(transform_list: Sequence[np.ndarray]) -> np.ndarray:
    """Average 4x4 homogeneous transforms using antipodal-aligned quaternion mean and mean translation."""
    if len(transform_list) == 0:
        raise ValueError("No transforms provided.")

    quats = []
    t_sum = np.zeros(3, dtype=np.float64)
    for T_i in transform_list:
        q = Rotation.from_matrix(T_i[:3, :3]).as_quat()
        if quats and np.dot(quats[0], q) < 0:
            q = -q
        quats.append(q)
        t_sum += T_i[:3, 3]

    q_mean = np.mean(quats, axis=0)
    q_mean /= np.linalg.norm(q_mean)

    T_avg = np.eye(4, dtype=np.float64)
    T_avg[:3, :3] = Rotation.from_quat(q_mean).as_matrix()
    T_avg[:3, 3] = t_sum / len(transform_list)
    return T_avg


def filter_translations_mad(transformations, mad_multiplier: float = 3.0) -> list[int]:
    """Filter Nx3 translation vectors by per-axis Median Absolute Deviation (MAD)."""
    if not isinstance(transformations, (list, tuple, np.ndarray)) or len(transformations) == 0:
        return []

    translations_np = np.asarray(transformations, dtype=np.float64)
    if translations_np.ndim == 1:
        translations_np = translations_np.reshape(1, -1)

    if translations_np.shape[0] <= 2:
        return list(range(translations_np.shape[0]))

    num_translations, num_axes = translations_np.shape
    if num_axes != 3:
        raise ValueError(
            f"Transformations should be an Nx3 array, but got shape {translations_np.shape}."
        )

    valid_mask = np.ones(num_translations, dtype=bool)
    for axis_idx in range(num_axes):
        axis_data = translations_np[:, axis_idx]
        median_val = np.median(axis_data)
        abs_deviations = np.abs(axis_data - median_val)
        mad_val = np.median(abs_deviations)

        if mad_val < 1e-9:
            axis_mask = abs_deviations <= 1e-9
        else:
            axis_mask = abs_deviations <= (mad_multiplier * mad_val)

        valid_mask &= axis_mask

    return np.where(valid_mask)[0].tolist()
