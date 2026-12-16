"""Compute and average relative poses from saved 4x4 transformation files."""

from collections import deque
import os

import numpy as np

from ..common.transforms import (
    average_transform_quaternion,
    average_transform_svd,
    calculate_relative_pose,
)
from ..common.yaml_io import load_project_stereo_params

np.set_printoptions(precision=3, suppress=True, linewidth=120)


class ExtrinsicTransform:
    def __init__(self, yaml_path_1: str, yaml_path_2: str):
        self.active = self.read_yaml_file(yaml_path_1)
        self.passive = self.read_yaml_file(yaml_path_2)

    def read_yaml_file(self, yaml_file: str) -> dict:
        return load_project_stereo_params(yaml_file)

    def read_transforms(self, transform_file: str) -> deque:
        """Read multiple 4x4 comma-separated transformation matrices separated by blank lines."""
        if not os.path.exists(transform_file):
            raise FileNotFoundError(f"Transform file {transform_file} does not exist.")

        matrices = deque()
        with open(transform_file, "r", encoding="utf-8") as f:
            lines = []
            for line in f:
                if line.strip() == "":
                    if lines:
                        matrix = np.loadtxt(lines, delimiter=",")
                        if matrix.shape != (4, 4):
                            raise ValueError("Each transform matrix must be a 4x4 matrix.")
                        matrices.append(matrix)
                        lines = []
                else:
                    lines.append(line)
            if lines:
                matrix = np.loadtxt(lines, delimiter=",")
                if matrix.shape != (4, 4):
                    raise ValueError("Each transform matrix must be a 4x4 matrix.")
                matrices.append(matrix)
        return matrices

    def calculate_relative_pose(self, T_0_2, T_1_2):
        if T_0_2 is None or T_1_2 is None:
            return None
        if len(T_0_2) != len(T_1_2):
            raise ValueError("List of Transformation matrices must have the same dimensions.")

        T01 = deque()
        for T02, T12 in zip(T_0_2, T_1_2):
            if T02.shape != (4, 4) or T12.shape != (4, 4):
                raise ValueError("Each transformation matrix must be a 4x4 matrix.")
            rel = calculate_relative_pose(T02, T12)
            if rel is None:
                print("Erro: Singularidade ao inverter matriz de transformação.")
            else:
                T01.append(rel)
        return T01

    def average_transform_svd(self, transform_list: list) -> np.ndarray:
        return average_transform_svd(transform_list)

    def average_transform_quaternion(self, transform_list: list) -> np.ndarray:
        return average_transform_quaternion(transform_list)


def main():
    active = "./cfg/system2.yaml"
    passive = "./cfg/system1.yaml"
    transform_path = "./data/20251211"
    transform_files = sorted(os.listdir(transform_path))
    transform = ExtrinsicTransform(active, passive)
    transform_list = {
        "active": {"cam1": deque(), "cam2": deque()},
        "passive": {"cam1": deque(), "cam2": deque()},
        "fpv": {"cam": deque()},
    }
    for file in transform_files:
        if file.endswith(".txt"):
            system = file.split("_")[1]
            cam = file.split("_")[2].split(".")[0]
            transform_list[system][cam] = transform.read_transforms(
                os.path.join(transform_path, file)
            )

    for label, left_seq, right_seq in (
        (
            "Passive Left-Right",
            transform_list["passive"]["cam1"],
            transform_list["passive"]["cam2"],
        ),
        ("FPV-Passive Left", transform_list["fpv"]["cam"], transform_list["passive"]["cam1"]),
        ("FPV-Passive Right", transform_list["fpv"]["cam"], transform_list["passive"]["cam2"]),
    ):
        rel = transform.calculate_relative_pose(left_seq, right_seq)
        T_avg_svd = transform.average_transform_svd(rel)
        print(f"Average Transform SVD {label}:\n{T_avg_svd}")
        print(f"Average translate vector SVD {label}:\n{T_avg_svd[:3, 3]}")
        print("-" * 50)


if __name__ == "__main__":
    main()
