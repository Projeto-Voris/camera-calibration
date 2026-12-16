"""Extrinsic pose estimation using ChArUco boards and shared SE(3) averaging."""

import cv2
import numpy as np

from ..common.transforms import (
    average_transform_quaternion,
    average_transform_svd,
    calculate_relative_pose,
    filter_translations_mad,
)


class ExtrinsicCalib:
    def __init__(
        self, marker_ids=None, marker_size=100, dpi=600, aruco_dict=cv2.aruco.DICT_5X5_100
    ):
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict)
        if self.aruco_dict is None:
            raise ValueError("Erro ao carregar o dicionário ArUco.")

        self.marker_ids = list(range(50)) if marker_ids is None else marker_ids
        self.marker_size = marker_size
        self.dpi = dpi

        square_len = marker_size if isinstance(marker_size, (int, float)) else float(marker_size[0])
        marker_len = marker_size if isinstance(marker_size, (int, float)) else float(marker_size[1])
        self.charuco_board = cv2.aruco.CharucoBoard(
            size=(12, 8),
            squareLength=square_len,
            markerLength=marker_len,
            dictionary=self.aruco_dict,
        )
        self.camera_params = {}

    def set_camera_params(self, camera, kk, kc):
        """Set intrinsic matrix (kk) and distortion coefficients (kc) for a camera."""
        self.camera_params[camera] = {
            "kk": np.array(kk, dtype=np.float64),
            "kc": np.array(kc, dtype=np.float64),
        }

    def detect_charuco_board(self, image):
        if image is None:
            return None, None

        gray_image = image
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) != 2:
            return None, None

        corners, ids, _ = cv2.aruco.detectMarkers(gray_image, self.aruco_dict)
        if ids is None or len(ids) == 0:
            return None, None

        _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            markerCorners=corners,
            markerIds=ids,
            image=gray_image,
            board=self.charuco_board,
        )
        return charuco_corners, charuco_ids

    def match_charuco_points(self, charuco_corners, charuco_ids):
        """Match detected ChArUco corners with 3D board coordinates."""
        if (
            charuco_corners is None
            or charuco_ids is None
            or len(charuco_corners) == 0
            or len(charuco_ids) == 0
        ):
            return None, None

        obj_points, img_points = self.charuco_board.matchImagePoints(
            detectedCorners=charuco_corners,
            detectedIds=charuco_ids,
        )
        return obj_points, img_points

    def pose_estimation_charuco(self, camera, obj_points, img_points):
        if camera not in self.camera_params:
            print(f"Erro: Parâmetros intrínsecos não definidos para a câmera {camera}.")
            return None
        if obj_points is None or img_points is None or len(obj_points) < 4 or len(img_points) < 4:
            return None

        kk = self.camera_params[camera]["kk"]
        kc = self.camera_params[camera]["kc"]
        success, rvec, tvec = cv2.solvePnP(
            objectPoints=obj_points,
            imagePoints=img_points,
            cameraMatrix=kk,
            distCoeffs=kc,
            flags=cv2.SOLVEPNP_IPPE,
        )
        if not success:
            return None

        T = np.eye(4)
        R_mat, _ = cv2.Rodrigues(rvec)
        T[:3, :3] = R_mat
        T[:3, 3] = tvec.flatten()
        return T

    def calculate_relative_pose(self, T_0_2, T_1_2):
        return calculate_relative_pose(T_0_2, T_1_2)

    def filter_images_by_precision(self, transformations, mad_multiplier=3.0):
        return filter_translations_mad(transformations, mad_multiplier=mad_multiplier)

    def average_transform_svd(self, transform_list: list) -> np.ndarray:
        return average_transform_svd(transform_list)

    def average_transform_quaternion(self, transform_list: list) -> np.ndarray:
        return average_transform_quaternion(transform_list)
