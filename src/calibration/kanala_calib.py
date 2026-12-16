"""Omnidirectional (Kannala-Brandt / Mei) stereo camera calibration."""

import argparse
import glob
import os

import cv2
import numpy as np


def calibrate_omnidir_stereo(
    left_glob: str,
    right_glob: str,
    checkerboard: tuple[int, int] = (15, 10),
    square_size: float = 0.25,
):
    """Run cv2.omnidir.stereoCalibrate on paired checkerboard images."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = np.zeros((checkerboard[0] * checkerboard[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : checkerboard[0], 0 : checkerboard[1]].T.reshape(-1, 2) * square_size

    images_left = sorted(glob.glob(left_glob))
    images_right = sorted(glob.glob(right_glob))
    if not images_left or len(images_left) != len(images_right):
        raise ValueError(
            f"Mismatched or empty image pairs: {len(images_left)} left, {len(images_right)} right"
        )

    objpoints, imgpoints_left, imgpoints_right = [], [], []
    image_size = None

    for img_left_path, img_right_path in zip(images_left, images_right):
        gray_left = cv2.imread(img_left_path, cv2.IMREAD_GRAYSCALE)
        gray_right = cv2.imread(img_right_path, cv2.IMREAD_GRAYSCALE)
        if gray_left is None or gray_right is None:
            continue
        if image_size is None:
            image_size = (int(gray_left.shape[1]), int(gray_left.shape[0]))

        ret_l, corners_l = cv2.findChessboardCorners(gray_left, checkerboard, None)
        ret_r, corners_r = cv2.findChessboardCorners(gray_right, checkerboard, None)
        if ret_l and ret_r:
            objpoints.append(objp.reshape(-1, 1, 3).astype(np.float32))
            imgpoints_left.append(
                cv2.cornerSubPix(gray_left, corners_l, (11, 11), (-1, -1), criteria).astype(
                    np.float32
                )
            )
            imgpoints_right.append(
                cv2.cornerSubPix(gray_right, corners_r, (11, 11), (-1, -1), criteria).astype(
                    np.float32
                )
            )

    if not objpoints:
        raise RuntimeError("No valid stereo checkerboard pairs detected.")

    flags = cv2.omnidir.CALIB_FIX_K1 | cv2.omnidir.CALIB_FIX_K2
    K1 = np.eye(3, dtype=np.float64)
    D1 = np.zeros((4, 1), dtype=np.float64)
    xi1 = np.array([0.0], dtype=np.float64)
    K2 = np.eye(3, dtype=np.float64)
    D2 = np.zeros((4, 1), dtype=np.float64)
    xi2 = np.array([0.0], dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    t = np.zeros((3, 1), dtype=np.float64)

    rms, K1, xi1, D1, K2, xi2, D2, R, t, _, _, _ = cv2.omnidir.stereoCalibrate(
        objectPoints=objpoints,
        imagePoints1=imgpoints_left,
        imagePoints2=imgpoints_right,
        imageSize1=image_size,
        imageSize2=image_size,
        K1=K1,
        xi1=xi1,
        D1=D1,
        K2=K2,
        xi2=xi2,
        D2=D2,
        flags=flags,
        criteria=criteria,
    )
    return dict(rms=rms, K1=K1, xi1=xi1, D1=D1, K2=K2, xi2=xi2, D2=D2, R=R, T=t)


def main():
    parser = argparse.ArgumentParser(description="Omnidirectional stereo calibration.")
    parser.add_argument("folder", help="Folder containing left/ and right/ PNG images")
    parser.add_argument("--cols", type=int, default=15)
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--square-size", type=float, default=0.25)
    args = parser.parse_args()

    result = calibrate_omnidir_stereo(
        os.path.join(args.folder, "left", "*.png"),
        os.path.join(args.folder, "right", "*.png"),
        checkerboard=(args.cols, args.rows),
        square_size=args.square_size,
    )
    for key, val in result.items():
        print(f"{key}:\n{val}")


if __name__ == "__main__":
    main()
