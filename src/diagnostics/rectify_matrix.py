"""Rectification previews and project-format YAML export."""

import cv2
import os
import argparse

from . import plotting
from ..common.yaml_io import load_project_stereo_params, save_stereo_yaml


def remap_rect_images(left, right, Kl, Dl, Rl, Pl, Kr, Dr, Rr, Pr):
    # Compute the undistortion and rectification transformation map
    map1x, map1y = cv2.initUndistortRectifyMap(
        Kl, Dl, Rl, Pl, (left.shape[1], left.shape[0]), cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        Kr, Dr, Rr, Pr, (right.shape[1], right.shape[0]), cv2.CV_32FC1
    )

    # Apply the rectification maps to the images
    rectified_left = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR)
    return rectified_left, rectified_right


def rectify_images(left, right, Kl, Dl, Kr, Dr, R, T, alpha_val=0):
    # Perform stereo rectification
    Rr1, Rr2, Pr1, Pr2, Q, ROI1, ROI2 = cv2.stereoRectify(
        Kl, Dl, Kr, Dr, (left.shape[1], left.shape[0]), R, T, alpha=alpha_val
    )
    return Rr1, Rr2, Pr1, Pr2, Q, ROI1, ROI2


def load_camera_params(yaml_file):
    """Return the historical matrix tuple from the shared project YAML reader."""
    params = load_project_stereo_params(yaml_file)
    left, right, stereo = params["left"], params["right"], params["stereo"]
    return (
        left["kk"],
        left["kc"],
        left["r"],
        left["t"],
        right["kk"],
        right["kc"],
        right["r"],
        right["t"],
        stereo["R"],
        stereo["T"],
    )


def save_camera_parameters_to_yaml(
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
):
    """
    Save stereo camera parameters to a YAML file.

    Parameters:
        file_path (str): Path to the YAML file.
        camera_matrix_left (np.ndarray): Intrinsic parameters of the left camera.
        dist_coeffs_left (np.ndarray): Distortion coefficients of the left camera.
        proj_matrix_left (np.ndarray): Projection matrix of the left camera.
        camera_matrix_right (np.ndarray): Intrinsic parameters of the right camera.
        dist_coeffs_right (np.ndarray): Distortion coefficients of the right camera.
        proj_matrix_right (np.ndarray): Projection matrix of the right camera.
        R (np.ndarray): Rotation matrix between the two cameras.
        T (np.ndarray): Translation vector between the two cameras.
    """
    save_stereo_yaml(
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
    )

    print(f"Camera parameters saved to {file_path}")


# Draw horizontal lines for visualization
def draw_rectification_lines(img, color=(0, 255, 0), n_lines=10):
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h = img.shape[0]
    step = h // (n_lines + 1)
    for i in range(1, n_lines + 1):
        y = i * step
        cv2.line(img_color, (0, y), (img.shape[1], y), color, 1)
    return img_color


def main():
    parser = argparse.ArgumentParser(description="Review rectification of a stereo capture.")
    parser.add_argument("folder", help="Capture folder containing left/ and right/")
    parser.add_argument("calibration", help="Stereo calibration YAML")
    args = parser.parse_args()
    path, yaml_file = args.folder, args.calibration
    left_images = sorted(os.listdir(os.path.join(path, "left")))
    right_images = sorted(os.listdir(os.path.join(path, "right")))
    alpha = 0  # value of rectify map (0 - used ROI that are similar, 1 - uses all image)

    left_image = cv2.imread(os.path.join(path, "left", left_images[0]), 0)
    right_image = cv2.imread(os.path.join(path, "right", right_images[0]), 0)

    Kl, Dl, Rl, Pl, Kr, Dr, Rr, Pr, R, T = load_camera_params(yaml_file=yaml_file)
    Rr1, Rr2, Pr1, Pr2, Q, ROI1, ROI2 = rectify_images(
        left_image, right_image, Kl=Kl, Dl=Dl, Kr=Kr, Dr=Dr, R=R, T=T, alpha_val=alpha
    )

    rect_l, rect_r = remap_rect_images(
        left_image, right_image, Kl=Kl, Dl=Dl, Rl=Rr1, Pl=Pr1, Kr=Kr, Dr=Dr, Rr=Rr2, Pr=Pr2
    )

    rect_l_lines = draw_rectification_lines(rect_l)
    rect_r_lines = draw_rectification_lines(rect_r)

    # Show images with lines
    plotting.show_stereo_images_named(
        rect_l_lines, rect_r_lines, name="Rectified images with lines"
    )

    rect_yaml_file = yaml_file.split(".yaml")[0] + "_rect_" + str(alpha) + ".yaml"

    save_camera_parameters_to_yaml(
        rect_yaml_file,
        camera_matrix_left=Kl,
        camera_matrix_right=Kr,
        dist_coeffs_left=Dl,
        dist_coeffs_right=Dr,
        rot_matrix_left=Rr1,
        rot_matrix_right=Rr2,
        proj_matrix_left=Pr1,
        proj_matrix_right=Pr2,
        R=R,
        T=T,
    )

    # plotting.show_stereo_images(rect_l, rect_r, name='Rectified images')


if __name__ == "__main__":
    main()
    cv2.destroyAllWindows()
