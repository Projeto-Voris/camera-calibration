"""Calibration data and state transitions shared by the stereo GUI tabs.

This module has no Qt dependency and can also be used by batch workflows.
"""

import os
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class CalibState:
    """Central data container shared by all GUI tabs."""

    def __init__(self):
        self.imgs_l: list = []
        self.imgs_r: list = []
        self.names_l: list = []
        self.names_r: list = []
        self.img_size: tuple = (0, 0)
        self.folder: str = ""

        # Board config
        self.board_type = "ChArUco"
        self.squares = (12, 9)
        self.sq_len = 30.0
        self.mk_len = 22.0
        self.dict_id = cv2.aruco.DICT_4X4_100
        self.board = None
        self.adict = None

        # Detection results — indexed by detection pair (0..N-1)
        self.det_cl: list = []  # charuco corners left
        self.det_il: list = []  # charuco ids left
        self.det_cr: list = []  # charuco corners right
        self.det_ir: list = []  # charuco ids right
        self.det_orig: list = []  # original image-pair indices

        # Intrinsic / stereo calibration
        self.Kl = self.Dl = self.Kr = self.Dr = None
        self.rv_l = self.tv_l = self.rv_r = self.tv_r = None
        self.R = self.T = self.E = self.F = None
        self.extrinsics = None
        self.errs_l: np.ndarray | None = None  # per detection pair
        self.errs_r: np.ndarray | None = None
        self.rms_l = self.rms_r = self.rms_s = None
        self.calibrated: bool = False

        # Rectification
        self.alpha: float = 0.0
        self.Rl = self.Rr = self.Pl = self.Pr = self.Q = None
        self.roi_l = self.roi_r = None
        self.rectified: bool = False

    def build_board(self):
        if self.board_type != "Chessboard":
            self.adict = cv2.aruco.getPredefinedDictionary(self.dict_id)
        else:
            self.adict = None

        if self.board_type == "ChArUco":
            self.board = cv2.aruco.CharucoBoard(
                size=self.squares,
                squareLength=self.sq_len,
                markerLength=self.mk_len,
                dictionary=self.adict,
            )
        elif self.board_type == "ArUco Grid":
            # For GridBoard, sq_len represents marker separation
            self.board = cv2.aruco.GridBoard(
                size=self.squares,
                markerLength=self.mk_len,
                markerSeparation=self.sq_len,
                dictionary=self.adict,
            )
        else:
            self.board = None

    def load_imgs(self, folder: str) -> int:
        self.folder = folder
        ld = os.path.join(folder, "left")
        rd = os.path.join(folder, "right")
        lf = sorted(f for f in os.listdir(ld) if Path(f).suffix.lower() in IMG_EXTS)
        rf = sorted(f for f in os.listdir(rd) if Path(f).suffix.lower() in IMG_EXTS)
        n = min(len(lf), len(rf))
        self.names_l = lf[:n]
        self.names_r = rf[:n]
        self.imgs_l = [cv2.imread(os.path.join(ld, f)) for f in self.names_l]
        self.imgs_r = [cv2.imread(os.path.join(rd, f)) for f in self.names_r]
        if self.imgs_l:
            h, w = self.imgs_l[0].shape[:2]
            self.img_size = (w, h)
        return n

    def apply_detection(self, det: dict):
        L, R = det["L"], det["R"]
        ld = {i: (c, ids) for i, c, ids in zip(L["idx"], L["corners"], L["ids"])}
        rd = {i: (c, ids) for i, c, ids in zip(R["idx"], R["corners"], R["ids"])}
        common = sorted(set(ld) & set(rd))
        self.det_orig = common
        self.det_cl = [ld[i][0] for i in common]
        self.det_il = [ld[i][1] for i in common]
        self.det_cr = [rd[i][0] for i in common]
        self.det_ir = [rd[i][1] for i in common]

    def apply_calib(self, res: dict):
        l = res["left"]
        r = res["right"]
        self.Kl, self.Dl = l["K"], l["D"]
        self.rv_l, self.tv_l, self.rms_l = l["rvecs"], l["tvecs"], l["rms"]
        self.Kr, self.Dr = r["K"], r["D"]
        self.rv_r, self.tv_r, self.rms_r = r["rvecs"], r["tvecs"], r["rms"]
        self.errs_l = res.get("errors_l")
        self.errs_r = res.get("errors_r")
        self.extrinsics = res.get("extrinsics")
        if "stereo" in res:
            s = res["stereo"]
            self.R, self.T, self.E, self.F, self.rms_s = (s["R"], s["T"], s["E"], s["F"], s["rms"])
        else:
            self.R = self.T = self.E = self.F = self.rms_s = None
        self.calibrated = True
        self.rectified = False

    def rectify(self, alpha: float) -> bool:
        if not self.calibrated or self.R is None:
            return False
        self.alpha = alpha
        (self.Rl, self.Rr, self.Pl, self.Pr, self.Q, self.roi_l, self.roi_r) = cv2.stereoRectify(
            self.Kl, self.Dl, self.Kr, self.Dr, self.img_size, self.R, self.T, alpha=alpha
        )
        self.rectified = True
        return True

    def get_rect_sample(self, pair_idx: int = 0):
        if not self.rectified or not self.det_orig:
            return None, None
        k = min(pair_idx, len(self.det_orig) - 1)
        orig = self.det_orig[k]
        il = self.imgs_l[orig]
        ir = self.imgs_r[orig]
        ml1, ml2 = cv2.initUndistortRectifyMap(
            self.Kl, self.Dl, self.Rl, self.Pl, self.img_size, cv2.CV_32FC1
        )
        mr1, mr2 = cv2.initUndistortRectifyMap(
            self.Kr, self.Dr, self.Rr, self.Pr, self.img_size, cv2.CV_32FC1
        )
        return (
            cv2.remap(il, ml1, ml2, cv2.INTER_LINEAR),
            cv2.remap(ir, mr1, mr2, cv2.INTER_LINEAR),
        )
