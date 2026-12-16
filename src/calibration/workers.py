"""Qt workers for pattern detection and calibration outside the GUI thread."""

import traceback as _tb

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from .pattern_utils import get_single_pts, get_stereo_pts, pattern_geometry


class DetectWorker(QThread):
    sig_progress = pyqtSignal(int, str)
    sig_done = pyqtSignal(dict)
    sig_error = pyqtSignal(str)

    def __init__(self, imgs_l, imgs_r, state, parent=None):
        super().__init__(parent)
        self.imgs_l, self.imgs_r = imgs_l, imgs_r
        self.board_type = state.board_type
        self.board = state.board
        self.adict = state.adict
        self.squares = state.squares

    def run(self):
        try:
            L = {"corners": [], "ids": [], "idx": []}
            R = {"corners": [], "ids": [], "idx": []}
            n = len(self.imgs_l)
            for i, (il, ir) in enumerate(zip(self.imgs_l, self.imgs_r)):
                self.sig_progress.emit(int((i + 1) / n * 100), f"Detecting pair {i+1}/{n}")
                for img, store in ((il, L), (ir, R)):
                    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                    if self.board_type == "Chessboard":
                        ok, corners = cv2.findChessboardCorners(gray, self.squares, None)
                        if ok:
                            corners = cv2.cornerSubPix(
                                gray,
                                corners,
                                (11, 11),
                                (-1, -1),
                                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
                            )
                            store["corners"].append(corners)
                            store["ids"].append(
                                np.arange(len(corners), dtype=np.int32).reshape(-1, 1)
                            )
                            store["idx"].append(i)

                    elif self.board_type == "ChArUco":
                        mc, mi, _ = cv2.aruco.detectMarkers(gray, self.adict)
                        if mi is not None and len(mi) > 0:
                            ok, cc, ci = cv2.aruco.interpolateCornersCharuco(
                                mc, mi, gray, self.board
                            )
                            if ok and cc is not None and len(cc) >= 4:
                                store["corners"].append(cc.astype(np.float32))
                                store["ids"].append(ci.astype(np.int32))
                                store["idx"].append(i)

                    elif self.board_type == "ArUco Grid":
                        mc, mi, _ = cv2.aruco.detectMarkers(gray, self.adict)
                        if mi is not None and len(mi) > 0:
                            store["corners"].append(mc)
                            store["ids"].append(mi.astype(np.int32))
                            store["idx"].append(i)

            self.sig_done.emit({"L": L, "R": R})
        except Exception:
            self.sig_error.emit(_tb.format_exc())


class CalibWorker(QThread):
    sig_status = pyqtSignal(str)
    sig_done = pyqtSignal(dict)
    sig_error = pyqtSignal(str)

    def __init__(
        self,
        sel_cl,
        sel_il,
        sel_cr,
        sel_ir,
        all_cl,
        all_il,
        all_cr,
        all_ir,
        img_size,
        state,
        pair_labels,
        parent=None,
    ):
        super().__init__(parent)
        self.sel_cl, self.sel_il = sel_cl, sel_il
        self.sel_cr, self.sel_ir = sel_cr, sel_ir
        self.all_cl, self.all_il = all_cl, all_il
        self.all_cr, self.all_ir = all_cr, all_ir
        self.img_size = img_size
        self.board_type = state.board_type
        self.board = state.board
        self.squares = state.squares
        self.sq_len = state.sq_len
        self.pair_labels = pair_labels

        # Keep track of prior intrinsics if we are re-calibrating
        self.Kl_guess = state.Kl.copy() if state.calibrated and state.Kl is not None else None
        self.Dl_guess = state.Dl.copy() if state.calibrated and state.Dl is not None else None
        self.Kr_guess = state.Kr.copy() if state.calibrated and state.Kr is not None else None
        self.Dr_guess = state.Dr.copy() if state.calibrated and state.Dr is not None else None

    def _calib_single(self, clist, ilist, K_guess=None, D_guess=None):
        import cv2

        obj_pts, img_pts = [], []
        fitted = []
        for idx, (c, i) in enumerate(zip(clist, ilist)):
            o, p = get_single_pts(self.board_type, c, i, self.board, self.squares, self.sq_len)
            if o is not None and len(o) >= 4:
                obj_pts.append(o.astype(np.float32))
                img_pts.append(p.astype(np.float32))
                fitted.append(idx)
        if not obj_pts:
            raise ValueError("No valid points for calibration")

        flags = 0
        if K_guess is not None and D_guess is not None:
            flags |= cv2.CALIB_USE_INTRINSIC_GUESS
            K_in = K_guess.copy()
            D_in = D_guess.copy()
        else:
            K_in = None
            D_in = None

        result = cv2.calibrateCamera(obj_pts, img_pts, self.img_size, K_in, D_in, flags=flags)
        return (*result, fitted)

    def run(self):
        try:
            res = {}

            self.sig_status.emit("Calibrating left camera…")
            rms_l, Kl, Dl, rvl, tvl, fitted_l = self._calib_single(
                self.sel_cl, self.sel_il, self.Kl_guess, self.Dl_guess
            )
            res["left"] = {"K": Kl, "D": Dl, "rvecs": rvl, "tvecs": tvl, "rms": rms_l}

            self.sig_status.emit("Calibrating right camera…")
            rms_r, Kr, Dr, rvr, tvr, _ = self._calib_single(
                self.sel_cr, self.sel_ir, self.Kr_guess, self.Dr_guess
            )
            res["right"] = {"K": Kr, "D": Dr, "rvecs": rvr, "tvecs": tvr, "rms": rms_r}

            self.sig_status.emit("Computing reprojection errors for all images…")
            res["errors_l"] = self._errors_all(self.all_cl, self.all_il, Kl, Dl)
            res["errors_r"] = self._errors_all(self.all_cr, self.all_ir, Kr, Dr)

            self.sig_status.emit("Stereo calibration…")
            obj_pts, pts_l, pts_r = self._match_stereo()
            if obj_pts:
                rms_s, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
                    obj_pts,
                    pts_l,
                    pts_r,
                    Kl,
                    Dl,
                    Kr,
                    Dr,
                    self.img_size,
                    flags=cv2.CALIB_FIX_INTRINSIC,
                )
                res["stereo"] = {"R": R, "T": T, "E": E, "F": F, "rms": rms_s}

            outline, segments = pattern_geometry(
                self.board_type, self.board, self.squares, self.sq_len
            )
            res["extrinsics"] = {
                "outline": outline,
                "segments": segments,
                "poses": [
                    (self.pair_labels[idx], cv2.Rodrigues(rv)[0], tv.reshape(3))
                    for idx, rv, tv in zip(fitted_l, rvl, tvl)
                ],
            }
            self.sig_done.emit(res)
        except Exception:
            self.sig_error.emit(_tb.format_exc())

    def _errors_all(self, all_c, all_i, K, D) -> np.ndarray:
        errs = []
        for c, i in zip(all_c, all_i):
            obj, img = get_single_pts(self.board_type, c, i, self.board, self.squares, self.sq_len)
            if obj is None or len(obj) < 4:
                errs.append(np.nan)
                continue
            ok, rv, tv = cv2.solvePnP(
                obj.astype(np.float64), img.astype(np.float64), K, D, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not ok:
                errs.append(np.nan)
                continue
            proj, _ = cv2.projectPoints(obj.astype(np.float64), rv, tv, K, D)
            errs.append(
                float(np.mean(np.linalg.norm(img.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)))
            )
        return np.array(errs)

    def _match_stereo(self):
        obj_pts, pts_l, pts_r = [], [], []
        for cl, il, cr, ir in zip(self.sel_cl, self.sel_il, self.sel_cr, self.sel_ir):
            o, pl, pr = get_stereo_pts(
                self.board_type, cl, il, cr, ir, self.board, self.squares, self.sq_len
            )
            if o is not None and len(o) >= 4:
                obj_pts.append(o.astype(np.float32))
                pts_l.append(pl.astype(np.float32))
                pts_r.append(pr.astype(np.float32))
        return obj_pts, pts_l, pts_r
