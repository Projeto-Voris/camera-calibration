"""Calibration pattern point-matching and 3D geometry helpers."""

import cv2
import numpy as np

ARUCO_DICTS: dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
    "DICT_APRILTAG_16h5": cv2.aruco.DICT_APRILTAG_16h5,
    "DICT_APRILTAG_25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "DICT_APRILTAG_36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def get_single_pts(board_type, c, i, board, squares, sq_len):
    if board_type == "Chessboard":
        cols, rows = squares
        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq_len
        return objp, c.reshape(-1, 2)
    if board_type == "ChArUco":
        bpts = board.getChessboardCorners()
        objp = bpts[i.flatten()]
        return objp, c.reshape(-1, 2)
    if board_type == "ArUco Grid":
        objp, imgp = board.matchImagePoints(c, i)
        if objp is not None and len(objp) > 0:
            return objp.reshape(-1, 3), imgp.reshape(-1, 2)
        return None, None
    raise ValueError(f"Unsupported board type: {board_type}")


def pattern_geometry(board_type, board, squares, sq_len):
    """Return the board perimeter and line segments in calibration coordinates."""
    cols, rows = squares
    if board_type == "ArUco Grid":
        markers = np.asarray(board.getObjPoints())
        x0, y0, _ = markers.min(axis=(0, 1))
        x1, y1, _ = markers.max(axis=(0, 1))
        segments = np.stack((markers, np.roll(markers, -1, axis=1)), axis=2).reshape(-1, 2, 3)
    else:
        start = -1 if board_type == "Chessboard" else 0
        xs = np.arange(start, cols + 1) * sq_len
        ys = np.arange(start, rows + 1) * sq_len
        x0, x1 = xs[0], xs[-1]
        y0, y1 = ys[0], ys[-1]
        segments = np.array(
            [[(x, y0, 0), (x, y1, 0)] for x in xs[1:-1]]
            + [[(x0, y, 0), (x1, y, 0)] for y in ys[1:-1]]
        ).reshape(-1, 2, 3)
    outline = np.array([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)])
    return outline, segments


def get_stereo_pts(board_type, cl, il, cr, ir, board, squares, sq_len):
    if board_type == "Chessboard":
        cols, rows = squares
        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq_len
        return objp, cl.reshape(-1, 2), cr.reshape(-1, 2)
    if board_type == "ChArUco":
        common = np.intersect1d(il.flatten(), ir.flatten())
        if len(common) < 4:
            return None, None, None
        ml = np.isin(il.flatten(), common)
        mr = np.isin(ir.flatten(), common)
        bpts = board.getChessboardCorners()
        objp = bpts[common]
        return objp, cl[ml].reshape(-1, 2), cr[mr].reshape(-1, 2)
    if board_type == "ArUco Grid":
        il_flat = il.flatten()
        ir_flat = ir.flatten()
        common = np.intersect1d(il_flat, ir_flat)
        if len(common) == 0:
            return None, None, None
        cl_filt = [cl[idx] for idx, v in enumerate(il_flat) if v in common]
        il_filt = np.array([v for v in il_flat if v in common], dtype=np.int32).reshape(-1, 1)
        cr_filt = [cr[idx] for idx, v in enumerate(ir_flat) if v in common]
        ir_filt = np.array([v for v in ir_flat if v in common], dtype=np.int32).reshape(-1, 1)
        sort_l = np.argsort(il_filt.flatten())
        sort_r = np.argsort(ir_filt.flatten())
        cl_filt = [cl_filt[idx] for idx in sort_l]
        il_filt = il_filt[sort_l]
        cr_filt = [cr_filt[idx] for idx in sort_r]
        ir_filt = ir_filt[sort_r]
        objp_l, imgp_l = board.matchImagePoints(cl_filt, il_filt)
        objp_r, imgp_r = board.matchImagePoints(cr_filt, ir_filt)
        if objp_l is not None and objp_r is not None and len(objp_l) > 0:
            return objp_l.reshape(-1, 3), imgp_l.reshape(-1, 2), imgp_r.reshape(-1, 2)
        return None, None, None
    raise ValueError(f"Unsupported board type: {board_type}")
