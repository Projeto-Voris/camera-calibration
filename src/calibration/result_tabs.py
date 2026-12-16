"""Stereo calibration GUI: result tabs."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QGridLayout,
    QWidget,
)

from ..common.image_utils import draw_epipolar_lines
from ..common.qt_utils import np2pixmap
from .state import CalibState
from .yaml_export import (
    build_camerainfo_yaml,
    build_custom_yaml,
    build_orbslam_yaml,
    build_passive_stereo_yaml,
)


def fmt_mat(m) -> str:
    if m is None:
        return "N/A"
    return "\n".join("  [" + ", ".join(f"{v:.8g}" for v in row) + "]" for row in np.atleast_2d(m))


def fmt_vec(v) -> str:
    if v is None:
        return "N/A"
    return "[" + ", ".join(f"{x:.8g}" for x in np.ravel(v)) + "]"


class ResultsTab(QWidget):
    def __init__(self, state: CalibState):
        super().__init__()
        self.state = state
        self._build()

    def _te(self, h=90) -> QTextEdit:
        te = QTextEdit()
        te.setReadOnly(True)
        te.setFont(QFont("Monospace", 9))
        te.setFixedHeight(h)
        return te

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        self.lbl_rms = QLabel("No calibration yet.")
        self.lbl_rms.setFont(QFont("Monospace", 10))
        self.lbl_rms.setAlignment(Qt.AlignCenter)
        root.addWidget(self.lbl_rms)

        spl = QSplitter(Qt.Horizontal)

        gl = QGroupBox("Left Camera")
        vl = QVBoxLayout(gl)
        vl.addWidget(QLabel("K — camera matrix"))
        self.te_Kl = self._te()
        vl.addWidget(self.te_Kl)
        vl.addWidget(QLabel("D — distortion"))
        self.te_Dl = self._te(50)
        vl.addWidget(self.te_Dl)
        vl.addWidget(QLabel("rot_matrix  (camera → 1st pattern)"))
        self.te_Rl = self._te()
        vl.addWidget(self.te_Rl)
        vl.addWidget(QLabel("t_left  (camera → 1st pattern)"))
        self.te_tl = self._te(50)
        vl.addWidget(self.te_tl)
        spl.addWidget(gl)

        gr = QGroupBox("Right Camera")
        vr = QVBoxLayout(gr)
        vr.addWidget(QLabel("K — camera matrix"))
        self.te_Kr = self._te()
        vr.addWidget(self.te_Kr)
        vr.addWidget(QLabel("D — distortion"))
        self.te_Dr = self._te(50)
        vr.addWidget(self.te_Dr)
        vr.addWidget(QLabel("rot_matrix  (camera → 1st pattern)"))
        self.te_Rr = self._te()
        vr.addWidget(self.te_Rr)
        vr.addWidget(QLabel("t_right  (camera → 1st pattern)"))
        self.te_tr = self._te(50)
        vr.addWidget(self.te_tr)
        spl.addWidget(gr)
        root.addWidget(spl, 1)

        gs = QGroupBox("Stereo Parameters")
        hs = QHBoxLayout(gs)
        vR = QVBoxLayout()
        vR.addWidget(QLabel("R — stereo rotation"))
        self.te_R = self._te()
        vR.addWidget(self.te_R)
        vT = QVBoxLayout()
        vT.addWidget(QLabel("T — stereo translation"))
        self.te_T = self._te(50)
        vT.addWidget(self.te_T)
        hs.addLayout(vR)
        hs.addLayout(vT)
        root.addWidget(gs)

        ge = QGroupBox("Per-Image Reprojection Errors")
        ve = QVBoxLayout(ge)
        self.etable = QTableWidget(0, 4)
        self.etable.setHorizontalHeaderLabels(
            ["Det.#", "Orig.#", "Left Err (px)", "Right Err (px)"]
        )
        self.etable.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.etable.setMaximumHeight(180)
        ve.addWidget(self.etable)
        root.addWidget(ge)

    def refresh(self):
        s = self.state
        if not s.calibrated:
            return
        rms = f"RMS —  Left: {s.rms_l:.4f} px    Right: {s.rms_r:.4f} px"
        if s.rms_s:
            rms += f"    Stereo: {s.rms_s:.4f} px"
        self.lbl_rms.setText(rms)

        Rl_m, _ = cv2.Rodrigues(s.rv_l[0])
        Rr_m, _ = cv2.Rodrigues(s.rv_r[0])
        self.te_Kl.setText(fmt_mat(s.Kl))
        self.te_Dl.setText(fmt_vec(s.Dl))
        self.te_Rl.setText(fmt_mat(Rl_m))
        self.te_tl.setText(fmt_vec(s.tv_l[0]))
        self.te_Kr.setText(fmt_mat(s.Kr))
        self.te_Dr.setText(fmt_vec(s.Dr))
        self.te_Rr.setText(fmt_mat(Rr_m))
        self.te_tr.setText(fmt_vec(s.tv_r[0]))
        self.te_R.setText(fmt_mat(s.R) if s.R is not None else "N/A")
        self.te_T.setText(fmt_vec(s.T) if s.T is not None else "N/A")

        n = len(s.det_orig)
        self.etable.setRowCount(n)
        el = s.errs_l
        er = s.errs_r
        for i in range(n):
            orig = s.det_orig[i]
            e_l = float(el[i]) if el is not None and i < len(el) and not np.isnan(el[i]) else np.nan
            e_r = float(er[i]) if er is not None and i < len(er) and not np.isnan(er[i]) else np.nan
            for col, val in enumerate(
                [
                    str(i),
                    str(orig),
                    f"{e_l:.4f}" if not np.isnan(e_l) else "N/A",
                    f"{e_r:.4f}" if not np.isnan(e_r) else "N/A",
                ]
            ):
                self.etable.setItem(i, col, QTableWidgetItem(val))
            if not np.isnan(e_l) and not np.isnan(e_r):
                mx = max(e_l, e_r)
                c = QColor("#ffcdd2" if mx > 1.5 else "#fff9c4" if mx > 0.8 else "#c8e6c9")
                for col in range(4):
                    it = self.etable.item(i, col)
                    if it:
                        it.setBackground(QBrush(c))


class RectTab(QWidget):
    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._sample = 0
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # Alpha
        ac = QHBoxLayout()
        ac.addWidget(QLabel("Alpha:"))
        self.cb_alpha = QComboBox()
        self.cb_alpha.addItems(
            ["-1.0 (Default scaling)", "0.0 (Crop invalid pixels)", "1.0 (Preserve all pixels)"]
        )
        self.cb_alpha.setCurrentIndex(1)  # Default to 0.0
        ac.addWidget(self.cb_alpha)
        ac.addSpacing(16)
        self.btn_rect = QPushButton("⟳  Compute Rectification")
        self.btn_rect.setFixedHeight(34)
        self.btn_rect.clicked.connect(self._compute)
        ac.addWidget(self.btn_rect)
        ac.addStretch()
        root.addLayout(ac)

        # Sample nav
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Prev")
        self.btn_prev.clicked.connect(self._prev)
        self.btn_next = QPushButton("Next ▶")
        self.btn_next.clicked.connect(self._next)
        self.lbl_samp = QLabel("—")
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.lbl_samp)
        nav.addWidget(self.btn_next)
        nav.addStretch()
        root.addLayout(nav)

        # Preview
        spl = QSplitter(Qt.Horizontal)
        self.lbl_L = self._preview_lbl("Left  (not computed)")
        self.lbl_R = self._preview_lbl("Right (not computed)")
        spl.addWidget(self.lbl_L)
        spl.addWidget(self.lbl_R)
        root.addWidget(spl, 1)

        self.lbl_roi = QLabel("ROI: —")
        self.lbl_roi.setStyleSheet("font-size: 11px;")
        root.addWidget(self.lbl_roi)

    def _preview_lbl(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setMinimumSize(400, 280)
        lbl.setStyleSheet("background: #111; color: #555; font-size: 13px;")
        lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        return lbl

    def _compute(self):
        if not self.state.calibrated:
            QMessageBox.warning(self, "Not calibrated", "Run calibration first.")
            return

        idx = self.cb_alpha.currentIndex()
        if idx == 0:
            alpha = -1.0
        elif idx == 1:
            alpha = 0.0
        else:
            alpha = 1.0

        if self.state.rectify(alpha):
            self._show()
            self.status(f"Rectification computed  (α = {alpha:.1f})")
        else:
            QMessageBox.warning(
                self, "Failed", "Rectification failed — ensure stereo calibration succeeded."
            )

    def _show(self):
        n = len(self.state.det_orig)
        if not self.state.rectified or n == 0:
            return
        self._sample = max(0, min(self._sample, n - 1))
        self.lbl_samp.setText(f"Sample {self._sample + 1} / {n}")
        rl, rr = self.state.get_rect_sample(self._sample)
        if rl is None:
            return
        rl_ep = draw_epipolar_lines(rl)
        rr_ep = draw_epipolar_lines(rr)
        for roi, ep in ((self.state.roi_l, rl_ep), (self.state.roi_r, rr_ep)):
            if roi and any(roi):
                x, y, w, h = roi
                cv2.rectangle(ep, (x, y), (x + w, y + h), (255, 160, 0), 2)
        pw = max(self.lbl_L.width() - 4, 400)
        self.lbl_L.setPixmap(np2pixmap(rl_ep, pw))
        self.lbl_R.setPixmap(np2pixmap(rr_ep, pw))
        self.lbl_roi.setText(f"ROI Left: {self.state.roi_l}    ROI Right: {self.state.roi_r}")

    def _prev(self):
        self._sample = max(0, self._sample - 1)
        self._show()

    def _next(self):
        n = len(self.state.det_orig)
        self._sample = min(n - 1, self._sample + 1)
        self._show()

    def refresh(self):
        if self.state.rectified:
            self._show()


class ExportTab(QWidget):
    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # Format
        gf = QGroupBox("Export Format")
        vf = QVBoxLayout(gf)
        self.chk_custom = QCheckBox("Custom YAML  (project format — both cameras in one file)")
        self.chk_passive = QCheckBox("Passive stereo capture YAML (OpenCV — translation in metres)")
        self.chk_passive.setToolTip(
            "Exports K1/D1 left, K2/D2 right, R and T at calibration resolution. Board dimensions are entered in mm; T is exported in metres."
        )
        self.chk_ci_l = QCheckBox("CameraInfo YAML — Left camera  (ROS2 format)")
        self.chk_ci_r = QCheckBox("CameraInfo YAML — Right camera  (ROS2 format)")
        self.chk_orb_pinhole = QCheckBox("ORB-SLAM3 YAML (PinHole)")
        self.chk_orb_rect = QCheckBox("ORB-SLAM3 YAML (Rectified)")
        self.chk_rect = QCheckBox(
            "Include rectification matrices for Custom/CameraInfo (requires Rectification tab)"
        )

        for c in (
            self.chk_custom,
            self.chk_passive,
            self.chk_ci_l,
            self.chk_ci_r,
            self.chk_orb_pinhole,
            self.chk_orb_rect,
            self.chk_rect,
        ):
            if c in (
                self.chk_custom,
                self.chk_passive,
                self.chk_ci_l,
                self.chk_ci_r,
                self.chk_rect,
            ):
                c.setChecked(True)
            else:
                c.setChecked(False)
            vf.addWidget(c)
            c.stateChanged.connect(self._update_preview)

        row = QHBoxLayout()
        row.addWidget(QLabel("ORB-SLAM3 Rescale Factor:"))
        self.dsb_rescale = QDoubleSpinBox()
        self.dsb_rescale.setRange(0.1, 10.0)
        self.dsb_rescale.setValue(1.0)
        self.dsb_rescale.setSingleStep(0.1)
        self.dsb_rescale.valueChanged.connect(self._update_preview)
        row.addWidget(self.dsb_rescale)
        row.addStretch()
        vf.addLayout(row)

        note = QLabel(
            "Passive stereo: calibration image resolution, unscaled intrinsics, T in metres.\nCalibrate with native images for native-resolution capture; ORB rescale applies only to ORB-SLAM3."
        )
        note.setWordWrap(True)
        vf.addWidget(note)
        root.addWidget(gf)

        # Metadata
        gm = QGroupBox("Metadata")
        mg = QGridLayout(gm)
        mg.addWidget(QLabel("Image width (px):"), 0, 0)
        self.sb_w = QSpinBox()
        self.sb_w.setRange(1, 20000)
        self.sb_w.setValue(1600)
        mg.addWidget(self.sb_w, 0, 1)
        mg.addWidget(QLabel("Image height (px):"), 0, 2)
        self.sb_h = QSpinBox()
        self.sb_h.setRange(1, 20000)
        self.sb_h.setValue(1200)
        mg.addWidget(self.sb_h, 0, 3)
        mg.addWidget(QLabel("Camera name left:"), 1, 0)
        self.le_nl = QLineEdit("left")
        mg.addWidget(self.le_nl, 1, 1)
        mg.addWidget(QLabel("Camera name right:"), 1, 2)
        self.le_nr = QLineEdit("right")
        mg.addWidget(self.le_nr, 1, 3)
        mg.addWidget(QLabel("Output directory:"), 2, 0)
        self.le_out = QLineEdit()
        self.le_out.setPlaceholderText("Select output directory…")
        mg.addWidget(self.le_out, 2, 1, 1, 2)
        bd = QPushButton("Browse…")
        bd.clicked.connect(self._browse_dir)
        mg.addWidget(bd, 2, 3)
        mg.addWidget(QLabel("Filename prefix:"), 3, 0)
        self.le_pfx = QLineEdit(datetime.now().strftime("%Y%m%d"))
        mg.addWidget(self.le_pfx, 3, 1)
        root.addWidget(gm)

        for w in (self.sb_w, self.sb_h):
            w.valueChanged.connect(self._update_preview)
        for w in (self.le_nl, self.le_nr, self.le_pfx):
            w.textChanged.connect(self._update_preview)

        # Preview
        gp = QGroupBox("YAML Preview")
        vp = QVBoxLayout(gp)
        self.cb_prev = QComboBox()
        self.cb_prev.addItems(
            [
                "Custom YAML",
                "CameraInfo Left",
                "CameraInfo Right",
                "ORB-SLAM3 PinHole",
                "ORB-SLAM3 Rectified",
                "Passive stereo capture (metres)",
            ]
        )
        self.cb_prev.currentIndexChanged.connect(self._update_preview)
        vp.addWidget(self.cb_prev)
        self.te_prev = QTextEdit()
        self.te_prev.setReadOnly(True)
        self.te_prev.setFont(QFont("Monospace", 9))
        vp.addWidget(self.te_prev)
        root.addWidget(gp, 1)

        btn_exp = QPushButton("💾  Export")
        btn_exp.setFixedHeight(38)
        btn_exp.clicked.connect(self._export)
        root.addWidget(btn_exp)

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output directory")
        if d:
            self.le_out.setText(d)

    def refresh(self):
        s = self.state
        if s.img_size != (0, 0):
            self.sb_w.setValue(s.img_size[0])
            self.sb_h.setValue(s.img_size[1])
        self._update_preview()

    def _update_preview(self):
        if not self.state.calibrated:
            self.te_prev.setText("# Calibrate first to see preview")
            return
        w, h = self.sb_w.value(), self.sb_h.value()
        inc = self.chk_rect.isChecked()
        which = self.cb_prev.currentText()
        try:
            if which == "Custom YAML":
                txt = build_custom_yaml(self.state, inc)
            elif which == "CameraInfo Left":
                txt = build_camerainfo_yaml(self.state, "left", self.le_nl.text(), w, h, inc)
            elif which == "CameraInfo Right":
                txt = build_camerainfo_yaml(self.state, "right", self.le_nr.text(), w, h, inc)
            elif which == "ORB-SLAM3 PinHole":
                txt = build_orbslam_yaml(self.state, "PinHole", self.dsb_rescale.value())
            elif which == "ORB-SLAM3 Rectified":
                txt = build_orbslam_yaml(self.state, "Rectified", self.dsb_rescale.value())
            elif which == "Passive stereo capture (metres)":
                txt = build_passive_stereo_yaml(self.state)
            else:
                txt = "Unknown format."
            self.te_prev.setText(txt)
        except Exception as e:
            self.te_prev.setText(f"# Preview error: {e}")

    def _export(self):
        s = self.state
        if not s.calibrated:
            QMessageBox.warning(self, "Not calibrated", "Run calibration first.")
            return
        out = self.le_out.text().strip()
        if not out:
            QMessageBox.warning(self, "No directory", "Select an output directory.")
            return
        os.makedirs(out, exist_ok=True)
        pfx = self.le_pfx.text().strip() or "calib"
        w, h = self.sb_w.value(), self.sb_h.value()
        inc = self.chk_rect.isChecked()
        saved = []
        try:
            if self.chk_custom.isChecked():
                p = os.path.join(out, f"{pfx}_stereo.yaml")
                Path(p).write_text(build_custom_yaml(s, inc))
                saved.append(p)
            if self.chk_passive.isChecked():
                p = os.path.join(out, f"{pfx}_passive_stereo_capture.yaml")
                Path(p).write_text(build_passive_stereo_yaml(s))
                saved.append(p)
            if self.chk_ci_l.isChecked():
                p = os.path.join(out, f"{pfx}_{self.le_nl.text()}.yaml")
                Path(p).write_text(build_camerainfo_yaml(s, "left", self.le_nl.text(), w, h, inc))
                saved.append(p)
            if self.chk_ci_r.isChecked():
                p = os.path.join(out, f"{pfx}_{self.le_nr.text()}.yaml")
                Path(p).write_text(build_camerainfo_yaml(s, "right", self.le_nr.text(), w, h, inc))
                saved.append(p)
            if self.chk_orb_pinhole.isChecked():
                p = os.path.join(out, f"{pfx}_orbslam3_pinhole.yaml")
                Path(p).write_text(build_orbslam_yaml(s, "PinHole", self.dsb_rescale.value()))
                saved.append(p)
            if self.chk_orb_rect.isChecked():
                p = os.path.join(out, f"{pfx}_orbslam3_rectified.yaml")
                Path(p).write_text(build_orbslam_yaml(s, "Rectified", self.dsb_rescale.value()))
                saved.append(p)
            if not saved:
                QMessageBox.warning(self, "Nothing selected", "Select at least one format.")
                return
            self.status("Exported: " + ", ".join(saved))
            QMessageBox.information(self, "Done", "Saved:\n" + "\n".join(saved))
        except Exception as e:
            QMessageBox.critical(self, "Export error", str(e))
