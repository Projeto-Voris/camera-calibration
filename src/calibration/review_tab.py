"""Stereo calibration GUI: review tab."""

from __future__ import annotations

import os

import numpy as np

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from ..common.qt_utils import np2pixmap
from .pattern_utils import ARUCO_DICTS
from .state import CalibState
from .workers import CalibWorker, DetectWorker

THUMB = 100


class ImageReviewTab(QWidget):
    sig_calib_done = pyqtSignal()

    # Column indices
    COL_IDX, COL_THUMB_L, COL_ERR_L, COL_THUMB_R, COL_ERR_R, COL_KEEP = range(6)

    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._wd = None  # DetectWorker
        self._wc = None  # CalibWorker
        self._chart_timer = QTimer()
        self._chart_timer.setSingleShot(True)
        self._chart_timer.setInterval(300)
        self._chart_timer.timeout.connect(self._refresh_chart)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # ── Setup ─────────────────────────────────────────────────────────────
        setup = QGroupBox("Setup")
        sg = QVBoxLayout(setup)

        r0 = QHBoxLayout()
        r0.addWidget(QLabel("Images folder:"))
        self.le_folder = QLineEdit()
        self.le_folder.setPlaceholderText("Folder with left/ and right/ sub-directories")
        r0.addWidget(self.le_folder)
        b = QPushButton("Browse…")
        b.setFixedWidth(80)
        b.clicked.connect(self._browse)
        r0.addWidget(b)
        sg.addLayout(r0)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Board:"))
        self.cb_board_type = QComboBox()
        self.cb_board_type.addItems(["ChArUco", "ArUco Grid", "Chessboard"])
        self.cb_board_type.currentTextChanged.connect(self._on_board_type_changed)
        r1.addWidget(self.cb_board_type)
        r1.addSpacing(12)
        r1.addWidget(QLabel("Cols×Rows:"))
        self.sb_cols = QSpinBox()
        self.sb_cols.setRange(3, 30)
        self.sb_cols.setValue(12)
        self.sb_rows = QSpinBox()
        self.sb_rows.setRange(3, 30)
        self.sb_rows.setValue(9)
        r1.addWidget(self.sb_cols)
        r1.addWidget(QLabel("×"))
        r1.addWidget(self.sb_rows)
        r1.addSpacing(12)
        self.lbl_sq = QLabel("Square/Sep (mm):")
        r1.addWidget(self.lbl_sq)
        self.dsb_sq = QDoubleSpinBox()
        self.dsb_sq.setRange(0.1, 1000)
        self.dsb_sq.setValue(30.0)
        r1.addWidget(self.dsb_sq)
        self.lbl_mk = QLabel("Marker len (mm):")
        r1.addWidget(self.lbl_mk)
        self.dsb_mk = QDoubleSpinBox()
        self.dsb_mk.setRange(0.1, 1000)
        self.dsb_mk.setValue(22.0)
        r1.addWidget(self.dsb_mk)
        r1.addSpacing(12)
        self.lbl_dict = QLabel("Dict:")
        r1.addWidget(self.lbl_dict)
        self.cb_dict = QComboBox()
        self.cb_dict.addItems(ARUCO_DICTS)
        self.cb_dict.setCurrentText("DICT_4X4_100")
        r1.addWidget(self.cb_dict)
        r1.addStretch()
        sg.addLayout(r1)
        self._on_board_type_changed(self.cb_board_type.currentText())

        self.btn_detect = QPushButton("🔍  Detect & Calibrate")
        self.btn_detect.setFixedHeight(34)
        self.btn_detect.clicked.connect(self._start)
        sg.addWidget(self.btn_detect)

        self.progress = QProgressBar()
        self.progress.hide()
        sg.addWidget(self.progress)
        self.lbl_prog = QLabel("")
        self.lbl_prog.setAlignment(Qt.AlignCenter)
        sg.addWidget(self.lbl_prog)
        root.addWidget(setup)

        # ── Filter bar ────────────────────────────────────────────────────────
        fc = QHBoxLayout()
        fc.addWidget(QLabel("Error threshold (px):"))
        self.dsb_thr = QDoubleSpinBox()
        self.dsb_thr.setRange(0.01, 50.0)
        self.dsb_thr.setSingleStep(0.05)
        self.dsb_thr.setValue(1.0)
        self.dsb_thr.valueChanged.connect(self._apply_threshold)
        fc.addWidget(self.dsb_thr)
        fc.addSpacing(12)
        for txt, fn in [
            ("Select All", self._sel_all),
            ("Deselect All", self._sel_none),
            ("Invert", self._sel_inv),
        ]:
            b2 = QPushButton(txt)
            b2.clicked.connect(fn)
            fc.addWidget(b2)
        fc.addStretch()
        self.lbl_sel = QLabel("—")
        fc.addWidget(self.lbl_sel)
        root.addLayout(fc)

        # ── Table + chart ──────────────────────────────────────────────────────
        spl = QSplitter(Qt.Horizontal)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["#", "Left", "L.Err(px)", "Right", "R.Err(px)", "Keep"]
        )
        hh = self.table.horizontalHeader()
        for col, mode in [
            (0, QHeaderView.ResizeToContents),
            (1, QHeaderView.Fixed),
            (2, QHeaderView.ResizeToContents),
            (3, QHeaderView.Fixed),
            (4, QHeaderView.ResizeToContents),
            (5, QHeaderView.ResizeToContents),
        ]:
            hh.setSectionResizeMode(col, mode)
        self.table.setColumnWidth(1, THUMB + 8)
        self.table.setColumnWidth(3, THUMB + 8)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setDefaultSectionSize(THUMB + 10)
        # Connect itemChanged to track checkbox changes
        self.table.itemChanged.connect(self._on_item_changed)
        spl.addWidget(self.table)

        chart_w = QWidget()
        cl = QVBoxLayout(chart_w)
        cl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(5, 3), dpi=90, tight_layout=True)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        cl.addWidget(self.canvas)
        spl.addWidget(chart_w)
        spl.setSizes([620, 380])
        root.addWidget(spl, 1)

        # ── Re-calibrate ──────────────────────────────────────────────────────
        bot = QHBoxLayout()
        bot.addStretch()
        self.btn_recal = QPushButton("🔄  Re-Calibrate with Selected Images")
        self.btn_recal.setFixedHeight(34)
        self.btn_recal.setEnabled(False)
        self.btn_recal.clicked.connect(self._recalibrate)
        bot.addWidget(self.btn_recal)
        root.addLayout(bot)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _on_board_type_changed(self, text):
        if text == "Chessboard":
            self.lbl_sq.setText("Square len (mm):")
            self.lbl_mk.hide()
            self.dsb_mk.hide()
            self.lbl_dict.hide()
            self.cb_dict.hide()
        elif text == "ArUco Grid":
            self.lbl_sq.setText("Marker Sep (mm):")
            self.lbl_mk.show()
            self.dsb_mk.show()
            self.lbl_dict.show()
            self.cb_dict.show()
        else:  # ChArUco
            self.lbl_sq.setText("Square len (mm):")
            self.lbl_mk.show()
            self.dsb_mk.show()
            self.lbl_dict.show()
            self.cb_dict.show()

    def _set_busy(self, busy: bool):
        self.btn_detect.setEnabled(not busy)
        self.progress.setVisible(busy)
        if not busy:
            self.lbl_prog.setText("")
            self.btn_recal.setEnabled(self.state.calibrated)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Select images folder")
        if d:
            self.le_folder.setText(d)

    def _start(self):
        folder = self.le_folder.text().strip()
        if not folder or not os.path.isdir(os.path.join(folder, "left")):
            QMessageBox.warning(
                self,
                "Error",
                "Select a valid folder containing 'left/' and 'right/' sub-directories.",
            )
            return
        self.state.board_type = self.cb_board_type.currentText()
        self.state.squares = (self.sb_cols.value(), self.sb_rows.value())
        self.state.sq_len = self.dsb_sq.value()
        self.state.mk_len = self.dsb_mk.value()
        self.state.dict_id = ARUCO_DICTS[self.cb_dict.currentText()]

        try:
            self.state.build_board()
        except Exception as e:
            QMessageBox.critical(self, "Board Configuration Error", str(e))
            return

        n = self.state.load_imgs(folder)
        self.status(f"Loaded {n} image pairs from {folder}")
        self._set_busy(True)
        self._wd = DetectWorker(self.state.imgs_l, self.state.imgs_r, self.state)
        self._wd.sig_progress.connect(
            lambda p, m: (self.progress.setValue(p), self.lbl_prog.setText(m))
        )
        self._wd.sig_done.connect(self._on_detect_done)
        self._wd.sig_error.connect(self._on_error)
        self._wd.start()

    def _on_detect_done(self, det: dict):
        self.state.apply_detection(det)
        n = len(self.state.det_orig)
        self.lbl_prog.setText(f"Detected {n} valid pairs — calibrating…")
        if n < 4:
            QMessageBox.warning(
                self, "Too few detections", f"Only {n} valid stereo pairs found. Need ≥ 4."
            )
            self._set_busy(False)
            return
        self._run_calib(list(range(n)))

    def _run_calib(self, sel: list[int]):
        sc_l = [self.state.det_cl[i] for i in sel]
        si_l = [self.state.det_il[i] for i in sel]
        sc_r = [self.state.det_cr[i] for i in sel]
        si_r = [self.state.det_ir[i] for i in sel]
        originals = [self.state.det_orig[i] for i in sel]
        pair_labels = [f"Pair {idx} — {self.state.names_l[idx]}" for idx in originals]
        self._wc = CalibWorker(
            sc_l,
            si_l,
            sc_r,
            si_r,
            self.state.det_cl,
            self.state.det_il,
            self.state.det_cr,
            self.state.det_ir,
            self.state.img_size,
            self.state,
            pair_labels,
        )
        self._wc.sig_status.connect(self.lbl_prog.setText)
        self._wc.sig_done.connect(self._on_calib_done)
        self._wc.sig_error.connect(self._on_error)
        self._wc.start()

    def _on_calib_done(self, res: dict):
        self.state.apply_calib(res)
        self._set_busy(False)
        self._populate_table()
        self._refresh_chart()
        self.sig_calib_done.emit()
        rms = f"L={self.state.rms_l:.3f}  R={self.state.rms_r:.3f}"
        if self.state.rms_s:
            rms += f"  Stereo={self.state.rms_s:.3f}"
        self.status(f"Calibration done — RMS {rms} px")

    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Error", msg)
        self._set_busy(False)

    def _populate_table(self):
        n = len(self.state.det_orig)
        el = self.state.errs_l
        er = self.state.errs_r

        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(n)

        for k in range(n):
            orig = self.state.det_orig[k]

            # Col 0: original index; UserRole = detection array index k
            it0 = QTableWidgetItem(str(orig))
            it0.setData(Qt.UserRole, k)
            it0.setFlags(it0.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(k, self.COL_IDX, it0)

            # Col 1: left thumbnail (icon follows item on sort)
            it1 = QTableWidgetItem()
            it1.setData(Qt.DecorationRole, np2pixmap(self.state.imgs_l[orig], THUMB))
            it1.setFlags(it1.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(k, self.COL_THUMB_L, it1)

            # Col 2: left error
            e_l = float(el[k]) if el is not None and k < len(el) and not np.isnan(el[k]) else np.nan
            it2 = QTableWidgetItem("N/A" if np.isnan(e_l) else f"{e_l:.4f}")
            it2.setData(Qt.UserRole, e_l if not np.isnan(e_l) else 9999.0)
            it2.setFlags(it2.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(k, self.COL_ERR_L, it2)

            # Col 3: right thumbnail
            it3 = QTableWidgetItem()
            it3.setData(Qt.DecorationRole, np2pixmap(self.state.imgs_r[orig], THUMB))
            it3.setFlags(it3.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(k, self.COL_THUMB_R, it3)

            # Col 4: right error
            e_r = float(er[k]) if er is not None and k < len(er) and not np.isnan(er[k]) else np.nan
            it4 = QTableWidgetItem("N/A" if np.isnan(e_r) else f"{e_r:.4f}")
            it4.setData(Qt.UserRole, e_r if not np.isnan(e_r) else 9999.0)
            it4.setFlags(it4.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(k, self.COL_ERR_R, it4)

            # Col 5: checkbox via CheckState (follows item on sort)
            it5 = QTableWidgetItem()
            it5.setCheckState(Qt.Checked)
            it5.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            self.table.setItem(k, self.COL_KEEP, it5)

        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)
        self._apply_threshold()

    def _on_item_changed(self, item):
        if item.column() == self.COL_KEEP:
            self._update_sel_label()
            self._chart_timer.start()

    def _apply_threshold(self):
        thr = self.dsb_thr.value()
        el = self.state.errs_l
        er = self.state.errs_r
        if el is None or er is None:
            return
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            it0 = self.table.item(row, self.COL_IDX)
            it5 = self.table.item(row, self.COL_KEEP)
            if it0 is None or it5 is None:
                continue
            k = int(it0.data(Qt.UserRole))
            e_l = float(el[k]) if k < len(el) and not np.isnan(el[k]) else 9999.0
            e_r = float(er[k]) if k < len(er) and not np.isnan(er[k]) else 9999.0
            it5.setCheckState(Qt.Checked if max(e_l, e_r) <= thr else Qt.Unchecked)
        self.table.blockSignals(False)
        self._update_sel_label()
        self._chart_timer.start()

    def _set_all_checked(self, v: Qt.CheckState):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            it5 = self.table.item(row, self.COL_KEEP)
            if it5:
                it5.setCheckState(v)
        self.table.blockSignals(False)
        self._update_sel_label()
        self._chart_timer.start()

    def _sel_all(self):
        self._set_all_checked(Qt.Checked)

    def _sel_none(self):
        self._set_all_checked(Qt.Unchecked)

    def _sel_inv(self):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            it5 = self.table.item(row, self.COL_KEEP)
            if it5:
                it5.setCheckState(Qt.Unchecked if it5.checkState() == Qt.Checked else Qt.Checked)
        self.table.blockSignals(False)
        self._update_sel_label()
        self._chart_timer.start()

    def _update_sel_label(self):
        total = self.table.rowCount()
        sel = sum(
            1
            for r in range(total)
            if (it := self.table.item(r, self.COL_KEEP)) and it.checkState() == Qt.Checked
        )
        self.lbl_sel.setText(f"{sel}/{total} selected")
        self.btn_recal.setText(f"🔄  Re-Calibrate  ({sel}/{total} images)")

    def _get_sel_det_indices(self) -> list[int]:
        sel = []
        for row in range(self.table.rowCount()):
            it0 = self.table.item(row, self.COL_IDX)
            it5 = self.table.item(row, self.COL_KEEP)
            if it0 and it5 and it5.checkState() == Qt.Checked:
                sel.append(int(it0.data(Qt.UserRole)))
        return sorted(sel)

    def _recalibrate(self):
        sel = self._get_sel_det_indices()
        if len(sel) < 4:
            QMessageBox.warning(
                self, "Too few images", "Select at least 4 image pairs for calibration."
            )
            return
        self._set_busy(True)
        self.lbl_prog.setText(f"Re-calibrating with {len(sel)} images…")
        self._run_calib(sel)

    def _refresh_chart(self):
        self.ax.clear()
        n = len(self.state.det_orig)
        el = self.state.errs_l
        er = self.state.errs_r
        if n == 0 or el is None:
            self.canvas.draw()
            return

        # Build selection map: det_idx → bool
        sel_map: dict[int, bool] = {}
        for row in range(self.table.rowCount()):
            it0 = self.table.item(row, self.COL_IDX)
            it5 = self.table.item(row, self.COL_KEEP)
            if it0:
                k = int(it0.data(Qt.UserRole))
                sel_map[k] = it5 is not None and it5.checkState() == Qt.Checked

        xs = np.arange(n)
        cl = ["#4CAF50" if sel_map.get(i, True) else "#F44336" for i in range(n)]
        cr = ["#2196F3" if sel_map.get(i, True) else "#FF9800" for i in range(n)]
        bw = 0.4
        self.ax.bar(xs - bw / 2, el[:n], width=bw, color=cl, alpha=0.85, label="Left")
        self.ax.bar(xs + bw / 2, er[:n], width=bw, color=cr, alpha=0.85, label="Right")
        thr = self.dsb_thr.value()
        self.ax.axhline(thr, color="red", lw=1.2, ls="--", label=f"Threshold ({thr:.2f} px)")
        self.ax.set_xlabel("Detection pair index", fontsize=8)
        self.ax.set_ylabel("Reprojection error (px)", fontsize=8)
        self.ax.set_title("Per-image Reprojection Error", fontsize=9)
        self.ax.legend(fontsize=7)
        self.ax.tick_params(labelsize=7)
        self.fig.tight_layout()
        self.canvas.draw()
