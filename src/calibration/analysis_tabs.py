"""Stereo calibration GUI: analysis tabs."""

from __future__ import annotations

import cv2
import numpy as np

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QGridLayout,
    QWidget,
)

from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

try:
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
except ImportError:
    Line3DCollection = Poly3DCollection = None

from ..common.image_utils import apply_clahe
from ..common.qt_utils import np2pixmap
from .distortion import compute_distortion_field
from .state import CalibState


class DistortionTab(QWidget):
    """Visualises radial & tangential distortion fields from calibration data."""

    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # Controls
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Camera:"))
        self.cb_cam = QComboBox()
        self.cb_cam.addItems(["Left", "Right"])
        ctl.addWidget(self.cb_cam)
        ctl.addSpacing(16)
        ctl.addWidget(QLabel("Component:"))
        self.cb_mode = QComboBox()
        self.cb_mode.addItems(["All", "Radial", "Tangential"])
        ctl.addWidget(self.cb_mode)
        ctl.addSpacing(16)
        ctl.addWidget(QLabel("Grid step (px):"))
        self.sb_step = QSpinBox()
        self.sb_step.setRange(10, 200)
        self.sb_step.setValue(40)
        ctl.addWidget(self.sb_step)
        ctl.addSpacing(16)
        self.btn_plot = QPushButton("⟳  Plot Distortion")
        self.btn_plot.setFixedHeight(34)
        self.btn_plot.clicked.connect(self._plot)
        ctl.addWidget(self.btn_plot)
        ctl.addStretch()
        root.addLayout(ctl)

        # Matplotlib canvas
        self.fig = Figure(figsize=(14, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        root.addWidget(self.canvas, 1)

        # Info label
        self.lbl_info = QLabel("Calibrate first, then plot distortion.")
        self.lbl_info.setStyleSheet("color: #555; font-size: 11px;")
        root.addWidget(self.lbl_info)

    def _compute_field(self, K, D, w, h, mode, step):
        """Compute distortion displacement field."""
        return compute_distortion_field(K, D, w, h, mode=mode, step=step)

    def _plot(self):
        s = self.state
        if not s.calibrated:
            QMessageBox.warning(self, "Not calibrated", "Run calibration first.")
            return

        cam = self.cb_cam.currentText().lower()
        mode = self.cb_mode.currentText()
        step = self.sb_step.value()
        K = s.Kl if cam == "left" else s.Kr
        D = s.Dl if cam == "left" else s.Dr
        w, h = s.img_size

        self.fig.clear()

        if mode == "All":
            # Show radial and tangential side-by-side
            ax1 = self.fig.add_subplot(1, 2, 1)
            ax2 = self.fig.add_subplot(1, 2, 2)
            for ax, m, title in [
                (ax1, "Radial", "Radial Component"),
                (ax2, "Tangential", "Tangential Component"),
            ]:
                u, v, du, dv = self._compute_field(K, D, w, h, m, step)
                mag = np.sqrt(du**2 + dv**2)
                ax.contourf(u, v, mag, 20, cmap="Greys", alpha=0.15)
                cont = ax.contour(u, v, mag, levels=10, colors="black", linewidths=0.6)
                ax.clabel(cont, inline=True, fontsize=8, fmt="%.1f")
                ax.quiver(
                    u,
                    v,
                    du,
                    dv,
                    color="royalblue",
                    alpha=0.8,
                    scale_units="xy",
                    scale=0.2,
                    width=0.002,
                    headwidth=3,
                )
                ax.set_title(f"{cam.upper()} — {title}", fontsize=11, fontweight="bold")
                ax.set_aspect("equal")
                ax.invert_yaxis()
                ax.set_xlim(0, w)
                ax.set_ylim(h, 0)
                ax.grid(True, linestyle=":", alpha=0.5)
        else:
            ax = self.fig.add_subplot(1, 1, 1)
            u, v, du, dv = self._compute_field(K, D, w, h, mode, step)
            mag = np.sqrt(du**2 + dv**2)
            q = ax.quiver(u, v, du, dv, mag, cmap="viridis", scale_units="xy", scale=0.1, alpha=0.9)
            self.fig.colorbar(q, ax=ax, label="Distortion (px)")
            ax.set_title(f"{cam.upper()} — {mode} Distortion", fontsize=12, fontweight="bold")
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.grid(True, linestyle=":", alpha=0.3)

        d = D.flatten()
        info = (
            f"Focal: ({K[0,0]:.2f}, {K[1,1]:.2f})  "
            f"PP: ({K[0,2]:.2f}, {K[1,2]:.2f})  "
            f"k1={d[0]:.5f}  k2={d[1]:.5f}  p1={d[2]:.6f}  p2={d[3]:.6f}"
            + (f"  k3={d[4]:.5f}" if len(d) > 4 else "")
        )
        self.lbl_info.setText(info)
        self.canvas.draw()
        self.status(f"Distortion plotted — {cam} camera, {mode} mode")

    def refresh(self):
        pass


class HistogramTab(QWidget):
    """Interactive per-channel histogram with switchable color spaces."""

    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # Controls row
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Camera:"))
        self.cb_cam = QComboBox()
        self.cb_cam.addItems(["Left", "Right"])
        ctl.addWidget(self.cb_cam)
        ctl.addSpacing(12)

        ctl.addWidget(QLabel("Image:"))
        self.sb_idx = QSpinBox()
        self.sb_idx.setRange(0, 0)
        ctl.addWidget(self.sb_idx)
        ctl.addSpacing(12)

        ctl.addWidget(QLabel("Color Space:"))
        self.cb_cs = QComboBox()
        self.cb_cs.addItems(["BGR", "RGB", "HSV", "LAB", "YCrCb", "Grayscale"])
        ctl.addWidget(self.cb_cs)
        ctl.addSpacing(12)

        self.btn_plot = QPushButton("⟳  Plot")
        self.btn_plot.setFixedHeight(34)
        self.btn_plot.clicked.connect(self._plot)
        ctl.addWidget(self.btn_plot)
        ctl.addStretch()
        root.addLayout(ctl)

        # Layout: image preview on left, histogram on right
        spl = QSplitter(Qt.Horizontal)

        # Image preview
        self.lbl_img = QLabel("Load images first")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setMinimumSize(400, 300)
        spl.addWidget(self.lbl_img)

        # Histogram canvas
        self.fig = Figure(figsize=(7, 4), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        spl.addWidget(self.canvas)

        spl.setStretchFactor(0, 1)
        spl.setStretchFactor(1, 2)
        root.addWidget(spl, 1)

    def _get_img(self):
        """Return the selected image (BGR)."""
        cam = self.cb_cam.currentText().lower()
        imgs = self.state.imgs_l if cam == "left" else self.state.imgs_r
        if not imgs:
            return None
        idx = min(self.sb_idx.value(), len(imgs) - 1)
        return imgs[idx]

    def _plot(self):
        img = self._get_img()
        if img is None:
            QMessageBox.warning(self, "No images", "Load images first.")
            return

        cs = self.cb_cs.currentText()

        # Convert color space
        if cs == "RGB":
            conv = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ch_names = ["Red", "Green", "Blue"]
            ch_colors = ["red", "green", "blue"]
        elif cs == "HSV":
            conv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            ch_names = ["Hue", "Saturation", "Value"]
            ch_colors = ["orange", "cyan", "gray"]
        elif cs == "LAB":
            conv = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            ch_names = ["L (Lightness)", "A (Green-Red)", "B (Blue-Yellow)"]
            ch_colors = ["black", "green", "blue"]
        elif cs == "YCrCb":
            conv = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            ch_names = ["Y (Luma)", "Cr (Red-diff)", "Cb (Blue-diff)"]
            ch_colors = ["gray", "red", "blue"]
        elif cs == "Grayscale":
            conv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ch_names = ["Intensity"]
            ch_colors = ["black"]
        else:  # BGR
            conv = img
            ch_names = ["Blue", "Green", "Red"]
            ch_colors = ["blue", "green", "red"]

        # Show converted image as preview
        if conv.ndim == 2:
            disp = cv2.cvtColor(conv, cv2.COLOR_GRAY2BGR)
        elif cs == "RGB":
            disp = cv2.cvtColor(conv, cv2.COLOR_RGB2BGR)
        elif cs in ("HSV", "LAB", "YCrCb"):
            # show original for non-RGB spaces (converting back would be misleading for display)
            disp = img
        else:
            disp = conv

        pw = max(self.lbl_img.width() - 4, 400)
        self.lbl_img.setPixmap(np2pixmap(disp, pw))

        # Plot histograms
        self.fig.clear()
        n_ch = len(ch_names)
        axes = [self.fig.add_subplot(n_ch, 1, i + 1) for i in range(n_ch)]

        for i, (ax, name, color) in enumerate(zip(axes, ch_names, ch_colors)):
            if conv.ndim == 2:
                ch = conv
            else:
                ch = conv[:, :, i]
            hist = cv2.calcHist([ch], [0], None, [256], [0, 256])
            ax.fill_between(range(256), hist.flatten(), alpha=0.5, color=color)
            ax.plot(hist, color=color, linewidth=0.8)
            ax.set_xlim(0, 255)
            ax.set_ylabel(name, fontsize=9)
            ax.tick_params(labelsize=8)
            if i < n_ch - 1:
                ax.set_xticklabels([])

        axes[-1].set_xlabel("Pixel value", fontsize=9)
        self.fig.suptitle(f"{cs} Histogram", fontsize=11, fontweight="bold")
        self.canvas.draw()
        self.status(
            f"Histogram — {cs} space, {self.cb_cam.currentText()} camera, image #{self.sb_idx.value()}"
        )

    def refresh(self):
        n = max(len(self.state.imgs_l), len(self.state.imgs_r))
        self.sb_idx.setRange(0, max(0, n - 1))


class CLAHETab(QWidget):
    """Interactive CLAHE with Grayscale and LAB (L-channel) modes."""

    def __init__(self, state: CalibState, status_fn):
        super().__init__()
        self.state = state
        self.status = status_fn
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setSpacing(6)

        # Controls
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Camera:"))
        self.cb_cam = QComboBox()
        self.cb_cam.addItems(["Left", "Right"])
        ctl.addWidget(self.cb_cam)
        ctl.addSpacing(12)

        ctl.addWidget(QLabel("Image:"))
        self.sb_idx = QSpinBox()
        self.sb_idx.setRange(0, 0)
        ctl.addWidget(self.sb_idx)
        ctl.addSpacing(12)

        ctl.addWidget(QLabel("Clip Limit:"))
        self.dsb_clip = QDoubleSpinBox()
        self.dsb_clip.setRange(0.1, 40.0)
        self.dsb_clip.setValue(2.0)
        self.dsb_clip.setSingleStep(0.5)
        ctl.addWidget(self.dsb_clip)
        ctl.addSpacing(12)

        ctl.addWidget(QLabel("Grid Size:"))
        self.sb_grid = QSpinBox()
        self.sb_grid.setRange(1, 64)
        self.sb_grid.setValue(8)
        ctl.addWidget(self.sb_grid)
        ctl.addSpacing(12)

        self.btn_apply = QPushButton("⟳  Apply CLAHE")
        self.btn_apply.setFixedHeight(34)
        self.btn_apply.clicked.connect(self._apply)
        ctl.addWidget(self.btn_apply)
        ctl.addStretch()
        root.addLayout(ctl)

        # Auto-update on parameter change
        self.dsb_clip.valueChanged.connect(self._apply)
        self.sb_grid.valueChanged.connect(self._apply)
        self.cb_cam.currentIndexChanged.connect(self._apply)
        self.sb_idx.valueChanged.connect(self._apply)

        # Labels for the 4 images: Original | Grayscale CLAHE | LAB Original | LAB CLAHE
        grid = QGridLayout()

        self.lbl_title_orig = QLabel("Original")
        self.lbl_title_orig.setAlignment(Qt.AlignCenter)
        self.lbl_title_orig.setStyleSheet("font-weight: bold; font-size: 12px;")
        self.lbl_title_gray = QLabel("Grayscale CLAHE")
        self.lbl_title_gray.setAlignment(Qt.AlignCenter)
        self.lbl_title_gray.setStyleSheet("font-weight: bold; font-size: 12px;")
        self.lbl_title_lab_orig = QLabel("LAB (Original)")
        self.lbl_title_lab_orig.setAlignment(Qt.AlignCenter)
        self.lbl_title_lab_orig.setStyleSheet("font-weight: bold; font-size: 12px;")
        self.lbl_title_lab_clahe = QLabel("LAB CLAHE (L channel)")
        self.lbl_title_lab_clahe.setAlignment(Qt.AlignCenter)
        self.lbl_title_lab_clahe.setStyleSheet("font-weight: bold; font-size: 12px;")

        grid.addWidget(self.lbl_title_orig, 0, 0)
        grid.addWidget(self.lbl_title_gray, 0, 1)
        grid.addWidget(self.lbl_title_lab_orig, 2, 0)
        grid.addWidget(self.lbl_title_lab_clahe, 2, 1)

        self.lbl_orig = QLabel()
        self.lbl_orig.setAlignment(Qt.AlignCenter)
        self.lbl_gray = QLabel()
        self.lbl_gray.setAlignment(Qt.AlignCenter)
        self.lbl_lab = QLabel()
        self.lbl_lab.setAlignment(Qt.AlignCenter)
        self.lbl_lab_c = QLabel()
        self.lbl_lab_c.setAlignment(Qt.AlignCenter)

        for lbl in (self.lbl_orig, self.lbl_gray, self.lbl_lab, self.lbl_lab_c):
            lbl.setMinimumSize(300, 220)
            lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        grid.addWidget(self.lbl_orig, 1, 0)
        grid.addWidget(self.lbl_gray, 1, 1)
        grid.addWidget(self.lbl_lab, 3, 0)
        grid.addWidget(self.lbl_lab_c, 3, 1)

        root.addLayout(grid, 1)

    def _get_img(self):
        cam = self.cb_cam.currentText().lower()
        imgs = self.state.imgs_l if cam == "left" else self.state.imgs_r
        if not imgs:
            return None
        idx = min(self.sb_idx.value(), len(imgs) - 1)
        return imgs[idx]

    def _apply(self):
        img = self._get_img()
        if img is None:
            return

        clip = self.dsb_clip.value()
        grid = self.sb_grid.value()

        # Compute target pixel width from label size
        pw = max(min(self.lbl_orig.width(), self.lbl_orig.height()) - 4, 300)

        self.lbl_orig.setPixmap(np2pixmap(img, pw))
        self.lbl_gray.setPixmap(np2pixmap(apply_clahe(img, "Grayscale", clip, grid), pw))
        self.lbl_lab.setPixmap(np2pixmap(img, pw))
        self.lbl_lab_c.setPixmap(np2pixmap(apply_clahe(img, "Lab L", clip, grid), pw))

        self.status(
            f"CLAHE — clip={clip:.1f}, grid={grid}x{grid}, "
            f"{self.cb_cam.currentText()} camera, image #{self.sb_idx.value()}"
        )

    def refresh(self):
        n = max(len(self.state.imgs_l), len(self.state.imgs_r))
        self.sb_idx.setRange(0, max(0, n - 1))


class ExtrinsicsTab(QWidget):
    LEFT_COLOR = "#2463b5"
    RIGHT_COLOR = "#c45922"
    BOARD_COLOR = "#16816c"

    def __init__(self, state: CalibState):
        super().__init__()
        self.state = state

        layout = QVBoxLayout(self)
        if Line3DCollection is None:
            message = QLabel("3D plotting requires matching Matplotlib and mplot3d versions.")
            message.setAlignment(Qt.AlignCenter)
            layout.addWidget(message)
            return

        self.view = QComboBox()
        self.view.addItems(["Camera-centric", "Pattern-centric"])
        self.pair = QComboBox()
        self.pair.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.pair.setMinimumContentsLength(20)
        self.summary = QLabel()

        controls = QHBoxLayout()
        controls.addWidget(QLabel("View"))
        controls.addWidget(self.view)
        controls.addSpacing(12)
        controls.addWidget(QLabel("Highlight"))
        controls.addWidget(self.pair, 1)
        controls.addWidget(self.summary)

        self.fig = Figure(layout="constrained")
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.ax = self.fig.add_subplot(projection="3d")

        layout.addLayout(controls)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

        self.view.currentIndexChanged.connect(self._plot)
        self.pair.currentIndexChanged.connect(self._highlight)
        self.refresh()

    def refresh(self):
        if Line3DCollection is None:
            return
        self.pair.blockSignals(True)
        self.pair.clear()
        self.pair.addItem("All pairs")
        data = self.state.extrinsics
        if data:
            self.pair.addItems([label for label, _, _ in data["poses"]])
        self.pair.blockSignals(False)
        self.view.setEnabled(bool(data))
        self.pair.setEnabled(bool(data))
        self._plot()

    def _plot(self):
        self.ax.clear()
        self._pair_artists = []
        self.toolbar.update()
        data = self.state.extrinsics
        if not data:
            self.ax.set_axis_off()
            self.ax.text2D(
                0.5,
                0.5,
                "Run calibration to view camera and pattern poses.",
                transform=self.ax.transAxes,
                ha="center",
                va="center",
            )
            self.summary.clear()
            self.canvas.draw_idle()
            return

        pattern_fixed = self.view.currentIndex() == 1
        outline = data["outline"]
        size = float(np.ptp(outline, axis=0).max())
        # Frusta indicate orientation. Their size is chosen for readability.
        frustum = (
            size
            * 0.18
            * np.array(
                [
                    (0, 0, 0),
                    (-0.65, -0.45, 1),
                    (0.65, -0.45, 1),
                    (0.65, 0.45, 1),
                    (-0.65, 0.45, 1),
                ]
            )
        )

        cameras = [(frustum, self.LEFT_COLOR)]
        baseline = "Stereo pose unavailable"
        if self.state.R is not None:
            # stereoCalibrate gives X_right = R @ X_left + T.
            right_in_left = (frustum - self.state.T.reshape(3)) @ self.state.R
            cameras.append((right_in_left, self.RIGHT_COLOR))
            baseline = f"Baseline {np.linalg.norm(self.state.T):.1f} mm"
        count = len(data["poses"])
        self.summary.setText(f"{count} fitted {'pair' if count == 1 else 'pairs'}  ·  {baseline}")

        bounds = []
        if pattern_fixed:
            self._draw_board(outline, data["segments"])
            bounds.append(outline)
        else:
            self._draw_rig(cameras)
            bounds.extend(vertices for vertices, _ in cameras)

        for _, rotation, translation in data["poses"]:
            if pattern_fixed:
                # Invert the board-to-left pose for both cameras.
                rig = [((vertices - translation) @ rotation, color) for vertices, color in cameras]
                self._pair_artists.append(self._draw_rig(rig))
                bounds.extend(vertices for vertices, _ in rig)
            else:
                corners = outline @ rotation.T + translation
                grid = data["segments"] @ rotation.T + translation
                self._pair_artists.append(self._draw_board(corners, grid))
                bounds.append(corners)

        points = np.concatenate(bounds)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        span = np.maximum(np.ptp(points, axis=0), 0.35 * size) * 1.15
        self.ax.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
        self.ax.set_ylim(center[1] + span[1] / 2, center[1] - span[1] / 2)
        self.ax.set_zlim(center[2] - span[2] / 2, center[2] + span[2] / 2)
        self.ax.set_box_aspect(span, zoom=1 if pattern_fixed else 1.15)
        if pattern_fixed:
            self.ax.view_init(elev=22, azim=-55, vertical_axis="y")
        else:
            # Start behind the cameras looking along +Z. A shallow tilt and
            # yaw expose depth while keeping +X to the right and +Y down.
            self.ax.view_init(elev=-16, azim=-14, vertical_axis="y")
            self.ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        self.ax.set_axis_on()
        self.ax.set(
            xlabel="X (mm)",
            ylabel="Y (mm)",
            zlabel="Z (mm)",
            title="Pattern coordinate frame" if pattern_fixed else "Left camera coordinate frame",
        )

        legend = [Line2D([], [], color=self.LEFT_COLOR, label="Left camera")]
        if len(cameras) == 2:
            legend.append(Line2D([], [], color=self.RIGHT_COLOR, label="Right camera"))
        legend.append(Line2D([], [], color=self.BOARD_COLOR, label="Calibration pattern"))
        self.ax.legend(handles=legend, loc="upper left")
        self._highlight()

    def _draw_board(self, outline, grid):
        face = Poly3DCollection([outline], facecolor=self.BOARD_COLOR, alpha=0.14)
        perimeter = np.stack((outline, np.roll(outline, -1, axis=0)), axis=1)
        edges = Line3DCollection(
            np.concatenate((perimeter, grid)), colors=self.BOARD_COLOR, linewidths=0.9, alpha=0.8
        )
        self.ax.add_collection3d(face)
        self.ax.add_collection3d(edges)
        return [(face, 0.14), (edges, 0.8)]

    def _draw_rig(self, cameras):
        artists = []
        for vertices, color in cameras:
            edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
            camera = Line3DCollection(vertices[np.array(edges)], colors=color, linewidths=1.6)
            self.ax.add_collection3d(camera)
            artists.append((camera, 1.0))
        if len(cameras) == 2:
            centers = [vertices[0] for vertices, _ in cameras]
            baseline = Line3DCollection([centers], colors="#65717d", linestyles="dashed")
            self.ax.add_collection3d(baseline)
            artists.append((baseline, 0.75))
        return artists

    def _highlight(self):
        selected = self.pair.currentIndex() - 1
        for idx, artists in enumerate(self._pair_artists):
            for artist, opacity in artists:
                artist.set_alpha(opacity if selected in (-1, idx) else 0.15 * opacity)
        self.canvas.draw_idle()
