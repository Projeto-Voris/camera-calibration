"""Launch with ``python -m src.stereo_color.calibration_preview_gui``."""

import json
import sys
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QLabel,
    QSplitter,
    QScrollArea,
    QTabWidget,
    QMessageBox,
    QGridLayout,
    QPlainTextEdit,
)

from ..common.qt_utils import ImageView, configure_qt_plugins
from . import calibration_preview_core as core

configure_qt_plugins()


class PreviewWorker(QThread):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, request):
        super().__init__()
        self.request = request

    def run(self):
        try:
            self.ready.emit(core.run_preview(self.request))
        except Exception as exc:
            self.failed.emit(str(exc))


class PreviewWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Calibração de cores e sombras")
        self.resize(1500, 950)
        self.worker = None
        self.result = None
        self.dirty = True
        self.pending = False
        self.processing_profile = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.live_run)
        central = QSplitter()
        self.setCentralWidget(central)
        controls = QWidget()
        sidebar = QVBoxLayout(controls)
        control_tabs = QTabWidget()
        for title, mode in (("Calibrar WB e CCM…", "--colors"), ("Calibrar sombras…", "--shadows")):
            button = QPushButton(title)
            button.clicked.connect(
                lambda _, m=mode: subprocess.Popen(
                    [sys.executable, "-m", "src.stereo_color.color_calibration_gui", m],
                    cwd=Path(__file__).resolve().parents[2],
                )
            )
            sidebar.addWidget(button)
        sidebar.addWidget(control_tabs)
        forms = {}
        for title in ("Files", "Processing", "Geometry / view"):
            page = QWidget()
            forms[title] = QFormLayout(page)
            control_tabs.addTab(
                page,
                {
                    "Files": "Arquivos",
                    "Processing": "Processamento",
                    "Geometry / view": "Geometria",
                }[title],
            )
        form = forms["Files"]
        self.paths = {}
        for key, title in (
            ("left", "Left / single image"),
            ("right", "Right image (optional)"),
            ("color_left", "Left / single color YAML"),
            ("color_right", "Right color YAML"),
            ("calibration", "Calibration YAML"),
        ):
            edit = QLineEdit()
            edit.setPlaceholderText("Choose a file…")
            button = QPushButton("…")
            button.setMaximumWidth(32)
            button.clicked.connect(lambda _, k=key: self.browse(k))
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(edit)
            layout.addWidget(button)
            form.addRow(title, row)
            self.paths[key] = edit
            edit.textChanged.connect(self.schedule)
        import_button = QPushButton("Abrir perfil de processamento…")
        import_button.clicked.connect(lambda: self.import_processing_config())
        form.addRow(import_button)
        self.profile_label = QLabel("Nenhum perfil de processamento carregado.")
        self.profile_label.setWordWrap(True)
        form.addRow(self.profile_label)
        self.use_profile = self.check("Usar perfil WB / CCM importado", False)
        self.use_profile.setEnabled(False)
        self.use_profile.toggled.connect(self.sync_color_sources)
        form.addRow(self.use_profile)
        self.layout_choice = self.combo(["Single / separate", "Side by side", "Top / bottom"])
        form.addRow("Image layout", self.layout_choice)
        self.encoding = self.combo(["Auto", "sRGB", "Linear"])
        form.addRow("Input image encoding", self.encoding)
        hint = QLabel(
            "Auto: Bayer12p = linear; PNG/JPEG/TIFF = sRGB.\nFor linear TIFF/PNG select Linear. Bayer12p needs\nan adjacent capture JSON with dimensions/CFA.\n16-bit images use the full 0–65535 range."
        )
        hint.setWordWrap(True)
        form.addRow(hint)
        self.share = self.check("Use left color YAML for both cameras", False)
        form.addRow(self.share)
        self.share.toggled.connect(self.sync_color_sources)
        form = forms["Processing"]
        self.wb = self.check("Balanço de branco (WB)", True)
        self.ccm = self.check("Matriz de cor (CCM)", True)
        self.postprocess = self.check("Redução de ruído e saturação", True)
        self.clahe = self.check("CLAHE", False)
        form.addRow(self.wb)
        form.addRow(self.ccm)
        self.shadows = self.check("Aplicar sombras calibradas", False)
        self.shadows.setEnabled(False)
        self.shadow_profile = None
        form.addRow(self.shadows)
        form.addRow(self.postprocess)
        adjustments = QWidget()
        grid = QGridLayout(adjustments)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(QLabel("Camera"), 0, 0)
        grid.addWidget(QLabel("Noise (Lab)"), 0, 1)
        grid.addWidget(QLabel("Saturation"), 0, 2)
        self.denoise_controls = {}
        self.saturation_controls = {}
        for row, side in enumerate(("left", "right"), 1):
            strength = QDoubleSpinBox()
            strength.setRange(0, 10)
            strength.setDecimals(3)
            strength.setSingleStep(0.1)
            strength.setToolTip(
                "0 disables denoise. Chroma sigma; luminance sigma = 0.4 × this value."
            )
            saturation = QDoubleSpinBox()
            saturation.setRange(0, 2)
            saturation.setDecimals(3)
            saturation.setSingleStep(0.025)
            saturation.setValue(1.0)
            saturation.setToolTip("1 preserves saturation; 0 gives grayscale. Adjusts Lab a/b.")
            strength.valueChanged.connect(self.schedule)
            saturation.valueChanged.connect(self.schedule)
            grid.addWidget(QLabel(side.capitalize()), row, 0)
            grid.addWidget(strength, row, 1)
            grid.addWidget(saturation, row, 2)
            self.denoise_controls[side] = strength
            self.saturation_controls[side] = saturation
        self.postprocess.toggled.connect(adjustments.setEnabled)
        form.addRow(adjustments)
        form.addRow(QLabel("Exposure is preserved. No digital exposure gain."))
        form.addRow(self.clahe)
        self.mode = self.combo(core.CLAHE_MODES)
        form.addRow("CLAHE color space", self.mode)
        self.clip = QDoubleSpinBox()
        self.clip.setRange(0.1, 100)
        self.clip.setValue(2)
        self.clip.setSingleStep(0.1)
        self.clip.valueChanged.connect(self.schedule)
        form.addRow("Clip limit", self.clip)
        self.grid = QSpinBox()
        self.grid.setRange(1, 64)
        self.grid.setValue(8)
        self.grid.valueChanged.connect(self.schedule)
        form.addRow("Tile grid (N × N)", self.grid)
        form = forms["Geometry / view"]
        self.rectification = self.check("Rectification / undistortion", False)
        self.saved = self.check("Use saved rectification matrices", False)
        self.saved.setToolTip(
            "Stereo: R1/R2/P1/P2 or rect_matrix_*/proj_matrix_*; CameraInfo: R/P."
        )
        form.addRow(self.rectification)
        form.addRow(self.saved)
        self.model = self.combo(["Auto", "Pinhole", "Fisheye"])
        form.addRow("Distortion model", self.model)
        self.alpha = QDoubleSpinBox()
        self.alpha.setRange(0, 1)
        self.alpha.setSingleStep(0.05)
        self.alpha.valueChanged.connect(self.schedule)
        form.addRow("Alpha / fisheye balance", self.alpha)
        self.saved.toggled.connect(lambda enabled: self.alpha.setEnabled(not enabled))
        self.lines = QCheckBox("Alignment guides (preview only)")
        form.addRow(self.lines)
        self.lines.toggled.connect(self.render)
        self.zoom = QComboBox()
        self.zoom.addItems(["Fit", "25%", "50%", "100%", "200%"])
        self.zoom.currentTextChanged.connect(self.render)
        form.addRow("Preview zoom", self.zoom)
        footer = QWidget()
        form = QFormLayout(footer)
        form.setContentsMargins(0, 0, 0, 0)
        sidebar.addWidget(footer)
        self.live = QCheckBox("Atualização automática")
        self.live.setChecked(True)
        self.live.toggled.connect(self.schedule)
        form.addRow(self.live)
        buttons = QWidget()
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        self.run_button = QPushButton("Atualizar resultado")
        self.run_button.clicked.connect(self.start)
        self.export_button = QPushButton("Exportar resultado…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.run_button)
        row.addWidget(self.export_button)
        form.addRow(buttons)
        pipeline = QLabel(
            "WB → CCM → redução de ruído / sombras → CLAHE → rectification.\nOriginal / result compares the capture and processed image at the original exposure."
        )
        pipeline.setWordWrap(True)
        form.addRow(pipeline)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(160)
        form.addRow(QLabel("Loaded parameters"))
        form.addRow(self.details)
        scroll = QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)
        central.addWidget(scroll)
        self.tabs = QTabWidget()
        self.views = {}
        comparison = QWidget()
        comparison_grid = QGridLayout(comparison)
        self.before_after_views = []
        for row in range(2):
            pair = []
            for column, title in enumerate(("Original", "Processed result")):
                label = QLabel(title)
                label.setAlignment(Qt.AlignCenter)
                view = ImageView()
                comparison_grid.addWidget(label, row * 2, column)
                comparison_grid.addWidget(view, row * 2 + 1, column)
                comparison_grid.setColumnStretch(column, 1)
                pair.append((label, view))
            self.before_after_views.append(pair)
        self.tabs.addTab(comparison, "Original / resultado")
        self.stage_pages = {}
        for name in ("Original", "White balance", "CCM", "Processed", "CLAHE", "Rectified"):
            page = QWidget()
            grid = QGridLayout(page)
            self.views[name] = []
            for index, side in enumerate(("Left / single", "Right")):
                label = QLabel(side)
                label.setAlignment(Qt.AlignCenter)
                view = ImageView()
                grid.addWidget(label, 0, index)
                grid.addWidget(view, 1, index)
                grid.setColumnStretch(index, 1)
                self.views[name].append((label, view))
            self.stage_pages[name] = page
            self.tabs.addTab(page, name)
        compare = QWidget()
        grid = QGridLayout(compare)
        self.comparison_views = {}
        for index, mode in enumerate(core.CLAHE_MODES):
            box = QWidget()
            column = QVBoxLayout(box)
            column.addWidget(QLabel(mode + " — left | right"))
            view = ImageView()
            column.addWidget(view)
            grid.addWidget(box, index // 3, index % 3)
            self.comparison_views[mode] = view
        self.tabs.addTab(compare, "Comparar modos de CLAHE")
        stages = QCheckBox("Ver etapas intermediárias")
        footer.layout().addRow(stages)

        def show_stages(visible):
            for i in range(1, self.tabs.count()):
                self.tabs.setTabVisible(i, visible)
            if not visible:
                self.tabs.setCurrentIndex(0)

        stages.toggled.connect(show_stages)
        show_stages(False)
        central.addWidget(self.tabs)
        central.setStretchFactor(1, 1)
        central.setSizes([430, 1070])
        self.statusBar().showMessage(
            "Import an image and optional color / calibration YAML, then update preview."
        )

    def sync_color_sources(self, *_):
        imported = self.use_profile.isChecked()
        self.paths["color_left"].setEnabled(not imported)
        self.paths["color_right"].setEnabled(not imported and not self.share.isChecked())
        self.share.setEnabled(not imported)
        self.shadows.setEnabled(imported and self.shadow_profile is not None)

    def import_processing_config(self, path=None):
        if path is None:
            default = Path(__file__).parent / "profiles/lab/lab_processing_global.json"
            if not default.exists():
                default = Path(__file__).parent / "profiles/lab/lab_processing_found.json"
            path, _ = QFileDialog.getOpenFileName(
                self, "Import processing profile", str(default), "JSON (*.json);;All files (*)"
            )
        if not path:
            return
        try:
            profile = core.load_processing_profile(path)
            shadow_file = Path(path).with_name("shadow_preview.yaml")
            shadows = core.read_yaml(shadow_file) if shadow_file.is_file() else None
            if shadows is not None:
                for side, camera in profile["cameras"].items():
                    if str(shadows[side]["serial"]) != str(camera["serial"]):
                        raise ValueError("Os seriais dos perfis de cor e sombras são diferentes.")
                    core.matrix(shadows[side]["chroma"], (3, 2), "chroma")

        except Exception as exc:
            QMessageBox.critical(self, "Invalid processing profile", str(exc))
            return
        self.shadow_profile = shadows
        self.shadows.setChecked(shadows is not None)
        self.processing_profile = profile
        for side in ("left", "right"):
            entry = profile["cameras"].get(side, {})
            self.denoise_controls[side].setValue(entry.get("denoise_lab_sigma", 0))
            self.saturation_controls[side].setValue(entry.get("saturation", 1))
        self.wb.setChecked(True)
        self.ccm.setChecked(True)
        self.postprocess.setChecked(True)
        self.clahe.setChecked(False)
        self.use_profile.setEnabled(True)
        self.use_profile.setChecked(True)
        self.profile_label.setText(
            Path(path).name
            + "\n"
            + ", ".join(
                side + ": " + (c["serial"] or "no serial") for side, c in profile["cameras"].items()
            )
        )
        self.sync_color_sources()
        self.profile_label.setToolTip(str(path))
        self.schedule()
        self.statusBar().showMessage(
            "Processing profile loaded. Adjust noise and saturation in Processing."
        )

    @staticmethod
    def current_processing_profile(request):
        profile = json.loads(json.dumps(request["processing_profile"]))
        for side, entry in profile["cameras"].items():
            entry["denoise_lab_sigma"] = request["denoise_" + side] if request["postprocess"] else 0
            entry["saturation"] = request["saturation_" + side] if request["postprocess"] else 1
            if not request["wb"]:
                entry["wb"] = [1, 1, 1]
            if not request["ccm"]:
                entry["ccm"] = np.eye(3).tolist()
        return profile

    def combo(self, items):
        box = QComboBox()
        box.addItems(items)
        box.currentTextChanged.connect(self.schedule)
        return box

    def check(self, title, checked):
        box = QCheckBox(title)
        box.setChecked(checked)
        box.toggled.connect(self.schedule)
        return box

    def browse(self, key):
        filters = (
            "YAML (*.yaml *.yml);;All files (*)"
            if "color" in key or key == "calibration"
            else "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.bayer12p);;All files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(self, "Import file", "", filters)
        if path:
            self.paths[key].setText(path)

    def request(self):
        return dict(
            {key: edit.text().strip() for key, edit in self.paths.items()},
            layout=self.layout_choice.currentText(),
            encoding=self.encoding.currentText(),
            share_color=self.share.isChecked(),
            wb=self.wb.isChecked(),
            ccm=self.ccm.isChecked(),
            clahe=self.clahe.isChecked(),
            clahe_mode=self.mode.currentText(),
            clip=self.clip.value(),
            grid=self.grid.value(),
            rectify=self.rectification.isChecked(),
            saved=self.saved.isChecked(),
            model=self.model.currentText(),
            alpha=self.alpha.value(),
            processing_profile=self.processing_profile if self.use_profile.isChecked() else None,
            shadows=(
                self.shadow_profile
                if self.shadows.isEnabled() and self.shadows.isChecked()
                else None
            ),
            postprocess=self.postprocess.isChecked(),
            denoise_left=self.denoise_controls["left"].value(),
            denoise_right=self.denoise_controls["right"].value(),
            saturation_left=self.saturation_controls["left"].value(),
            saturation_right=self.saturation_controls["right"].value(),
        )

    def schedule(self, *_):
        self.dirty = True
        self.export_button.setEnabled(False)
        if hasattr(self, "live") and self.live.isChecked():
            self.timer.start(350)

    def live_run(self):
        if self.live.isChecked() and self.paths["left"].text().strip():
            self.start()

    def start(self):
        if self.worker is not None:
            self.pending = True
            return
        self.timer.stop()
        request = self.request()
        if not request["left"]:
            self.statusBar().showMessage("Choose an image first.")
            return
        self.dirty = True
        self.export_button.setEnabled(False)
        self.run_button.setEnabled(False)
        self.statusBar().showMessage("Processing images at full resolution…")
        self.worker = PreviewWorker(request)
        self.worker.ready.connect(self.received)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def received(self, result):
        self.result = result
        self.dirty = self.request() != result["request"]
        self.export_button.setEnabled(not self.dirty)
        self.details.setPlainText("\n".join(result["notes"]) or "No color corrections loaded.")
        self.render()
        self.statusBar().showMessage(
            "Preview ready." if not self.dirty else "Settings changed; preview update pending."
        )

    def failed(self, message):
        self.dirty = True
        self.export_button.setEnabled(False)
        self.statusBar().showMessage("Preview failed: " + message)
        self.details.setPlainText(message)

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.run_button.setEnabled(True)
        if self.pending:
            self.pending = False
            self.start()

    def decorated(self, image):
        if not self.lines.isChecked():
            return image
        image = image.copy()
        for y in range(0, image.shape[0], max(16, image.shape[0] // 16)):
            cv2.line(image, (0, y), (image.shape[1] - 1, y), (0, 255, 0), 1)
        return image

    def render(self, *_):
        if self.result is None:
            return
        text = self.zoom.currentText()
        zoom = 0 if text == "Fit" else float(text.rstrip("%")) / 100
        for name, views in self.views.items():
            images = self.result["stages"][name]
            for column in range(2):
                self.stage_pages[name].layout().setColumnStretch(
                    column, 1 if column < len(images) else 0
                )
            for index, (label, view) in enumerate(views):
                present = index < len(images)
                label.setVisible(present)
                view.setVisible(present)
                if present:
                    view.zoom = zoom
                    view.set_image(self.decorated(images[index]))
        original = self.result["stages"]["Original"]
        processed = self.result["stages"]["Rectified"]
        names = self.result.get("camera_labels", ["Left", "Right"])
        page = self.tabs.widget(0)
        for index, pair in enumerate(self.before_after_views):
            present = index < len(original)
            page.layout().setRowStretch(index * 2 + 1, 1 if present else 0)
            for column, (label, view) in enumerate(pair):
                label.setVisible(present)
                view.setVisible(present)
                if present:
                    label.setText(names[index] + (" — Original" if column == 0 else " — Resultado"))
                    view.zoom = zoom
                    view.set_image(self.decorated((original if column == 0 else processed)[index]))
        for mode, view in self.comparison_views.items():
            images = self.result["comparisons"][mode]
            height = min(image.shape[0] for image in images)
            thumbnails = [
                cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height))
                for image in images
            ]
            view.zoom = zoom
            view.set_image(self.decorated(np.hstack(thumbnails)))

    def export(self):
        if self.result is None or self.dirty:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder")
        if not folder:
            return
        try:
            # Each export gets its own directory so existing images are preserved.
            from datetime import datetime

            target = Path(folder) / datetime.now().strftime("calibration_preview_%Y%m%d_%H%M%S_%f")
            target.mkdir()
            for name, images in self.result["stages"].items():
                for side, image in zip(("left", "right"), images):
                    path = target / f'{side}_{name.lower().replace(" ", "_")}.png'
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f"Cannot write {path}")
            for mode, images in self.result["comparisons"].items():
                for side, image in zip(("left", "right"), images):
                    path = target / f'{side}_clahe_{mode.lower().replace(" ", "_")}.png'
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f"Cannot write {path}")
            if self.result["request"].get("processing_profile"):
                profile = self.current_processing_profile(self.result["request"])
                (target / "processing.json").write_text(
                    json.dumps(profile, indent=2), encoding="utf-8"
                )
            (target / "settings.json").write_text(
                json.dumps(self.result["request"], indent=2), encoding="utf-8"
            )
            self.statusBar().showMessage(
                f"Exported full-resolution 8-bit sRGB previews to {target}"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def closeEvent(self, event):
        self.timer.stop()
        if self.worker is not None:
            self.statusBar().showMessage(
                "Processing is finishing; close the window again when it completes."
            )
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    window = PreviewWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
