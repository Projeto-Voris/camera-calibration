"""Shared PyQt5 helpers: OpenCV Qt plugin conflict fix, thumbnail conversion, zoomable ImageView."""

import os
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QLibraryInfo, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel, QScrollArea


def configure_qt_plugins() -> None:
    """Undo cv2 wheel Qt overrides before creating a PyQt5 QApplication.

    Non-headless OpenCV wheels set QT_QPA_PLATFORM_PLUGIN_PATH / QT_QPA_FONTDIR
    during import. Their bundled Qt plugins are ABI-incompatible with PyQt5.
    """
    cv2_root = Path(cv2.__file__).resolve().parent
    for variable in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        value = os.environ.get(variable)
        if value and Path(value).resolve().is_relative_to(cv2_root):
            if variable == "QT_QPA_PLATFORM_PLUGIN_PATH":
                os.environ[variable] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
            else:
                os.environ.pop(variable, None)


def np2pixmap(img: np.ndarray, max_px: int = 100) -> QPixmap:
    """Scale a BGR or grayscale numpy array into a QPixmap thumbnail."""
    if img is None:
        return QPixmap()
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = max_px / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    qi = QImage(small.tobytes(), nw, nh, nw * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qi)


class ImageView(QScrollArea):
    """Scrollable image viewer supporting fit-to-window and discrete zoom levels."""

    def __init__(
        self,
        placeholder: str = "Load images and calibration, then run.",
        *,
        scroll_at_zoom: bool = False,
        viewport_padding: int = 8,
    ):
        super().__init__()
        self.label = QLabel(placeholder)
        self.label.setAlignment(Qt.AlignCenter)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self.image = None
        self.zoom = 0  # 0 = fit to viewport
        self.scroll_at_zoom = scroll_at_zoom
        self.viewport_padding = viewport_padding

    def set_image(self, image: np.ndarray) -> None:
        self.image = image
        self.render()

    def render(self) -> None:
        if self.image is None:
            return
        rgb = np.ascontiguousarray(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        pix = QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy())
        if self.zoom:
            pix = pix.scaled(
                max(1, int(w * self.zoom)),
                max(1, int(h * self.zoom)),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            if self.scroll_at_zoom:
                self.setWidgetResizable(False)
                self.label.resize(pix.size())
        else:
            if self.scroll_at_zoom:
                self.setWidgetResizable(True)
            size = self.viewport().size()
            padding = self.viewport_padding
            pix = pix.scaled(
                max(1, size.width() - padding),
                max(1, size.height() - padding),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        self.label.setPixmap(pix)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self.zoom:
            self.render()
