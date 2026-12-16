"""Image-space ROI selection shared by the color calibration workflows."""

import tkinter as tk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk


class ImageCanvas(tk.Frame):
    """
    Scrollable, zoomable canvas that lets the user draw one bounding box at a time.
    The canvas always works in *image space*; zoom only affects rendering.
    """

    ZOOM_STEP = 1.2
    ZOOM_MIN = 0.1
    ZOOM_MAX = 10.0

    # visual config
    COLOR_UNSET = "#888888"
    COLOR_ACTIVE = "#f0c040"
    COLOR_DONE = "#44cc66"
    COLOR_HOVER = "#ff5533"
    TEXT_UNSET = "white"
    TEXT_ACTIVE = "black"
    TEXT_DONE = "black"

    def __init__(self, parent, on_roi_drawn, **kwargs):
        super().__init__(parent, **kwargs)
        self.roi_labels = None
        self._on_roi_drawn = on_roi_drawn  # callback(patch_idx, x, y, w, h)

        # image state
        self._cv_image: Optional[np.ndarray] = None  # BGR original
        self._pil_image: Optional[Image.Image] = None
        self._zoom: float = 1.0
        self._tk_image = None  # keep reference

        # ROI drawing state
        self._corner_callback = None
        self._corners = []
        self._draw_start: Optional[Tuple[int, int]] = None  # canvas coords
        self._draw_rect_id = None
        self._active_patch: int = 0

        # stored rois: list of 24, each None or (x, y, w, h) in image space
        self._rois: List[Optional[Tuple[int, int, int, int]]] = [None] * 24
        self._rect_ids: Dict[int, int] = {}  # patch_idx -> canvas rect item id
        self._label_ids: Dict[int, int] = {}  # patch_idx -> canvas text item id

        # widgets
        self._hbar = tk.Scrollbar(self, orient=tk.HORIZONTAL)
        self._vbar = tk.Scrollbar(self, orient=tk.VERTICAL)
        self._canvas = tk.Canvas(
            self,
            bg="#2b2b2b",
            cursor="crosshair",
            xscrollcommand=self._hbar.set,
            yscrollcommand=self._vbar.set,
        )
        self._hbar.config(command=self._canvas.xview)
        self._vbar.config(command=self._canvas.yview)

        self._hbar.pack(side=tk.BOTTOM, fill=tk.X)
        self._vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # bindings
        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<MouseWheel>", self._on_mousewheel)
        self._canvas.bind("<Button-4>", self._on_mousewheel)  # Linux scroll up
        self._canvas.bind("<Button-5>", self._on_mousewheel)  # Linux scroll down
        self._canvas.bind("<Escape>", self._cancel_draw)

    # ── public API ────────────────────────────────────────────────────────────

    def load_image(self, cv_img: np.ndarray):
        """Load a new BGR image and reset all ROIs."""
        self.cancel_corner_selection()
        self._cv_image = cv_img
        self._rois = [None] * 24
        self._rect_ids.clear()
        self._label_ids.clear()
        self._zoom = 1.0
        self._fit_image()
        self._redraw_canvas()

    def set_rois(self, rois):
        self._cancel_draw()
        self._rois = list(rois)
        self._redraw_all_rois()

    def start_corner_selection(self, callback):
        self._cancel_draw()
        self.cancel_corner_selection()
        self._corner_callback = callback
        self._canvas.focus_set()

    def cancel_corner_selection(self):
        self._corner_callback = None
        self._corners = []
        self._canvas.delete("corner")

    def set_active_patch(self, idx: int):
        self._active_patch = idx
        self._redraw_all_rois()

    def clear_roi(self, idx: int):
        self._rois[idx] = None
        self._redraw_all_rois()

    def get_rois(self) -> List[Optional[Tuple[int, int, int, int]]]:
        return list(self._rois)

    def set_roi(self, idx: int, roi: Optional[Tuple[int, int, int, int]]):
        """Set ROI from external source (e.g. undo)."""
        self._rois[idx] = roi
        self._redraw_all_rois()

    # ── internal helpers ──────────────────────────────────────────────────────

    def _fit_image(self):
        if self._cv_image is None:
            return
        canvas_w = self._canvas.winfo_width() or 800
        canvas_h = self._canvas.winfo_height() or 600
        img_h, img_w = self._cv_image.shape[:2]
        self._zoom = min(canvas_w / img_w, canvas_h / img_h, 1.0)

    def _img_to_canvas(self, x, y) -> Tuple[float, float]:
        return x * self._zoom, y * self._zoom

    def _canvas_to_img(self, cx, cy) -> Tuple[float, float]:
        # account for scroll offset
        ox = self._canvas.canvasx(0)
        oy = self._canvas.canvasy(0)
        return (cx + ox) / self._zoom, (cy + oy) / self._zoom

    def _redraw_canvas(self):
        self._canvas.delete("all")
        if self._cv_image is None:
            return
        img_h, img_w = self._cv_image.shape[:2]
        dw = max(1, int(img_w * self._zoom))
        dh = max(1, int(img_h * self._zoom))
        rgb = cv2.cvtColor(self._cv_image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS)
        self._tk_image = ImageTk.PhotoImage(pil)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_image, tags="img")
        self._canvas.config(scrollregion=(0, 0, dw, dh))
        self._redraw_all_rois()

    def _redraw_all_rois(self):
        # remove old rect/label canvas items
        for item_id in list(self._rect_ids.values()) + list(self._label_ids.values()):
            self._canvas.delete(item_id)
        self._rect_ids.clear()
        self._label_ids.clear()

        for idx in range(len(self._rois)):
            roi = self._rois[idx]
            if roi is None:
                continue
            x, y, w, h = roi
            cx0, cy0 = self._img_to_canvas(x, y)
            cx1, cy1 = self._img_to_canvas(x + w, y + h)

            if idx == self._active_patch:
                outline = self.COLOR_ACTIVE
                width = 2
            else:
                outline = self.COLOR_DONE
                width = 1

            rid = self._canvas.create_rectangle(
                cx0, cy0, cx1, cy1, outline=outline, width=width, tags=f"roi_{idx}"
            )
            # reference color swatch inside the rect corner
            lid = self._canvas.create_text(
                cx0 + 2,
                cy0 + 2,
                text=self.roi_labels[idx] if self.roi_labels else str(idx + 1),
                fill=outline,
                anchor=tk.NW,
                font=("Helvetica", 8, "bold"),
                tags=f"label_{idx}",
            )
            self._rect_ids[idx] = rid
            self._label_ids[idx] = lid

    # ── mouse events ──────────────────────────────────────────────────────────

    def _on_press(self, event):
        if self._cv_image is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        if self._corner_callback is not None:
            height, width = self._cv_image.shape[:2]
            if not (0 <= ix < width and 0 <= iy < height):
                return
            self._corners.append((ix, iy))
            x, y = self._img_to_canvas(ix, iy)
            self._canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="yellow", tags="corner")
            self._canvas.create_text(
                x + 10, y, text=str(len(self._corners)), fill="yellow", tags="corner"
            )
            if len(self._corners) == 4:
                callback, corners = self._corner_callback, self._corners[:]
                self.cancel_corner_selection()
                callback(corners)
            return
        self._draw_start = (ix, iy)
        if self._draw_rect_id:
            self._canvas.delete(self._draw_rect_id)
            self._draw_rect_id = None

    def _on_drag(self, event):
        if self._draw_start is None or self._cv_image is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        sx, sy = self._draw_start
        cx0, cy0 = self._img_to_canvas(min(sx, ix), min(sy, iy))
        cx1, cy1 = self._img_to_canvas(max(sx, ix), max(sy, iy))
        if self._draw_rect_id:
            self._canvas.coords(self._draw_rect_id, cx0, cy0, cx1, cy1)
        else:
            self._draw_rect_id = self._canvas.create_rectangle(
                cx0, cy0, cx1, cy1, outline=self.COLOR_ACTIVE, width=2, dash=(4, 2), tags="drawing"
            )

    def _on_release(self, event):
        if self._draw_start is None or self._cv_image is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        sx, sy = self._draw_start
        self._draw_start = None
        if self._draw_rect_id:
            self._canvas.delete(self._draw_rect_id)
            self._draw_rect_id = None

        x = int(min(sx, ix))
        y = int(min(sy, iy))
        w = int(abs(ix - sx))
        h = int(abs(iy - sy))
        if w < 3 or h < 3:
            return  # too small, ignore

        img_h, img_w = self._cv_image.shape[:2]
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = min(w, img_w - x)
        h = min(h, img_h - y)

        self._previous_roi = self._rois[self._active_patch]
        self._rois[self._active_patch] = (x, y, w, h)
        self._redraw_all_rois()
        self._on_roi_drawn(self._active_patch, x, y, w, h)

    def _cancel_draw(self, event=None):
        self.cancel_corner_selection()
        self._draw_start = None
        if self._draw_rect_id:
            self._canvas.delete(self._draw_rect_id)
            self._draw_rect_id = None

    def _on_mousewheel(self, event):
        # determine direction
        if event.num == 4 or event.delta > 0:
            factor = self.ZOOM_STEP
        else:
            factor = 1.0 / self.ZOOM_STEP

        new_zoom = max(self.ZOOM_MIN, min(self.ZOOM_MAX, self._zoom * factor))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        self._zoom = new_zoom
        self._redraw_canvas()

    def zoom_in(self):
        self._zoom = min(self.ZOOM_MAX, self._zoom * self.ZOOM_STEP)
        self._redraw_canvas()

    def zoom_out(self):
        self._zoom = max(self.ZOOM_MIN, self._zoom / self.ZOOM_STEP)
        self._redraw_canvas()

    def zoom_fit(self):
        self._fit_image()
        self._redraw_canvas()
