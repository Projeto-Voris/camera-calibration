"""Tk workflow for marking a stereo dataset and calibrating the CUDA preview."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import yaml
from PIL import Image, ImageTk

from .image_canvas import ImageCanvas
from .calibration import HERE, SIDES
from .preview import pair_intensity, render
from .chart_detection import chart_rois

from .color_processing import filtered_lab
from .calibration_image_io import display_bgr, read_capture_metadata, read_color_image


class StereoCalibrationWindow(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("Calibração estéreo Bayer12p")
        self.geometry("1000x720")
        self.folder = None
        self.regions = {}
        self.images = {}
        self.job = None
        self.result = None
        self.side = tk.StringVar(self, "left")
        self.status = tk.StringVar(
            self, "Abra um RAW de referência com a carta visível nas duas câmeras."
        )
        self.frame_name = tk.StringVar(self)
        self.inputs = []
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        for title, command in [
            ("Abrir RAW de referência…", self.open_reference),
            ("Importar regiões…", self.import_regions),
            ("Salvar regiões…", self.save_regions),
            ("Calibrar e exportar…", self.start),
        ]:
            button = ttk.Button(bar, text=title, command=command)
            button.pack(side="left", padx=2, pady=4)
            self.inputs.append(button)
        tools = ttk.Frame(self)
        tools.pack(fill="x")
        for side, title in zip(SIDES, ("Esquerda", "Direita")):
            ttk.Radiobutton(
                tools, text=title, value=side, variable=self.side, command=self.show_image
            ).pack(side="left")
        for title, command in [
            ("4 cantos da carta", self.mark_chart),
            ("Área lisa", lambda: self.mark_box(24)),
            ("Área de detalhe", lambda: self.mark_box(25)),
        ]:
            button = ttk.Button(tools, text=title, command=command)
            button.pack(side="left")
            self.inputs.append(button)
        ttk.Label(self, textvariable=self.status, wraplength=950).pack(fill="x", padx=6)
        self.canvas = ImageCanvas(self, self.box_drawn)
        self.canvas.roi_labels = [str(i + 1) for i in range(24)] + ["Ruído", "Detalhe"]
        self.canvas.pack(fill="both", expand=True)
        bottom = ttk.Frame(self)
        bottom.pack(fill="x")
        ttk.Label(bottom, text="Comparar par").pack(side="left")
        self.frames = ttk.Combobox(bottom, state="readonly", textvariable=self.frame_name)
        self.frames.pack(side="left", padx=4)
        load_profile = ttk.Button(bottom, text="Abrir perfil CUDA…", command=self.open_profile)
        load_profile.pack(side="left")
        self.inputs.append(load_profile)
        self.compare_button = ttk.Button(
            bottom, text="Original / perfil final", state="disabled", command=self.compare
        )
        self.compare_button.pack(side="left")
        self.bind("<Destroy>", self.cleanup, add="+")

    def load_reference(self, path, regions=None):
        path = Path(path)
        if path.parent.name not in SIDES:
            raise ValueError("Selecione um RAW dentro de left/ ou right/.")
        folder = path.parent.parent
        images = {}
        new = {"reference_frame": path.stem}
        for s in SIDES:
            raw = folder / s / path.name
            meta = read_capture_metadata(raw)
            serial = str(meta.get("serial") or meta.get("DeviceSerialNumber") or "")
            if not serial:
                raise ValueError(f"Serial ausente em {raw.name} ({s}).")
            images[s] = display_bgr(read_color_image(raw))
            if regions is None:
                new[s] = {"serial": serial}
            else:
                entry = regions[s]
                if str(entry["serial"]) != serial or regions["reference_frame"] != path.stem:
                    raise ValueError(f"Referência ou serial incompatível ({s}).")
                self.validate(entry, images[s])
                new[s] = dict(entry, serial=serial)
        self.folder, self.regions, self.images = folder, new, images
        names = sorted(
            p.stem
            for p in (folder / "left").glob("*.bayer12p")
            if (folder / "right" / p.name).is_file()
        )
        self.frames.configure(values=names)
        self.frame_name.set(path.stem)
        self.result = None
        self.compare_button.configure(state="disabled")
        self.show_image()

    def open_reference(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("RAW Bayer12p", "*.bayer12p")])
        if path:
            self.guard(lambda: self.load_reference(path))

    def guard(self, action):
        try:
            action()
        except (KeyError, TypeError, ValueError, OSError, cv2.error, yaml.YAMLError) as exc:
            messagebox.showerror("Calibração estéreo", str(exc), parent=self)

    def import_regions(self):
        if not self.folder:
            self.open_reference()
        if not self.folder:
            return
        path = filedialog.askopenfilename(
            parent=self,
            initialdir=Path(__file__).with_name("profiles"),
            filetypes=[("Regiões JSON", "*.json")],
        )
        if path:

            def load():
                regions = json.loads(Path(path).read_text())
                self.load_reference(
                    self.folder / "left" / (regions["reference_frame"] + ".bayer12p"), regions
                )

            self.guard(load)

    @staticmethod
    def validate(entry, image):
        chart_rois(entry.get("chart_corners"), image.shape)
        h, w = image.shape[:2]
        for key in ("noise_roi", "detail_roi"):
            if key not in entry:
                raise ValueError("Marque a área lisa e a área de detalhe nas duas câmeras.")
            x, y, rw, rh = entry[key]
            if min(x, y) < 0 or min(rw, rh) < 8 or x + rw > w or y + rh > h:
                raise ValueError(
                    f"Região inválida: {key}. Use pelo menos 8 × 8 pixels dentro da imagem."
                )

    def show_image(self):
        if not self.images:
            return
        s = self.side.get()
        self.canvas.load_image(self.images[s])
        self.overlays()
        self.canvas.set_active_patch(24)
        self.status.set(
            f"Referência {self.regions['reference_frame']} · serial {self.regions[s]['serial']}"
        )

    def overlays(self):
        entry = self.regions[self.side.get()]
        corners = entry.get("chart_corners")
        rois = chart_rois(corners, self.images[self.side.get()].shape) if corners else [None] * 24
        self.canvas.set_rois(rois + [entry.get("noise_roi"), entry.get("detail_roi")])

    def mark_chart(self):
        if not self.images:
            return
        self.status.set(
            "Clique nos cantos da grade: superior esquerdo, superior direito, inferior direito, inferior esquerdo."
        )

        def selected(corners):
            def accept():
                chart_rois(corners, self.images[self.side.get()].shape)
                self.regions[self.side.get()]["chart_corners"] = corners
                self.show_image()

            self.guard(accept)

        self.canvas.start_corner_selection(selected)

    def mark_box(self, idx):
        if self.images:
            self.canvas.cancel_corner_selection()
            self.canvas.set_active_patch(idx)
            self.status.set(
                "Arraste um retângulo sobre a área lisa."
                if idx == 24
                else "Arraste um retângulo sobre uma região com textura e bordas."
            )

    def box_drawn(self, idx, x, y, w, h):
        if self.job or min(w, h) < 8:
            self.status.set("Use uma área com pelo menos 8 × 8 pixels.")
            self.overlays()
            return
        self.regions[self.side.get()]["noise_roi" if idx == 24 else "detail_roi"] = [x, y, w, h]

    def check_regions(self):
        if not self.images:
            raise ValueError("Abra o par de referência.")
        for s in SIDES:
            self.validate(self.regions[s], self.images[s])

    def save_regions(self):
        def save():
            self.check_regions()
            path = filedialog.asksaveasfilename(
                parent=self, defaultextension=".json", initialfile="regions.json"
            )
            if path:
                Path(path).write_text(json.dumps(self.regions, indent=2))

        self.guard(save)

    def start(self):
        def select_output():
            self.check_regions()
            path = filedialog.asksaveasfilename(
                parent=self,
                title="Nome da nova pasta de resultados",
                initialdir=self.folder.parent,
                initialfile=self.folder.name + "_calibracao",
            )
            if path:
                self.run(Path(path))

        self.guard(select_output)

    def run(self, output):
        self.check_regions()
        if output.exists():
            raise ValueError("Escolha um nome de pasta que ainda não exista.")
        self.temp = tempfile.TemporaryDirectory(prefix=".color-calibration-", dir=output.parent)
        tmp = Path(self.temp.name)
        regions = tmp / "regions.json"
        regions.write_text(json.dumps(self.regions))
        log = tmp / "progress.log"
        with log.open("w") as stream:
            self.job = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "src.stereo_color.calibration",
                    "--folder",
                    str(self.folder),
                    "--regions",
                    str(regions),
                    "--output",
                    str(tmp / "result"),
                ],
                cwd=HERE.parent,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        self.log = log.open()
        self.output = output
        self.status.set("Calibrando os pares Bayer12p…")
        for button in self.inputs:
            button.configure(state="disabled")
        self.after(200, self.poll)

    def poll(self):
        code = self.job.poll()
        lines = self.log.readlines()
        if lines:
            self.status.set(lines[-1].strip()[:240])
        if code is None:
            self.after(250, self.poll)
            return
        self.job = None
        self.log.close()
        if code == 0:
            try:
                if self.output.exists():
                    raise FileExistsError(f"A pasta de destino já existe: {self.output}")
                (Path(self.temp.name) / "result").rename(self.output)
            except OSError as exc:
                self.status.set(str(exc))
                code = 1
        self.temp.cleanup()
        for button in self.inputs:
            button.configure(state="normal")
        if code:
            messagebox.showerror("Falha na calibração", self.status.get(), parent=self)
        else:
            self.result = self.output / "shadow_preview.yaml"
            self.compare_button.configure(state="normal")
            self.status.set(f"Perfil exportado em {self.result}")

    def cleanup(self, event):
        if event.widget is self and self.job:
            self.job.terminate()
            self.job.wait()
            self.log.close()
            self.temp.cleanup()
            self.job = None

    def open_profile(self):
        if not self.images:
            self.open_reference()
        if not self.images:
            return
        path = filedialog.askopenfilename(parent=self, filetypes=[("Perfil CUDA", "*.yaml *.yml")])
        if path:

            def load():
                self.read_profile(Path(path))
                self.result = Path(path)
                self.compare_button.configure(state="normal")
                self.status.set(f"Perfil carregado: {path}")

            self.guard(load)

    def read_profile(self, path):
        profile = yaml.safe_load(path.read_text())
        for s in SIDES:
            camera = profile[s]
            if str(camera["serial"]) != self.regions[s]["serial"]:
                raise ValueError(f"Serial incompatível para {s}.")
            for key, size in (("linear_rgb", 9), ("chroma", 6)):
                values = np.asarray(camera[key], dtype=float)
                if values.shape != (size,) or not np.isfinite(values).all():
                    raise ValueError(f"Coeficientes inválidos: {s} / {key}.")
            if not 0 < float(camera["denoise_sigma"]) <= 10:
                raise ValueError(f"Redução de ruído inválida para {s}.")
        return profile

    def compare(self):
        def show():
            profile = self.read_profile(self.result)
            panels, labs = {}, {}
            for s in SIDES:
                path = self.folder / s / (self.frame_name.get() + ".bayer12p")
                meta = read_capture_metadata(path)
                serial = str(meta.get("serial") or meta.get("DeviceSerialNumber") or "")
                if serial != str(profile[s]["serial"]):
                    raise ValueError(f"Serial incompatível: {path}")
                raw = read_color_image(path)
                panels[s] = display_bgr(raw)
                c = profile[s]
                labs[s] = filtered_lab(
                    raw[..., ::-1],
                    np.ones(3),
                    np.array(c["linear_rgb"]).reshape(3, 3),
                    c["denoise_sigma"],
                )
            factor = pair_intensity(labs)
            window = tk.Toplevel(self)
            window.title(f"{self.frame_name.get()} · Original / perfil final (CPU)")
            width = min(560, max(160, (self.winfo_screenwidth() - 80) // 2))
            for row, s in enumerate(SIDES):
                final = render(labs[s], factor, profile[s]["chroma"])
                for col, (caption, image) in enumerate(
                    [("Original", panels[s]), ("Perfil final", final)]
                ):
                    height = min(
                        int(width * image.shape[0] / image.shape[1]),
                        max(100, (self.winfo_screenheight() - 180) // 2),
                    )
                    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    rgb.thumbnail((width, height), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(rgb)
                    label = ttk.Label(window, text=f"{s} · {caption}", image=photo, compound="top")
                    label.image = photo
                    label.grid(row=row, column=col)

        self.guard(show)
