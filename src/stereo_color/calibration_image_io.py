"""Color images and PFNC Bayer12p, preserving linear measurement precision.

PFNC 12p: P0=B0|((B1&15)<<8), P1=(B1>>4)|(B2<<4).
Bayer12Packed is a different layout and is deliberately rejected.
"""

import json
from pathlib import Path
import cv2
import numpy as np

from .color_space import linear_to_srgb

IMAGE_TYPES = [
    ("Imagens e Bayer12p", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.bayer12p"),
    ("Bayer12p bruto", "*.bayer12p"),
    ("Todos os arquivos", "*.*"),
]
SESSION_TYPES = [
    ("Imagem ou JSON", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif *.bayer12p *.json"),
    *IMAGE_TYPES,
]


class MissingRawMetadata(ValueError):
    pass


def is_raw(path):
    return Path(path).suffix.lower() == ".bayer12p"


def read_capture_metadata(path, metadata_path=None):
    """Read an explicit JSON or an adjacent capture JSON; never execute its contents."""
    candidates = (
        [Path(metadata_path)]
        if metadata_path
        else [Path(path).with_suffix(".json"), Path(str(path) + ".json")]
    )
    for candidate in candidates:
        if candidate.exists():
            try:
                meta = json.loads(candidate.read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                raise ValueError(f"Metadados inválidos: {candidate}: {exc}") from exc
            if not isinstance(meta, dict):
                raise ValueError("Metadados da imagem devem ser um objeto JSON.")
            return meta
    if metadata_path:
        raise ValueError(f"JSON não encontrado: {metadata_path}")
    return {}


def raw_settings(path, defaults=None, metadata_path=None):
    meta = read_capture_metadata(path, metadata_path)
    base = defaults or {}

    def pick(*names, default=None):
        for source in (meta, base):
            for name in names:
                if name in source:
                    return source[name]
        return default

    width = pick("width", "Width")
    height = pick("height", "Height")
    if width is None or height is None:
        raise MissingRawMetadata("Bayer12p sem largura/altura. Informe os parâmetros da captura.")
    fmt = str(pick("pixel_format", "PixelFormat", default="BayerRG12p"))
    patterns = {
        "BayerRG12p": "RGGB",
        "BayerGR12p": "GRBG",
        "BayerGB12p": "GBRG",
        "BayerBG12p": "BGGR",
    }
    if fmt not in patterns:
        raise ValueError(
            f"Formato {fmt} não suportado; esperado PFNC Bayer*12p, não Bayer*12Packed."
        )
    packing = str(pick("packing", default="PFNC_12p"))
    if "12Packed" in packing and "not_Bayer" not in packing:
        raise ValueError("Bayer12Packed não é o mesmo empacotamento de Bayer12p.")
    cfa = str(pick("cfa", "bayer_pattern", default=patterns[fmt])).upper()
    if cfa not in ("RGGB", "GRBG", "GBRG", "BGGR"):
        raise ValueError("Padrão CFA inválido.")
    try:
        width = int(width)
        height = int(height)
        stride = int(
            pick("saved_stride_bytes", "stride_bytes", "row_bytes", default=(width * 12 + 7) // 8)
        )
        black = float(pick("black_level_dn", "PixelDynamicRangeMin", default=0))
        white = float(pick("white_level_dn", "PixelDynamicRangeMax", default=4095))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Dimensões/níveis Bayer inválidos.") from exc
    if not (2 <= width <= 32768 and 2 <= height <= 32768 and stride >= (width * 12 + 7) // 8):
        raise ValueError("Dimensões ou stride Bayer inválidos.")
    if not (np.isfinite(black) and np.isfinite(white) and 0 <= black < white <= 4095):
        raise ValueError("Níveis devem satisfazer 0 ≤ preto < branco ≤ 4095.")
    # BlackLevel camera node can be percent, so never assume it means raw DN.
    if str(pick("IspEnable", default="0")).lower() not in ("0", "false", "off"):
        if str(pick("GammaEnable", default="0")).lower() in ("1", "true", "on") or str(
            pick("LUTEnable", default="0")
        ).lower() in ("1", "true", "on"):
            raise ValueError("Captura Bayer com gamma/LUT ativo: resposta linear não confirmada.")
    return dict(
        width=width,
        height=height,
        stride_bytes=stride,
        cfa=cfa,
        pixel_format=fmt,
        black_level_dn=black,
        white_level_dn=white,
    )


def unpack_bayer12p(data, width, height, stride_bytes=None):
    stride = (width * 12 + 7) // 8 if stride_bytes is None else stride_bytes
    payload = (width * 12 + 7) // 8
    if width < 2 or height < 2 or stride < payload:
        raise ValueError("Dimensões/stride inválidos.")
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size != height * stride:
        raise ValueError(
            f"Tamanho Bayer inválido: {raw.size} bytes; esperado {height*stride} ({width}×{height}, stride {stride}). Verifique os metadados."
        )
    rows = raw.reshape(height, stride)
    pairs = width // 2
    block = rows[:, : pairs * 3].reshape(height, pairs, 3).astype(np.uint16)
    result = np.empty((height, width), np.uint16)
    result[:, : pairs * 2 : 2] = block[:, :, 0] | ((block[:, :, 1] & 15) << 8)
    result[:, 1 : pairs * 2 : 2] = (block[:, :, 1] >> 4) | (block[:, :, 2] << 4)
    if width % 2:
        tail = rows[:, pairs * 3 : pairs * 3 + 2].astype(np.uint16)
        result[:, -1] = tail[:, 0] | ((tail[:, 1] & 15) << 8)
    return result


def read_color_image(path, raw_config=None, metadata_path=None):
    if not is_raw(path):
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Não foi possível abrir: {path}")
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Selecione uma imagem colorida RGB/BGR.")
        image = image[..., :3]
        return image
    settings = raw_settings(path, raw_config, metadata_path)
    data = Path(path).read_bytes()
    mosaic = unpack_bayer12p(data, settings["width"], settings["height"], settings["stride_bytes"])
    # Explicit four-letter names avoid OpenCV's legacy two-letter aliases.
    code = getattr(cv2, f'COLOR_Bayer{settings["cfa"]}2BGR')
    bgr = cv2.demosaicing(mosaic, code)
    return np.clip(
        (bgr.astype(np.float32) - settings["black_level_dn"])
        / (settings["white_level_dn"] - settings["black_level_dn"]),
        0,
        1,
    )


def display_bgr(image, exposure=0.0):
    if np.issubdtype(image.dtype, np.floating):
        encoded = linear_to_srgb(image * 2.0**exposure)
        return np.rint(encoded * 255).astype(np.uint8)
    if image.dtype == np.uint16:
        return np.rint(np.clip(image.astype(float) / 65535.0 * 2.0**exposure, 0, 1) * 255).astype(
            np.uint8
        )
    lut = np.clip(np.arange(256, dtype=float) * 2.0**exposure, 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def ask_raw_settings(parent, initial=None):
    import tkinter as tk
    from tkinter import ttk, simpledialog, messagebox

    initial = initial or {}

    class Dialog(simpledialog.Dialog):
        def body(self, master):
            tk.Label(
                master, text="PFNC Bayer12p sem cabeçalho. Valores devem corresponder à captura."
            ).grid(row=0, columnspan=2, pady=6)
            self.entries = {}
            for row, (key, label, default) in enumerate(
                [
                    ("width", "Largura", 2448),
                    ("height", "Altura", 2048),
                    ("stride_bytes", "Bytes por linha (vazio = sem padding)", ""),
                    ("black_level_dn", "Nível preto (DN)", 0),
                    ("white_level_dn", "Nível branco (DN)", 4095),
                ],
                1,
            ):
                tk.Label(master, text=label).grid(row=row, column=0, sticky="w")
                entry = tk.Entry(master)
                entry.insert(0, str(initial.get(key, default)))
                entry.grid(row=row, column=1)
                self.entries[key] = entry
            self.cfa = tk.StringVar(value=initial.get("cfa", "RGGB"))
            ttk.Combobox(
                master,
                textvariable=self.cfa,
                values=["RGGB", "GRBG", "GBRG", "BGGR"],
                state="readonly",
            ).grid(row=6, column=1)
            tk.Label(master, text="CFA efetivo no arquivo").grid(row=6, column=0)
            return self.entries["width"]

        def validate(self):
            try:
                values = {key: entry.get().strip() for key, entry in self.entries.items()}
                if not values["stride_bytes"]:
                    values.pop("stride_bytes")
                values["cfa"] = self.cfa.get()
                values["pixel_format"] = {
                    "RGGB": "BayerRG12p",
                    "GRBG": "BayerGR12p",
                    "GBRG": "BayerGB12p",
                    "BGGR": "BayerBG12p",
                }[values["cfa"]]
                self.values = raw_settings("/tmp/no_metadata_for_bayer_dialog.bayer12p", values)
            except ValueError as exc:
                messagebox.showerror("Bayer12p", str(exc), parent=self)
                return False
            return True

        def apply(self):
            self.result = self.values

    return Dialog(parent, title="Parâmetros Bayer12p").result
