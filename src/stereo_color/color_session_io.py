"""Image/JSON resolution shared by the color editor and dataset window."""

import json
from pathlib import Path
import numpy as np

from .calibration_image_io import is_raw, read_capture_metadata
from .color_space import srgb_to_linear

SIDES = {"left": "Esquerda", "right": "Direita", "esquerda": "Esquerda", "direita": "Direita"}
IMAGE_SUFFIXES = (".bayer12p", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def camera_identity(metadata, fallback="Esquerda"):
    side = SIDES.get(str(metadata.get("camera", metadata.get("side", ""))).lower(), fallback)
    serial = str(metadata.get("DeviceSerialNumber", metadata.get("serial", ""))).strip()
    model = str(metadata.get("DeviceModelName", metadata.get("model", ""))).strip()
    return side, serial, model


def resolve_image_input(path):
    """An image loads its sibling JSON; a JSON resolves its matching image.

    A list is a saved color dataset and is routed to the dataset window by the GUI.
    Ambiguous image siblings require selecting an image explicitly.
    """
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".json":
        return str(path), None, read_capture_metadata(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return None, str(path), data
    if not isinstance(data, dict):
        raise ValueError("JSON deve conter metadados de captura ou uma lista de imagens.")
    for key in ("image_path", "image_file", "path", "filename"):
        if data.get(key):
            stored = Path(data[key])
            for candidate in (path.parent / stored.name, path.parent / stored, stored):
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
                    return str(candidate.resolve()), str(path), data
    # Also support capture.bayer12p.json as well as capture.json.
    base = path.with_suffix("")
    if base.is_file() and base.suffix.lower() in IMAGE_SUFFIXES:
        return str(base), str(path), data
    matches = [
        p
        for p in path.parent.iterdir()
        if p.is_file() and p.stem == path.stem and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    if len(matches) != 1:
        raise ValueError(
            "Selecione a imagem e use «Imagem + JSON»: imagem correspondente ausente ou ambígua."
        )
    return str(matches[0]), str(path), data


def input_encoding(path, metadata, fallback="sRGB"):
    if is_raw(path):
        return "Linear"
    encoding = str(metadata.get("encoding", "")).lower()
    if encoding in ("linear", "srgb"):
        return "Linear" if encoding == "linear" else "sRGB"
    if str(metadata.get("GammaEnable", "")).lower() in ("1", "true", "on"):
        return "Gamma câmera"
    if str(metadata.get("GammaEnable", "")).lower() in ("0", "false", "off"):
        return "Linear"
    return fallback


def linearize_image(image, encoding, metadata=None):
    pixels = image.astype(np.float32)
    if image.dtype == np.uint8:
        pixels /= 255.0
    elif image.dtype == np.uint16:
        pixels /= 65535.0
    if not np.isfinite(pixels).all():
        raise ValueError("Imagem contém pixels não finitos.")
    if encoding == "sRGB":
        return srgb_to_linear(pixels).astype(np.float32)
    if encoding == "Gamma câmera":
        gamma = float((metadata or {}).get("Gamma", 0))
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("O JSON precisa informar Gamma > 0 para decodificar Gamma câmera.")
        return np.maximum(pixels, 0) ** (1.0 / gamma)
    if encoding != "Linear":
        raise ValueError("Codificação da imagem inválida.")
    return pixels


def load_color_dataset(path):
    """Relocate image paths and prefer capture identity over stale GUI labels."""
    path = Path(path).resolve()
    samples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or not samples:
        raise ValueError("Conjunto JSON deve conter uma lista de imagens.")
    normalized = []
    for entry in samples:
        s = dict(entry)
        stored = Path(s.get("path", s.get("name", "")))
        name = Path(s.get("name", stored.name)).name
        candidates = (
            path.parent / stored.parent.name / name,
            path.parent / name,
            path.parent / stored,
            stored,
        )
        resolved = next((p.resolve() for p in candidates if p.is_file()), None)
        if resolved:
            s["path"] = str(resolved)
            metadata = read_capture_metadata(resolved)
        else:
            s["path"] = str(candidates[0])
            metadata = {}
        metadata = {**s.get("capture_metadata", {}), **metadata}
        folder_side = SIDES.get(stored.parent.name.lower())
        fallback = folder_side or SIDES.get(str(s.get("camera", "")).lower())
        side, serial, model = camera_identity(metadata, fallback)
        if side not in ("Esquerda", "Direita"):
            raise ValueError(f"{name}: câmera desconhecida.")
        colors = np.asarray(s.get("colors"), float)
        valid = np.asarray(s.get("valid"), bool)
        if (
            colors.shape != (24, 3)
            or valid.shape != (24,)
            or np.any(valid & ~np.isfinite(colors).all(1))
        ):
            raise ValueError(f"{name}: medições inválidas.")
        rois = s.get("rois")
        if rois is not None and len(rois) != 24:
            raise ValueError(f"{name}: esperado 24 ROIs.")
        distance = s.get("distance_m")
        if distance is not None and (not np.isfinite(distance) or distance <= 0):
            raise ValueError(f"{name}: distância inválida.")
        encoding = "Linear" if is_raw(s["path"]) else s.get("encoding", "sRGB")
        if encoding not in ("sRGB", "Linear", "Gamma câmera"):
            raise ValueError(f"{name}: codificação inválida.")
        s.update(
            camera=side,
            name=name,
            encoding=encoding,
            capture_metadata=metadata,
            serial=serial,
            model=model,
            validation=bool(s.get("validation", False)),
        )
        normalized.append(s)
    return normalized
