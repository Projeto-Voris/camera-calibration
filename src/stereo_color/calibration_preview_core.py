"""Color/geometry preview pipeline. Arrays are BGR; YAML gains/matrices are RGB."""

from pathlib import Path
import json

import cv2
import numpy as np

from ..common.image_utils import CLAHE_MODES, apply_clahe
from ..common.yaml_io import load_stereo_calibration, matrix, read_yaml
from .calibration_image_io import is_raw, read_capture_metadata, read_color_image
from .preview import pair_intensity, render
from .color_processing import denoise_lab, postprocess_bgr, validate_controls
from .color_space import linear_to_srgb as encode_srgb, srgb_to_linear as decode_srgb


def load_color(path, side="left"):
    """Read project CCM, linear_calibration, or Spinnaker export without double WB."""
    data = read_yaml(path)
    linear = data.get("linear_calibration", {})
    nodes = data.get("spinnaker_nodes", {})
    settings = data.get("flir_camera_settings", {})
    gains = linear.get("white_balance_gains", data.get("white_balance_gains"))
    if gains is None and nodes:
        gains = [nodes.get("BalanceRatioRed", 1), 1, nodes.get("BalanceRatioBlue", 1)]
    if gains is None and "BalanceRatioRed" in settings:
        gains = [settings["BalanceRatioRed"], 1, settings.get("BalanceRatioBlue", 1)]
    wb = matrix(gains if gains is not None else [1, 1, 1], (3,), "White balance")
    if np.any(wb <= 0):
        raise ValueError("White balance gains must be positive (R, G, B).")
    # The legacy color_correction_matrix can already include WB and exposure.
    # Prefer the explicitly separated linear matrix whenever it is exported.
    value = linear.get(
        "color_matrix",
        data.get(
            "color_matrix",
            data.get("color_correction_matrix", data.get("ccm", data.get(f"color_ccm_{side}"))),
        ),
    )
    if value is None:
        node_gains = nodes.get("ColorTransformationValue", settings.get("gains", {}))
        if node_gains:
            value = [[node_gains[f"Gain{i}{j}"] for j in range(3)] for i in range(3)]
    if value is None and gains is None:
        raise ValueError("No CCM or white_balance_gains found in color YAML.")
    ccm = matrix(value if value is not None else np.eye(3), (3, 3), "CCM")
    domain = str(
        data.get(
            "input_domain",
            data.get("calibration", {}).get("fit_domain", data.get("ccm_domain", "sRGB")),
        )
    ).lower()
    if linear or nodes:
        domain = "linear"
    if domain not in ("linear", "srgb"):
        raise ValueError(f"Unsupported color input domain: {domain}.")
    return dict(
        wb=wb,
        ccm=ccm,
        domain=domain,
        has_wb=gains is not None,
        has_ccm=value is not None,
        path=str(path),
    )


def validate_processing_profile(data):
    """Validate the optimizer's processing.json and keep only executable settings."""
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("cameras"), dict)
        or not data["cameras"]
    ):
        raise ValueError("Processing JSON must contain a nonempty cameras mapping.")
    if float(data.get("exposure_gain", 1)) != 1:
        raise ValueError(
            "Processing profiles must use exposure_gain=1; exposure adjustments are not supported."
        )
    cameras = {}
    for side, entry in data["cameras"].items():
        if side not in ("left", "right") or not isinstance(entry, dict):
            raise ValueError("Processing cameras must be left/right mappings.")
        if float(entry.get("exposure_gain", 1)) != 1:
            raise ValueError(f"{side}: exposure_gain must be 1.")
        if entry.get("sharpening") or entry.get("clahe"):
            raise ValueError(
                "Imported processing profiles must have CLAHE and sharpening disabled."
            )
        wb = matrix(entry.get("wb"), (3,), f"{side} WB")
        if np.any(wb <= 0):
            raise ValueError("WB gains must be positive.")
        ccm = matrix(entry.get("ccm"), (3, 3), f"{side} CCM")
        strength = float(entry.get("denoise_lab_sigma", 0))
        saturation = float(entry.get("saturation", 1))
        validate_controls(strength, saturation)
        cameras[side] = dict(
            serial=str(entry.get("serial", "")).strip(),
            wb=wb.tolist(),
            ccm=ccm.tolist(),
            denoise_lab_sigma=strength,
            saturation=saturation,
            exposure_gain=1.0,
            clahe=False,
            sharpening=False,
        )
    serials = [c["serial"] for c in cameras.values() if c["serial"]]
    if len(serials) != len(set(serials)):
        raise ValueError("Processing profiles must have distinct camera serials.")
    return dict(exposure_gain=1.0, cameras=cameras)


def load_processing_profile(path):
    return validate_processing_profile(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def to_display(value, domain):
    value = encode_srgb(value) if domain == "linear" else np.clip(value, 0, 1)
    return np.rint(value * 255).astype(np.uint8)


def load_images(left_path, right_path="", layout="Single / separate", encoding="Auto"):
    images = [read_color_image(left_path)]
    paths = [left_path]
    if layout == "Side by side":
        if images[0].shape[1] % 2:
            raise ValueError("Combined image width must be even.")
        images = list(np.split(images[0], 2, axis=1))
        paths *= 2
    elif layout == "Top / bottom":
        if images[0].shape[0] % 2:
            raise ValueError("Combined image height must be even.")
        images = list(np.split(images[0], 2, axis=0))
        paths *= 2
    elif right_path:
        images.append(read_color_image(right_path))
        paths.append(right_path)
    result = []
    for image, path in zip(images, paths):
        domain = ("linear" if is_raw(path) else "srgb") if encoding == "Auto" else encoding.lower()
        if is_raw(path) and domain != "linear":
            raise ValueError("Bayer12p images contain linear pixels; select Auto or Linear.")
        scale = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else 1.0
        result.append((image.astype(np.float32) / scale, domain))
    return result


def rectify(images, path, model="Auto", alpha=0.0, saved=False):
    """Stereo rectification or single-camera CameraInfo undistortion at native size."""
    data = read_yaml(path)
    stereo = any(k in data for k in ("K1", "camera_matrix_left", "M1"))
    if stereo:
        c = load_stereo_calibration(path)
        if len(images) == 2 and images[0].shape != images[1].shape:
            raise ValueError("Stereo images must have the same dimensions.")
        size = (images[0].shape[1], images[0].shape[0])
        if saved:
            if not all(k in c for k in ("R1", "R2", "P1", "P2")):
                raise ValueError(
                    "Saved rectification requires R1/R2/P1/P2 (or rect_matrix_*/proj_matrix_*)."
                )
            rs, ps = [c["R1"], c["R2"]], [c["P1"], c["P2"]]
        else:
            if "R" not in c or "T" not in c:
                raise ValueError(
                    "Stereo rectification requires R and T, or saved rectification matrices."
                )
            fisheye = _fisheye(model, data)
            if fisheye:
                _check_fisheye(c["D1"], c["D2"])
                r1, r2, p1, p2, _ = cv2.fisheye.stereoRectify(
                    c["K1"],
                    c["D1"].ravel(),
                    c["K2"],
                    c["D2"].ravel(),
                    size,
                    c["R"],
                    c["T"].reshape(3, 1),
                    flags=cv2.CALIB_ZERO_DISPARITY,
                    balance=alpha,
                )
            else:
                r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
                    c["K1"],
                    c["D1"].ravel(),
                    c["K2"],
                    c["D2"].ravel(),
                    size,
                    c["R"],
                    c["T"].reshape(3, 1),
                    alpha=alpha,
                )
            rs, ps = [r1, r2], [p1, p2]
        ks, ds = [c["K1"], c["K2"]], [c["D1"], c["D2"]]
    else:
        if len(images) != 1:
            raise ValueError("Single-camera YAML needs one image. Load a stereo YAML for a pair.")
        k = matrix(data.get("camera_matrix", data.get("K")), (3, 3), "Camera matrix")
        d = data.get("distortion_coefficients", data.get("dist_coeffs", data.get("D")))
        if isinstance(d, dict):
            d = d["data"]
        d = np.asarray(d, dtype=np.float64).ravel()
        if not np.isfinite(d).all() or d.size not in (4, 5, 8, 12, 14):
            raise ValueError("Invalid distortion coefficients.")
        if k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Camera focal lengths must be positive.")
        size = (images[0].shape[1], images[0].shape[0])
        if saved:
            r = matrix(
                data.get("rectification_matrix", data.get("R")), (3, 3), "Rectification matrix"
            )
            p = matrix(data.get("projection_matrix", data.get("P")), (3, 4), "Projection matrix")
        elif _fisheye(model, data):
            _check_fisheye(d)
            r = np.eye(3)
            p = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k, d, size, r, balance=alpha)
        else:
            r = np.eye(3)
            p, _ = cv2.getOptimalNewCameraMatrix(k, d, size, alpha)
        ks, ds, rs, ps = [k], [d], [r], [p]
    if "image_width" in data and "image_height" in data:
        if size != (int(data["image_width"]), int(data["image_height"])):
            raise ValueError(
                "Image size differs from calibration. Use native, uncropped calibration-size images."
            )
    mapper = (
        cv2.fisheye.initUndistortRectifyMap
        if _fisheye(model, data)
        else cv2.initUndistortRectifyMap
    )
    output = []
    for image, k, d, r, p in zip(images, ks, ds, rs, ps):
        if _fisheye(model, data):
            _check_fisheye(d)
        mx, my = mapper(k, d, r, p, size, cv2.CV_32FC1)
        output.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR))
    return output


def _fisheye(model, data):
    return model == "Fisheye" or (
        model == "Auto"
        and str(data.get("distortion_model", "")).lower() in ("equidistant", "fisheye")
    )


def _check_fisheye(*ds):
    if any(d.size != 4 for d in ds):
        raise ValueError("Fisheye requires four distortion coefficients per camera.")


def run_preview(request):
    sources = load_images(
        request["left"], request.get("right", ""), request["layout"], request["encoding"]
    )
    configs = [
        (
            load_color(request["color_left"])
            if request.get("color_left") and not request.get("processing_profile")
            else None
        ),
        None,
    ]
    if len(sources) == 2 and not request.get("processing_profile"):
        if request.get("share_color"):
            configs[1] = configs[0]
        elif request.get("color_right"):
            configs[1] = load_color(request["color_right"], "right")
        elif request.get("color_left") and "color_ccm_right" in read_yaml(request["color_left"]):
            configs[1] = load_color(request["color_left"], "right")
    profile = (
        validate_processing_profile(request["processing_profile"])
        if request.get("processing_profile")
        else None
    )
    stages = {
        name: [] for name in ("Original", "White balance", "CCM", "Processed", "CLAHE", "Rectified")
    }
    comparisons = {mode: [] for mode in CLAHE_MODES}
    notes = []
    labels = []
    shadow_inputs = []
    for index, (source, encoding) in enumerate(sources):
        config = configs[index]
        side = ("left", "right")[index]
        if profile:
            source_path = (
                request["right"]
                if index == 1 and request["layout"] == "Single / separate"
                else request["left"]
            )
            metadata = read_capture_metadata(source_path)
            serial = str(metadata.get("serial", metadata.get("DeviceSerialNumber", ""))).strip()
            # Combined stereo files have no separate per-camera identity.
            if serial and request["layout"] == "Single / separate":
                matches = [s for s, c in profile["cameras"].items() if c["serial"] == serial]
                if not matches:
                    raise ValueError(
                        f"Image serial {serial} does not match the imported processing profile."
                    )
                side = matches[0]
            if side not in profile["cameras"]:
                raise ValueError(f"No {side} camera in processing profile.")
            entry = profile["cameras"][side]
            config = dict(
                wb=np.asarray(entry["wb"]),
                ccm=np.asarray(entry["ccm"]),
                domain="linear",
                has_wb=True,
                has_ccm=True,
            )
            if not serial:
                notes.append(f"{side}: no image serial; profile assigned by image position.")
        labels.append(side.capitalize())
        stages["Original"].append(to_display(source, encoding))
        domain = config["domain"] if config else encoding
        value = source.copy()
        if domain != encoding:
            value = decode_srgb(value) if domain == "linear" else encode_srgb(value)
        if config:
            notes.append(
                f'{side.capitalize()}: {domain} CCM; RGB WB {np.round(config["wb"], 4).tolist()}\n'
                + np.array2string(config["ccm"], precision=4)
            )
            if request["wb"] and not config["has_wb"]:
                notes.append("No separate WB in YAML: unit gains used; legacy CCM may include WB.")
        elif request["wb"] or request["ccm"]:
            notes.append(f'{("Left", "Right")[index]}: no color YAML; color stages bypassed.')
        # Keep float precision and unclipped values between WB and CCM.
        if request["wb"] and config:
            value = value * config["wb"][::-1]
        stages["White balance"].append(to_display(value, domain))
        if request["ccm"] and config:
            value = (value[..., ::-1] @ config["ccm"].T)[..., ::-1]
        current = to_display(value, domain)
        stages["CCM"].append(current)
        strength = float(
            request.get(
                "denoise_" + side, profile["cameras"][side]["denoise_lab_sigma"] if profile else 0
            )
        )
        saturation = float(
            request.get(
                "saturation_" + side, profile["cameras"][side]["saturation"] if profile else 1
            )
        )
        if request.get("shadows"):
            display = encode_srgb(value) if domain == "linear" else np.clip(value, 0, 1)
            lab = cv2.cvtColor(display.astype(np.float32), cv2.COLOR_BGR2LAB)
            lab = denoise_lab(lab, strength if request.get("postprocess", True) else 0.0)
            shadow_inputs.append(
                (
                    lab,
                    request["shadows"][side]["chroma"],
                    saturation if request.get("postprocess", True) else 1.0,
                )
            )
        elif request.get("postprocess", True) and (strength != 0 or saturation != 1):
            current = postprocess_bgr(value, domain, strength, saturation)
        stages["Processed"].append(current)
        notes.append(
            f"{side}: Lab noise reduction {strength:g}; saturation {saturation:g}; exposure gain 1."
            if request.get("postprocess", True)
            else f"{side}: noise / saturation bypassed; exposure gain 1."
        )
    if shadow_inputs:
        factor = pair_intensity(dict(enumerate(item[0] for item in shadow_inputs)))
        stages["Processed"] = [
            render(lab, factor, chroma, sat) for lab, chroma, sat in shadow_inputs
        ]
        notes.append(f"Intensidade das sombras: {factor:.2f}")
    for current in stages["Processed"]:
        for mode in CLAHE_MODES:
            comparisons[mode].append(apply_clahe(current, mode, request["clip"], request["grid"]))
        stages["CLAHE"].append(
            comparisons[request["clahe_mode"]][-1] if request["clahe"] else current
        )
    final = stages["CLAHE"]
    if request["rectify"]:
        if not request.get("calibration"):
            raise ValueError("Import calibration YAML to enable rectification.")
        final = rectify(
            final, request["calibration"], request["model"], request["alpha"], request["saved"]
        )
    stages["Rectified"] = final
    return dict(
        stages=stages,
        comparisons=comparisons,
        notes=notes,
        request=dict(request),
        camera_labels=labels,
    )
