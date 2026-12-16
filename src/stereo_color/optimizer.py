#!/usr/bin/env python3
"""Tune processing using existing lab RAWs, without acquisition or exposure gain.

Noise is a spatial high-pass MAD proxy on a reviewed flat ROI, NOT temporal SNR.
Select richer colors only under noise/detail/neutrality limits relative to WB.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lab-processing-mpl")
from .calibration_image_io import display_bgr, read_capture_metadata, read_color_image
from .calibration_preview_core import load_color
from .ccm_noise import (
    Observations,
    camera_white,
    fit_color_matrix,
    noise_amplification,
    prepare_sample,
)
from .chart_detection import chart_rois
from .chart_tracking import ChartTemplate
from .color_processing import filtered_lab, finish, process, validate_controls
from .multi_image_color import sample_image


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def hp_sigma(channel):
    # Robust high-pass noise proxy. Demosaicing introduces correlations, so only
    # comparisons on the SAME input pixels/ROI are used, not absolute sensor SNR.
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
    residual = cv2.filter2D(channel.astype(np.float32), -1, kernel)[3:-3, 3:-3]
    median = np.median(residual)
    return float(np.median(np.abs(residual - median)) / 0.67448975)


def noise(lab):
    return dict(
        luma=hp_sigma(lab[..., 0]),
        chroma=float(np.sqrt((hp_sigma(lab[..., 1]) ** 2 + hp_sigma(lab[..., 2]) ** 2) / 2)),
    )


def edge_map(luma):
    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def tile(image, roi, pad=10):
    x, y, w, h = map(int, roi)
    height, width = image.shape[:2]
    if x < 0 or y < 0 or w < 8 or h < 8 or x + w > width or y + h > height:
        raise ValueError(f"Invalid ROI: {roi}")
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(width, x + w + pad), min(height, y + h + pad)
    return image[y0:y1, x0:x1], (x - x0, y - y0, w, h)


def inside(image, roi):
    x, y, w, h = roi
    return image[y : y + h, x : x + w]


def patch_means(lab, rois):
    return np.array([lab[y : y + h, x : x + w].mean((0, 1)) for x, y, w, h in rois])


def evaluate_frame(rgb, rois, regions, wb, models, strengths, saturations):
    flat, flat_roi = tile(rgb, regions["noise_roi"])
    detail, detail_roi = tile(rgb, regions["detail_roi"])
    charts = None
    local_rois = []
    if rois:
        x0 = min(r[0] for r in rois)
        y0 = min(r[1] for r in rois)
        x1 = max(r[0] + r[2] for r in rois)
        y1 = max(r[1] + r[3] for r in rois)
        # Keep 10 px padding so filters see the same neighborhood as full frames.
        x0 = max(0, x0 - 10)
        y0 = max(0, y0 - 10)
        charts = rgb[y0 : min(rgb.shape[0], y1 + 10), x0 : min(rgb.shape[1], x1 + 10)]
        local_rois = [(x - x0, y - y0, w, h) for x, y, w, h in rois]
    base_lab = filtered_lab(flat, wb, np.eye(3), 0)
    base_noise = noise(inside(base_lab, flat_roi))
    base_detail = inside(filtered_lab(detail, wb, np.eye(3), 0), detail_roi)[..., 0]
    edges = edge_map(base_detail)
    mask = edges > max(0.5, float(np.percentile(edges, 92)))
    base_edge = float(np.mean(edges[mask])) if mask.any() else 1.0
    base_patches = (
        patch_means(filtered_lab(charts, wb, np.eye(3), 0), local_rois)
        if charts is not None
        else None
    )
    out = []
    for name, model in models.items():
        C = model["ccm"]
        for strength in strengths:
            labs = [filtered_lab(part, wb, C, strength) for part in (flat, detail)]
            chart_lab = filtered_lab(charts, wb, C, strength) if charts is not None else None
            flat_noise = noise(inside(labs[0], flat_roi))
            d = inside(labs[1], detail_roi)[..., 0]
            edge_ratio = (
                float(edge_map(d)[mask].mean() / max(base_edge, 1e-9)) if mask.any() else 1.0
            )
            chart_patches = patch_means(chart_lab, local_rois) if chart_lab is not None else None
            for sat in saturations:
                # Saturation scales a/b: noise and patch chroma scale identically.
                n = dict(luma=flat_noise["luma"], chroma=flat_noise["chroma"] * sat)
                rendered = finish(labs[0], sat)
                high = float(np.mean(np.any((rendered < 0) | (rendered > 1), axis=2)))
                row = dict(
                    model=name,
                    denoise_lab_sigma=strength,
                    saturation=sat,
                    luma_noise_ratio=n["luma"] / max(base_noise["luma"], 1e-5),
                    chroma_noise_ratio=n["chroma"] / max(base_noise["chroma"], 1e-5),
                    edge_ratio=edge_ratio,
                    flat_gamut_fraction=high,
                )
                if chart_lab is not None:
                    patches = chart_patches.copy()
                    patches[:, 1:] *= sat
                    base_chroma = np.linalg.norm(base_patches[:18, 1:], axis=1).mean()
                    row["color_chroma_ratio"] = float(
                        np.linalg.norm(patches[:18, 1:], axis=1).mean() / max(base_chroma, 1e-5)
                    )
                    # Drift of the already balanced neutral chroma, in Lab units.
                    row["neutral_drift"] = float(
                        np.linalg.norm(patches[18:23, 1:] - base_patches[18:23, 1:], axis=1).mean()
                    )
                out.append(row)
    return out, base_noise


def folder_models(root, side, paths, regions, regularizations):
    """Fit one camera model to every accepted chart observation in the folder."""
    ref_path = root / side / (regions["reference_frame"] + ".bayer12p")
    reference = read_color_image(ref_path)
    ref_rois = chart_rois(regions[side]["chart_corners"], reference.shape)
    # Tracker shrinks projected rectangles again. Larger central reference boxes
    # prevent otherwise valid distant charts from disappearing due to rounding.
    expanded = []
    for x, y, w, h in ref_rois:
        nw, nh = round(w * 1.6), round(h * 1.6)
        expanded.append((x - (nw - w) // 2, y - (nh - h) // 2, nw, nh))
    tracker = ChartTemplate(reference, expanded)
    prepared = []
    tracking = []
    frame_rois = {}
    for path in paths:
        metadata = read_capture_metadata(path)
        if (
            str(metadata.get("serial", metadata.get("DeviceSerialNumber", "")))
            != regions[side]["serial"]
        ):
            raise ValueError(f"{path}: camera serial does not match regions file")
        image = read_color_image(path)
        rois = None
        fit_status = "no chart"
        try:
            rois = ref_rois if path == ref_path else tracker.locate(image)
            status = "tracked"
        except ValueError as exc:
            status = str(exc)
        if rois:
            colors, valid = sample_image(image, rois, "Linear")
            try:
                if valid.sum() < 8:
                    raise ValueError("fewer than eight usable patches")
                prepared.append(prepare_sample(colors, valid))
                fit_status = "used"
            except ValueError as exc:
                fit_status = str(exc)
        frame_rois[path.name] = rois
        tracking.append(
            dict(
                image=path.name,
                chart_status=status,
                fit_status=fit_status,
                valid_patches=int(valid.sum()) if rois else 0,
                rois=rois,
            )
        )
        print(side, "chart", path.name, status, "fit:", fit_status, flush=True)
    if not prepared:
        raise ValueError(f"{side}: no usable chart observations for a folder-wide fit")
    white = camera_white(prepared)
    full_wb = 1.0 / white
    wb = full_wb / full_wb[1]
    obs = Observations(prepared)
    models = {"wb_only": dict(ccm=np.eye(3), noise_model_max=1.0)}
    for reg in regularizations:
        C = fit_color_matrix(obs, full_wb, reg)
        naf, _ = noise_amplification(C, white)
        models[f"wpp_{reg:g}"] = dict(ccm=C, noise_model_max=float(max(naf)))
    return wb, models, tracking, frame_rois


def summarize_candidates(measurements, models, strengths, saturations, args):
    candidates = []
    for name, model in models.items():
        for strength in strengths:
            for sat in saturations:
                rows = [
                    r
                    for r in measurements
                    if r["model"] == name
                    and r["denoise_lab_sigma"] == strength
                    and r["saturation"] == sat
                ]
                row = dict(
                    model=name,
                    denoise_lab_sigma=strength,
                    saturation=sat,
                    noise_model_max=model["noise_model_max"],
                )
                for key, pct in [
                    ("luma_noise_ratio", 100),
                    ("chroma_noise_ratio", 100),
                    ("edge_ratio", 0),
                    ("neutral_drift", 100),
                    ("flat_gamut_fraction", 100),
                    ("color_chroma_ratio", 0),
                ]:
                    values = [r[key] for r in rows if key in r]
                    row[key] = float(np.percentile(values, pct)) if values else None
                chroma = [r["color_chroma_ratio"] for r in rows if "color_chroma_ratio" in r]
                row["color_chroma_max"] = float(max(chroma)) if chroma else None
                row["color_chroma_median"] = float(np.median(chroma)) if chroma else None
                row["image_count"] = len(rows)
                row["chart_image_count"] = len(chroma)
                row["eligible"] = (
                    row["luma_noise_ratio"] <= args.noise_limit
                    and row["chroma_noise_ratio"] <= args.noise_limit
                    and row["edge_ratio"] >= args.edge_min
                    and row["neutral_drift"] is not None
                    and row["neutral_drift"] <= 1.5
                    and row["flat_gamut_fraction"] <= 0.001
                    and row["noise_model_max"] <= 1.35
                    and row["color_chroma_max"] is not None
                    and row["color_chroma_max"] <= 1.35
                )
                candidates.append(row)
    return candidates


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--regions",
        default=str(Path(__file__).with_name("profiles") / "lab_processing_regions.json"),
    )
    parser.add_argument("--noise-limit", type=float, default=1.0)
    parser.add_argument("--edge-min", type=float, default=0.95)
    parser.add_argument(
        "--regularizations",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0],
    )
    parser.add_argument(
        "--denoise-values", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    )
    parser.add_argument(
        "--saturations", type=float, nargs="+", default=[1.0, 1.025, 1.05, 1.075, 1.1, 1.125, 1.15]
    )
    parser.add_argument(
        "--apply-config", help="Apply an already selected processing.json instead of searching."
    )
    args = parser.parse_args(argv)
    if (
        not np.isfinite(args.noise_limit)
        or args.noise_limit <= 0
        or not np.isfinite(args.edge_min)
        or not 0 < args.edge_min <= 1
    ):
        parser.error("Noise limit must be positive; edge minimum must be between 0 and 1.")
    if any(not np.isfinite(r) or r < 0 for r in args.regularizations):
        parser.error("Regularizations must be finite and nonnegative.")
    for strength in args.denoise_values:
        validate_controls(strength, 1.0)
    for saturation in args.saturations:
        validate_controls(0.0, saturation)
    root = Path(args.folder)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    regions = json.loads(Path(args.regions).read_text())
    report = {
        "exposure_gain": 1.0,
        "noise_measure": "spatial high-pass MAD proxy in fixed flat ROI; not temporal sensor SNR",
        "limits": dict(
            noise_max=args.noise_limit,
            edge_min=args.edge_min,
            neutral_drift_max_lab=1.5,
            max_chroma_gain=1.35,
        ),
        "cameras": {},
    }
    configs = {}
    if args.apply_config:
        configs = json.loads(Path(args.apply_config).read_text())["cameras"]
    for side in ("left", "right"):
        paths = sorted((root / side).glob("*.bayer12p"))
        if not paths:
            raise ValueError(f"No real Bayer12p files in {root/side}")
        if args.apply_config:
            chosen = configs[side]
        else:
            wb, models, tracking, frame_rois = folder_models(
                root, side, paths, regions, args.regularizations
            )
            measurements = []
            for path in paths:
                metadata = read_capture_metadata(path)
                if (
                    str(metadata.get("serial", metadata.get("DeviceSerialNumber", "")))
                    != regions[side]["serial"]
                ):
                    raise ValueError(f"{path}: camera serial does not match regions file")
                image = read_color_image(path)
                rois = frame_rois[path.name]
                print(side, "evaluate", path.name, flush=True)
                rows, base_noise = evaluate_frame(
                    image[..., ::-1],
                    rois,
                    regions[side],
                    wb,
                    models,
                    args.denoise_values,
                    args.saturations,
                )
                for row in rows:
                    row["image"] = path.name
                    measurements.append(row)
            candidates = summarize_candidates(
                measurements, models, args.denoise_values, args.saturations, args
            )
            eligible = [c for c in candidates if c["eligible"]]
            if not eligible:
                raise ValueError(f"{side}: no candidate meets noise/detail limits")
            # Richest measured chart chroma under explicit noise/detail constraints;
            # this is a bounded visual choice, not calibrated color accuracy.
            best = max(eligible, key=lambda r: (r["color_chroma_ratio"], -r["chroma_noise_ratio"]))
            chosen = dict(
                serial=regions[side]["serial"],
                wb=wb.tolist(),
                ccm=models[best["model"]]["ccm"].tolist(),
                denoise_lab_sigma=best["denoise_lab_sigma"],
                saturation=best["saturation"],
                model=best["model"],
                exposure_gain=1.0,
                clahe=False,
                sharpening=False,
                metrics=best,
            )
            configs[side] = chosen
            report["cameras"][side] = dict(
                selected=chosen,
                candidates=candidates,
                tracking=tracking,
                fit_source="all usable chart observations",
                selection="worst-case constraints and maximin chroma gain",
                candidate_count=len(candidates),
            )
            save_json(output / f"{side}_measurements.json", measurements)
            print("SELECTED", side, json.dumps(chosen), flush=True)
        folder = output / side
        folder.mkdir()
        old_paths = list(root.glob(f"color_{side}*_spinnaker.yaml"))
        old = load_color(old_paths[0]) if old_paths else None
        for path in paths:
            image = read_color_image(path)
            rgb = image[..., ::-1]
            metadata = read_capture_metadata(path)
            if (
                str(metadata.get("serial", metadata.get("DeviceSerialNumber", "")))
                != chosen["serial"]
            ):
                raise ValueError(f"{path}: processing config serial mismatch")
            processed = process(rgb, chosen)
            cv2.imwrite(str(folder / (path.stem + ".png")), processed)
            if path.stem == regions["reference_frame"]:
                baseline = display_bgr((rgb * np.array(chosen["wb"]))[..., ::-1])
                panels = [("Original", display_bgr(image)), ("Somente WB", baseline)]
                if old:
                    panels.append(
                        ("YAML anterior", display_bgr((rgb * old["wb"] @ old["ccm"].T)[..., ::-1]))
                    )
                panels.append(("Processamento escolhido", processed))
                blocks = []
                for title, preview in panels:
                    small = cv2.resize(preview, (606, 465), interpolation=cv2.INTER_AREA)
                    header = np.full((46, 606, 3), 245, np.uint8)
                    cv2.putText(
                        header,
                        title,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (20, 20, 20),
                        1,
                        cv2.LINE_AA,
                    )
                    blocks.append(np.vstack([header, small]))
                cv2.imwrite(str(output / f"{side}_comparison.png"), np.hstack(blocks))
                # Actual pixels at native resolution around face, chart and background.
                crops = []
                for title, preview in panels:
                    x, y, w, h = regions[side]["detail_roi"]
                    crop = preview[y : y + h, x : x + w]
                    head = np.full((36, w, 3), 245, np.uint8)
                    cv2.putText(head, title, (5, 24), 0, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
                    crops.append(np.vstack([head, crop]))
                cv2.imwrite(str(output / f"{side}_detail.png"), np.hstack(crops))
    save_json(
        output / "processing.json",
        dict(
            exposure_gain=1.0,
            cameras=configs,
            description="Fixed WB, neutral-preserving CCM, bilateral Lab denoise, moderate chroma. No digital exposure adjustment.",
        ),
    )
    save_json(output / "search_report.json", report)
    print("Output:", output)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
