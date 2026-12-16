"""Calibrate the BayerRG12p stereo preview profile from paired laboratory RAWs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .calibration_image_io import raw_settings, read_color_image
from .color_processing import filtered_lab
from .optimizer import inside, main as optimize
from .preview import pair_intensity, render

SIDES = ("left", "right")
HERE = Path(__file__).resolve().parents[1]


def chart_colors(lab, boxes, factor):
    rgb8 = render(lab, factor)
    display_lab = cv2.cvtColor(rgb8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    return np.array([inside(display_lab, box).mean((0, 1))[1:] for box in boxes])


def fit_chroma(samples, target):
    if len(samples) < 2:
        raise ValueError(
            "Need at least two dark stereo pairs with a tracked chart for leave-one-pair-out fitting."
        )
    ridge = np.diag([120, 120, 8])
    fits = []
    for held_out in range(len(samples)):
        training = samples[:held_out] + samples[held_out + 1 :]
        x = np.concatenate(training)
        x = np.column_stack([x, np.ones(len(x))])
        y = np.tile(target, (len(training), 1))
        fits.append(np.linalg.solve(x.T @ x + ridge, x.T @ y + ridge @ np.eye(3, 2)))
    return np.mean(fits, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--regions",
        type=Path,
        default=Path(__file__).with_name("profiles") / "lab_processing_regions.json",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    calibrate(args.folder, args.regions, args.output)


def calibrate(folder, regions_file, output_dir):
    regions = json.loads(regions_file.read_text())
    ref = regions["reference_frame"]
    files = {s: {p.stem: p for p in (folder / s).glob("*.bayer12p")} for s in SIDES}
    if files["left"].keys() != files["right"].keys() or ref not in files["left"]:
        raise ValueError(
            "Expected matching left/right frame names, including the configured reference frame."
        )
    for paths in files.values():
        for p in paths.values():
            settings = raw_settings(p)
            if settings["pixel_format"] != "BayerRG12p" or settings["cfa"] != "RGGB":
                raise ValueError(f"{p}: the CUDA preview expects BayerRG12p RGGB.")
    # CUDA uses a fixed chroma multiplier and accepts positive denoise sigma.
    optimize(
        [
            "--folder",
            str(folder),
            "--regions",
            str(regions_file),
            "--output",
            str(output_dir),
            "--saturations",
            "1.125",
            "--denoise-values",
            ".25",
            ".5",
            ".75",
            "1",
            "1.5",
        ]
    )
    cameras = json.loads((output_dir / "search_report.json").read_text())["cameras"]
    boxes = {s: {Path(t["image"]).stem: t["rois"] for t in cameras[s]["tracking"]} for s in SIDES}
    target = {}
    dark = {s: [] for s in SIDES}
    for frame in sorted(files["left"]):
        if not all(boxes[s][frame] for s in SIDES):
            continue
        labs = {}
        for s in SIDES:
            c = cameras[s]["selected"]
            rgb = read_color_image(files[s][frame])[..., ::-1]
            labs[s] = filtered_lab(
                rgb, np.array(c["wb"]), np.array(c["ccm"]), c["denoise_lab_sigma"]
            )
        factor = pair_intensity(labs)
        if frame == ref and factor > 2.9:
            raise ValueError("Choose a brighter chart frame as reference.")
        if frame == ref or factor > 2.9:
            for s in SIDES:
                colors = chart_colors(labs[s], boxes[s][frame], factor)
                if frame == ref:
                    target[s] = colors
                else:
                    dark[s].append(colors)
    profile = {}
    for s in SIDES:
        if s not in target:
            raise ValueError("Reference chart missing from tracking results.")
        c = cameras[s]["selected"]
        profile[s] = dict(
            serial=str(c["serial"]),
            linear_rgb=(np.array(c["ccm"]) * c["wb"]).ravel().tolist(),
            chroma=fit_chroma(dark[s], target[s]).ravel().tolist(),
            denoise_sigma=c["denoise_lab_sigma"],
        )
    output = output_dir / "shadow_preview.yaml"
    output.write_text(yaml.safe_dump(profile, sort_keys=False))
    (output_dir / "regions.json").write_text(json.dumps(regions, indent=2))
    print(f'{len(dark["left"])} dark pairs. CUDA preview profile: {output.resolve()}')


if __name__ == "__main__":
    main()
