#!/usr/bin/env python3
"""Review a plan, inspect cameras, or explicitly apply volatile Blackfly S settings.

No SDK is needed for --plan (the default). Requires the vendor's PySpin SDK for
--inspect/--apply. Stop SpinView and other acquisition clients before applying.
An error stops configuration; earlier writes may already have taken effect.
User sets and power-on defaults are never changed by this helper.
"""
import argparse
import json
import math
from pathlib import Path

CONFIG = Path(__file__).with_name("recommended_config.json")


def plan(args, config):
    side = next((s for s, c in config["cameras"].items() if c["serial"] == args.serial), None)
    if args.apply and side is None:
        raise ValueError(
            "Use a serial listed in recommended_config.json after verifying its camera side."
        )
    if args.profile == "isp" and args.apply and (args.wb_red is None or args.wb_blue is None):
        raise ValueError("ISP requires --wb-red and --wb-blue measured for the current scene.")
    fps = args.fps if args.fps is not None else (30.0 if args.profile == "raw" else 20.0)
    if not all(math.isfinite(x) and x > 0 for x in [fps, args.exposure_us]):
        raise ValueError("Exposure and FPS must be finite and positive.")
    if args.exposure_us >= 1e6 / fps:
        raise ValueError(
            "Exposure must be shorter than the frame period; allow readout/trigger margin too."
        )
    for v in (args.wb_red, args.wb_blue):
        if v is not None and (not math.isfinite(v) or v <= 0):
            raise ValueError("White-balance gains must be finite and positive.")
    return dict(
        serial=args.serial,
        side=side,
        profile=args.profile,
        pixel_format="BayerRG12p" if args.profile == "raw" else "BGR8",
        adc="Bit12",
        gain_db=0.0,
        exposure_us=args.exposure_us,
        fps=fps,
        isp=args.profile == "isp",
        gamma_enabled=False,
        lut_enabled=False,
        wb_red=args.wb_red if args.profile == "isp" else None,
        wb_blue=args.wb_blue if args.profile == "isp" else None,
        ccm=args.ccm if args.profile == "isp" else "host processing",
        trigger="existing configuration preserved; inspect separately",
        persistence="volatile; no UserSetSave",
    )


class Nodes:
    def __init__(self, sdk, nodemap):
        self.sdk, self.nm = sdk, nodemap

    def node(self, name, kind, write=False):
        n = getattr(self.sdk, "C" + kind + "Ptr")(self.nm.GetNode(name))
        if not self.sdk.IsAvailable(n) or not self.sdk.IsReadable(n):
            raise RuntimeError(f"{name} unavailable/unreadable in this camera state")
        if write and not self.sdk.IsWritable(n):
            raise RuntimeError(
                f"{name} is not writable; stop acquisition and check dependent features"
            )
        return n

    def enum(self, name, value):
        n = self.node(name, "Enumeration", True)
        entry = n.GetEntryByName(value)
        if not self.sdk.IsAvailable(entry) or not self.sdk.IsReadable(entry):
            raise RuntimeError(f"{name} does not support {value}")
        n.SetIntValue(entry.GetValue())
        actual = n.GetCurrentEntry().GetSymbolic()
        if actual != value:
            raise RuntimeError(f"{name}: requested {value}, got {actual}")
        print(f"{name} = {actual}")

    def boolean(self, name, value):
        # A fixed read-only false is acceptable when disabling an optional stage.
        n = self.node(name, "Boolean")
        if bool(n.GetValue()) != value:
            if not self.sdk.IsWritable(n):
                raise RuntimeError(f"{name} cannot be changed to {value}")
            n.SetValue(value)
        if bool(n.GetValue()) != value:
            raise RuntimeError(f"{name} readback mismatch")
        print(f"{name} = {bool(n.GetValue())}")

    def number(self, name, value):
        n = self.node(name, "Float", True)
        if not n.GetMin() <= value <= n.GetMax():
            raise ValueError(f"{name}={value} outside [{n.GetMin()}, {n.GetMax()}]; not clamped")
        n.SetValue(value)
        actual = n.GetValue()
        if not math.isclose(actual, value, rel_tol=0.002, abs_tol=1e-6):
            raise RuntimeError(f"{name}: requested {value}, read back {actual}")
        print(f"{name} = {actual}")


def configure(nodes, p, config):
    # Set Bayer first so ISP bypass is legal even if the camera was in RGB mode.
    nodes.enum("PixelFormat", "BayerRG12p")
    nodes.boolean("IspEnable", True)
    nodes.boolean("GammaEnable", False)
    nodes.boolean("LUTEnable", False)
    nodes.boolean("SaturationEnable", False)
    nodes.boolean("SharpeningEnable", False)
    nodes.enum("BalanceWhiteAuto", "Off")
    nodes.enum("ColorTransformationSelector", "RGBtoRGB")
    nodes.boolean("ColorTransformationEnable", False)
    if p["isp"]:
        # Custom may reset WB: always set scene WB AFTER selecting Custom.
        nodes.enum("RgbTransformLightSource", "Custom")
        C = (
            config["cameras"][p["side"]]["provisional_white_ccm"]
            if p["ccm"] == "provisional-white"
            else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        for i in range(3):
            for j in range(3):
                nodes.enum("ColorTransformationValueSelector", f"Gain{i}{j}")
                nodes.number("ColorTransformationValue", C[i][j])
        for i in range(3):
            nodes.enum("ColorTransformationValueSelector", f"Offset{i}")
            nodes.number("ColorTransformationValue", 0.0)
        for color, gain in [("Red", p["wb_red"]), ("Blue", p["wb_blue"])]:
            nodes.enum("BalanceRatioSelector", color)
            nodes.number("BalanceRatio", gain)
        nodes.boolean("ColorTransformationEnable", True)
        nodes.enum("PixelFormat", "BGR8")
    else:
        nodes.boolean("IspEnable", False)
    nodes.enum("AdcBitDepth", "Bit12")
    nodes.enum("ExposureAuto", "Off")
    nodes.enum("ExposureMode", "Timed")
    nodes.enum("GainAuto", "Off")
    nodes.enum("GainSelector", "All")
    nodes.number("Gain", 0.0)
    nodes.enum("AcquisitionMode", "Continuous")
    nodes.boolean("AcquisitionFrameRateEnable", True)
    nodes.number("AcquisitionFrameRate", p["fps"])
    nodes.number("ExposureTime", p["exposure_us"])
    # ROI, flips, trigger wiring, black-level/clamping and link bandwidth are preserved.


def inspect(sdk, cam):
    n = Nodes(sdk, cam.GetNodeMap())
    for name, kind in [
        ("DeviceModelName", "String"),
        ("DeviceSerialNumber", "String"),
        ("Width", "Integer"),
        ("Height", "Integer"),
        ("PixelFormat", "Enumeration"),
        ("AdcBitDepth", "Enumeration"),
        ("IspEnable", "Boolean"),
        ("ExposureTime", "Float"),
        ("Gain", "Float"),
        ("AcquisitionFrameRate", "Float"),
        ("AcquisitionResultingFrameRate", "Float"),
        ("TriggerSelector", "Enumeration"),
        ("TriggerMode", "Enumeration"),
        ("TriggerSource", "Enumeration"),
    ]:
        try:
            node = n.node(name, kind)
            value = (
                node.GetCurrentEntry().GetSymbolic() if kind == "Enumeration" else node.GetValue()
            )
            print(f"{name} = {value}")
        except RuntimeError as exc:
            print(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--plan", action="store_true", help="print plan without importing PySpin (default)"
    )
    action.add_argument("--inspect", action="store_true", help="read camera settings only")
    action.add_argument(
        "--apply", action="store_true", help="write volatile settings to one serial"
    )
    parser.add_argument("--serial")
    parser.add_argument("--profile", choices=["raw", "isp"], default="raw")
    parser.add_argument("--exposure-us", type=float, default=15000.0)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--wb-red", type=float)
    parser.add_argument("--wb-blue", type=float)
    parser.add_argument("--ccm", choices=["identity", "provisional-white"], default="identity")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    try:
        p = plan(args, config)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.inspect and not args.apply:
        print(json.dumps(p, indent=2))
        return
    if args.apply and not args.serial:
        parser.error("--apply requires --serial")
    try:
        import PySpin
    except ImportError:
        parser.error(
            "Install the vendor Spinnaker Python bindings for your Python version; PySpin is unavailable."
        )
    system = PySpin.System.GetInstance()
    cameras = system.GetCameras()
    cam = None
    found = False
    try:
        for cam in cameras:
            serial = PySpin.CStringPtr(
                cam.GetTLDeviceNodeMap().GetNode("DeviceSerialNumber")
            ).GetValue()
            if args.serial and serial != args.serial:
                continue
            found = True
            cam.Init()
            try:
                model = PySpin.CStringPtr(cam.GetNodeMap().GetNode("DeviceModelName")).GetValue()
                if args.apply:
                    if "BFS-U3-50S4C" not in model:
                        raise RuntimeError(
                            f"Unexpected model {model}; this helper targets BFS-U3-50S4C"
                        )
                    print(json.dumps(p, indent=2))
                    configure(Nodes(PySpin, cam.GetNodeMap()), p, config)
                inspect(PySpin, cam)
            finally:
                cam.DeInit()
        if not found:
            raise RuntimeError("No camera matched the requested serial")
    finally:
        cam = None
        cameras.Clear()
        system.ReleaseInstance()


if __name__ == "__main__":
    main()
