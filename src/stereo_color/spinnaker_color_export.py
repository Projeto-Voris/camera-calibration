"""Export linear color calibration to inspectable GenICam nodes and PySpin."""

import json
import re
from pathlib import Path
import numpy as np
import yaml

from .color_session_io import camera_identity


def filename_component(value):
    name = re.sub(r"[^\w.-]+", "_", str(value)).strip("._")
    if not name:
        raise ValueError("Nome de câmera inválido.")
    return name


def build_spinnaker_config(
    matrix,
    camera,
    metadata=None,
    wb_gains=None,
    source_images=(),
    fit_domain="Linear",
    exposure_scale=None,
):
    if fit_domain != "Linear":
        raise ValueError("Spinnaker requer CCM em luz linear. Selecione ajuste Linear e recalcule.")
    C = np.asarray(matrix, float)
    wb = np.ones(3) if wb_gains is None else np.asarray(wb_gains, float)
    if C.shape != (3, 3) or not np.isfinite(C).all():
        raise ValueError("CCM deve ser uma matriz 3×3 finita.")
    if wb.shape != (3,) or not np.isfinite(wb).all() or np.any(wb <= 0) or not np.isclose(wb[1], 1):
        raise ValueError("WB deve conter ganhos positivos R, G=1, B.")
    metadata = dict(metadata or {})
    side, serial, model = camera_identity(metadata, camera)
    if camera not in ("Esquerda", "Direita") or side != camera:
        raise ValueError("Câmera selecionada difere da identificação no JSON.")
    if str(metadata.get("IspEnable", "0")).lower() in ("1", "true", "on"):
        # A residual correction fitted after a camera's WB/CCM is not a native CCM.
        # Refuse known processed captures instead of silently applying it twice.
        for node in ("ColorTransformationEnable", "LUTEnable", "SaturationEnable"):
            if str(metadata.get(node, "0")).lower() in ("1", "true", "on"):
                raise ValueError(
                    f"{node} ativo na captura. Use RAW com ISP desligado para exportar CCM nativa."
                )
        for node in ("BalanceRatioRed", "BalanceRatioBlue"):
            if node not in metadata or not np.isclose(float(metadata[node]), 1):
                raise ValueError(
                    "Captura com ISP ativo exige WB unitário documentado; use RAW com ISP desligado."
                )
    nodes = dict(
        IspEnable=True,
        PixelFormat="BGR8",
        ColorTransformationSelector="RGBtoRGB",
        RgbTransformLightSource="Custom",
        ColorTransformationEnable=True,
        BalanceWhiteAuto="Off",
        BalanceRatioRed=float(wb[0]),
        BalanceRatioBlue=float(wb[2]),
        GammaEnable=False,
        LUTEnable=False,
        SaturationEnable=False,
        SharpeningEnable=False,
        ColorTransformationValue={
            **{f"Gain{i}{j}": float(C[i, j]) for i in range(3) for j in range(3)},
            **{f"Offset{i}": 0.0 for i in range(3)},
        },
    )
    return dict(
        schema_version=1,
        camera=dict(
            side="left" if camera == "Esquerda" else "right",
            label=camera,
            serial=serial,
            model=model,
        ),
        spinnaker_nodes=nodes,
        color_matrix=C.tolist(),
        white_balance_gains=wb.tolist(),
        calibration=dict(
            fit_domain="Linear",
            source_images=list(map(str, source_images)),
            source_metadata=metadata,
            exposure_scale=exposure_scale,
            exposure_note="Chart exposure normalization is not written into the camera CCM.",
            input_note="Use native linear RGB/RAW; undocumented processed RGB needs new RAW validation.",
        ),
        application_order=[
            "ISP on",
            "RGBtoRGB",
            "Custom",
            "all gains and zero offsets",
            "scene WB",
            "enable transform",
            "linear BGR8 output",
        ],
        persistence="Volatile settings; save a camera user set only after image validation.",
    )


def calibration_config(calib, camera, metadata=None, source_images=()):
    if not calib.linear_input or calib.color_matrix is None:
        raise ValueError("Recalibre em luz linear antes de exportar para Spinnaker.")
    return build_spinnaker_config(
        calib.color_matrix,
        camera,
        metadata,
        calib.wb_gains,
        source_images,
        exposure_scale=float(calib.exposure_scale),
    )


def generate_pyspin_script(config):
    # JSON is embedded as a string literal, not executable source from metadata.
    literal = repr(json.dumps(config, ensure_ascii=True, allow_nan=False))
    return (
        '''#!/usr/bin/env python3
"""Generated color configuration. Stop acquisition before applying.

python this_file.py --show-config
python this_file.py --apply [--serial SERIAL]
No settings are applied unless --apply is supplied. No user set is saved.
"""
import argparse
import json
import math

CONFIG = json.loads('''
        + literal
        + """)


def apply_custom_ccm_to_camera(nodemap):
    import PySpin

    def node(name, kind):
        value = getattr(PySpin, 'C' + kind + 'Ptr')(nodemap.GetNode(name))
        if not PySpin.IsAvailable(value) or not PySpin.IsReadable(value):
            raise RuntimeError(name + ' is unavailable or unreadable')
        if not PySpin.IsWritable(value):
            raise RuntimeError(name + ' is not writable; stop acquisition first')
        return value

    def enum(name, symbol):
        value = node(name, 'Enumeration')
        entry = value.GetEntryByName(symbol)
        if not PySpin.IsAvailable(entry) or not PySpin.IsReadable(entry):
            raise RuntimeError(name + ' does not support ' + symbol)
        value.SetIntValue(entry.GetValue())
        if value.GetCurrentEntry().GetSymbolic() != symbol:
            raise RuntimeError(name + ' readback mismatch')

    def boolean(name, requested):
        value = node(name, 'Boolean')
        value.SetValue(requested)
        if bool(value.GetValue()) != requested:
            raise RuntimeError(name + ' readback mismatch')

    def number(name, requested):
        value = node(name, 'Float')
        if not value.GetMin() <= requested <= value.GetMax():
            raise ValueError(f'{name}={requested} outside [{value.GetMin()}, {value.GetMax()}]')
        value.SetValue(requested)
        if not math.isclose(value.GetValue(), requested, rel_tol=.002, abs_tol=1e-6):
            raise RuntimeError(name + ' readback mismatch')
        print(name, '=', value.GetValue())

    cfg = CONFIG['spinnaker_nodes']
    enum('PixelFormat', 'BayerRG12p')
    boolean('IspEnable', True)
    enum('ColorTransformationSelector', 'RGBtoRGB')
    boolean('ColorTransformationEnable', False)
    enum('RgbTransformLightSource', 'Custom')
    for name in ('GammaEnable', 'LUTEnable', 'SaturationEnable', 'SharpeningEnable'):
        boolean(name, False)
    for selector, gain in cfg['ColorTransformationValue'].items():
        enum('ColorTransformationValueSelector', selector)
        number('ColorTransformationValue', gain)
    # Light-source presets may reset WB, so write it AFTER Custom.
    enum('BalanceWhiteAuto', 'Off')
    for color in ('Red', 'Blue'):
        enum('BalanceRatioSelector', color)
        number('BalanceRatio', cfg['BalanceRatio' + color])
    boolean('ColorTransformationEnable', True)
    enum('PixelFormat', cfg['PixelFormat'])
    print('Color settings applied; validate images before saving a user set.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--show-config', action='store_true')
    parser.add_argument('--serial')
    args = parser.parse_args()
    if not args.apply:
        print(json.dumps(CONFIG, indent=2, ensure_ascii=False))
        return
    expected = CONFIG['camera']['serial']
    serial = args.serial or expected
    if not serial:
        parser.error('Camera serial is missing; pass --serial after verifying camera identity.')
    if expected and serial != expected:
        parser.error('Serial does not match the camera selected during export.')
    import PySpin
    system = PySpin.System.GetInstance()
    cameras = system.GetCameras()
    camera = None
    found = False
    try:
        for camera in cameras:
            actual = PySpin.CStringPtr(camera.GetTLDeviceNodeMap().GetNode('DeviceSerialNumber')).GetValue()
            if actual != serial:
                continue
            found = True
            camera.Init()
            try:
                apply_custom_ccm_to_camera(camera.GetNodeMap())
            finally:
                camera.DeInit()
            break
        if not found:
            raise RuntimeError('Selected camera serial not found: ' + serial)
    finally:
        camera = None
        cameras.Clear()
        system.ReleaseInstance()


if __name__ == '__main__':
    main()
"""
    )


def export_spinnaker_bundle(folder, prefix, config):
    folder = Path(folder)
    prefix = filename_component(prefix)
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    script = generate_pyspin_script(config)
    compile(script, prefix + "_apply_spinnaker.py", "exec")
    folder.mkdir(parents=True, exist_ok=True)
    files = (folder / (prefix + "_spinnaker.yaml"), folder / (prefix + "_apply_spinnaker.py"))
    files[0].write_text(text, encoding="utf-8")
    files[1].write_text(script, encoding="utf-8")
    return files
