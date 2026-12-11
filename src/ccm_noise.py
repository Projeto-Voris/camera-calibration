"""Noise-aware colour-correction matrix (CCM) fitting.

The full raw -> linear-sRGB matrix is factored as

    CCM = C @ diag(wb)

* ``wb``  white-balance gains (G = 1) that make the camera's measured neutral
  grey neutral.  These gains are unavoidable and, being diagonal, do not change
  the per-channel SNR.
* ``C``   a colour matrix whose rows sum to 1, so a white-balanced grey stays
  grey.  All extra noise comes from ``C``: off-diagonal terms subtract noisy
  channels from each other.

``C`` is fitted by ridge regression towards the identity.  ``lam`` trades colour
accuracy against noise amplification; ``fit_noise_limited`` picks the smallest
``lam`` whose noise amplification stays below a user limit.

Noise amplification factor (NAF) is reported relative to white balance only,
using a shot-noise model (variance proportional to the raw signal, identical
conversion gain in every CFA channel):

    NAF_i = sqrt( sum_j C_ij^2 * g_i / g_j )

where ``g`` is the raw camera response to a neutral grey.  NAF = 1 means the
CCM adds no noise beyond white balance; NAF = 2 halves the SNR of that channel.
The overall brightness (exposure) is deliberately *not* part of the matrix:
brightness should come from exposure time, not from digital gain in the CCM.
"""
import numpy as np

if __package__:
    from .macbeth_generator import get_standard_srgb_matrix
    from .color_calibration import calculate_delta_e76
else:
    from macbeth_generator import get_standard_srgb_matrix
    from color_calibration import calculate_delta_e76

LUMA = np.array([.2126, .7152, .0722])
# 19-23; the black patch (24) is too sensitive to offsets/flare to anchor white.
NEUTRALS = np.arange(18, 23)
DEFAULT_LAMBDAS = np.r_[0.0, np.geomspace(1e-4, 10.0, 41)]


def to_linear(rgb):
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)


def linear_target():
    """Reference patches (24, 3) in linear sRGB, from macbeth_generator."""
    return to_linear(get_standard_srgb_matrix().T / 255.0)


def prepare_sample(colors, valid, target=None):
    """Normalise one chart observation to the reference exposure.

    :param colors: (24, 3) linear camera RGB (black-subtracted, any scale).
    :param valid: (24,) bool mask of usable patches.
    :return: (colors * exposure, valid, exposure)
    """
    target = linear_target() if target is None else target
    colors = np.asarray(colors, float)
    valid = np.asarray(valid, bool) & np.isfinite(colors).all(axis=1)
    neutral = np.zeros(24, bool)
    neutral[NEUTRALS] = True
    neutral &= valid
    if neutral.sum() < 2:
        raise ValueError('São necessários ≥2 patches neutros válidos (19–23).')
    ratios = (target[neutral] @ LUMA) / np.maximum(colors[neutral] @ LUMA, 1e-12)
    exposure = float(np.median(ratios))
    return colors * exposure, valid, exposure


ANCHORS = {'greys': NEUTRALS, 'white': np.array([18])}


def camera_white(prepared, target=None, anchor='greys'):
    """Camera RGB of a unit-luminance neutral (median over images).

    anchor 'greys': median over patches 19-23.  'white': patch 19 only.  On a print
    whose greys are tinted relative to its paper (this dataset), 'white' keeps real
    whites neutral, 'greys' keeps the printed greys neutral.
    """
    target = linear_target() if target is None else target
    level = target @ LUMA
    patches = ANCHORS[anchor]
    per_image = []
    for colors, valid, _ in prepared:
        idx = [p for p in patches if valid[p]]
        if not idx:
            continue
        per_image.append(np.median(colors[idx] / level[idx, None], axis=0))
    if not per_image:
        raise ValueError(f'Nenhum patch válido para a âncora {anchor!r}.')
    white = np.median(per_image, axis=0)
    if not np.isfinite(white).all() or np.any(white <= 0):
        raise ValueError('Branco da câmera inválido.')
    return white


def white_balance_per_image(samples, target=None, anchor='greys'):
    """Copies of ``samples`` with each image divided by its own camera white (G = 1).

    Use when the light colour changes between captures (mixed illumination):
    every image's neutrals become grey, so the fitted colour matrix no longer has
    to absorb illuminant differences.  At run time white balance must then come
    from the scene (grey card at the working position or auto white balance);
    the exported white-balance gains are only a typical value.
    """
    out = []
    for s in samples:
        colors, valid, exposure = prepare_sample(s['colors'], s['valid'], target)
        white = camera_white([(colors, valid, exposure)], target, anchor)
        copy = dict(s)
        copy['colors'] = (np.asarray(s['colors'], float) / (white / white[1])).tolist()
        copy['per_image_white'] = (white / white[1]).tolist()
        out.append(copy)
    return out


def noise_amplification(C, white):
    """Per-channel and luminance NAF of colour matrix ``C`` (see module docstring).

    ``C`` acts on white-balanced data (grey -> [1, 1, 1]); ``white`` is the raw
    camera response to a neutral.  Rows of C need not sum to 1: the result is
    normalised by the output grey level, so the NAF is independent of brightness.
    """
    C = np.asarray(C, float)
    white = np.asarray(white, float)
    g = white / white[1]
    grey_out = C.sum(axis=1)
    if np.any(grey_out <= 0):
        return np.full(3, np.inf), float('inf')
    per_channel = np.sqrt((C ** 2 * (g[:, None] / g[None, :])).sum(axis=1)) / grey_out
    # Luminance: Y = LUMA @ C @ D x  versus  Y_wb = LUMA @ D x, with D = diag(1/g).
    d = 1.0 / g
    var_ccm = ((LUMA @ C) ** 2 * d ** 2 * g).sum()
    var_wb = (LUMA ** 2 * d ** 2 * g).sum()
    return per_channel, float(np.sqrt(var_ccm / var_wb) / (LUMA @ grey_out))


class Observations:
    """All valid patch observations of one camera, stacked once."""

    def __init__(self, prepared, target=None):
        target = linear_target() if target is None else target
        xs, ts, ids = [], [], []
        for colors, valid, _ in prepared:
            xs.append(colors[valid])
            ts.append(target[valid])
            ids.append(np.flatnonzero(valid))
        self.x = np.concatenate(xs)
        self.t = np.concatenate(ts)
        self.patch = np.concatenate(ids)
        self.t_srgb = to_srgb(self.t).T * 255

    def mask(self, patch_mask=None):
        return np.ones(len(self.x), bool) if patch_mask is None else patch_mask[self.patch]


def fit_color_matrix(obs, wb, lam, patch_mask=None):
    """Ridge fit of C (rows sum to 1) on white-balanced data.

    ``lam`` is dimensionless: the penalty is lam * N * mean(x^2) * ||C - I||^2,
    so the same value behaves similarly for any number of images/exposure.
    """
    m = obs.mask(patch_mask)
    X, Y = obs.x[m] * wb, obs.t[m]
    if len(X) < 3 or np.linalg.matrix_rank(X) < 3:
        raise ValueError('Patches sem diversidade de cores suficiente para uma CCM.')
    # Parametrise C_i = e_i + Z v_i with Z an orthonormal basis of {u : sum(u) = 0}.
    Z = np.linalg.svd(np.ones((1, 3)))[2][1:].T
    A = X @ Z
    reg = lam * len(X) * float(np.mean(X ** 2)) * np.eye(2)
    V = np.linalg.solve(A.T @ A + reg, A.T @ (Y - X))  # (2, 3), one column per output row
    return np.eye(3) + (Z @ V).T


def delta_e(obs, M, patch_mask=None):
    """Per-observation ΔE76 (sRGB/D65) of ``M @ x`` against the reference."""
    m = obs.mask(patch_mask)
    if not m.any():
        return np.array([])
    return calculate_delta_e76(obs.t_srgb[:, m], to_srgb(obs.x[m] @ M.T).T * 255)


def leave_patch_out(obs, wb, lam):
    """Mean ΔE on each colour when that patch is excluded from the fit.

    Every image shows the same 24 patches, so leaving out an *image* says little
    about generalisation; leaving out a *colour* does.
    """
    errors = []
    for p in np.unique(obs.patch):
        fit_mask = np.ones(24, bool)
        fit_mask[p] = False
        C = fit_color_matrix(obs, wb, lam, fit_mask)
        errors.append(delta_e(obs, C * wb[None, :], ~fit_mask))
    # Averaged over observations, like the training ΔE, so both are comparable.
    return float(np.concatenate(errors).mean())


def evaluate(obs, wb, white, lam, with_lpo=True, noise_white=None):
    if np.isinf(lam):
        C = np.eye(3)
    else:
        C = fit_color_matrix(obs, wb, lam)
    M = C * wb[None, :]
    naf, naf_y = noise_amplification(C, white if noise_white is None else noise_white)
    row = dict(lam=float(lam), C=C, M=M, delta_e=float(delta_e(obs, M).mean()),
               naf=naf, naf_max=float(naf.max()), naf_luma=naf_y)
    if with_lpo:
        row['delta_e_leave_patch_out'] = (row['delta_e'] if np.isinf(lam)
                                          else leave_patch_out(obs, wb, lam))
    return row


def fit_noise_limited(samples, max_noise_gain=1.5, lambdas=None, target=None, noise_white=None,
                      anchor='greys'):
    """Fit WB gains and a noise-limited colour matrix for one camera.

    :param samples: dicts with 'colors' (24x3 linear) and 'valid' (24 bools), e.g.
                    the entries of a dataset JSON saved by the multi-image GUI.
    :param max_noise_gain: maximum allowed per-channel NAF (1 = WB only).
    :param anchor: 'greys' (patches 19-23) or 'white' (patch 19) defines the neutral
                   that white balance and C keep grey.
    :param noise_white: raw camera white used for the noise model. Defaults to the
                        white measured in ``samples``; pass the raw white when the
                        samples were already white balanced (white_balance_per_image).
    :return: dict with the chosen solution, the full sweep and WB information.
    """
    target = linear_target() if target is None else target
    lambdas = DEFAULT_LAMBDAS if lambdas is None else np.asarray(lambdas, float)
    prepared = [prepare_sample(s['colors'], s['valid'], target) for s in samples]
    white = camera_white(prepared, target, anchor)
    wb = 1.0 / white
    obs = Observations(prepared, target)
    if noise_white is None and all('per_image_white' in s for s in samples):
        noise_white = np.median([s['per_image_white'] for s in samples], axis=0)
    sweep = [evaluate(obs, wb, white, lam, noise_white=noise_white) for lam in sorted(lambdas)]
    sweep.append(evaluate(obs, wb, white, np.inf, noise_white=noise_white))  # white balance only
    admissible = [r for r in sweep if r['naf_max'] <= max_noise_gain + 1e-9]
    chosen = admissible[0]  # smallest lambda (most accurate) within the noise budget
    # Raw chromaticity of each printed neutral. For truly neutral greys a linear
    # sensor gives the same r/g and b/g at every level; drift = tinted print.
    tint = np.full((len(prepared), len(NEUTRALS), 2), np.nan)
    for k, (colors, valid, _) in enumerate(prepared):
        for j, p in enumerate(NEUTRALS):
            if valid[p]:
                tint[k, j] = colors[p, [0, 2]] / colors[p, 1]
    return dict(
        chosen=chosen,
        sweep=sweep,
        camera_white=white,
        wb_gains=wb / wb[1],
        exposure_scales=[p[2] for p in prepared],
        max_noise_gain=float(max_noise_gain),
        neutral_chromaticity=np.nanmedian(tint, axis=0),  # (5, 2): r/g, b/g for patches 19-23
    )
