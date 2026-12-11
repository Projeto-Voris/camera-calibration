"""Shared linear RGB CCM fitting with independent neutral-patch exposure scales."""
import numpy as np

if __package__:
    from .macbeth_generator import get_standard_srgb_matrix
    from .color_calibration import calculate_delta_e76
else:
    from macbeth_generator import get_standard_srgb_matrix
    from color_calibration import calculate_delta_e76


def to_linear(rgb):
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)


def sample_image(image, rois, encoding='sRGB'):
    """Linearize each original pixel before averaging; reject clipped/dark ROIs."""
    if encoding not in ('sRGB','Linear'):
        raise ValueError('Codificação inválida.')
    floating=np.issubdtype(image.dtype,np.floating)
    colors = np.full((24, 3), np.nan)
    valid = np.zeros(24, dtype=bool)
    for index, roi in enumerate(rois):
        if roi is None:
            continue
        x,y,w,h = map(int, roi)
        if x < 0 or y < 0 or w < 1 or h < 1 or x+w > image.shape[1] or y+h > image.shape[0]:
            continue
        pixels = image[y:y+h, x:x+w, ::-1].reshape(-1,3).astype(float)
        if not floating:pixels/=65535 if image.dtype==np.uint16 else 255
        clipped = np.mean(np.any(pixels >= 250/255, axis=1)) > .01
        dark = float(np.mean(pixels @ np.array([.2126,.7152,.0722]))) < 5/255
        colors[index] = (to_linear(pixels) if encoding == 'sRGB' else pixels).mean(axis=0)
        valid[index] = not clipped and not dark
    return colors, valid


def _prepare(sample):
    colors = np.asarray(sample['colors'], float)
    valid = np.asarray(sample['valid'], bool) & np.isfinite(colors).all(axis=1)
    target = to_linear(get_standard_srgb_matrix().T/255)
    neutral = valid.copy()
    neutral[:18] = False
    neutral[23] = False  # black is especially sensitive to black-level offsets
    if neutral.sum() < 2:
        raise ValueError(f"{sample['name']}: marque ≥2 patches neutros válidos (19–23).")
    luminance = np.array([.2126,.7152,.0722])
    ratios = (target[neutral] @ luminance)/np.maximum(colors[neutral] @ luminance,1e-8)
    exposure = float(np.median(ratios))
    if valid.sum() < 8:
        raise ValueError(f"{sample['name']}: apenas {valid.sum()} patches válidos; são necessários ≥8.")
    return colors*exposure, target, valid, exposure


def _fit(prepared, preserve_neutrals=True, neutral_anchor="median"):
    x = np.concatenate([p[0][p[2]] for p in prepared])
    y = np.concatenate([p[1][p[2]] for p in prepared])
    if np.linalg.matrix_rank(x) < 3:
        raise ValueError('Patches sem diversidade de cores suficiente para uma CCM.')
    # Dark observations carry less weight after exposure amplification. Equal
    # image mass prevents images with more boxes dominating the whole dataset.
    weights = np.concatenate([np.full(p[2].sum(), 1/(p[3]*p[2].sum())) for p in prepared])
    white=None
    if preserve_neutrals:
        anchors=[]
        for source,target,valid,_ in prepared:
            neutral=valid.copy()
            neutral[:18]=False
            neutral[23]=False
            level=target[neutral] @ np.array([.2126,.7152,.0722])
            ratios=source[neutral]/level[:,None]
            anchors.append(ratios[np.argmax(level)] if neutral_anchor=='brightest'
                           else np.median(ratios,axis=0))
        # This is the measured camera white, not [1,1,1]: it includes the
        # camera/illuminant color cast. Map it to an achromatic output white.
        white=np.median(anchors,axis=0)
        if not np.isfinite(white).all() or np.linalg.norm(white)<1e-8:
            raise ValueError('Ponto branco inválido nos patches neutros.')
        base=np.outer(np.ones(3),white)/np.dot(white,white)
        null=np.linalg.svd(white[None,:],full_matrices=True)[2][1:].T
    robust = np.ones(len(x))
    for _ in range(6):
        root = np.sqrt(weights*robust)
        if white is None:
            matrix = np.linalg.lstsq(x*root[:,None],y*root[:,None],rcond=None)[0].T
        else:
            coefficients=np.linalg.lstsq((x @ null)*root[:,None],
                (y-x @ base.T)*root[:,None],rcond=None)[0]
            matrix=base+coefficients.T @ null.T
        residual = np.linalg.norm(x @ matrix.T-y,axis=1)
        cutoff = max(.005, 1.5*float(np.median(residual)))
        robust = np.minimum(1, cutoff/np.maximum(residual,1e-9))
    return matrix


def _metrics(prepared, matrix, fit_domain="Linear"):
    source,target,valid,exposure = prepared
    encode=to_srgb if fit_domain=='Linear' else lambda rgb:np.clip(rgb,0,1)
    before = encode(source[valid]).T*255
    after = encode(source[valid] @ matrix.T).T*255
    reference = encode(target[valid]).T*255
    neutral_indices=np.flatnonzero(valid)>=18
    neutral_indices &= np.flatnonzero(valid)<23
    neutral_de=calculate_delta_e76(reference[:,neutral_indices],after[:,neutral_indices])
    white_position=np.flatnonzero(np.flatnonzero(valid)==18)
    white_de=(float(calculate_delta_e76(reference[:,white_position],after[:,white_position])[0])
              if len(white_position) else None)
    return dict(white_delta_e_after=white_de,neutral_delta_e_after=float(neutral_de.mean()),exposure_scale=exposure, valid_patches=int(valid.sum()),
        rmse_before=float(np.sqrt(np.mean((before-reference)**2))),
        rmse_after=float(np.sqrt(np.mean((after-reference)**2))),
        delta_e_before=float(calculate_delta_e76(reference,before).mean()),
        delta_e_after=float(calculate_delta_e76(reference,after).mean()))


def fit_dataset(samples, preserve_neutrals=True, fit_domain="Linear", neutral_anchor="median"):
    """Fit training images only. Held-out images supply neutral exposure, never CCM weights."""
    if not samples:
        raise ValueError('Adicione imagens ao conjunto primeiro.')
    if neutral_anchor not in ('median','brightest'):
        raise ValueError('Âncora de neutros inválida.')
    if fit_domain not in ('Linear','sRGB'):
        raise ValueError('Domínio de ajuste deve ser Linear ou sRGB.')
    prepared = [_prepare(s) for s in samples]
    # Exposure is always estimated/applied in linear light. Only the matrix
    # fitting domain changes; stored linear measurements remain reusable.
    if fit_domain=='sRGB':
        prepared=[(to_srgb(source),to_srgb(target),valid,exposure)
                  for source,target,valid,exposure in prepared]
    train = [i for i,s in enumerate(samples) if not s.get('validation',False)]
    if len(train) < 2:
        raise ValueError('Adicione pelo menos duas imagens de treino por câmera.')
    matrix = _fit([prepared[i] for i in train],preserve_neutrals,neutral_anchor)
    rows = []
    for i,sample in enumerate(samples):
        row = dict(name=sample['name'], path=sample.get('path', sample['name']), distance_m=sample.get('distance_m'), group=sample.get('group','Unknown'),
                   role='validation' if sample.get('validation',False) else 'training',
                   **_metrics(prepared[i],matrix,fit_domain))
        if i in train and len(train) >= 3:
            held_out = _fit([prepared[j] for j in train if j != i],preserve_neutrals,neutral_anchor)
            row['loo_delta_e'] = _metrics(prepared[i],held_out,fit_domain)['delta_e_after']
        rows.append(row)
    return dict(matrix=matrix.tolist(), images=rows, preserve_neutrals=bool(preserve_neutrals),
                neutral_anchor=neutral_anchor, fit_domain=fit_domain, exposure_domain='Linear',
                domain=f'{fit_domain} RGB, exposure normalized in linear light',
                application=('Decode input if sRGB; multiply linear RGB by exposure_scale; '
                             + ('apply CCM then encode sRGB.' if fit_domain=='Linear' else 'encode sRGB then apply CCM.')
                             + ' Exposure scales are chart-derived per image, not fixed runtime gains.'),
                validation='Held-out color evaluation uses neutral patches to estimate image exposure; LOO excludes the entire image from CCM fitting.')
