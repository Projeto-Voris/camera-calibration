"""Locate a 6 x 4 ColorChecker and propose conservative sampling rectangles."""

import cv2
import numpy as np

from .calibration_image_io import display_bgr
from .macbeth_generator import get_cmyk_nominal_rgb_matrix, get_standard_srgb_matrix


def chart_rois(corners, image_shape):
    """Corners follow patch order: top-left, top-right, bottom-right, bottom-left.

    Corners delimit the patch grid (excluding the surrounding board frame).
    Rectangles stay inside the projected central region of each cell.
    """
    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Selecione quatro cantos válidos.")
    if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < 100:
        raise ValueError("Os quatro cantos devem formar um quadrilátero convexo.")
    height, width = image_shape[:2]
    if np.any(corners < 0) or np.any(corners[:, 0] >= width) or np.any(corners[:, 1] >= height):
        raise ValueError("Os cantos devem estar dentro da imagem.")
    transform = cv2.getPerspectiveTransform(np.float32([[0, 0], [6, 0], [6, 4], [0, 4]]), corners)
    rois = []
    for row in range(4):
        for col in range(6):
            # Small central region leaves space for gaps, printed labels and perspective.
            points = np.float32(
                [
                    [col + 0.32, row + 0.32],
                    [col + 0.68, row + 0.32],
                    [col + 0.68, row + 0.68],
                    [col + 0.32, row + 0.68],
                ]
            )
            quad = cv2.perspectiveTransform(points[None], transform)[0]
            center = quad.mean(axis=0)
            edges = np.roll(quad, -1, axis=0) - quad
            delta = center - quad
            distances = np.abs(
                edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0]
            ) / np.linalg.norm(edges, axis=1)
            half = float(distances.min()) / np.sqrt(2) * 0.9
            x0, y0 = np.ceil(center - half).astype(int)
            x1, y1 = np.floor(center + half).astype(int)
            if x1 - x0 < 3 or y1 - y0 < 3:
                raise ValueError("Gráfico pequeno demais; use uma imagem de maior resolução.")
            rois.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return rois


def _layout_score(image, corners):
    """Compare relative patch colors, allowing per-channel exposure/white balance."""
    rois = chart_rois(corners, image.shape)
    colors = np.array(
        [np.median(image[y : y + h, x : x + w], axis=(0, 1))[::-1] for x, y, w, h in rois]
    )
    scores = []
    for reference in (get_standard_srgb_matrix().T, get_cmyk_nominal_rgb_matrix().T):
        a = colors - colors.mean(axis=0)
        b = reference - reference.mean(axis=0)
        denom = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
        corr = np.sum(a * b, axis=0) / np.maximum(denom, 1e-8)
        scores.append(float(corr.mean()))
    return max(scores), rois


def detect_chart_rois(image):
    """Find a chart outline, validate its 24-color layout and return ordered boxes.

    Raises ValueError rather than supplying unverified boxes when the board is
    occluded, too small, or lacks a recognizable outline.
    """
    if image is not None and np.issubdtype(image.dtype, np.floating):
        image = display_bgr(image)
    if image is None or image.ndim != 3 or image.dtype != np.uint8:
        raise ValueError("Use uma imagem BGR de 8 bits.")
    scale = min(1.0, 1200 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(gray, 35, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    # When the frame is invisible, group similarly sized patch quadrilaterals
    # and propose their outer hull as the chart. Color-layout scoring below
    # rejects unrelated groups instead of trusting geometry alone.
    patch_candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(30, gray.size * 0.0002) or area > gray.size * 0.06:
            continue
        quad = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
        if len(quad) == 4 and cv2.isContourConvex(quad):
            _, _, w, h = cv2.boundingRect(quad)
            if 0.35 < w / max(h, 1) < 2.8:
                patch_candidates.append((area, quad))
    proposals = []
    for area, _ in patch_candidates:
        similar = [q for a, q in patch_candidates if 0.65 * area < a < 1.55 * area]
        if 12 <= len(similar) <= 65:
            hull = cv2.convexHull(np.concatenate(similar))
            quad = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
            if len(quad) == 4:
                proposals.append(quad)
    contours = list(contours) + proposals
    best = None
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:100]:
        if cv2.contourArea(contour) < small.shape[0] * small.shape[1] * 0.01:
            continue
        quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        quad = quad.reshape(4, 2).astype(np.float32) / scale
        # Contours are cyclic. Test every starting corner and both orientations.
        for winding in (quad, quad[::-1]):
            for rotation in range(4):
                ordered = np.roll(winding, rotation, axis=0)
                for margin in (0.0, 0.035, 0.065):
                    inner = cv2.perspectiveTransform(
                        np.float32(
                            [
                                [
                                    [margin, margin],
                                    [1 - margin, margin],
                                    [1 - margin, 1 - margin],
                                    [margin, 1 - margin],
                                ]
                            ]
                        ),
                        cv2.getPerspectiveTransform(
                            np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), ordered
                        ),
                    )[0]
                    try:
                        score, rois = _layout_score(image, inner)
                    except ValueError:
                        continue
                    if best is None or score > best[0]:
                        best = (score, rois)
    if best is None or best[0] < 0.82:
        raise ValueError("Gráfico não localizado com confiança. Use «4 cantos → 24 caixas».")
    return best[1]
