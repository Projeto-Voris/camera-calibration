"""Transfer reviewed patch labels using chart-local feature registration."""

import cv2
import numpy as np

from .calibration_image_io import display_bgr


def _gray(image):
    gray = cv2.cvtColor(display_bgr(image), cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)


class ChartTemplate:
    def __init__(self, image, rois):
        self.rois = list(rois)
        self.shape = image.shape
        points = []
        for roi in rois:
            if roi is not None:
                x, y, w, h = roi
                points.extend([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        if sum(r is not None for r in rois) < 8:
            raise ValueError("Marque pelo menos 8 patches para criar uma referência.")
        hull = cv2.convexHull(np.float32(points)).astype(np.int32)
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        size = max(5, int(np.sqrt(cv2.contourArea(hull)) * 0.12))
        mask = cv2.dilate(mask, np.ones((size, size), np.uint8))
        self.sift = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.015)
        self.keypoints, self.descriptors = self._features(image, mask)
        if self.descriptors is None or len(self.keypoints) < 10:
            raise ValueError("Referência sem detalhes suficientes para rastreamento.")
        self.colors = self._colors(image, rois)
        self.area = max(1.0, cv2.contourArea(hull))

    def _features(self, image, mask=None):
        scale = min(1.0, 1600 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale)
            if mask is not None:
                mask = cv2.resize(
                    mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
                )
        keys, descriptors = self.sift.detectAndCompute(_gray(image), mask)
        if scale < 1:
            for key in keys:
                key.pt = (key.pt[0] / scale, key.pt[1] / scale)
        return keys, descriptors

    @staticmethod
    def _colors(image, rois):
        colors = []
        for roi in rois:
            if roi is None:
                colors.append([np.nan] * 3)
            else:
                x, y, w, h = roi
                colors.append(np.median(image[y : y + h, x : x + w], axis=(0, 1)))
        return np.array(colors)

    def locate(self, image):
        keys, descriptors = self._features(image)
        if descriptors is None:
            raise ValueError("Sem detalhes suficientes na imagem.")
        pairs = cv2.BFMatcher().knnMatch(self.descriptors, descriptors, k=2)
        good = [
            pair[0]
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance
        ]
        # Do not count repeated matches to the same destination as independent evidence.
        good = sorted(good, key=lambda m: m.distance)
        unique = {}
        for match in good:
            unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        if len(good) < 10:
            raise ValueError("Poucas correspondências com a referência.")
        source = np.float32([self.keypoints[m.queryIdx].pt for m in good])
        target = np.float32([keys[m.trainIdx].pt for m in good])
        transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
        if transform is None or inliers.sum() < 10 or inliers.mean() < 0.4:
            raise ValueError("Correspondência geométrica insuficiente.")
        support = source[inliers.ravel().astype(bool)]
        if cv2.contourArea(cv2.convexHull(support)) < 0.12 * self.area:
            raise ValueError("Correspondências concentradas em uma região pequena.")
        rois = []
        height, width = image.shape[:2]
        for roi in self.rois:
            if roi is None:
                rois.append(None)
                continue
            x, y, w, h = roi
            quad = cv2.perspectiveTransform(
                np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]), transform
            )[0]
            if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
                raise ValueError("Projeção de patches inválida.")
            if np.any(quad < 0) or np.any(quad[:, 0] >= width) or np.any(quad[:, 1] >= height):
                raise ValueError("Gráfico parcialmente fora da imagem.")
            center = quad.mean(axis=0)
            edges = np.roll(quad, -1, axis=0) - quad
            delta = center - quad
            distance = np.abs(edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0]) / np.maximum(
                np.linalg.norm(edges, axis=1), 1e-8
            )
            half = distance.min() / np.sqrt(2) * 0.95
            lo = np.ceil(center - half).astype(int)
            hi = np.floor(center + half).astype(int)
            if np.any(hi - lo < 3):
                raise ValueError("Patches pequenos demais após projeção.")
            rois.append((int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])))
        colors = self._colors(image, rois)
        valid = np.isfinite(self.colors).all(axis=1)
        a = self.colors[valid] - self.colors[valid].mean(axis=0)
        b = colors[valid] - colors[valid].mean(axis=0)
        correlation = np.sum(a * b, axis=0) / np.maximum(
            np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0), 1e-8
        )
        if float(correlation.mean()) < 0.75:
            raise ValueError("Cores incompatíveis com a referência marcada.")
        return rois
