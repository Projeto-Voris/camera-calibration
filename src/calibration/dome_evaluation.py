"""Dome-pupil alignment and corner evaluation utilities."""

import argparse
import os

import cv2
import numpy as np

from ..common.yaml_io import load_ros2_calibration


def _to_gray_and_bgr(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image.copy()
    return image.copy(), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _refine_and_draw(
    gray: np.ndarray, vis_img: np.ndarray, corners: np.ndarray, color: tuple[int, int, int]
):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
    corners_refined = cv2.cornerSubPix(gray, np.float32(corners), (5, 5), (-1, -1), criteria)
    for corner in corners_refined:
        x, y = corner.ravel()
        cv2.circle(vis_img, (int(x), int(y)), 4, color, -1)
    return corners_refined, vis_img


def cortar_regiao_interesse(imagem: np.ndarray) -> np.ndarray:
    """Open an interactive ROI selector and return the cropped region."""
    nome_janela = "Selecione a ROI - [Enter/Espaco] Confirma | [C] Cancela"
    cv2.namedWindow(nome_janela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(nome_janela, 1200, 760)
    roi = cv2.selectROI(nome_janela, imagem, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(nome_janela)

    x, y, w, h = roi
    if w > 0 and h > 0:
        imagem_cortada = imagem[int(y) : int(y + h), int(x) : int(x + w)]
        print(f"ROI selecionada com sucesso! Dimensões: {w}x{h} pixels.")
        cv2.imshow("ROI Selecionada", imagem_cortada)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return imagem_cortada

    print("Nenhuma seleção feita ou operação cancelada. Retornando a imagem original.")
    return imagem


def get_point_to_line_distance(point, line_params) -> float:
    """Orthogonal distance from a 2D point to a line fitted by cv2.fitLine."""
    vx, vy, x0, y0 = line_params
    x, y = point
    return float(abs(vx * (y - y0) - vy * (x - x0)) / np.sqrt(vx**2 + vy**2))


def find_corners_shitomasi(img_color, max_corners=100, quality_level=0.15, min_distance=15):
    """Detect and subpixel-refine corners using Shi-Tomasi."""
    gray, vis_img = _to_gray_and_bgr(img_color)
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=max_corners, qualityLevel=quality_level, minDistance=min_distance
    )
    if corners is None:
        print("Aviso: Nenhum canto detectado pelo Shi-Tomasi.")
        return None, vis_img
    return _refine_and_draw(gray, vis_img, corners, (0, 255, 0))


def find_corners_harris(img_color, block_size=2, ksize=3, k=0.04, threshold_rel=0.01):
    """Detect and subpixel-refine corners using Harris corner detector."""
    gray, vis_img = _to_gray_and_bgr(img_color)
    dst = cv2.cornerHarris(np.float32(gray), blockSize=block_size, ksize=ksize, k=k)
    corner_mask = np.uint8(dst > threshold_rel * dst.max())
    _, _, _, centroids = cv2.connectedComponentsWithStats(corner_mask)
    if len(centroids) <= 1:
        print("Aviso: Nenhum canto detectado pelo Harris com o threshold atual.")
        return None, vis_img
    return _refine_and_draw(gray, vis_img, centroids[1:], (0, 0, 255))


def chessboard_evaluate(img, yaml_path, chessboard_size=(9, 6)):
    """Evaluate dome-pupil alignment by measuring vertical line straightness."""
    K, D, R, P = load_ros2_calibration(yaml_path)
    h, w = img.shape[:2]
    map1, map2 = cv2.initUndistortRectifyMap(K, D, R, P[:3, :3], (w, h), cv2.CV_32FC1)
    rectified_img = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
    rectified_gray = (
        cv2.cvtColor(rectified_img, cv2.COLOR_BGR2GRAY)
        if rectified_img.ndim == 3
        else rectified_img.copy()
    )

    ret, corners = cv2.findChessboardCorners(rectified_gray, chessboard_size, None)
    if not ret:
        print("Erro: Não foi possível encontrar o tabuleiro de xadrez na imagem retificada.")
        return None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(rectified_gray, corners, (11, 11), (-1, -1), criteria)
    corners_grid = corners.reshape(chessboard_size[1], chessboard_size[0], 2)

    total_errors = []
    _, vis_img = _to_gray_and_bgr(rectified_img)
    print(f"\n--- Análise de Retas Verticais (Total de Colunas: {chessboard_size[0]}) ---")

    for col in range(chessboard_size[0]):
        pts_col = corners_grid[:, col, :]
        line_params = cv2.fitLine(pts_col, cv2.DIST_L2, 0, 0.01, 0.01)
        col_errors = []
        for pt in pts_col:
            err = get_point_to_line_distance(pt, line_params)
            col_errors.append(err)
            total_errors.append(err)
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)

        vx, vy, x0, y0 = line_params
        pt1 = (int(x0 - vx * 1000), int(y0 - vy * 1000))
        pt2 = (int(x0 + vx * 1000), int(y0 + vy * 1000))
        cv2.line(vis_img, pt1, pt2, (255, 0, 0), 1)
        print(
            f"Coluna {col}: Erro Médio = {np.mean(col_errors):.3f} px | Erro Máx = {np.max(col_errors):.3f} px"
        )

    rmse = float(np.sqrt(np.mean(np.square(total_errors))))
    max_err = float(np.max(total_errors))
    print("\n--- Resultado Global ---")
    print(f"Erro Médio Quadrático (RMSE): {rmse:.3f} pixels")
    print(f"Erro Máximo Encontrado: {max_err:.3f} pixels")

    cv2.imshow("Avaliacao de Alinhamento (Linhas Ajustadas)", vis_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return rmse, max_err


def find_free_vertices_in_roi(img_color, max_corners=150, quality_level=0.15, min_distance=15):
    """Select an ROI interactively and detect subpixel vertices inside it using Shi-Tomasi."""
    gray, vis_img = _to_gray_and_bgr(img_color)
    cv2.namedWindow("Selecione o Tabuleiro", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Selecione o Tabuleiro", 1200, 760)
    roi = cv2.selectROI("Selecione o Tabuleiro", vis_img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Selecione o Tabuleiro")

    x, y, w, h = roi
    if w == 0 or h == 0:
        print("Nenhuma região selecionada. Abortando.")
        return None, vis_img

    mask = np.zeros_like(gray)
    mask[y : y + h, x : x + w] = 255
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        mask=mask,
    )
    if corners is None:
        print("Nenhum vértice foi encontrado dentro da área selecionada.")
        return None, vis_img

    cv2.rectangle(vis_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
    corners_refined, vis_img = _refine_and_draw(gray, vis_img, corners, (0, 255, 0))
    print(f"Sucesso! {len(corners_refined)} vértices encontrados de forma livre.")
    return corners_refined, vis_img


def main():
    parser = argparse.ArgumentParser(description="Inspect free vertices in a stereo folder.")
    parser.add_argument("folder", help="Folder containing left/ and right/ images")
    args = parser.parse_args()

    left_imgs = sorted(os.listdir(os.path.join(args.folder, "left")))
    right_imgs = sorted(os.listdir(os.path.join(args.folder, "right")))
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(5, 5))

    for left, right in zip(left_imgs, right_imgs):
        img_l = clahe.apply(
            cv2.imread(os.path.join(args.folder, "left", left), cv2.IMREAD_GRAYSCALE)
        )
        print(f"\n--- Avaliando Imagem: {left} e {right} ---")
        _, vis = find_free_vertices_in_roi(img_l)
        cv2.imshow("Free Vertices - Left", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
