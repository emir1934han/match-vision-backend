import math
import cv2
import numpy as np

from src.field_masking import create_field_mask


def build_grass_hull(img_bgr: np.ndarray) -> np.ndarray:
    """HSV yesil saha maskesini morfolojik kapatma ve dis kabukla tek parca hale getirir."""
    mask = create_field_mask(img_bgr)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.full(img_bgr.shape[:2], 255, dtype=np.uint8)

    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 255)

    if float(np.mean(hull_mask > 0)) < 0.12:
        return np.full(img_bgr.shape[:2], 255, dtype=np.uint8)
    return hull_mask


def compute_vanishing_point(
    p1: tuple[int, int],
    p2: tuple[int, int],
    p3: tuple[int, int],
    p4: tuple[int, int],
) -> tuple[tuple[float, float] | None, tuple[float, float]]:
    """
    Iki paralel saha cizgisinin perspektifte kesistigi ufuk noktasini (Vanishing Point)
    ve paralel olmasi durumunda yedek yon vektorunu hesaplar.
    """
    v1 = np.array([float(p2[0] - p1[0]), float(p2[1] - p1[1])], dtype=np.float64)
    v2 = np.array([float(p4[0] - p3[0]), float(p4[1] - p3[1])], dtype=np.float64)

    u1 = v1 / max(1e-6, float(np.linalg.norm(v1)))
    u2 = v2 / max(1e-6, float(np.linalg.norm(v2)))
    if float(np.dot(u1, u2)) < 0.0:
        u2 = -u2
    avg_dir = u1 + u2
    avg_norm = float(np.linalg.norm(avg_dir))
    fallback_dir = (
        (float(avg_dir[0] / avg_norm), float(avg_dir[1] / avg_norm))
        if avg_norm > 1e-6
        else (0.0, 1.0)
    )

    l1 = np.cross(np.array([p1[0], p1[1], 1.0]), np.array([p2[0], p2[1], 1.0]))
    l2 = np.cross(np.array([p3[0], p3[1], 1.0]), np.array([p4[0], p4[1], 1.0]))
    vp_h = np.cross(l1, l2)

    if abs(float(vp_h[2])) < 1e-6:
        return None, fallback_dir

    vx = float(vp_h[0] / vp_h[2])
    vy = float(vp_h[1] / vp_h[2])

    if math.hypot(vx, vy) > 40000.0:
        return None, fallback_dir

    return (vx, vy), fallback_dir


def line_x_at_y(
    foot_xy: tuple[int, int],
    dir_xy: tuple[float, float],
    target_y: float,
) -> float:
    """Bir nokta ve yonden gecen dogrunun belirli bir Y yuksekligindeki X koordinatini bulur."""
    dx, dy = dir_xy
    if abs(dy) < 1e-4:
        return float(foot_xy[0])
    t = (target_y - foot_xy[1]) / dy
    return float(foot_xy[0] + t * dx)