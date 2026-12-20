import cv2
import numpy as np


def create_2d_pitch(width: int = 600, height: int = 400) -> np.ndarray:
    """NumPy matrisi kullanarak 2D mini futbol sahası (BGR) oluşturur."""
    pitch = np.zeros((height, width, 3), dtype=np.uint8)

    # Çim şeritleri (Matris dilimleme ile koyu/açık yeşil desen)
    stripe_count = 10
    stripe_w = width // stripe_count
    for i in range(stripe_count):
        color = (42, 138, 42) if i % 2 == 0 else (50, 152, 50)
        x_start = i * stripe_w
        x_end = width if i == stripe_count - 1 else (i + 1) * stripe_w
        pitch[:, x_start:x_end] = color

    white = (255, 255, 255)
    margin = int(min(width, height) * 0.04)  # Kenar çerçeve boşluğu
    thickness = 2

    # Dış saha sınır çizgisi
    cv2.rectangle(
        pitch,
        (margin, margin),
        (width - margin, height - margin),
        white,
        thickness,
    )

    # Orta saha çizgisi ve orta yuvarlak
    mid_x = width // 2
    mid_y = height // 2
    cv2.line(pitch, (mid_x, margin), (mid_x, height - margin), white, thickness)
    cv2.circle(pitch, (mid_x, mid_y), int(height * 0.14), white, thickness)
    cv2.circle(pitch, (mid_x, mid_y), 4, white, -1)

    # Sol ve sağ ceza sahaları
    box_w = int((width - 2 * margin) * 0.16)
    box_h = int((height - 2 * margin) * 0.56)
    box_y1 = mid_y - box_h // 2
    box_y2 = mid_y + box_h // 2

    cv2.rectangle(pitch, (margin, box_y1), (margin + box_w, box_y2), white, thickness)
    cv2.rectangle(
        pitch,
        (width - margin - box_w, box_y1),
        (width - margin, box_y2),
        white,
        thickness,
    )

    # Sol ve sağ kale alanları (altıpas)
    small_w = int(box_w * 0.36)
    small_h = int(box_h * 0.45)
    small_y1 = mid_y - small_h // 2
    small_y2 = mid_y + small_h // 2

    cv2.rectangle(
        pitch, (margin, small_y1), (margin + small_w, small_y2), white, thickness
    )
    cv2.rectangle(
        pitch,
        (width - margin - small_w, small_y1),
        (width - margin, small_y2),
        white,
        thickness,
    )

    return pitch


def draw_entities_on_radar(
    pitch_img: np.ndarray,
    team_a_coords: list[tuple[float, float]],
    team_b_coords: list[tuple[float, float]],
    ball_coord: tuple[float, float] | None = None,
) -> np.ndarray:
    """
    Normalize edilmiş (0.0 - 1.0) koordinatları 2D radar üzerine işler.
    Takım A: Kırmızı, Takım B: Mavi, Top: Sarı
    """
    radar = pitch_img.copy()
    height, width = radar.shape[:2]
    margin = int(min(width, height) * 0.04)

    usable_w = width - 2 * margin
    usable_h = height - 2 * margin

    def to_pixel(nx: float, ny: float) -> tuple[int, int]:
        px = int(margin + np.clip(nx, 0.0, 1.0) * usable_w)
        py = int(margin + np.clip(ny, 0.0, 1.0) * usable_h)
        return px, py

    for x, y in team_a_coords:
        pt = to_pixel(x, y)
        cv2.circle(radar, pt, 8, (40, 40, 230), -1)      # Kırmızı (BGR)
        cv2.circle(radar, pt, 8, (255, 255, 255), 1)     # Beyaz dış halka

    for x, y in team_b_coords:
        pt = to_pixel(x, y)
        cv2.circle(radar, pt, 8, (230, 110, 30), -1)     # Mavi (BGR)
        cv2.circle(radar, pt, 8, (255, 255, 255), 1)

    if ball_coord is not None:
        bx, by = to_pixel(ball_coord[0], ball_coord[1])
        cv2.circle(radar, (bx, by), 6, (0, 230, 255), -1)  # Sarı top
        cv2.circle(radar, (bx, by), 6, (0, 0, 0), 1)

    return radar