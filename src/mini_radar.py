import cv2
import numpy as np


def create_2d_pitch(width=600, height=400):
    pitch = np.zeros((height, width, 3), dtype=np.uint8)
    stripe_w = width // 10
    for i in range(10):
        color = (42, 138, 42) if i % 2 == 0 else (50, 152, 50)
        x_end = width if i == 9 else (i + 1) * stripe_w
        pitch[:, i * stripe_w:x_end] = color

    white = (255, 255, 255)
    m = int(min(width, height) * 0.04)
    mid_x, mid_y = width // 2, height // 2

    cv2.rectangle(pitch, (m, m), (width - m, height - m), white, 2)
    cv2.line(pitch, (mid_x, m), (mid_x, height - m), white, 2)
    cv2.circle(pitch, (mid_x, mid_y), int(height * 0.14), white, 2)
    cv2.circle(pitch, (mid_x, mid_y), 4, white, -1)

    box_w = int((width - 2 * m) * 0.16)
    box_h = int((height - 2 * m) * 0.56)
    by1, by2 = mid_y - box_h // 2, mid_y + box_h // 2
    cv2.rectangle(pitch, (m, by1), (m + box_w, by2), white, 2)
    cv2.rectangle(pitch, (width - m - box_w, by1), (width - m, by2), white, 2)

    small_w = int(box_w * 0.36)
    small_h = int(box_h * 0.45)
    sy1, sy2 = mid_y - small_h // 2, mid_y + small_h // 2
    cv2.rectangle(pitch, (m, sy1), (m + small_w, sy2), white, 2)
    cv2.rectangle(pitch, (width - m - small_w, sy1), (width - m, sy2), white, 2)

    return pitch


def draw_entities_on_radar(pitch_img, team_a_coords, team_b_coords, ball_coord=None):
    radar = pitch_img.copy()
    h, w = radar.shape[:2]
    m = int(min(w, h) * 0.04)
    uw, uh = w - 2 * m, h - 2 * m

    def to_pixel(nx, ny):
        return int(m + np.clip(nx, 0.0, 1.0) * uw), int(m + np.clip(ny, 0.0, 1.0) * uh)

    for coords, color in ((team_a_coords, (40, 40, 230)), (team_b_coords, (230, 110, 30))):
        for x, y in coords:
            pt = to_pixel(x, y)
            cv2.circle(radar, pt, 8, color, -1)
            cv2.circle(radar, pt, 8, (255, 255, 255), 1)

    if ball_coord is not None:
        pt = to_pixel(ball_coord[0], ball_coord[1])
        cv2.circle(radar, pt, 6, (0, 230, 255), -1)
        cv2.circle(radar, pt, 6, (0, 0, 0), 1)

    return radar