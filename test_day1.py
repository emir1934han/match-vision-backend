import os
import cv2
import numpy as np
from src.field_masking import (
    create_field_mask,
    apply_field_mask,
    extract_foreground_candidates,
)
from src.mini_radar import create_2d_pitch, draw_entities_on_radar


def create_dummy_match_frame() -> np.ndarray:
    """Örnek görsel yoksa test amaçlı basit bir maç karesi üretir."""
    frame = np.zeros((480, 720, 3), dtype=np.uint8)
    # Üst kısım: tribün (koyu gri)
    frame[:120, :] = (50, 50, 60)
    # Alt kısım: yeşil saha
    frame[120:, :] = (45, 145, 45)
    # Sentetik oyuncular ve top
    cv2.rectangle(frame, (200, 220), (220, 270), (30, 30, 220), -1)  # Takım A
    cv2.rectangle(frame, (450, 260), (470, 310), (220, 100, 30), -1)  # Takım B
    cv2.circle(frame, (360, 290), 8, (255, 255, 255), -1)             # Top
    return frame


def main():
    os.makedirs("outputs", exist_ok=True)

    # 1. Saha maskeleme testi
    sample_frame = create_dummy_match_frame()
    field_mask = create_field_mask(sample_frame)
    field_only = apply_field_mask(sample_frame, field_mask)
    candidates = extract_foreground_candidates(sample_frame, field_mask)

    cv2.imwrite("outputs/01_field_mask.png", field_mask)
    cv2.imwrite("outputs/02_field_only.png", field_only)
    cv2.imwrite("outputs/03_candidates.png", candidates)

    # 2. 2D Mini Radar testi
    pitch = create_2d_pitch()
    demo_team_a = [(0.22, 0.30), (0.35, 0.55), (0.48, 0.42)]
    demo_team_b = [(0.60, 0.35), (0.72, 0.62), (0.52, 0.48)]
    demo_ball = (0.50, 0.45)

    radar_demo = draw_entities_on_radar(pitch, demo_team_a, demo_team_b, demo_ball)
    cv2.imwrite("outputs/04_mini_radar.png", radar_demo)

    print("1. Gün görüntü işleme test çıktıları 'outputs/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()