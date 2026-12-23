import cv2
import numpy as np


def load_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")
    return img


def create_field_mask(frame_bgr, kernel_size=5):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 40, 40], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    raw_mask = cv2.inRange(hsv, lower_green, upper_green)

    open_kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    close_kernel = np.ones((kernel_size * 3, kernel_size * 3), dtype=np.uint8)

    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(closed)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest], -1, 255, thickness=cv2.FILLED)

    return final_mask


def apply_field_mask(frame_bgr, field_mask):
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=field_mask)


def extract_foreground_candidates(frame_bgr, field_mask):
    field_only = apply_field_mask(frame_bgr, field_mask)
    hsv = cv2.cvtColor(field_only, cv2.COLOR_BGR2HSV)

    lower_green = np.array([30, 40, 40], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    green_pixels = cv2.inRange(hsv, lower_green, upper_green)

    non_green = cv2.bitwise_and(field_mask, cv2.bitwise_not(green_pixels))
    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(non_green, cv2.MORPH_OPEN, kernel)
    return cv2.dilate(cleaned, kernel, iterations=1)