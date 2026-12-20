import cv2
import numpy as np


def load_image(image_path: str) -> np.ndarray:
    """Görüntüyü OpenCV (BGR) formatında okur."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")
    return img


def create_field_mask(frame_bgr: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Maç görüntüsünden yeşil saha bölgesini maskeler.
    1) BGR -> HSV renk uzayı dönüşümü
    2) Yeşil tonları için renk eşikleme
    3) Morfolojik açılma (gürültü temizleme) ve kapanma (saha içi boşluk doldurma)
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Çim yeşili için genel HSV alt ve üst sınırları
    lower_green = np.array([30, 40, 40], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)

    raw_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Morfolojik işlemler için çekirdek (kernel) matrisi
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    # Tribündeki küçük yeşil gürültüleri temizle (Opening = Erosion -> Dilation)
    opened_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)

    # Saha içindeki beyaz çizgi ve oyuncuların oluşturduğu boşlukları doldur (Closing)
    closing_kernel = np.ones((kernel_size * 3, kernel_size * 3), dtype=np.uint8)
    clean_field_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, closing_kernel)

    # En büyük bağlantılı bileşeni (ana saha alanını) seç
    contours, _ = cv2.findContours(
        clean_field_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    final_mask = np.zeros_like(clean_field_mask)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    return final_mask


def apply_field_mask(frame_bgr: np.ndarray, field_mask: np.ndarray) -> np.ndarray:
    """Saha dışındaki tribün ve reklam panolarını siyahlayarak sadece sahayı bırakır."""
    return cv2.bitwise_and(frame_bgr, frame_bgr, mask=field_mask)


def extract_foreground_candidates(
    frame_bgr: np.ndarray, field_mask: np.ndarray
) -> np.ndarray:
    """
    Saha içindeki çim dışı nesneleri (oyuncu, hakem, top adayları)
    ters maske ve Otsu eşikleme ile ön plana çıkarır.
    """
    field_only = apply_field_mask(frame_bgr, field_mask)
    hsv = cv2.cvtColor(field_only, cv2.COLOR_BGR2HSV)

    lower_green = np.array([30, 40, 40], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    green_pixels = cv2.inRange(hsv, lower_green, upper_green)

    # Saha içinde olup yeşil olmayan pikseller
    non_green = cv2.bitwise_and(field_mask, cv2.bitwise_not(green_pixels))

    kernel = np.ones((3, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(non_green, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)

    return cleaned