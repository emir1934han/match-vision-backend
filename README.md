# Match Vision Backend

Futbol maç kesitlerinden saha ayrıştırma, oyuncu/top hareket analizi ve 2D mini taktik haritası üreten OpenCV tabanlı görüntü işleme servisi. Android istemci uygulaması (`match-analyzer-android`) ile birlikte çalışacak şekilde yapılandırılmıştır.

## Proje Yapısı
- `src/field_masking.py`: HSV renk uzayı eşikleme ve morfolojik işlemlerle yeşil saha maskeleme ve ön plan ayrıştırma.
- `src/mini_radar.py`: NumPy ve OpenCV kullanarak 2D saha çizimi ve normalize edilmiş oyuncu/top koordinatlarının yerleştirilmesi.
- `test_day1.py`: Saha maskeleme ve 2D radar modüllerinin test betiği.

## Kurulum ve Çalıştırma
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python test_day1.py
```