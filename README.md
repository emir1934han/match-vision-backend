
# VAR Ofsayt ve 2D Konum Analiz Sistemi

OpenCV ve NumPy kullanarak maç ekran görüntüleri üzerinden perspektif tabanlı VAR ofsayt çizgisi oluşturma, santimetre bazlı mesafe hesabı ve 2D saha konum radarı üretme uygulaması.

## Özellikler
- **2 Çizgi (Eksik Saha / Ufuk Noktası) Modu:** Ceza sahasının tamamı kadrajda görünmese bile birbirine paralel iki saha çizgisinden ufuk noktasını hesaplayarak doğru açıda ofsayt çizgisi çizer.
- **4 Köşe (Homography) Modu:** Ceza sahası köşelerinden FIFA standart ölçülerine (`16.5m x 40.32m`) perspektif dönüşümü uygular.
- **HSV Çim Maskeleme:** Yeşil saha alanını izole ederek ofsayt çizgilerinin tribün ve reklam panolarını kapatmasını engeller.
- **1 Piksel İnce Ayar ve 4x Büyüteç:** Tüm referans ve oyuncu noktaları tıklanarak seçilebilir, ok tuşlarıyla 1 piksel hassasiyetle ayarlanabilir ve büyüteçle yakından takip edilebilir.
- **2D Mini Radar ve Yayın Raporu:** Oyuncuların saha konumlarını 2D radarda gösterir ve tek tuşla (`S`) yakınlaştırma kesitli PNG raporu kaydeder.

## Kurulum ve Çalıştırma
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```