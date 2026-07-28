# 👁️ Akıllı Görüntü Analiz Sistemi (Smart Vision Analysis System)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Contrib_4.8%2B-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision_API-orange?logo=google)
![License](https://img.shields.io/badge/License-MIT-purple)

**Akıllı Görüntü Analiz Sistemi**, web kamerası üzerinden gerçek zamanlı (real-time) olarak yüz tanıma, canlı yüz kaydı, 52 blendshape ile detaylı duygu ve mimik analizi, göz kırpma/uyku takibi, açısal el jestleri tespiti ve kol/vücut duruşu analizi gerçekleştiren modüler bir bilgisayarlı görü (Computer Vision) uygulamasıdır.

---

## 🌟 Öne Çıkan Özellikler (Key Features)

### 👤 1. Biyometrik Yüz Tanıma ve Canlı Kayıt (Face Identification & Enrollment)
* **LBPH (Local Binary Patterns Histograms):** OpenCV `cv2.face` modülü ile yüz öznitelik tanıma.
* **Canlı Yüz Kaydı:** Tanınmayan kişiler için ekran üzerinden isim girerek 5 farklı açıdan (Düz, Sağa, Sola, Yukarı, Aşağı) 30 adet yüz örneği toplama.
* **Dinamik Model Eğitimi:** Yeni kişi eklendiğinde modelin otomatik olarak yeniden eğitilmesi.
* **Tüm Kayıtları Sıfırlama:** Tek tuşla tüm veri setini temizleme imkanı.

### 🎭 2. Mimik, Duygu ve Bakış Analizi (Facial Expression & Gaze)
* **MediaPipe Face Landmarker:** 478 3D yüz noktası ve 52 Blendshape skoru ile kural tabanlı duygu analizi (*Mutlu, Üzgün, Şaşkın, Sinirli, İğrenmiş, Korkmuş, Şüpheci, Gergin vb.*).
* **Bakış Yönü:** Göz bebeklerinin hareketine göre *Kameraya, Sola, Sağa, Yukarı, Aşağı* bakış tespiti.
* **Baş Hareketi:** Yaw, Pitch ve Roll açıları ile *Evet (Nodding)*, *Hayır (Head Shake)* ve baş eğikliği tespiti.

### 👁️ 3. Göz & Uykusuzluk Takibi (Blink & Drowsiness Alert)
* Sol/Sağ tek göz kırpma, çift göz kırpma ve art arda göz kırpma tespiti.
* **0.8 saniyeden uzun** göz kapalılığında uykusuzluk/yorgunluk uyarısı.

### ✋ 4. El Jestleri ve Parmak Sayma (Hand Gesture & Finger Counting)
* MediaPipe Gesture Recognizer entegrasyonu + özel geometrik açı hesaplamaları (`angle_degrees`).
* **Özel İşaretler:** *OK İşareti, Tek Parmak, Zafer (V), Rock İşareti, Kalp Benzeri İşaret, Dua / Birleşik Eller*.
* **Dinamik Hareketler:** Zaman serisi bilek analizi ile *El Sallama (Waving)* tespiti.

### 🧘 5. Poz ve Vücut Duruşu Takibi (Body Pose & Arm Tracking)
* **MediaPipe Pose Landmarker:** *Kollar Çapraz, İki Kol Yana Açık, Dirsekten Bükülü, Çömelmiş, Oturuyor, Ayakta Dik* pozisyonlarının tespiti.

### 🖥️ 6. Titreşimsiz HUD Bilgi Paneli (Anti-Flicker HUD Overlay)
* `StableValue` ve `MotionMemory` kararlılık motoru sayesinde ekrandaki tahminlerdeki anlık sıçramalar engellenir.

---

## 🛠️ Kurulum ve Gereksinimler (Installation & Setup)

### 1. Depoyu Klonlayın veya İndirin
```bash
git clone https://github.com/KULLANICI_ADI/AKILLI_GORUNTU_FINAL.git
cd AKILLI_GORUNTU_FINAL
```

### 2. Sanal Ortam Oluşturun (Tavsiye Edilir)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin
> ⚠️ **ÖNEMLİ:** Projede yüz tanıma için OpenCV'nin `cv2.face` modülü kullanılmaktadır. Bu nedenle standart `opencv-python` yerine **`opencv-contrib-python`** yüklenmelidir.

```bash
pip install -r requirements.txt
```

---

## 🚀 Çalıştırma (Usage)

Uygulamayı başlatmak için:
```bash
python main.py
```
> *Not: İlk çalıştırmada gerekli MediaPipe model dosyaları (`.task` ve `.tflite`) otomatik olarak indirilecektir.*

---

## ⌨️ Klavye Kontrolleri (Controls)

| Tuş | Açıklama |
| :---: | :--- |
| **`Q`** | Uygulamadan güvenli çıkış yapar. |
| **`K`** | Ekrandaki bilinmeyen kişiyi canlı olarak kaydetme modunu başlatır. |
| **`C`** | Bilinmeyen kişiyi kaydetmeden devam eder. |
| **`R`** | Tüm yüz veri setini ve eğitilmiş modelleri sıfırlama onayını açar. |

---

## 📂 Proje Klasör Yapısı (Project Structure)

```text
AKILLI_GORUNTU_FINAL/
├── main.py              # Ana uygulama döngüsü ve analiz motoru
├── requirements.txt     # Gerekli Python paketleri
├── .gitignore           # Git tarafından izlenmeyecek dosyalar
├── README.md            # Proje dokümantasyonu
├── dataset/             # Yüz veri seti klasörü (Kayıt anında otomatik oluşur)
├── models/              # MediaPipe model dosyaları (Açılışta otomatik indirilir)
└── trainer/             # Eğitilmiş LBPH yüz modeli ve etiketler
```

---

## 📄 Lisans (License)
Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
