# 🎯 FocusLens AI — Gerçek Zamanlı Duygu ve Katılım Analizörü

**FocusLens AI**, çevrimiçi eğitimler, canlı dersler ve video konferans oturumları sırasında katılımcıların yüz mikro-ifadelerini derin öğrenme ile analiz ederek **anlık odaklanma seviyesini**, **kafa karışıklığı riskini** ve **eyleme geçirilebilir eğitmen önerilerini** gerçek zamanlı sunan yapay zeka destekli analiz platformudur.

> **Geliştirici:** Talha Yiğit Altıparmak  
> **Kurum:** Bartın Üniversitesi — Robotik ve Yapay Zeka Programı  
> **Proje Kategorisi:** Yapay Sinir Ağları & Bilgisayarlı Görü (Computer Vision)

---

## 🚀 Öne Çıkan Özellikler

* **7 Sınıflı Mikro-İfade Tanıma:** `MobileNetV2` transfer öğrenme mimarisi ile eğitilmiş model sayesinde yüz ifadelerini *Mutlu/İlgili, Şaşkın/Meraklı, Nötr/Sakin, Sıkılmış/Dalgın, Öfkeli/Gergin, Endişeli* ve *Memnuniyetsiz* olarak sınıflandırır.
* **Dinamik Odaklanma & Kafa Karışıklığı Metriği:** Ham duygu olasılıklarını ağırlıklandırarak **0–100 arası Odaklanma Skoru**, son 10 karelik hareketli ortalama (**Smoothed Engagement**) ve **Kafa Karışıklığı Riski** hesaplar.
* **Canlı AI Eğitmen Önerileri:** Düşen odaklanma veya artan kafa karışıklığı sinyallerinde arayüz üzerinden anlık pedagojik aksiyon önerileri üretir.
* **Gizlilik Odaklı Mimari:** Kamera görüntüleri diskte veya bulutta saklanmaz; kareler bellek içi (`in-memory`) işlenerek yalnızca anonimleştirilmiş duygu ve odak metrikleri döndürülür.
* **Zaman Çizelgeli Analiz & Oturum Raporu:** Canlı grafik üzerinden oturum boyu dikkat eğrisini izleme ve tek tıkla JSON formatında oturum raporu indirme imkânı sunar.

---

## 🏗️ Sistem Mimarisi

```text
[Tarayıcı Kamerası (WebRTC)]
        │  (Base64 Frame - 2 FPS)
        ▼
[FastAPI Backend (Python 3.12)]
        ├──► OpenCV Haar Cascade (Yüz Tespiti & Kırpma)
        ├──► MobileNetV2 (.keras) (7 Sınıf Duygu Çıkarımı)
        └──► FocusLens Metrik Motoru (Odak Skoru & Hareketli Ortalama)
        │  (JSON Yanıt)
        ▼
[Modern Web Dashboard (HTML5 / CSS3 / Chart.js)]
📂 Proje Dizin Yapısı
FocusLens-AI/
├── backend/
│   ├── main.py                  # FastAPI REST API uç noktaları ve CORS yapılandırması
│   ├── emotion_engine.py        # Yüz tespiti, MobileNetV2 çıkarımı ve odak skoru hesaplama motoru
│   ├── requirements.txt         # Python bağımlılıkları
│   └── Dockerfile               # Bulut dağıtımı (Hugging Face / Docker) yapılandırması
├── frontend/
│   └── index.html               # Gerçek zamanlı kamera arayüzü, Chart.js grafiği ve raporlama paneli
├── model/
│   └── focuslens_mobilenetv2.keras  # Eğitilmiş duygu sınıflandırma modeli
└── README.md
⚙️ Yerel Kurulum ve Çalıştırma
1. Backend Sunucusunu Başlatmacd backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 80002. Frontend Arayüzünü Başlatma
Yeni bir terminal sekmesinde:cd frontend
python -m http.server 5500
Tarayıcıda http://127.0.0.1:5500 adresine giderek sağ üstteki Kamerayı Başlat butonuna tıklayın.

🛠️ Kullanılan Teknolojiler
Derin Öğrenme & Görüntü İşleme: TensorFlow / Keras (MobileNetV2), OpenCV, NumPy

Backend & API: Python, FastAPI, Uvicorn, Pydantic

Frontend & Veri Görselleştirme: HTML5, CSS3, Vanilla JavaScript, Chart.js

Dağıtım: Docker, GitHub

📄 Lisans
Bu proje eğitim ve yarışma amaçlı geliştirilmiştir.
