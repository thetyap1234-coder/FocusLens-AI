import os
import cv2
import numpy as np
import tensorflow as tf
from collections import deque

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

TR_LABELS = {
    "angry": "Öfkeli / Gergin",
    "disgust": "Memnuniyetsiz",
    "fear": "Endişeli",
    "happy": "Mutlu / İlgili",
    "neutral": "Nötr / Sakin",
    "sad": "Sıkılmış / Dalgın",
    "surprise": "Şaşkın / Meraklı"
}

class FocusLensEngine:
    def __init__(self, model_path: str = "../model/focuslens_mobilenetv2.keras", history_size: int = 10):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")

        self.model = tf.keras.models.load_model(model_path)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_detector = cv2.CascadeClassifier(cascade_path)
        self.focus_history = deque(maxlen=history_size)

    def _calculate_focus_metrics(self, probs: dict) -> dict:
        raw_focus = (
            probs["happy"] * 0.45 +
            probs["surprise"] * 0.30 +
            probs["neutral"] * 0.25
        ) * 100.0

        confusion_risk = (
            probs["sad"] * 0.40 +
            probs["angry"] * 0.30 +
            probs["fear"] * 0.20 +
            probs["disgust"] * 0.10
        ) * 100.0

        focus_score = round(min(max(raw_focus, 0.0), 100.0), 1)
        confusion_score = round(min(max(confusion_risk, 0.0), 100.0), 1)

        self.focus_history.append(focus_score)
        smoothed_focus = round(float(np.mean(self.focus_history)), 1)

        if smoothed_focus >= 70.0:
            status = "Yüksek Katılım"
            insight = "Katılımcıların dikkati ve ilgisi yüksek seviyede. Mevcut tempoyu koruyabilirsiniz."
        elif smoothed_focus >= 45.0:
            status = "Orta Seviye Odak"
            insight = "Dikkat dengeli seyrediyor. Etkileşimi artırmak için kısa bir soru yöneltebilirsiniz."
        else:
            status = "Dikkat Dağınıklığı / Zorlanma"
            insight = "Sıkılma veya kafa karışıklığı sinyali arttı. Konuyu somut bir örnekle özetleyin."

        return {
            "focus_score": focus_score,
            "smoothed_focus_score": smoothed_focus,
            "confusion_score": confusion_score,
            "engagement_status": status,
            "actionable_insight": insight
        }

    def analyze_frame(self, bgr_image: np.ndarray) -> dict:
        h, w, _ = bgr_image.shape
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(60, 60)
        )

        if len(faces) == 0:
            return {
                "face_detected": False,
                "message": "Kamerada yüz algılanamadı. Lütfen kadraja girin."
            }

        # En büyük yüz alanını seç
        x, y, fw, fh = max(faces, key=lambda rect: rect[2] * rect[3])
        pad_x = int(fw * 0.10)
        pad_y = int(fh * 0.10)

        x1 = max(x - pad_x, 0)
        y1 = max(y - pad_y, 0)
        x2 = min(x + fw + pad_x, w)
        y2 = min(y + fh + pad_y, h)

        face_crop = rgb_image[y1:y2, x1:x2]
        if face_crop.size == 0:
            return {
                "face_detected": False,
                "message": "Yüz alanı geçersiz, tekrar deneniyor."
            }

        resized_face = cv2.resize(face_crop, (96, 96), interpolation=cv2.INTER_AREA)
        normalized_face = resized_face.astype("float32") / 255.0
        input_tensor = np.expand_dims(normalized_face, axis=0)

        predictions = self.model.predict(input_tensor, verbose=0)[0]
        probs = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}

        dominant_key = max(probs, key=probs.get)
        metrics = self._calculate_focus_metrics(probs)

        return {
            "face_detected": True,
            "bounding_box": {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)},
            "dominant_emotion": {
                "key": dominant_key,
                "label": TR_LABELS[dominant_key],
                "confidence": round(probs[dominant_key] * 100.0, 1)
            },
            "emotions": {k: round(v * 100.0, 1) for k, v in probs.items()},
            "metrics": metrics
        }
