"""Face modality: selfie -> stress score (0-100).

1. Face detection: OpenCV Haar cascade finds the largest face and crops it.
2. Expression recognition: Vision Transformer fine-tuned on FER-2013
   (trpakov/vit-face-expression) gives 7 emotion probabilities.
The image is processed in memory and discarded; only the score is stored.
"""
import io
from functools import lru_cache

import numpy as np

MODEL_NAME = "trpakov/vit-face-expression"
EMOTION_STRESS_WEIGHT = {
    "angry": 0.85, "disgust": 0.6, "fear": 1.0, "sad": 0.75,
    "surprise": 0.4, "neutral": 0.2, "happy": 0.0,
}
EMOTION_PHRASE = {
    "angry": "angry/tense expression", "disgust": "upset expression", "fear": "anxious/fearful expression",
    "sad": "sad/low expression", "surprise": "surprised expression", "neutral": "neutral expression",
    "happy": "happy expression",
}


def is_available():
    try:
        import cv2  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load():
    import cv2
    from transformers import pipeline
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return cascade, pipeline("image-classification", model=MODEL_NAME, top_k=None)


def detect_face(rgb, cascade):
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])  # largest face (x, y, w, h)


def score_face(image_bytes):
    """Return (stress_score 0-100, details dict, method name).
    details contains 'factors' for explanation and 'annotated' (PNG bytes with the face box)."""
    if not image_bytes:
        return None, {}, "none"
    if not is_available():
        return None, {"error": "Install opencv-python-headless and transformers"}, "unavailable"
    import cv2
    from PIL import Image
    cascade, clf = _load()
    rgb = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    box = detect_face(rgb, cascade)
    if box is None:
        return None, {"error": "No face detected - face the camera in good light."}, "no_face"

    x, y, w, h = box
    m = int(0.15 * w)
    crop = rgb[max(0, y - m): y + h + m, max(0, x - m): x + w + m]
    preds = clf(Image.fromarray(crop))
    probs = {p["label"].lower(): float(p["score"]) for p in preds}
    score = 100 * sum(EMOTION_STRESS_WEIGHT.get(k, 0.3) * v for k, v in probs.items())

    top = max(probs, key=probs.get)
    annotated = rgb.copy()
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 3)
    cv2.putText(annotated, f"{top} {probs[top]:.0%}", (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
    buf = io.BytesIO()
    Image.fromarray(annotated).save(buf, format="PNG")

    factors = [(f"Face: {EMOTION_PHRASE.get(k, k)} ({v:.0%})", 100 * EMOTION_STRESS_WEIGHT.get(k, 0.3) * v)
               for k, v in sorted(probs.items(), key=lambda kv: -kv[1])]
    return round(score, 1), {"emotions": probs, "factors": factors, "annotated": buf.getvalue()}, "opencv+vit"
