"""Voice modality: short voice note -> stress score (0-100).

Two parts, both computed on-device (raw audio is never stored or uploaded):
  1. Prosodic features (pitch, pitch variability, energy, zero-crossing rate) via librosa.
  2. Pretrained speech-emotion model (wav2vec2 fine-tuned on IEMOCAP) via transformers.
If the emotion model is unavailable, the prosody-only estimate is used.
"""
import io
from functools import lru_cache

import numpy as np

MODEL_NAME = "superb/wav2vec2-base-superb-er"
SR = 16000
# IEMOCAP labels: neu, hap, ang, sad
EMOTION_STRESS_WEIGHT = {"ang": 0.9, "sad": 0.7, "neu": 0.25, "hap": 0.05}


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        from transformers import pipeline
        return pipeline("audio-classification", model=MODEL_NAME, top_k=None)
    except Exception:
        return None


def load_audio(audio_bytes):
    import librosa
    import soundfile as sf
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    except Exception:
        data, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)
    return data.astype(np.float32)


def prosody_features(y):
    import librosa
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    f0 = librosa.yin(y, fmin=70, fmax=400, sr=SR)
    voiced = f0[(rms[: len(f0)] > np.percentile(rms, 40))] if len(rms) >= len(f0) else f0
    if len(voiced) == 0:
        voiced = f0
    return {
        "pitch_mean_hz": float(np.mean(voiced)),
        "pitch_std_hz": float(np.std(voiced)),
        "energy_mean": float(np.mean(rms)),
        "energy_std": float(np.std(rms)),
        "zcr_mean": float(np.mean(zcr)),
        "duration_s": float(len(y) / SR),
    }


EMOTION_PHRASE = {"ang": "tense/angry tone", "sad": "low/sad tone", "neu": "neutral tone", "hap": "cheerful tone"}


def _prosody_parts(f):
    """Heuristic arousal estimate: stressed speech tends to be higher-pitched,
    more variable in pitch, and more energetic / tense. Returns (label, points) parts summing to 0-100."""
    pitch = np.clip((f["pitch_mean_hz"] - 120) / 180, 0, 1)
    pitch_var = np.clip(f["pitch_std_hz"] / 60, 0, 1)
    energy = np.clip(f["energy_mean"] / 0.1, 0, 1)
    zcr = np.clip(f["zcr_mean"] / 0.15, 0, 1)
    return [
        (f"Voice: pitch level ({f['pitch_mean_hz']:.0f} Hz)", 30 * pitch),
        (f"Voice: pitch variability ({f['pitch_std_hz']:.0f} Hz)", 30 * pitch_var),
        (f"Voice: loudness/energy ({f['energy_mean']:.3f})", 25 * energy),
        (f"Voice: harshness/tension (ZCR {f['zcr_mean']:.3f})", 15 * zcr),
    ]


def score_voice(audio_bytes):
    """Return (stress_score 0-100, details dict, method name). details['factors'] explains the score."""
    if not audio_bytes:
        return None, {}, "none"
    try:
        y = load_audio(audio_bytes)
    except Exception as e:
        return None, {"error": str(e)}, "error"
    if len(y) < SR // 2:
        return None, {"error": "Recording too short (need at least 0.5 s)"}, "error"

    feats = prosody_features(y)
    parts = _prosody_parts(feats)
    clf = _load_pipeline()
    if clf is None:
        return round(sum(p for _, p in parts), 1), dict(feats, factors=parts), "prosody"

    preds = clf({"raw": y, "sampling_rate": SR})
    probs = {p["label"]: float(p["score"]) for p in preds}
    # final = 70% emotion model + 30% prosody
    factors = [(f"Voice: {EMOTION_PHRASE.get(k, k)} ({v:.0%})", 0.7 * 100 * EMOTION_STRESS_WEIGHT.get(k, 0.3) * v)
               for k, v in sorted(probs.items(), key=lambda kv: -kv[1])]
    factors += [(lbl, 0.3 * pts) for lbl, pts in parts]
    details = dict(feats, emotions=probs, factors=factors)
    return round(sum(p for _, p in factors), 1), details, "wav2vec2+prosody"
