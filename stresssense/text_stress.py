"""Text modality: journal entry -> stress score (0-100).

Primary: pretrained DistilRoBERTa emotion model (runs locally, text never leaves the device).
Fallback: lexicon-based scorer, so the app works offline / without torch.
"""
import re
from functools import lru_cache

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# How much each emotion contributes to stress (0 = calming, 1 = highly stressful)
EMOTION_STRESS_WEIGHT = {
    "anger": 0.85, "disgust": 0.6, "fear": 1.0, "sadness": 0.75,
    "surprise": 0.4, "neutral": 0.2, "joy": 0.0,
}

STRESS_WORDS = {
    "stress", "stressed", "anxious", "anxiety", "worried", "worry", "panic", "tired",
    "exhausted", "overwhelmed", "deadline", "deadlines", "exam", "exams", "fail", "failing",
    "pressure", "scared", "afraid", "nervous", "sad", "angry", "frustrated", "cry", "crying",
    "sleepless", "headache", "lonely", "hopeless", "behind", "backlog", "burnout", "tense",
}
CALM_WORDS = {
    "happy", "relaxed", "calm", "good", "great", "fine", "rested", "enjoyed", "fun",
    "peaceful", "confident", "ready", "proud", "excited", "grateful", "slept",
}
EMOTION_PHRASE = {
    "anger": "frustrated/angry", "disgust": "upset", "fear": "anxious/fearful", "sadness": "sad/low",
    "surprise": "surprised", "neutral": "neutral", "joy": "positive/happy",
}
NEGATIONS = {"not", "no", "never", "don't", "didnt", "didn't", "isn't", "wasn't", "can't"}


@lru_cache(maxsize=1)
def _load_pipeline():
    try:
        from transformers import pipeline
        return pipeline("text-classification", model=MODEL_NAME, top_k=None, truncation=True)
    except Exception:
        return None


def _lexicon_score(text):
    tokens = re.findall(r"[a-z']+", text.lower())
    found_s, found_c = [], []
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in NEGATIONS
        if tok in STRESS_WORDS:
            (found_c if negated else found_s).append(("not " if negated else "") + tok)
        elif tok in CALM_WORDS:
            (found_s if negated else found_c).append(("not " if negated else "") + tok)
    factors = [("Text: baseline", 30.0)]
    if found_s:
        factors.append((f"Text: stress words ({', '.join(found_s)})", 18.0 * len(found_s)))
    if found_c:
        factors.append((f"Text: calm words ({', '.join(found_c)})", -12.0 * len(found_c)))
    raw = sum(p for _, p in factors)
    score = float(max(0, min(100, raw)))
    if score != raw:
        factors.append(("Text: capped to 0-100 range", score - raw))
    return score, {"factors": factors}


def score_text(text):
    """Return (stress_score 0-100, details dict, method name). details['factors'] explains the score."""
    if not text or not text.strip():
        return None, {}, "none"
    clf = _load_pipeline()
    if clf is None:
        score, details = _lexicon_score(text)
        return score, details, "lexicon"
    out = clf(text)
    preds = out[0] if isinstance(out[0], list) else out
    probs = {p["label"]: float(p["score"]) for p in preds}
    factors = [(f"Journal sounds {EMOTION_PHRASE.get(k, k)} ({v:.0%})", 100 * EMOTION_STRESS_WEIGHT.get(k, 0.3) * v)
               for k, v in sorted(probs.items(), key=lambda kv: -kv[1])]
    return float(round(sum(p for _, p in factors), 1)), {"emotions": probs, "factors": factors}, "distilroberta"
