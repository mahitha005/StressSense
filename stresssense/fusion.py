"""Multimodal fusion: combine available modality scores + lifestyle signals into one
Daily Stress Score (0-100). Missing modalities are skipped and weights renormalised.

Every score is a sum of explainable parts, so the final score can be broken down exactly:
    final = sum over modalities m of  w_m * score_m        (w renormalised over present modalities)
          = sum over factors f of     w_m(f) * points_f
"""
import pandas as pd

BASE_WEIGHTS = {"text": 0.35, "voice": 0.30, "face": 0.15, "lifestyle": 0.20}
MODALITY_LABEL = {"text": "📝 Journal", "voice": "🎙️ Voice", "face": "🙂 Face", "lifestyle": "🛏️ Lifestyle"}


def lifestyle_breakdown(sleep_hours, screen_hours, deadlines_next_3_days):
    sleep_pen = min(max((8 - sleep_hours) / 4, 0), 1)         # <8h sleep raises stress
    screen_pen = min(max((screen_hours - 3) / 7, 0), 1)       # >3h screen raises stress
    deadline_pen = min(deadlines_next_3_days / 3, 1)
    return [
        (f"Sleep: {sleep_hours:g} h (recommended 8 h)", 45 * sleep_pen),
        (f"Screen time: {screen_hours:g} h (healthy ≤ 3 h)", 20 * screen_pen),
        (f"Deadlines/exams in next 3 days: {deadlines_next_3_days}", 35 * deadline_pen),
    ]


def lifestyle_score(sleep_hours, screen_hours, deadlines_next_3_days):
    return sum(p for _, p in lifestyle_breakdown(sleep_hours, screen_hours, deadlines_next_3_days))


def fuse(text=None, voice=None, face=None, lifestyle=None):
    scores = {"text": text, "voice": voice, "face": face, "lifestyle": lifestyle}
    present = {k: v for k, v in scores.items() if v is not None}
    if not present:
        return None, {}
    total_w = sum(BASE_WEIGHTS[k] for k in present)
    fused = sum(BASE_WEIGHTS[k] * v for k, v in present.items()) / total_w
    contrib = {k: round(BASE_WEIGHTS[k] * v / total_w, 1) for k, v in present.items()}
    return round(fused, 1), contrib


def explain(modality_factors):
    """modality_factors: {modality: [(factor label, points within modality 0-100), ...]} for present modalities.
    Returns DataFrame[modality, factor, modality_weight, points_in_modality, points_in_final]
    whose points_in_final column sums to the Daily Stress Score."""
    present = [m for m, f in modality_factors.items() if f]
    total_w = sum(BASE_WEIGHTS[m] for m in present)
    rows = []
    for m in present:
        w = BASE_WEIGHTS[m] / total_w
        for label, pts in modality_factors[m]:
            rows.append({"modality": MODALITY_LABEL[m], "factor": label, "modality_weight": round(w, 3),
                         "points_in_modality": round(pts, 1), "points_in_final": round(w * pts, 2)})
    return pd.DataFrame(rows)


def summary_sentences(df, top=4):
    """Plain-language reasons, biggest contributors first."""
    if df is None or len(df) == 0:
        return []
    d = df[df["points_in_final"].abs() >= 0.5].sort_values("points_in_final", key=abs, ascending=False)
    out = []
    for _, r in d.head(top).iterrows():
        verb = "added" if r["points_in_final"] > 0 else "removed"
        out.append(f"{r['factor']} → {verb} **{abs(r['points_in_final']):.1f}** points")
    return out


def level(score):
    if score is None:
        return "Unknown"
    if score < 35:
        return "Low"
    if score < 60:
        return "Moderate"
    if score < 80:
        return "High"
    return "Very High"
