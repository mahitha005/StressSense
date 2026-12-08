"""Rule-based assistant: turns scores, forecast and SHAP drivers into supportive guidance."""

HELPLINES = ("Tele-MANAS (24x7, free): 14416 or 1-800-891-4416  |  "
             "Talk to your college counsellor or a trusted person.")

TIPS = {
    "sleep": "Aim for 7-8 hours tonight - a consistent bedtime lowers next-day stress.",
    "deadline": "Break the upcoming task into 25-minute focus blocks (Pomodoro) and start with the smallest part today.",
    "exam": "Make a 3-day revision plan: one topic per block, with active recall instead of re-reading.",
    "screen": "Try a 1-hour screen-free window before sleep.",
    "trend": "Your stress has been climbing - schedule a 15-minute walk or a call with a friend today.",
    "general": "Try box breathing: inhale 4s, hold 4s, exhale 4s, hold 4s - repeat 4 times.",
}


def tips_for(drivers, forecast_peak):
    tips = []
    names = " ".join(d[0].lower() for d in drivers if d[2] > 0)
    if "sleep" in names:
        tips.append(TIPS["sleep"])
    if "exam" in names:
        tips.append(TIPS["exam"])
    if "assignment" in names or "deadline" in names:
        tips.append(TIPS["deadline"])
    if "screen" in names:
        tips.append(TIPS["screen"])
    if "trend" in names or "stress" in names:
        tips.append(TIPS["trend"])
    if not tips or forecast_peak >= 60:
        tips.append(TIPS["general"])
    return list(dict.fromkeys(tips))[:3]


def needs_support(recent_scores, threshold=80, days=3):
    """Flag if stress has stayed very high for several consecutive days."""
    recent = [s for s in recent_scores[-days:] if s is not None]
    return len(recent) == days and all(s >= threshold for s in recent)
