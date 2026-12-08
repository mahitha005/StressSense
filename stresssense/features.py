"""Feature engineering shared by training (synthetic cohort) and inference (the user's own history)."""
import datetime as dt

import numpy as np
import pandas as pd

HORIZONS = (1, 2, 3)

FEATURES = [
    "stress_t", "stress_t1", "stress_t2", "stress_mean7", "stress_trend3",
    "sleep_t", "sleep_mean3", "screen_t",
    "assign_on_target", "exam_on_target", "events_next3_from_target",
    "days_to_next_exam", "target_is_weekend", "horizon",
]

FRIENDLY = {
    "stress_t": "Today's stress level",
    "stress_t1": "Yesterday's stress",
    "stress_t2": "Stress 2 days ago",
    "stress_mean7": "Weekly average stress",
    "stress_trend3": "3-day stress trend",
    "sleep_t": "Last night's sleep",
    "sleep_mean3": "Recent sleep (3-day avg)",
    "screen_t": "Screen time",
    "assign_on_target": "Assignment due that day",
    "exam_on_target": "Exam that day",
    "events_next3_from_target": "Deadlines clustered around that day",
    "days_to_next_exam": "Days until next exam",
    "target_is_weekend": "Weekend",
    "horizon": "How far ahead",
}


def _prep_daily(daily):
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.date
    d = d.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    full = pd.date_range(min(d.index), max(d.index), freq="D").date
    return d.reindex(full).ffill().bfill()


def _event_lookup(events):
    if events is None or len(events) == 0:
        return [], []
    e = events.copy()
    e["date"] = pd.to_datetime(e["date"]).dt.date
    return list(e.loc[e["type"] == "exam", "date"]), list(e.loc[e["type"] != "exam", "date"])


def row_features(d, exams, assigns, t_idx, h):
    """Features for predicting stress on day t+h using data up to day t (d = prepared daily)."""
    s = d["stress"].values
    t = d.index[t_idx]
    target = t + dt.timedelta(days=h)

    def lag(k):
        return s[max(t_idx - k, 0)]

    future_exams = [(x - target).days for x in exams if (x - target).days >= 0]
    win = lambda dates: sum(1 for x in dates if 0 <= (x - target).days <= 2)
    return {
        "stress_t": s[t_idx], "stress_t1": lag(1), "stress_t2": lag(2),
        "stress_mean7": float(np.mean(s[max(0, t_idx - 6): t_idx + 1])),
        "stress_trend3": s[t_idx] - lag(3),
        "sleep_t": d["sleep"].values[t_idx],
        "sleep_mean3": float(np.mean(d["sleep"].values[max(0, t_idx - 2): t_idx + 1])),
        "screen_t": d["screen"].values[t_idx],
        "assign_on_target": sum(1 for x in assigns if x == target),
        "exam_on_target": sum(1 for x in exams if x == target),
        "events_next3_from_target": win(exams) + win(assigns),
        "days_to_next_exam": min(future_exams) if future_exams else 30,
        "target_is_weekend": int(target.weekday() >= 5),
        "horizon": h,
    }


def build_training_set(daily_all, events_all):
    """X, y, group (student id) for every (student, day, horizon) with a known target."""
    rows, ys, groups = [], [], []
    for sid, daily in daily_all.groupby("student_id"):
        d = _prep_daily(daily)
        exams, assigns = _event_lookup(events_all[events_all["student_id"] == sid])
        s = d["stress"].values
        for t_idx in range(3, len(d) - max(HORIZONS)):
            for h in HORIZONS:
                rows.append(row_features(d, exams, assigns, t_idx, h))
                ys.append(s[t_idx + h])
                groups.append(sid)
    return pd.DataFrame(rows)[FEATURES], np.array(ys), np.array(groups)


def build_inference_rows(daily, events):
    """Feature rows for forecasting the next 1..3 days after the last recorded day."""
    d = _prep_daily(daily)
    exams, assigns = _event_lookup(events)
    t_idx = len(d) - 1
    rows = [row_features(d, exams, assigns, t_idx, h) for h in HORIZONS]
    dates = [d.index[t_idx] + dt.timedelta(days=h) for h in HORIZONS]
    return pd.DataFrame(rows)[FEATURES], dates
