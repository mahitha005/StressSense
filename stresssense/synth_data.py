"""Synthetic student timelines for training/evaluating the forecaster.

Real longitudinal student stress data with academic calendars is not publicly available
in a ready form, so we simulate it using patterns reported in StudentLife (Dartmouth):
stress rises before deadlines/exams, sleep drops near deadlines, weekends give relief,
and stress is autocorrelated day to day. Each student gets a different personality
(baseline stress, sensitivity to deadlines, sensitivity to sleep loss).
"""
import datetime as dt

import numpy as np
import pandas as pd


def _calendar(rng, start, n_days):
    events = []
    day = int(rng.integers(3, 8))
    while day < n_days:
        events.append((start + dt.timedelta(days=day), "assignment"))
        day += int(rng.integers(5, 11))
    for centre in (int(n_days * 0.4), int(n_days * 0.9)):     # mid-term + end-term exams
        for k in range(int(rng.integers(3, 5))):
            d = centre + 2 * k
            if d < n_days:
                events.append((start + dt.timedelta(days=d), "exam"))
    return pd.DataFrame(events, columns=["date", "type"])


def deadline_pressure(dates, events, weight_exam=1.6, weight_assign=1.0, window=5):
    """Pressure on each date from upcoming events: grows as the event approaches."""
    pressure = np.zeros(len(dates))
    for _, ev in events.iterrows():
        w = weight_exam if ev["type"] == "exam" else weight_assign
        for i, d in enumerate(dates):
            days_left = (ev["date"] - d).days
            if 0 <= days_left <= window:
                pressure[i] += w * (1 - days_left / (window + 1))
    return pressure


def simulate_student(student_id, n_days=120, start=None, seed=None):
    rng = np.random.default_rng(seed if seed is not None else student_id)
    start = start or dt.date(2026, 1, 5)
    dates = [start + dt.timedelta(days=i) for i in range(n_days)]
    events = _calendar(rng, start, n_days)

    base = rng.uniform(20, 40)
    dl_sens = rng.uniform(10, 18)
    sleep_sens = rng.uniform(4, 8)
    base_sleep = rng.uniform(6.5, 8.0)

    pressure = deadline_pressure(dates, events)
    sleep = np.clip(base_sleep - 0.6 * pressure + rng.normal(0, 0.6, n_days), 3, 10)
    screen = np.clip(rng.normal(5, 1.5, n_days) + 0.4 * pressure, 1, 14)

    stress = np.zeros(n_days)
    prev = base
    for i, d in enumerate(dates):
        weekend = 1 if d.weekday() >= 5 else 0
        target = (base + dl_sens * pressure[i] + sleep_sens * max(0, 7.5 - sleep[i])
                  + 1.2 * max(0, screen[i] - 6) - 6 * weekend)
        prev = 0.55 * prev + 0.45 * target + rng.normal(0, 4)
        stress[i] = np.clip(prev, 0, 100)

    daily = pd.DataFrame({
        "student_id": student_id, "date": dates, "stress": stress.round(1),
        "sleep": sleep.round(1), "screen": screen.round(1),
    })
    events = events.assign(student_id=student_id)
    return daily, events


def simulate_cohort(n_students=30, n_days=120):
    dailies, events = zip(*(simulate_student(s, n_days) for s in range(n_students)))
    return pd.concat(dailies, ignore_index=True), pd.concat(events, ignore_index=True)
