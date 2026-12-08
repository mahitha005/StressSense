"""Local SQLite storage. Privacy by design: ONLY numeric scores are stored -
raw journal text, audio and images are never written to disk."""
import datetime as dt
import os
import sqlite3

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "stresssense.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute("""CREATE TABLE IF NOT EXISTS checkins (
        date TEXT PRIMARY KEY, text_score REAL, voice_score REAL, face_score REAL,
        lifestyle_score REAL, sleep REAL, screen REAL, stress REAL)""")
    c.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, type TEXT, title TEXT)""")
    cols = [r[1] for r in c.execute("PRAGMA table_info(checkins)")]
    if "breakdown" not in cols:  # migrate older databases
        c.execute("ALTER TABLE checkins ADD COLUMN breakdown TEXT")
    return c


def save_checkin(date, text_score, voice_score, face_score, lifestyle_score, sleep, screen, stress,
                 breakdown=None):
    """breakdown: JSON string of factor labels + points (numbers only - no raw text/audio/image)."""
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO checkins (date, text_score, voice_score, face_score, lifestyle_score, "
                  "sleep, screen, stress, breakdown) VALUES (?,?,?,?,?,?,?,?,?)",
                  (str(date), text_score, voice_score, face_score, lifestyle_score, sleep, screen, stress,
                   breakdown))


def get_checkins():
    with _conn() as c:
        df = pd.read_sql("SELECT * FROM checkins ORDER BY date", c)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def add_event(date, type_, title):
    with _conn() as c:
        c.execute("INSERT INTO events (date, type, title) VALUES (?,?,?)", (str(date), type_, title))


def delete_event(event_id):
    with _conn() as c:
        c.execute("DELETE FROM events WHERE id=?", (int(event_id),))


def get_events():
    with _conn() as c:
        df = pd.read_sql("SELECT * FROM events ORDER BY date", c)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def clear_all():
    with _conn() as c:
        c.execute("DELETE FROM checkins")
        c.execute("DELETE FROM events")


def load_demo_history(days=30):
    """Fill the last `days` days with a realistic synthetic history + upcoming deadlines."""
    from .synth_data import simulate_student
    today = dt.date.today()
    start = today - dt.timedelta(days=days - 1)
    daily, events = simulate_student(999, n_days=days + 14, start=start, seed=7)
    clear_all()
    for _, r in daily[daily["date"] <= today].iterrows():
        save_checkin(r["date"], None, None, None, None, r["sleep"], r["screen"], r["stress"])
    n = {"exam": 0, "assignment": 0}
    for _, e in events.iterrows():
        n[e["type"]] += 1
        add_event(e["date"], e["type"], f"{e['type'].title()} {n[e['type']]}")
