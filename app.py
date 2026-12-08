"""Stress Sense - Streamlit app.  Run:  streamlit run app.py"""
import datetime as dt
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stresssense import assistant, db, face_stress, federated, forecaster, fusion
from stresssense.text_stress import score_text
from stresssense.voice_stress import score_voice

st.set_page_config(page_title="Stress Sense", page_icon="🧠", layout="wide")


@st.cache_resource
def get_model():
    return forecaster.load_model()


def deadlines_next_3(events, day):
    if len(events) == 0:
        return 0
    return int(sum(0 <= (d - day).days <= 3 for d in events["date"]))


def render_breakdown(df, total):
    """Explain a Daily Stress Score: plain-language reasons, waterfall chart and full calculation table."""
    if df is None or len(df) == 0:
        st.info("No breakdown available for this day (demo/synthetic entry).")
        return
    st.markdown(f"#### 🔍 Why is the score {total:.1f}?")
    for line in fusion.summary_sentences(df):
        st.write(f"- {line}")

    per_mod = df.groupby("modality", sort=False).agg(weight=("modality_weight", "first"),
                                                     score=("points_in_modality", "sum"),
                                                     points=("points_in_final", "sum")).reset_index()
    st.caption("Formula: Daily score = Σ (modality weight × modality score).  "
               + "  +  ".join(f"{r.weight:.2f}×{r.score:.0f} ({r.modality})" for r in per_mod.itertuples())
               + f"  =  **{per_mod['points'].sum():.1f}**")

    shown = df[df["points_in_final"].abs() >= 0.3]
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["relative"] * len(shown) + ["total"],
        y=[f"{m} · {f}" for m, f in zip(shown["modality"], shown["factor"])] + ["Daily Stress Score"],
        x=list(shown["points_in_final"]) + [0],
        text=[f"{v:+.1f}" for v in shown["points_in_final"]] + [f"{total:.1f}"], textposition="outside",
        increasing=dict(marker=dict(color="#e4572e")), decreasing=dict(marker=dict(color="#2e86ab")),
        totals=dict(marker=dict(color="#555"))))
    fig.update_layout(height=60 + 32 * (len(shown) + 1), margin=dict(l=10, r=40, t=10, b=10),
                      yaxis=dict(autorange="reversed"), xaxis_title="Points contributed to the score")
    st.plotly_chart(fig)
    with st.expander("Full calculation table"):
        st.dataframe(df, width="stretch", hide_index=True)


def privacy_safe(df):
    """Drop any journal words from labels before storing (keeps numbers only)."""
    d = df.copy()
    d["factor"] = [f.split(" (")[0] if f.startswith("Text: ") and "words" in f else f for f in d["factor"]]
    return d


# ---------------- sidebar ----------------
st.sidebar.title("🧠 Stress Sense")
st.sidebar.caption("Privacy-preserving multimodal stress-trend assistant for students")
page = st.sidebar.radio("Go to", ["Daily Check-in", "Dashboard & Forecast", "Academic Calendar",
                                  "Privacy & Federated Learning", "Model Performance", "About"])
st.sidebar.divider()
if st.sidebar.button("Load 30-day demo data"):
    db.load_demo_history(30)
    st.sidebar.success("Demo history + upcoming deadlines loaded.")
if st.sidebar.button("Delete all my data"):
    db.clear_all()
    st.sidebar.warning("All local data deleted.")
st.sidebar.caption("🔒 Raw text, voice and images are analysed in memory and never stored. "
                   "Only numeric scores are saved locally.")
st.sidebar.caption("⚠️ Wellness tool - not a medical diagnosis.")


# ---------------- Daily Check-in ----------------
if page == "Daily Check-in":
    st.header("📝 Daily Check-in")
    day = st.date_input("Date", dt.date.today())
    c1, c2 = st.columns(2)
    with c1:
        journal = st.text_area("How was your day? (2-3 lines)",
                               placeholder="e.g. Couldn't sleep well, worried about the DBMS exam on Friday...")
        if hasattr(st, "audio_input"):
            audio = st.audio_input("Record a 10-second voice note about your day")
        else:
            audio = st.file_uploader("Upload a short voice note (.wav)", type=["wav", "mp3", "m4a"])
        photo = None
        st.markdown("**🙂 Face check (optional)**")
        if not face_stress.is_available():
            st.caption("Face module needs: pip install opencv-python-headless")
        else:
            mode = st.radio("Selfie source", ["Off", "Camera", "Upload photo"], horizontal=True)
            if mode == "Camera":
                photo = st.camera_input("Look at the camera")
            elif mode == "Upload photo":
                photo = st.file_uploader("Upload a face photo", type=["jpg", "jpeg", "png"])
    with c2:
        sleep = st.slider("Hours slept last night", 0.0, 12.0, 7.0, 0.5)
        screen = st.slider("Screen time today (hours, non-study)", 0.0, 14.0, 4.0, 0.5)
        events = db.get_events()
        n_dl = deadlines_next_3(events, day)
        st.info(f"📅 Deadlines/exams in next 3 days (from your calendar): **{n_dl}**")

    if st.button("Analyse my stress", type="primary"):
        with st.spinner("Analysing on-device..."):
            t_score, t_det, t_m = score_text(journal)
            v_score, v_det, v_m = score_voice(audio.getvalue() if audio else None)
            f_score, f_det, f_m = face_stress.score_face(photo.getvalue() if photo else None)
            l_parts = fusion.lifestyle_breakdown(sleep, screen, n_dl)
            l_score = sum(p for _, p in l_parts)
            total, contrib = fusion.fuse(t_score, v_score, f_score, l_score)
            breakdown = fusion.explain({
                "text": t_det.get("factors") if t_score is not None else None,
                "voice": v_det.get("factors") if v_score is not None else None,
                "face": f_det.get("factors") if f_score is not None else None,
                "lifestyle": l_parts,
            })
        db.save_checkin(day, t_score, v_score, f_score, round(l_score, 1), sleep, screen, total,
                        privacy_safe(breakdown).to_json(orient="records"))

        st.subheader(f"Daily Stress Score: {total} / 100  ({fusion.level(total)})")
        st.progress(min(int(total), 100))
        cols = st.columns(4)
        for col, name, sc, m in zip(cols, ["Journal", "Voice", "Face", "Lifestyle"],
                                    [t_score, v_score, f_score, l_score], [t_m, v_m, f_m, "rules"]):
            col.metric(name, "-" if sc is None else f"{sc:.0f}", m, delta_color="off")
        for name, det in (("Voice", v_det), ("Face", f_det)):
            if det.get("error"):
                st.warning(f"{name}: {det['error']}")
        if f_det.get("annotated"):
            st.image(f_det["annotated"], caption="Detected face (image not saved)", width=320)
        render_breakdown(breakdown, total)
        st.success("Saved (scores only). See the Dashboard for your trend and 3-day forecast.")


# ---------------- Dashboard & Forecast ----------------
elif page == "Dashboard & Forecast":
    st.header("📈 Stress Trend & 3-Day Forecast")
    hist = db.get_checkins()
    events = db.get_events()
    if len(hist) < 3:
        st.warning("Need at least 3 check-ins. Do daily check-ins or click **Load 30-day demo data** in the sidebar.")
        st.stop()

    model = get_model()
    fc, X = forecaster.forecast(hist[["date", "stress", "sleep", "screen"]], events, model)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["stress"], mode="lines+markers", name="Daily stress"))
    fig.add_trace(go.Scatter(x=[hist["date"].iloc[-1]] + list(fc["date"]),
                             y=[hist["stress"].iloc[-1]] + list(fc["predicted_stress"]),
                             mode="lines+markers", name="Forecast", line=dict(dash="dash", color="orange")))
    if len(events):
        lo, hi = hist["date"].min(), fc["date"].max() + dt.timedelta(days=7)
        ev = events[(events["date"] >= lo) & (events["date"] <= hi)]
        for typ, sym, col in [("exam", "star", "red"), ("assignment", "diamond", "purple")]:
            e = ev[ev["type"] == typ]
            fig.add_trace(go.Scatter(x=e["date"], y=[102] * len(e), mode="markers", name=typ.title(),
                                     marker=dict(symbol=sym, size=12, color=col), text=e["title"],
                                     hovertemplate="%{text} (%{x})<extra></extra>"))
    fig.add_hrect(y0=70, y1=105, fillcolor="red", opacity=0.07, line_width=0)
    fig.update_layout(yaxis=dict(range=[0, 106], title="Stress (0-100)"), height=420,
                      legend=dict(orientation="h"))
    st.plotly_chart(fig)

    st.subheader("🧾 Explain a past score")
    pick = st.selectbox("Choose a day", list(hist["date"])[::-1],
                        format_func=lambda d: f"{d.strftime('%a %d %b')}  -  "
                                              f"{hist.loc[hist['date'] == d, 'stress'].iloc[0]:.0f}")
    row = hist[hist["date"] == pick].iloc[0]
    bd = row.get("breakdown")
    render_breakdown(pd.read_json(io.StringIO(bd)) if isinstance(bd, str) and bd else None, row["stress"])

    st.subheader("🌦️ Stress Forecast")
    cols = st.columns(3)
    for col, (_, r) in zip(cols, fc.iterrows()):
        lvl = fusion.level(r["predicted_stress"])
        icon = {"Low": "☀️", "Moderate": "⛅", "High": "🌧️", "Very High": "⛈️"}[lvl]
        col.metric(f"{icon} {r['date'].strftime('%a %d %b')}", f"{r['predicted_stress']:.0f}", lvl,
                   delta_color="off")

    peak_idx = int(fc["predicted_stress"].idxmax())
    base, top, _ = forecaster.explain(X.iloc[[peak_idx]], model)
    st.subheader(f"🔍 Why? Top stress drivers for {fc['date'][peak_idx].strftime('%A')}")
    for name, val, impact in top:
        arrow = "🔺 raises" if impact > 0 else "🔻 lowers"
        st.write(f"- **{name}** (value: {val:g}) {arrow} stress by **{abs(impact):.1f}** points")
    st.caption(f"Explained with SHAP. Average baseline prediction: {base:.1f}")

    st.subheader("💡 Suggestions")
    for t in assistant.tips_for(top, float(fc["predicted_stress"].max())):
        st.write(f"- {t}")
    if assistant.needs_support(list(hist["stress"])) or fc["predicted_stress"].max() >= 85:
        st.error("Your stress has been very high. You don't have to handle this alone.  \n" + assistant.HELPLINES)


# ---------------- Academic Calendar ----------------
elif page == "Academic Calendar":
    st.header("📅 Academic Calendar")
    st.caption("Deadlines drive the forecast - the model anticipates stress before exams/assignments.")
    with st.form("add_event"):
        c1, c2, c3 = st.columns(3)
        d = c1.date_input("Date", dt.date.today() + dt.timedelta(days=3))
        typ = c2.selectbox("Type", ["exam", "assignment"])
        title = c3.text_input("Title", "DBMS Mid-term")
        if st.form_submit_button("Add"):
            db.add_event(d, typ, title)
            st.success("Added.")
    ev = db.get_events()
    upcoming = ev[ev["date"] >= dt.date.today()] if len(ev) else ev
    st.dataframe(upcoming, width="stretch", hide_index=True)
    if len(ev):
        del_id = st.selectbox("Delete event id", ev["id"])
        if st.button("Delete"):
            db.delete_event(del_id)
            st.rerun()


# ---------------- Privacy & Federated Learning ----------------
elif page == "Privacy & Federated Learning":
    st.header("🔒 Privacy-Preserving Federated Learning")
    st.markdown("""
Each student's phone trains the forecaster **on its own data**. Only model updates go to the server,
which averages them (**FedAvg**). With **Differential Privacy**, each update is clipped and Gaussian
noise is added, so no single student's data can be reverse-engineered.
""")
    c1, c2, c3, c4 = st.columns(4)
    n_clients = c1.slider("Students (clients)", 10, 80, 50, 10)
    rounds = c2.slider("Rounds", 5, 60, 30)
    noise = c3.slider("DP noise multiplier", 0.1, 3.0, 0.5, 0.1)
    clip = c4.slider("Clip norm", 0.1, 3.0, 1.0, 0.1)
    if st.button("Run federated simulation", type="primary"):
        prog = st.progress(0.0)
        with st.spinner("Training without DP..."):
            h_plain = federated.run_simulation(n_clients, rounds=rounds, dp=False)
        prog.progress(0.5)
        with st.spinner("Training with DP..."):
            h_dp = federated.run_simulation(n_clients, rounds=rounds, dp=True, clip=clip, noise_mult=noise)
        prog.progress(1.0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[h["round"] for h in h_plain], y=[h["mae"] for h in h_plain], name="FedAvg"))
        fig.add_trace(go.Scatter(x=[h["round"] for h in h_dp], y=[h["mae"] for h in h_dp], name="FedAvg + DP"))
        m = forecaster.load_metrics()
        if m:
            fig.add_hline(y=m["model"]["mae"], line_dash="dot",
                          annotation_text="Centralised GBM (no privacy)")
        fig.update_layout(xaxis_title="Round", yaxis_title="MAE on unseen students (lower = better)", height=420)
        st.plotly_chart(fig)
        eps = federated.epsilon_estimate(noise, rounds)
        c1, c2, c3 = st.columns(3)
        c1.metric("Final MAE (FedAvg)", f"{h_plain[-1]['mae']:.2f}")
        c2.metric("Final MAE (FedAvg + DP)", f"{h_dp[-1]['mae']:.2f}")
        c3.metric("Privacy budget ε (approx.)", "∞" if eps == float("inf") else f"{eps:.1f}")
        st.caption("Trade-off: more noise → stronger privacy (lower ε) but higher error. "
                   "More participating students → less accuracy loss for the same privacy.")


# ---------------- Model Performance ----------------
elif page == "Model Performance":
    st.header("📊 Forecaster Performance (held-out synthetic students)")
    m = forecaster.load_metrics()
    if not m:
        st.info("Run `python train.py` first.")
        st.stop()
    rows = {"Gradient Boosting (ours)": m["model"], "Persistence baseline (tomorrow = today)": m["baseline_persistence"]}
    rows.update({f"Ours, {h}-day ahead": v for h, v in m["per_horizon"].items()})
    st.dataframe(pd.DataFrame(rows).T.round(3), width="stretch")
    fi = pd.Series(m["feature_importance"]).sort_values()
    st.plotly_chart(go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h")).update_layout(
        title="Feature importance", height=450))


# ---------------- About ----------------
else:
    st.header("About Stress Sense")
    st.markdown("""
**Pipeline:** Journal text (DistilRoBERTa emotion) + voice note (wav2vec2 emotion + prosody) +
optional selfie (DeepFace) + sleep/screen/deadlines → **Daily Stress Score** →
**deadline-aware 3-day forecast** (Gradient Boosting) → **SHAP** stress drivers → personalised tips.

**Unique features**
1. *Stress Forecast* - predicts stress spikes before exams/deadlines, not just detects current stress.
2. *Privacy by design* - on-device analysis, only scores stored, federated learning with differential privacy.
3. *Explainable* - shows **why** stress is rising.

**Disclaimer:** Stress Sense is a wellness aid, not a diagnostic tool.
""")
