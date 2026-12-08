# Stress Sense
**A Privacy-Preserving Multimodal Stress-Trend Assistant for Students**
Domain: Artificial Intelligence & Machine Learning

## Unique contribution
Most existing projects (WESAD/Dreaddit/emotion-recognition repos, Woebot/Wysa apps) only **detect current
stress** from one modality and send data to a server. Stress Sense:
1. **Deadline-aware Stress Forecast** - predicts stress 1-3 days ahead using the student's academic calendar
   (exams/assignments), recent stress trend, sleep and screen time.
2. **Privacy by design** - all AI runs locally; raw text/voice/images are never stored (only scores);
   the forecaster can be trained with **Federated Learning + Differential Privacy**.
3. **Explainable** - every Daily Stress Score is broken down point-by-point
   (e.g. "Journal sounds anxious (81%) → +51.5 points, Sleep 5 h → +9.6 points"), and SHAP shows *why*
   future stress is predicted to rise.

### How the Daily Stress Score is calculated (exactly decomposable)
- Each modality score (0-100) = Σ (emotion probability × stress weight × 100).
  Stress weights: fear 1.0, anger 0.85, sadness 0.75, disgust 0.6, surprise 0.4, neutral 0.2, joy 0.
  Voice = 70% speech-emotion + 30% prosody (pitch level, pitch variability, energy, harshness).
- Lifestyle (0-100) = 45 × sleep deficit + 20 × excess screen time + 35 × upcoming-deadline load.
- Daily score = Σ (modality weight × modality score), weights journal 0.35, voice 0.30, face 0.15,
  lifestyle 0.20, renormalised over the inputs provided.
- The app shows the top reasons, a waterfall chart and the full calculation table; the factor points
  always sum to the final score.

## Architecture
```
Journal text ──► DistilRoBERTa emotion model ─┐
Voice note  ──► wav2vec2 emotion + prosody ───┤
Selfie (opt)──► OpenCV face detect + ViT FER ─┼─► Weighted fusion ─► Daily Stress Score (0-100)
Sleep/screen/deadlines ─► lifestyle score ────┘                │
                                                              ▼
           Academic calendar ─► Gradient Boosting forecaster (t+1..t+3) ─► SHAP drivers ─► Tips / helpline
                                        ▲
             Federated training (FedAvg + DP) across student devices - only clipped, noised updates shared
```

## How to run
```bash
cd ~/StressSense
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py                 # trains forecaster + runs FL experiments (~15 s)
.venv/bin/streamlit run app.py --server.address 127.0.0.1
```
Open http://localhost:8501. For the demo, click **"Load 30-day demo data"** in the sidebar, then do a
check-in, then open **Dashboard & Forecast**.
First run downloads the text (~330 MB) and voice (~380 MB) models from Hugging Face; afterwards it works offline.
Face module: OpenCV Haar-cascade face detection + ViT expression model (trpakov/vit-face-expression, ~350 MB download).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit UI: check-in, dashboard/forecast, calendar, FL demo, metrics |
| `stresssense/text_stress.py` | Journal → stress (DistilRoBERTa emotions; lexicon fallback) |
| `stresssense/voice_stress.py` | Voice → stress (wav2vec2 emotions + pitch/energy prosody) |
| `stresssense/face_stress.py` | Optional selfie → face detection (OpenCV) → expression (ViT, FER-2013) → stress |
| `stresssense/fusion.py` | Multimodal weighted fusion, lifestyle score |
| `stresssense/synth_data.py` | Synthetic student timelines (StudentLife-inspired patterns) |
| `stresssense/features.py` | Forecast feature engineering (lags, sleep, deadline features) |
| `stresssense/forecaster.py` | Gradient Boosting forecaster, evaluation, SHAP explanations |
| `stresssense/federated.py` | FedAvg + Differential Privacy (clipping + Gaussian noise), RDP ε accountant |
| `stresssense/assistant.py` | Tips and crisis-helpline escalation |
| `stresssense/db.py` | Local SQLite (scores only) |
| `train.py` | Training + experiments for the report |

## Results (from `python train.py`; held-out unseen synthetic students)
**Forecaster**
| Model | MAE ↓ | RMSE ↓ | Spike precision | Spike recall |
|---|---|---|---|---|
| Persistence baseline (tomorrow = today) | 7.47 | 10.11 | 0.63 | 0.63 |
| **Stress Sense GBM (ours)** | **4.90** | **6.23** | **0.81** | **0.85** |
| Ours, 1 / 2 / 3 days ahead | 4.30 / 4.89 / 5.51 | | | |

**Federated learning (50 students, 30 rounds)**
| Setting | MAE |
|---|---|
| Centralised GBM (no privacy) | 4.90 |
| FedAvg (no raw data shared) | 5.78 |
| FedAvg + DP, noise 0.3 (ε≈255) | 5.92 |
| FedAvg + DP, noise 0.5 (ε≈113) | 6.34 |
| FedAvg + DP, noise 1.0 (ε≈41) | 8.28 |

Observation: privacy costs some accuracy; the cost shrinks as more students participate (tested 10/30/50).
ε values are client-level with full participation; with client sub-sampling at campus scale they drop substantially.

## Limitations / future work
- Forecaster is trained on **synthetic** data - next step: pilot with consenting students and fine-tune.
- Modality weights in fusion are fixed - could be learned from labelled data (e.g. WESAD).
- Move models to mobile with TensorFlow Lite / ONNX; run FL on real devices with Flower.

## Ethics
Wellness aid, **not a medical diagnosis**. Informed consent; face/voice optional; one-click data deletion;
sustained high stress triggers a referral to Tele-MANAS (14416) / college counsellor.
