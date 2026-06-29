# AI-Based Scrum Bottleneck & Sprint Risk Detector

A decision-support system that analyzes Scrum sprint data to detect bottlenecks,
score sprint health and risk, explain *why*, and provide a supplementary machine-
learning prediction — all in an interactive Streamlit dashboard.

The system is built in layers, with a **transparent rule-based analytics core** as
the authoritative source of truth and explainable/predictive AI layered on top
without ever overriding it.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [User Manual](#user-manual)
- [The AI Layers](#the-ai-layers)
- [Machine Learning](#machine-learning)
- [Decision Fusion](#decision-fusion)
- [Testing](#testing)
- [Deployment Notes](#deployment-notes)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)
- [Project Layout](#project-layout)

---

## Features

- Universal CSV/Excel upload with automatic + manual **column mapping**
- Rule-based **health score**, **risk level**, and **bottleneck detection**
- **Explainable AI**: natural-language assessment, root-cause analysis,
  prioritized recommendations, and a confidence level
- **Machine-learning** risk prediction (Decision Tree) with feature importance
- **Decision Fusion**: one coherent verdict combining rules + XAI + ML
- Historical trend comparison, PDF/CSV export, and a presentation Architecture page

---

## Architecture

The project follows a strict layered design; each layer has one responsibility and
depends only inward. The analytics engines are the source of truth — every AI
capability is built *on top of* their outputs and never modifies them.

| Layer | Modules | Responsibility |
|-------|---------|----------------|
| Presentation | `app.py` | Streamlit UI, dashboard, architecture page |
| Service / Orchestration | `core/analysis_service.py` | Runs the analysis pipeline |
| Analytics Engines (authoritative) | `health_engine`, `risk_engine`, `bottleneck_detector`, `feature_engineering` | Rule-based scoring |
| Explainable AI | `ai_assessment`, `ai_root_cause`, `ai_recommendations`, `ai_confidence` | Interprets analytics into narrative + reasons |
| ML Preparation | `ml_features`, `ml_dataset` | Builds/validates training data |
| ML Model | `ml_synthetic`, `ml_model`, `ml_predictor` | Trains + serves the Decision Tree (advisory) |
| Decision Fusion | `decision_fusion` | Combines rule + XAI + ML into one result |
| Storage / Utilities | `utils/*`, `core/config.py` | History, export, charts, config, logging |

```
CSV/Excel ─► data_processor ─► feature_engineering ─► [health | risk | bottleneck]
                                                            │
                                          ┌─────────────────┼───────────────────┐
                                          ▼                 ▼                   ▼
                                   Explainable AI      ML Prediction       (recommendations)
                                          └──────────► Decision Fusion ◄────────┘
                                                            │
                                                     Streamlit Dashboard
```

A live, presentation-friendly version of these flows is available in-app under
**Navigation → System Architecture**.

---

## Installation

**Prerequisites:** Python 3.10+ (developed on 3.13).

```bash
# 1. Clone and enter the project
cd test

# 2. (recommended) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. Install runtime dependencies
pip install -r requirements.txt

# 4. (optional) install dev/test dependencies
pip install -r requirements-dev.txt
```

---

## Running the App

```bash
python -m streamlit run app.py
```

Then open <http://localhost:8501>.

To enable the ML prediction section, train the model once:

```bash
python train_risk_model.py        # generates synthetic data, trains, saves the model
```

---

## User Manual

1. **Choose data** in the sidebar: upload a CSV/Excel file, tick *Use Sample Data*,
   or batch-import several sprints for history.
2. **Map columns** if your headers differ from the system fields (auto-suggested).
3. Review the dashboard sections:
   - **Overview** — health, risk, completion, blocked at a glance
   - **Decision Support** — fused decision, agreement, confidence, feature
     importance, and performance/model info
   - **AI Insights** — executive summary, root causes, key insights, actions
   - **Machine Learning Prediction** — advisory ML risk vs. the rule engine
   - **Sprint Metrics / Risk / Bottleneck / Recommendations / Visualizations**
   - **Historical Comparison** and **Export** (PDF/CSV)
4. Switch to **System Architecture** via the sidebar navigation for the design view.

**Expected input fields:** `task_id, status, story_points, assignee, created_date,
blocked, stage` (required) and `completed_date` (optional).

---

## The AI Layers

The **Explainable AI** layer (`core/ai_*`) is strictly interpretive — it reads the
analysis result and returns new structures, never mutating analytics. It produces:

- a professional natural-language **assessment** and **executive summary**,
- **root-cause analysis** grounded in the exact metrics/thresholds,
- **explainable recommendations** (reason / expected impact / priority), and
- a **confidence level** (Low/Medium/High) based on the consistency of the analytics.

---

## Machine Learning

A Decision Tree classifies `risk_level` (High/Medium/Low) from eight numeric
features. It is **advisory only** — the rule engine remains authoritative.
See [`documentation/ml_model.md`](documentation/ml_model.md) and
[`documentation/ml_preparation.md`](documentation/ml_preparation.md) for the dataset
schema, training workflow, and limitations.

> **Note:** labels are currently produced by the rule engine, so the model is a
> faithful *surrogate* of the rules (near-perfect metrics reflect label
> determinism, not real-world predictive accuracy). It becomes genuinely
> predictive once trained on real sprint outcomes.

---

## Decision Fusion

`core/decision_fusion.py` combines the three signals into one result:

- **Final Decision** — always the rule engine's classification (authoritative).
- **Overall Confidence** — the XAI confidence, nudged up when a strongly-confident
  ML prediction agrees, and down when it disagrees.
- **Agreement Status** — `Agreement` / `Disagreement` / `ML Unavailable`.
- **Unified Recommendation** — the highest-priority explainable action.

On disagreement the UI states explicitly that the ML prediction is supplementary
and the rule engine remains the authoritative result.

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest            # uses pytest.ini (pythonpath=., testpaths=tests)
```

The suite covers unit (engines, ML, fusion), integration (CSV→Analysis→AI→ML),
end-to-end (history + export + dataset journey), and performance (timing, memory,
large CSV) tests. Two `xfail` probes document known edge-case defects.

---

## Deployment Notes

- **Stateless analysis, file-based storage.** History is a JSON file under
  `data/history/`; the trained model and generated datasets live under `data/ml/`.
  Both are git-ignored and regenerated as needed.
- **Single-user design.** The JSON history store is not concurrency-safe; for
  multi-user deployment move to a database (e.g., SQLite/Postgres).
- **Run behind a reverse proxy** (e.g., `streamlit run` behind nginx) and set an
  upload size limit (`--server.maxUploadSize`).
- **Logs** are written to `data/logs/app.log` and the console.
- The app runs without scikit-learn installed (the ML section degrades gracefully);
  install `requirements.txt` in full for predictions.

---

## Known Limitations

- ML model is a rule-label **surrogate**, not trained on real outcomes (see above).
- `average_completion_time` is not guarded against `completed_date < created_date`
  and can be negative on bad input data.
- Bottleneck detection can over-weight a very small stage (a single blocked task in
  a tiny stage reaches a 100% blocked ratio).
- History auto-saves on each run and is keyed by sprint name (same-named sprints
  overwrite).
- No authentication; single-user, on-demand analysis (per the SRS scope).

---

## Future Improvements

- Retrain the model on real sprint **outcomes**; add Random Forest / boosting.
- Move history to a database; add model versioning and an in-app retrain action.
- Configurable rule thresholds per team; enforce upload size limits in code.
- Surface ML feature importance trends and add CI (lint + tests on every change).

---

## Project Layout

```
app.py                     Streamlit presentation layer
train_risk_model.py        Offline ML training entry point
core/                      Analytics, AI, ML, fusion, config
utils/                     Storage, export, charts, logging
tests/                     Unit / integration / e2e / performance tests
documentation/             SRS + system, ML, and preparation docs
sample_data/               Example sprint CSVs
data/                      Runtime history / ML artifacts / logs (git-ignored)
```
