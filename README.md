# Heart Risk Check

**Estimate the chance of heart disease from 15 health and lifestyle answers,
with an honest account of how far to trust the number.**

### [Open the live app → heart-risk-check-ycny.onrender.com](https://heart-risk-check-ycny.onrender.com)

[![CI](https://github.com/Ankush-S803/Heart-Diease-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Ankush-S803/Heart-Diease-Prediction/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
[![Deployed on Render](https://img.shields.io/badge/deployed%20on-Render-46E3B7?logo=render&logoColor=white)](https://heart-risk-check-ycny.onrender.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

| | |
|---|---|
| **App** | [https://heart-risk-check-ycny.onrender.com](https://heart-risk-check-ycny.onrender.com) |
| **How well the model works** | [https://heart-risk-check-ycny.onrender.com/performance](https://heart-risk-check-ycny.onrender.com/performance) |
| **API docs (Swagger)** | [https://heart-risk-check-ycny.onrender.com/docs](https://heart-risk-check-ycny.onrender.com/docs) |
| **Health check** | [https://heart-risk-check-ycny.onrender.com/health](https://heart-risk-check-ycny.onrender.com/health) |

> Hosted on Render's free plan. After 15 minutes without visitors it goes to
> sleep, and the first page load can take about 50 seconds while it wakes up.

| The form | A result | Model performance page |
|---|---|---|
| ![Form](docs/screenshots/form.png) | ![Result](docs/screenshots/result.png) | ![Performance](docs/screenshots/performance.png) |

> **Not a medical diagnosis.** On the dataset this project uses, no model we
> tried does better than chance (test ROC-AUC 0.473, 95% CI 0.441–0.506). The
> estimates are **not informative** about any real person. See the
> [model card](#model-card).

## Contents

- [About the project](#about-the-project)
- [Highlights](#highlights)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Run it locally](#run-it-locally)
- [API](#api)
- [Retrain the model](#retrain-the-model)
- [Tests and CI](#tests-and-ci)
- [Deployment](#deploy-to-render-free-tier)
- [Configuration](#configuration)
- [Model card](#model-card)

## About the project

You answer 15 questions about age, sex, BMI, blood pressure, medical history,
lifestyle and three blood markers. The app returns:

- a **calibrated probability** of heart disease, compared with the average
  person in the data (20%), on a plain 0–100% bar;
- the **three answers that moved the estimate most**, and in which direction;
- a **"how much to trust this"** note built from the model's real test scores,
  plus a medical disclaimer.

It started as a notebook and a logistic regression with a 52% accuracy
score. Rebuilding it properly turned up a few things:

- **Data leakage:** the scaler and the imputation were fit on all rows before
  the train/test split.
- **A silent bug:** one feature (sugar intake) was always 0.
- **No signal in the dataset:** five tuned model families all perform at
  chance on held-out data.

So the project became a case study in doing ML **honestly**. It has a
leak-free pipeline, a fair model comparison, calibrated probabilities, an
evaluation that reports the real numbers, and an app that tells users plainly
what those numbers mean. The same pipeline, API and UI would work unchanged
with a real clinical dataset.

## Highlights

**Machine learning** (`training/`, `app/ml.py`)
- One scikit-learn `Pipeline` (feature engineering → `ColumnTransformer` →
  model), saved as a single `joblib` file, so training and serving can't drift
  apart.
- Logistic regression, SVM, random forest, gradient boosting and LightGBM,
  tuned with `RandomizedSearchCV` under stratified 5-fold CV. Selection uses
  the one-standard-error rule.
- `CalibratedClassifierCV` for meaningful percentages (Brier 0.250 → 0.1605).
- The decision threshold is tuned for recall (F2), with a guard that detects
  when the model can't beat "flag everyone".
- Bootstrap confidence intervals, permutation importance, and seven report
  plots plus `metrics.json`.

**Backend** (`app/`)
- FastAPI with Pydantic validation (ranges, enums, unknown fields rejected)
  and clear 422 errors.
- `/predict`, `/health` and `/metrics-summary`, with the web pages served from
  the same service.
- Per-IP rate limiting, opt-in CORS, a Content-Security-Policy, request IDs,
  and logging that never records submitted health data.

**Frontend** (`static/`)
- Plain HTML, CSS and JavaScript, no framework (about 20 KB plus
  self-hosted fonts).
- Accessible: real labels, keyboard-friendly segmented controls, an error
  summary, AA contrast, and zero layout shift.
- Responsive down to 375px wide.

**Engineering**
- 51 pytest tests. GitHub Actions runs them on every push, then builds and
  smoke-tests the Docker image.
- Docker on Python 3.13 slim, with a non-root user and gunicorn + uvicorn,
  using about 145 MB of RAM.
- One-click deploy to Render (`render.yaml`), plus a Hugging Face Spaces
  workflow.

## Tech stack

| Layer | Tools |
|---|---|
| Model | scikit-learn 1.9, LightGBM, pandas, NumPy |
| Evaluation & plots | scikit-learn metrics, matplotlib (SVG) |
| API | FastAPI, Pydantic v2 |
| Server | gunicorn + uvicorn worker |
| Frontend | HTML, CSS, vanilla JavaScript; Source Serif 4 + Public Sans |
| Tests & CI | pytest, GitHub Actions |
| Packaging & hosting | Docker, Render (free plan) |

## Architecture

**At request time:** one container serves both the website and the API.

```mermaid
flowchart LR
    U[Browser] -->|"GET /, /performance"| F["FastAPI<br/>app/main.py"]
    U -->|"POST /predict (JSON)"| F
    U -->|"GET /metrics-summary"| F
    subgraph C["Docker container on Render: gunicorn + uvicorn"]
        F --> V["Pydantic validation<br/>app/schemas.py"]
        V --> P["Predictor<br/>app/predictor.py"]
        P --> M[("models/model.joblib<br/>calibrated Pipeline")]
        F --> S[("static/<br/>HTML, CSS, JS, fonts")]
        F --> R[("reports/<br/>metrics.json, plots")]
    end
```

**At training time:** offline, run by hand, and its outputs are committed.

```mermaid
flowchart LR
    D[("data/heart_disease.csv")] --> SP["Stratified 80/20 split"]
    SP -->|train 8,000| CV["Tune 5 models<br/>stratified 5-fold CV"]
    CV --> SEL["Select: best ROC-AUC,<br/>simplest within 1 SE"]
    SEL --> CAL["Calibrate (sigmoid)<br/>+ F2 threshold on OOF"]
    CAL --> OUT[("models/ + reports/")]
    SP -->|test 2,000, scored once| EV["Evaluate:<br/>ROC/PR-AUC, Brier, CI"]
    CAL --> EV --> OUT
```

**What happens on `POST /predict`:**

1. Pydantic checks every field: the range for numbers, an allowed value for
   choices. Bad input gets a 422 that names the field.
2. The pipeline engineers features (cholesterol/BMI, age × BP), imputes,
   scales and encodes, then returns a calibrated probability.
3. Each answer is swapped for the most typical one in the training data, to
   measure which answers moved the estimate most.
4. The probability is compared with the 20% base rate (lower / about average
   / higher), and any input outside the training data's range is flagged.

**Project layout:**

```
app/
  main.py        routes, CORS, rate limit, logging, security headers, static files
  schemas.py     Pydantic request/response models (ranges, enums)
  predictor.py   loads the pipeline once; probability, risk band, top factors
  ml.py          feature lists, engineered features, ColumnTransformer, data loading
static/          index.html, performance.html, css/, js/, fonts/ (no frameworks)
models/          model.joblib + model_meta.json (threshold, bands, reference profile)
reports/         metrics.json + SVG plots
training/        train.py, plots.py
tests/           pytest: API and model
data/            dataset goes here (not committed, see data/README.md)
deploy/          Hugging Face Spaces metadata
render.yaml      Render Blueprint
Dockerfile       production image
```

## Run it locally

With Docker (one command):

```bash
docker compose up --build
```

Then open http://localhost:8000.

Without Docker (Python 3.13):

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && uvicorn app.main:app --reload
```

The trained model is committed, so neither route needs the dataset.

## API

Interactive docs are served at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Estimate for one person |
| `GET` | `/health` | Liveness and model info (used by Docker and Render) |
| `GET` | `/metrics-summary` | Test metrics, CV results and training ranges for the UI |
| `GET` | `/`, `/performance` | Web pages |

`POST /predict` request:

```json
{
  "age": 55, "gender": "Male", "bmi": 28.5, "blood_pressure": 140,
  "cholesterol": 230, "crp_level": 4.2, "homocysteine": 14.0,
  "smoking": "Yes", "family_history": "No", "diabetes": "No", "high_bp": "Yes",
  "exercise_habits": "Low", "stress_level": "Medium",
  "sugar_consumption": "Medium", "alcohol": "Low"
}
```

| Field | Allowed |
|---|---|
| `age` | whole number, 18–100 |
| `blood_pressure` (systolic, mmHg) | whole number, 70–250 |
| `bmi` | 12–70 |
| `cholesterol` (mg/dL) | 80–500 |
| `crp_level` (mg/L) | 0–200 |
| `homocysteine` (µmol/L) | 1–100 |
| `gender` | `Female`, `Male` |
| `smoking`, `family_history`, `diabetes`, `high_bp` | `Yes`, `No` |
| `exercise_habits`, `stress_level`, `sugar_consumption` | `Low`, `Medium`, `High` |
| `alcohol` | `None`, `Low`, `Medium`, `High` |

Values must match exactly (`"yes"` is rejected), and unknown fields are
rejected. Values inside these limits but outside the training data's range
(e.g. blood pressure below 120) are accepted, with a warning in the response.

Response:

```json
{
  "probability": 0.2112, "probability_pct": 21.1,
  "risk_level": "average", "base_rate_pct": 20.0, "flagged": null,
  "top_factors": [
    {"feature": "sugar_consumption", "label": "Sugar intake", "value": "High",
     "typical": "Low", "effect_pct_points": 1.12, "direction": "up"}
  ],
  "warnings": [],
  "model": "logistic_regression", "model_trained_at": "…",
  "disclaimer": "Statistical estimate for learning purposes only. …"
}
```

- `risk_level` compares the probability with the training base rate:
  `lower` (< 90% of it), `average`, or `higher` (≥ 110% of it).
- `flagged` is `null` because the model doesn't support a yes/no rule (see
  the model card).
- `top_factors` replaces each answer with the most typical one in the training
  data and reports how far the probability moves.

Errors return `422` with `{"message": "Invalid input for: age", "detail": [...]}`,
and `429` with `Retry-After` when the rate limit is hit.

## Retrain the model

```bash
pip install -r requirements-dev.txt
# put the dataset at data/heart_disease.csv (see data/README.md)
python -m training.train            # ~3 min on 4 cores; --n-iter 40 for a wider search
```

This rewrites `models/` and `reports/`. Commit both, and the app and the
performance page pick up the new numbers. Some explanatory sentences in
`static/performance.html` quote today's numbers; reread them after
retraining on different data. `scikit-learn` is pinned because a pickled
pipeline should be loaded with the version that trained it, and a test
enforces this.

## Tests and CI

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

There are 51 tests covering `/predict` (valid input, boundaries, invalid values
and types, missing and unknown fields, malformed JSON), out-of-range warnings,
`/health`, `/metrics-summary`, static files, security headers, CORS, rate
limiting, model loading, imputation, determinism, the version pin, and a
regression test for the old sugar-consumption bug.

GitHub Actions (`.github/workflows/ci.yml`) runs them on every push and pull
request. It then builds the Docker image, starts it and checks `/health` and
`/predict`.

## Deploy to Render (free tier)

**Live at [https://heart-risk-check-ycny.onrender.com](https://heart-risk-check-ycny.onrender.com).** Every push to `main` redeploys automatically.

To deploy your own copy: the repo includes a Render Blueprint
(`render.yaml`) that builds the `Dockerfile`. No secrets are needed.

1. Make sure the code is on the `main` branch on GitHub. `render.yaml` deploys
   `main`; edit `branch:` there to deploy another branch.
2. Sign in at [dashboard.render.com](https://dashboard.render.com) with GitHub.
3. Click **New +** → **Blueprint**.
4. Under **Connect a repository**, choose `Heart-Diease-Prediction`. If it
   isn't listed, click **Configure account** and give Render access to the repo.
5. Render reads `render.yaml` and shows one web service, `heart-risk-check`,
   on the **Free** plan. Leave `ALLOWED_ORIGINS` empty (the frontend is
   same-origin) and click **Apply**.
6. Wait for the first build, about 3–6 minutes. Follow it under
   **heart-risk-check** → **Logs**. It's live when Render shows **Deploy live**
   and the health check on `/health` passes.
7. Open the URL at the top of the service page, e.g.
   `https://heart-risk-check.onrender.com`. The subdomain may carry a suffix
   if the name is taken.
8. Put that URL in the links at the top of this README.

Free-tier notes:
- The service sleeps after 15 minutes without traffic. The first request after
  that takes about a minute while it wakes.
- 512 MB RAM and 0.1 CPU. The app uses about 145 MB with one worker.
- No blueprint? **New +** → **Web Service** → pick the repo →
  Language **Docker** → Instance type **Free** → set **Health Check Path** to
  `/health` → add env var `TRUST_PROXY=1` → **Create Web Service**.

## Deploy to Hugging Face Spaces

The same Docker image runs on a Docker Space. `deploy/huggingface/README.md`
holds the Space metadata (`sdk: docker`, `app_port: 8000`).

1. On huggingface.co: **New Space** → name it → SDK **Docker** → template
   **Blank** → hardware **CPU basic (free)** → **Create Space**.
2. Create a token: **Settings** → **Access Tokens** → **New token** → type
   **Write**.
3. In the GitHub repo: **Settings** → **Secrets and variables** →
   **Actions**:
   - **Secrets** tab: add `HF_TOKEN` = the token.
   - **Variables** tab: add `HF_SPACE` = `your-username/your-space-name`.
4. **Actions** → **Deploy to Hugging Face Spaces** → **Run workflow**.
   It uploads the app with the Space README. The upload API handles the
   binary files (fonts, model), which a plain `git push` to a Space would
   reject without Git LFS/Xet.
5. The Space builds the Dockerfile and goes live at
   `https://huggingface.co/spaces/<user>/<space>`.

Set `TRUST_PROXY=1` under the Space's **Settings** → **Variables and secrets**
so rate limiting sees real client IPs.

## Configuration

All optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Port to bind. Render and HF set it themselves |
| `WEB_CONCURRENCY` | `1` | Gunicorn workers (each ~130 MB) |
| `RATE_LIMIT` | `30` | `/predict` requests per minute per client IP, **per worker** |
| `TRUST_PROXY` | `0` | `1` = take the client IP from `X-Forwarded-For` (set it behind Render/HF; leave it off when exposed directly, since the header can be forged) |
| `ALLOWED_ORIGINS` | empty | Comma-separated origins allowed to call the API cross-site. Empty = same-origin only |
| `LOG_LEVEL` | `info` | Request logs never include the submitted health data |

The rate limiter is in memory. With N workers or N instances the effective
limit is up to N × `RATE_LIMIT`. Use Redis or your proxy's limiter if you
scale out.

---

## Model card

### Dataset

- **Source:** Kaggle "Heart Disease" (oktayrdeki), 10,000 rows, 21 columns.
  The original notebook read an `.xlsx` export of this same file; its printed
  statistics (row count, missing-value counts, means) match it exactly.
- **Target:** `Heart Disease Status`, 20% Yes and 80% No.
- **Quality:** no duplicate rows, and about 0.25% missing values per column,
  except alcohol (26%, see below). Every numeric column is close to uniformly
  distributed, and every feature is almost independent of the target. On its
  own, no column (including the 6 the app does not use) reaches a ROC-AUC
  above 0.515. A gradient-boosted model on all 21 raw columns gets a CV ROC-AUC
  of 0.50. This looks like synthetic data with no real signal.

### Features

The same 15 inputs as the original app, plus the same two engineered features:

| Group | Inputs |
|---|---|
| Numeric | age, blood_pressure (mmHg), cholesterol (mg/dL), bmi, crp_level (mg/L), homocysteine (µmol/L) |
| Yes/No | gender, smoking, family_history, diabetes, high_bp |
| Low / Medium / High | exercise_habits, stress_level, **sugar_consumption** |
| None / Low / Medium / High | **alcohol** |
| Engineered (inside the pipeline) | chol_bmi_ratio = cholesterol / bmi, age_bp_product = age × blood_pressure |

Two inputs changed from the original:

- **sugar_consumption was a bug.** The data holds Low/Medium/High. The old code
  mapped Yes/No and filled the rest with 0, so the feature was always 0. It is
  now an ordinal Low/Medium/High input.
- **alcohol gains a "None" level.** About 26% of alcohol values are blank,
  against roughly 0.25% in every other column, and Low/Medium/High each cover
  about 25% of rows. Blank is almost certainly the missing fourth answer
  (doesn't drink). The old code filled it with the most common level, which
  invented data for a quarter of the rows.

The 6 columns the original app dropped stay dropped: low_hdl, high_ldl,
triglyceride, sleep_hours and fasting_blood_sugar. Adding them doesn't change
the result.

### Leakage audit (what changed from `train_model.py`)

| Issue in the original | Fix |
|---|---|
| `StandardScaler` fit on all rows **before** the train/test split | Scaling sits inside the Pipeline and is fit on training folds only |
| Median/mode imputation computed on the full dataset | `SimpleImputer` inside the Pipeline |
| Hand-coded encoding, duplicated in `main.py` (training/serving skew risk) | `ColumnTransformer` + `OneHotEncoder` / `OrdinalEncoder`, saved with the model |
| Engineered features computed twice, once in training and once in the API | A `FunctionTransformer` inside the Pipeline |
| Duplicates not checked | Checked: none present |
| Target leakage | None found. No feature is derived from the outcome |

### Method

1. 80/20 stratified split (seed 42). The test split is scored once, at the end.
2. Five model families, each tuned with `RandomizedSearchCV` (20 draws) under
   stratified 5-fold CV on the training split, scored by ROC-AUC and PR-AUC.
3. **Selection rule:** the highest mean CV ROC-AUC, then the *simplest* model
   whose score is within one standard error of it. All five were within 1 SE,
   so logistic regression was chosen.
4. **Calibration:** `CalibratedClassifierCV(method="sigmoid", cv=5)`. It
   matters here: balanced class weights push raw probabilities toward 50%, and
   the uncalibrated Brier score was 0.250. Calibrated, it is 0.1605.
5. **Decision threshold:** maximise F2 (recall counts twice as much as
   precision, because a missed sick patient is worse than a false alarm) on
   out-of-fold training predictions. A guard checks whether that rule beats
   simply flagging everyone. Here it doesn't: the F2 optimum is "flag 100%".
   So the model is marked `decision_rule_supported: false` and the app shows
   no yes/no verdict.

### Results

5-fold CV on the training split (mean ± sd):

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC (for reference only) |
|---|---|---|---|
| **Logistic regression (chosen)** | 0.520 ± 0.022 | 0.215 | 0.472 |
| SVM (RBF) | 0.523 ± 0.023 | 0.216 | 0.474 |
| Random forest | 0.525 ± 0.027 | 0.222 | 0.494 |
| Gradient boosting | 0.515 ± 0.021 | 0.207 | 0.472 |
| LightGBM | 0.519 ± 0.020 | 0.217 | 0.508 |
| No-skill baseline | 0.500 | 0.200 | 0.500 |

The CV scores sit slightly above 0.5 because each is the best of 20 tuning
draws on noise. The held-out set does not reproduce that edge.

Held-out test set (2,000 rows, 400 positive), calibrated logistic regression:

| Metric | Value | No-skill reference |
|---|---|---|
| ROC-AUC | **0.473** (95% CI 0.441–0.506) | 0.500 |
| PR-AUC | 0.188 (95% CI 0.169–0.214) | 0.200 |
| Brier score | 0.1605 | 0.1600 |
| Predicted probabilities | 16.9% – 23.9% (median 19.9%) | 20% |

At threshold = base rate (20%), the "above average" rule:

| Accuracy | Precision | Recall | Specificity | F1 | Flagged |
|---|---|---|---|---|---|
| 0.513 | 0.185 | 0.423 | 0.535 | 0.257 | 45.7% |

Confusion matrix at 20%: TN 856, FP 744, FN 231, TP 169.

At the F2-optimal threshold (0.162) the model flags everyone: recall 1.00,
precision 0.20, accuracy 0.20.

For comparison, the original project reported 51.95% accuracy, precision 0.197
and recall 0.458. That was chance-level too, and with leakage. The new pipeline
did not make the model better: no pipeline could on this data. It makes the
numbers **trustworthy**, and it makes the app say what they mean.

Plots: [ROC](reports/roc_curve.svg) · [PR](reports/pr_curve.svg) ·
[confusion matrix](reports/confusion_matrix.svg) ·
[calibration](reports/calibration_curve.svg) ·
[permutation importance](reports/feature_importance.svg) ·
[model comparison](reports/model_comparison.svg) ·
[threshold trade-off](reports/threshold_curve.svg). All numbers are in
[`reports/metrics.json`](reports/metrics.json).

### Limitations

- **No predictive signal.** The estimates sit within a few points of the 20%
  base rate for every input, and the "factors" behind them are noise. For
  example, the model currently says being male slightly *lowers* risk, which
  contradicts medical evidence.
- **Synthetic-looking data.** Do not draw any conclusion about real patients
  from it.
- **Population.** Even with real data, a model only describes the population
  it was trained on.
- **What would make this useful:** a real clinical dataset, for example the
  UCI Heart Disease (Cleveland) set or a cohort with real outcomes. The
  pipeline, evaluation, API and UI work unchanged if `app/ml.py` is pointed at
  the new columns.

### Not a medical diagnosis

This is a portfolio and learning project. It is not a medical device, gives no
diagnosis, and must not inform any health decision. If you're worried about
your heart, talk to a doctor.

## License

[MIT](LICENSE). The fonts in `static/fonts/` are under the SIL Open Font
License (see `static/fonts/LICENSE.txt`). The dataset is not part of this
repository. Check its licence on Kaggle before redistributing it.

`heart_disease_prediction.ipynb` is the original exploratory notebook. It's
kept for history and still contains the leaky preprocessing described in the
model card. `training/train.py` is the source of truth.
