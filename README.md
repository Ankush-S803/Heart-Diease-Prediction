# Heart Risk Check

A small web app that estimates the chance of heart disease from 15 health and
lifestyle answers, built with scikit-learn and FastAPI.

> **Read this first.** On the dataset this project uses, no model we tried does
> better than chance (test ROC-AUC 0.473, 95% CI 0.441–0.506). The app is a sound,
> honestly evaluated ML pipeline, but its estimates are **not informative**
> about any real person. See the [model card](#model-card).

## Training

```bash
pip install -r requirements-dev.txt
# put the dataset at data/heart_disease.csv (see data/README.md)
python -m training.train           # ~3 min on 4 cores
```

The run writes `models/model.joblib` (one calibrated sklearn Pipeline),
`models/model_meta.json`, `reports/metrics.json` and the SVG plots in `reports/`.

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

[MIT](LICENSE)
