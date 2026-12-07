"""
Train, compare, calibrate and evaluate heart-disease risk models.

    python -m training.train --data data/heart_disease.csv

Outputs
    models/model.joblib     one fitted sklearn object: calibrated Pipeline
                            (feature engineering -> ColumnTransformer -> model)
    models/model_meta.json  threshold, risk bands, reference profile, versions
    reports/metrics.json    every number reported in the README / UI
    reports/*.svg           ROC, PR, confusion matrix, calibration, importance,
                            model comparison

Leakage rules followed here
    * The train/test split happens before anything is learned from the data.
    * Imputation, scaling and encoding are fitted inside the Pipeline, so in
      cross-validation they only ever see the training folds.
    * Engineered features are row-wise (no dataset statistics).
    * Model choice, hyper-parameters, calibration and the decision threshold
      use the training split only. The test split is scored exactly once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ml import CATEGORIES, INPUT_FEATURES, LABELS, NUMERIC_INPUTS, build_preprocessor, load_raw  # noqa: E402

SEED = 42

# Simplest first. Used to break ties under the one-standard-error rule.
COMPLEXITY_ORDER = ["logistic_regression", "svm_rbf", "random_forest", "gradient_boosting", "lightgbm"]


def candidates(seed: int) -> dict[str, tuple[object, dict]]:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, random_state=seed),
            {"model__C": loguniform(1e-3, 1e2), "model__class_weight": [None, "balanced"]},
        ),
        "svm_rbf": (
            SVC(kernel="rbf", random_state=seed),
            {
                "model__C": loguniform(1e-2, 1e1),
                "model__gamma": loguniform(1e-3, 1e-1),
                "model__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed),
            {
                "model__max_depth": [3, 5, 8, 12, None],
                "model__min_samples_leaf": randint(1, 60),
                "model__max_features": ["sqrt", 0.3, 0.6],
                "model__class_weight": [None, "balanced_subsample"],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=seed),
            {
                "model__n_estimators": randint(50, 300),
                "model__learning_rate": loguniform(1e-2, 2e-1),
                "model__max_depth": randint(1, 4),
                "model__subsample": uniform(0.6, 0.4),
            },
        ),
        "lightgbm": (
            lightgbm.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=1),
            {
                "model__n_estimators": randint(50, 400),
                "model__learning_rate": loguniform(1e-2, 2e-1),
                "model__num_leaves": randint(4, 32),
                "model__min_child_samples": randint(20, 200),
                "model__subsample": uniform(0.6, 0.4),
                "model__subsample_freq": [1],
                "model__colsample_bytree": uniform(0.5, 0.5),
                "model__reg_lambda": loguniform(1e-3, 10),
                "model__class_weight": [None, "balanced"],
            },
        ),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


# ── Metrics helpers ────────────────────────────────────────────────────────
def threshold_metrics(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(thr), 4),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "flagged_rate": float(pred.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y, p, fn, n=1000, seed=SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        stats.append(fn(y[idx], p[idx]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def pick_threshold(y, p) -> tuple[float, pd.DataFrame]:
    """Threshold that maximises F2 (recall weighted 2x over precision).

    Chosen on out-of-fold training predictions. F2 encodes "a missed sick
    patient costs more than a false alarm" without needing invented costs.
    """
    grid = np.unique(np.round(p, 4))
    rows = [threshold_metrics(y, p, t) | {"threshold": float(t)} for t in grid]
    curve = pd.DataFrame(rows).drop(columns="confusion_matrix")
    best = curve.loc[curve["f2"].idxmax()]
    return float(best["threshold"]), curve


def r(x, n=4):
    if isinstance(x, dict):
        return {k: r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [r(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ── Main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "heart_disease.csv"))
    ap.add_argument("--n-iter", type=int, default=20, help="random-search iterations per model")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    data_path = Path(args.data)
    if not data_path.exists():
        sys.exit(f"Dataset not found at {data_path}. See data/README.md for how to get it.")
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()

    X, y = load_raw(str(data_path))
    n_dupes = int(pd.concat([X, y], axis=1).duplicated().sum())
    print(f"Loaded {len(X)} rows, {y.mean():.1%} positive, {n_dupes} exact duplicate rows")
    if n_dupes:
        keep = ~pd.concat([X, y], axis=1).duplicated()
        X, y = X[keep], y[keep]

    # 1) Split first. Nothing below touches X_test until the final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)

    # 2) Tune every candidate with stratified 5-fold CV on the training split.
    results, fitted = {}, {}
    for name, (est, space) in candidates(args.seed).items():
        t = time.time()
        search = RandomizedSearchCV(
            make_pipeline(est), space, n_iter=args.n_iter, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            refit="roc_auc", n_jobs=args.jobs, random_state=args.seed,
        )
        search.fit(X_train, y_train)
        i = search.best_index_
        cvr = search.cv_results_
        fold_auc = [cvr[f"split{k}_test_roc_auc"][i] for k in range(5)]
        results[name] = {
            "cv_roc_auc_mean": cvr["mean_test_roc_auc"][i],
            "cv_roc_auc_std": cvr["std_test_roc_auc"][i],
            "cv_roc_auc_se": float(np.std(fold_auc, ddof=1) / np.sqrt(5)),
            "cv_pr_auc_mean": cvr["mean_test_pr_auc"][i],
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "search_seconds": round(time.time() - t, 1),
        }
        fitted[name] = search.best_estimator_
        print(f"  {name:20s} CV ROC-AUC {results[name]['cv_roc_auc_mean']:.4f} "
              f"± {results[name]['cv_roc_auc_std']:.4f}  PR-AUC {results[name]['cv_pr_auc_mean']:.4f} "
              f"({results[name]['search_seconds']}s)")

    # Baseline that knows nothing but the class balance.
    dummy = make_pipeline(DummyClassifier(strategy="prior"))
    base_rate = float(y_train.mean())

    # 3) Selection: best mean CV ROC-AUC, then the one-standard-error rule —
    #    the simplest model whose score is within 1 SE of the best wins.
    best_name = max(results, key=lambda k: results[k]["cv_roc_auc_mean"])
    cutoff = results[best_name]["cv_roc_auc_mean"] - results[best_name]["cv_roc_auc_se"]
    eligible = [n for n in COMPLEXITY_ORDER if results[n]["cv_roc_auc_mean"] >= cutoff]
    chosen = eligible[0]
    print(f"Best CV ROC-AUC: {best_name}; within 1 SE: {eligible}; chosen: {chosen}")

    # 4) Calibrate (sigmoid / Platt, 5-fold internal CV) on the training split.
    calibrated = CalibratedClassifierCV(clone(fitted[chosen]), method="sigmoid", cv=cv)

    # 5) Threshold from out-of-fold calibrated probabilities on the training split.
    oof = cross_val_predict(calibrated, X_train, y_train, cv=cv, method="predict_proba", n_jobs=args.jobs)[:, 1]
    threshold, thr_curve = pick_threshold(y_train.to_numpy(), oof)
    oof_at_thr = threshold_metrics(y_train, oof, threshold)
    # Guard: with no real signal the F2 optimum collapses to "flag everyone"
    # (F2 = 5b / (4b + 1) at base rate b). If we can't beat that, the model
    # does not support a yes/no decision and the UI must not show one.
    b = float(y_train.mean())
    f2_flag_all = 5 * b / (4 * b + 1)
    decision_rule_supported = bool(oof_at_thr["f2"] > f2_flag_all + 0.01 and oof_at_thr["flagged_rate"] < 0.95)
    print(f"F2-optimal threshold on OOF: {threshold:.4f} -> recall {oof_at_thr['recall']:.3f}, "
          f"precision {oof_at_thr['precision']:.3f}, flags {oof_at_thr['flagged_rate']:.1%}; "
          f"flag-everyone F2 {f2_flag_all:.3f}; decision rule supported: {decision_rule_supported}")

    calibrated.fit(X_train, y_train)
    uncalibrated = clone(fitted[chosen]).fit(X_train, y_train)
    dummy.fit(X_train, y_train)

    # 6) One look at the test set.
    p_test = calibrated.predict_proba(X_test)[:, 1]
    p_uncal = (uncalibrated.predict_proba(X_test)[:, 1] if hasattr(uncalibrated, "predict_proba")
               else None)
    yt = y_test.to_numpy()
    test = {
        "n": int(len(yt)),
        "positives": int(yt.sum()),
        "roc_auc": roc_auc_score(yt, p_test),
        "roc_auc_95ci": bootstrap_ci(yt, p_test, roc_auc_score),
        "pr_auc": average_precision_score(yt, p_test),
        "pr_auc_95ci": bootstrap_ci(yt, p_test, average_precision_score),
        "pr_auc_no_skill": float(yt.mean()),
        "brier": brier_score_loss(yt, p_test),
        "brier_no_skill": brier_score_loss(yt, np.full_like(p_test, base_rate)),
        "brier_uncalibrated": brier_score_loss(yt, p_uncal) if p_uncal is not None else None,
        "at_threshold": threshold_metrics(yt, p_test, threshold),
        "at_base_rate": threshold_metrics(yt, p_test, base_rate),
        "probability_range": [float(p_test.min()), float(np.median(p_test)), float(p_test.max())],
    }
    other_models_test = {}
    for name, est in fitted.items():
        s = est.decision_function(X_test) if not hasattr(est, "predict_proba") else est.predict_proba(X_test)[:, 1]
        other_models_test[name] = {"roc_auc": roc_auc_score(yt, s), "pr_auc": average_precision_score(yt, s)}
    print(f"TEST ROC-AUC {test['roc_auc']:.4f} {np.round(test['roc_auc_95ci'], 3)}  "
          f"PR-AUC {test['pr_auc']:.4f} (no-skill {test['pr_auc_no_skill']:.3f})  "
          f"Brier {test['brier']:.4f} (no-skill {test['brier_no_skill']:.4f})")
    print(f"     at threshold: {r(test['at_threshold'], 3)}")

    # 7) Global importance: permutation importance of each *input* on test ROC-AUC.
    perm = permutation_importance(calibrated, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=args.seed, n_jobs=args.jobs)
    importance = sorted(
        [{"feature": f, "label": LABELS[f], "mean": m, "std": s}
         for f, m, s in zip(X_test.columns, perm.importances_mean, perm.importances_std)],
        key=lambda d: -d["mean"],
    )

    # Reference profile = a "typical" training patient, used by the API to say
    # which inputs push a given prediction up or down.
    reference = {c: float(X_train[c].median()) for c in NUMERIC_INPUTS}
    reference |= {c: str(X_train[c].mode()[0]) for c in CATEGORIES}

    # Risk bands, relative to the training base rate. A calibrated probability
    # within ±10% (relative) of the base rate reads as "about average".
    bands = {"base_rate": base_rate, "lower_below": base_rate * 0.9, "higher_from": base_rate * 1.1}

    # ── Save artefacts ────────────────────────────────────────────────────
    (ROOT / "models").mkdir(exist_ok=True)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    joblib.dump(calibrated, ROOT / "models" / "model.joblib", compress=3)

    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {
        "model_name": chosen,
        "trained_at": trained_at,
        "input_features": INPUT_FEATURES,
        "categories": CATEGORIES,
        "threshold": threshold,
        "decision_rule_supported": decision_rule_supported,
        "bands": bands,
        "reference_profile": reference,
        "training_ranges": {c: [float(np.floor(X_train[c].min() * 10) / 10), float(np.ceil(X_train[c].max() * 10) / 10)]
                            for c in NUMERIC_INPUTS},
        "data_sha256": data_sha,
        "versions": versions,
    }
    (ROOT / "models" / "model_meta.json").write_text(json.dumps(r(meta, 6), indent=2))

    metrics = {
        "generated_at": trained_at,
        "dataset": {
            "file": data_path.name, "sha256": data_sha, "rows": int(len(X)),
            "duplicates_removed": n_dupes, "positive_rate": float(y.mean()),
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        },
        "selection": {
            "rule": "highest mean 5-fold CV ROC-AUC, then simplest model within one standard error",
            "best_by_cv": best_name, "within_one_se": eligible, "chosen": chosen,
            "calibration": "CalibratedClassifierCV(method='sigmoid', cv=5)",
            "threshold_rule": "maximise F2 on out-of-fold calibrated training predictions",
        },
        "cv_results": results,
        "test_scores_all_models": other_models_test,
        "threshold": {"value": threshold, "oof_train": oof_at_thr, "f2_flag_everyone": f2_flag_all,
                      "decision_rule_supported": decision_rule_supported},
        "risk_bands": bands,
        "test": test,
        "baselines": {
            "prior_dummy_test_roc_auc": roc_auc_score(yt, dummy.predict_proba(X_test)[:, 1]),
            "original_project_logreg": {
                "note": "Original train_model.py as published (scaler fit before split, sugar "
                        "feature constant 0). Numbers from its notebook output.",
                "accuracy": 0.5195, "precision": 0.197, "recall": 0.4575, "f1": 0.28,
            },
        },
        "permutation_importance": importance,
        "versions": versions,
        "train_seconds": round(time.time() - t0, 1),
    }
    (reports / "metrics.json").write_text(json.dumps(r(metrics), indent=2))

    from training.plots import make_all_plots
    cm_thr = threshold if decision_rule_supported else base_rate
    make_all_plots(reports, yt, p_test, cm_thr, importance, results, chosen, thr_curve, threshold)
    print(f"Saved models/model.joblib, models/model_meta.json, reports/  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
