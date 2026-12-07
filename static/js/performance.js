/* Fills the performance page from /metrics-summary. Placeholders are already
   in the markup, so filling them in does not move anything. */
(() => {
  "use strict";
  const f3 = (x) => (x == null ? "–" : x.toFixed(3));
  const pct = (x) => `${Math.round(x * 100)}%`;
  const pct1 = (x) => `${(x * 100).toFixed(1)}%`;
  const int = (x) => x.toLocaleString("en-GB");
  const set = (key, text) => document.querySelectorAll(`[data-m="${key}"]`).forEach((el) => { el.textContent = text; });

  const MODELS = ["logistic_regression", "svm_rbf", "random_forest", "gradient_boosting", "lightgbm"];

  fetch("/metrics-summary", { headers: { Accept: "application/json" } })
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((m) => {
      const t = m.test;
      set("roc_auc", f3(t.roc_auc));
      set("roc_auc_ci", `${f3(t.roc_auc_95ci[0])} to ${f3(t.roc_auc_95ci[1])}`);
      set("pr_auc", f3(t.pr_auc));
      set("pr_auc_no_skill", f3(t.pr_auc_no_skill));
      set("brier", f3(t.brier));
      set("brier_no_skill", f3(t.brier_no_skill));
      set("prob_range", `${pct(t.probability_range[0])}–${pct(t.probability_range[2])}`);
      set("base_rate_pct", pct(m.base_rate));
      set("test_n", int(t.n));
      set("test_pos", int(t.positives));
      set("thr", t.at_threshold.threshold.toFixed(3));
      set("rows", int(m.dataset.rows));
      set("generated_at", new Date(m.generated_at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }));

      const rules = document.querySelectorAll("#t-rules tr");
      [t.at_threshold, t.at_base_rate].forEach((row, i) => {
        const cells = rules[i].querySelectorAll("td");
        [row.accuracy, row.precision, row.recall, row.specificity, row.f1].forEach((v, j) => { cells[j].textContent = f3(v); });
        cells[5].textContent = pct1(row.flagged_rate);
      });

      const rows = document.querySelectorAll("#t-models tr");
      MODELS.forEach((name, i) => {
        const cv = m.cv_results[name];
        const cells = rows[i].querySelectorAll("td");
        cells[0].textContent = `${f3(cv.cv_roc_auc_mean)} ± ${f3(cv.cv_roc_auc_std)}`;
        cells[1].textContent = f3(cv.cv_pr_auc_mean);
        cells[2].textContent = f3(m.test_scores_all_models[name].roc_auc);
        if (name === m.chosen_model) {
          rows[i].classList.add("is-chosen");
          rows[i].querySelector("th").textContent += " (chosen)";
        }
      });
    })
    .catch(() => {
      set("roc_auc", "unavailable");
    });
})();
