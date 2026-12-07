/* Heart Risk Check: form validation, request, result rendering. No dependencies. */
(() => {
  "use strict";

  // Hard limits mirror app/schemas.py. Soft "training range" warnings come from
  // /metrics-summary so they always match the deployed model.
  const NUMERIC = {
    age:            { label: "Age",               ask: "Enter your age",                     min: 18, max: 100, integer: true, unit: "years" },
    bmi:            { label: "BMI",               ask: "Enter your BMI",                     min: 12, max: 70,  unit: "kg/m²" },
    blood_pressure: { label: "Blood pressure",    ask: "Enter your systolic blood pressure", min: 70, max: 250, integer: true, unit: "mmHg" },
    cholesterol:    { label: "Total cholesterol", ask: "Enter your total cholesterol",       min: 80, max: 500, unit: "mg/dL" },
    crp_level:      { label: "CRP",               ask: "Enter your CRP level",               min: 0,  max: 200, unit: "mg/L" },
    homocysteine:   { label: "Homocysteine",      ask: "Enter your homocysteine level",      min: 1,  max: 100, unit: "µmol/L" },
  };
  const CHOICE = {
    gender: "sex",
    high_bp: "whether you've been diagnosed with high blood pressure",
    diabetes: "whether you have diabetes",
    family_history: "whether a close relative has heart disease",
    smoking: "whether you smoke",
    exercise_habits: "how much you exercise",
    stress_level: "your stress level",
    sugar_consumption: "how much sugar you eat",
    alcohol: "how much alcohol you drink",
  };
  const ORDER = ["age", "gender", "bmi", "blood_pressure", "high_bp", "diabetes", "family_history",
                 "smoking", "exercise_habits", "stress_level", "sugar_consumption", "alcohol",
                 "cholesterol", "crp_level", "homocysteine"];

  const form = document.getElementById("check-form");
  const submit = document.getElementById("submit");
  const status = document.getElementById("form-status");
  const summary = document.getElementById("error-summary");
  const summaryList = document.getElementById("error-list");
  const result = document.getElementById("result");
  let trainingRanges = {};
  let perf = null;

  fetch("/metrics-summary", { headers: { Accept: "application/json" } })
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data) return;
      perf = data;
      trainingRanges = data.training_ranges || {};
    })
    .catch(() => {});

  const fieldEl = (name) => form.querySelector(`[data-field="${name}"]`);

  function parseNumber(raw) {
    const s = String(raw).trim().replace(",", ".");
    if (s === "" || !/^-?\d*\.?\d+$/.test(s)) return null;
    return Number(s);
  }

  function fmt(n) {
    return Number.isInteger(n) ? String(n) : n.toFixed(1);
  }

  // Returns an error string, or "" if valid.
  function check(name) {
    if (NUMERIC[name]) {
      const rule = NUMERIC[name];
      const raw = form.elements[name].value;
      if (raw.trim() === "") return rule.ask;
      const v = parseNumber(raw);
      if (v === null) return `${rule.label} must be a number, like ${fmt(rule.min + 10)}`;
      if (rule.integer && !Number.isInteger(v)) return `${rule.label} must be a whole number`;
      if (v < rule.min || v > rule.max) return `${rule.label} must be between ${rule.min} and ${rule.max} ${rule.unit}`;
      return "";
    }
    const chosen = form.querySelector(`input[name="${name}"]:checked`);
    return chosen ? "" : `Select ${CHOICE[name]}`;
  }

  function show(name, message) {
    const field = fieldEl(name);
    const err = document.getElementById(`${name}-error`);
    field.classList.toggle("has-error", Boolean(message));
    err.textContent = message;
    const input = form.elements[name];
    if (input && input.tagName === "INPUT") input.setAttribute("aria-invalid", message ? "true" : "false");
  }

  function softWarn(name) {
    const warn = document.getElementById(`${name}-warn`);
    if (!warn) return;
    const v = parseNumber(form.elements[name].value);
    const range = trainingRanges[name];
    if (v === null || !range || check(name)) { warn.textContent = ""; return; }
    warn.textContent = v < range[0] || v > range[1]
      ? `Outside what the model saw (${fmt(range[0])}–${fmt(range[1])}), so treat the estimate with extra caution.`
      : "";
  }

  // Validate on blur (not on every keystroke), then live once a field has an error.
  Object.keys(NUMERIC).forEach((name) => {
    const input = form.elements[name];
    input.addEventListener("blur", () => {
      if (input.value.trim() !== "" || fieldEl(name).classList.contains("has-error")) show(name, check(name));
      softWarn(name);
    });
    input.addEventListener("input", () => {
      if (fieldEl(name).classList.contains("has-error")) show(name, check(name));
    });
  });
  Object.keys(CHOICE).forEach((name) => {
    form.querySelectorAll(`input[name="${name}"]`).forEach((r) =>
      r.addEventListener("change", () => show(name, "")));
  });

  function showSummary(errors) {
    summaryList.replaceChildren(...errors.map(([name, msg]) => {
      const li = document.createElement("li");
      const a = document.createElement("a");
      const target = NUMERIC[name] ? name : form.querySelector(`input[name="${name}"]`).id || name;
      a.href = `#${target}`;
      a.textContent = msg;
      a.addEventListener("click", (e) => {
        e.preventDefault();
        const el = NUMERIC[name] ? form.elements[name] : form.querySelector(`input[name="${name}"]`);
        el.focus();
        fieldEl(name).scrollIntoView({ block: "center" });
      });
      li.append(a);
      return li;
    }));
    summary.hidden = false;
    summary.focus();
  }

  function payload() {
    const data = {};
    ORDER.forEach((name) => {
      data[name] = NUMERIC[name]
        ? parseNumber(form.elements[name].value)
        : form.querySelector(`input[name="${name}"]:checked`).value;
    });
    return data;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errors = ORDER.map((n) => [n, check(n)]).filter(([, m]) => m);
    ORDER.forEach((n) => show(n, check(n)));
    if (errors.length) { showSummary(errors); return; }
    summary.hidden = true;

    submit.disabled = true;
    submit.textContent = "Working it out…";
    status.className = "status-line";
    status.textContent = "Calculating.";

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(payload()),
      });
      const body = await res.json().catch(() => ({}));
      if (res.status === 422 && Array.isArray(body.detail)) {
        const serverErrors = body.detail
          .map((d) => [d.loc && d.loc[d.loc.length - 1], d.msg])
          .filter(([n]) => ORDER.includes(n));
        serverErrors.forEach(([n, m]) => show(n, m));
        if (serverErrors.length) showSummary(serverErrors);
        throw new Error("The server didn't accept some answers. They're marked above.");
      }
      if (res.status === 429) throw new Error("Too many requests from your connection. Wait a minute and try again.");
      if (!res.ok) throw new Error("Something went wrong on our side. Please try again in a moment.");
      render(body);
      status.textContent = "Estimate ready. It's shown below the form.";
    } catch (err) {
      status.className = "status-line is-error";
      status.textContent = err instanceof TypeError
        ? "Couldn't reach the server. Check your connection and try again."
        : err.message;
    } finally {
      submit.disabled = false;
      submit.textContent = "See the estimate";
    }
  });

  document.getElementById("edit").addEventListener("click", () => {
    form.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    form.elements.age.focus({ preventScroll: true });
  });

  const LEVEL = {
    lower:   { text: "Lower than average",  cls: "level-lower",   say: "lower than" },
    average: { text: "About average",       cls: "level-average", say: "about the same as" },
    higher:  { text: "Higher than average", cls: "level-higher",  say: "higher than" },
  };

  const arrow = (dir) => {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("class", `factor-dir ${dir}`);
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", dir === "up" ? "M8 3 L14 12 H2 Z" : "M8 13 L14 4 H2 Z");
    path.setAttribute("fill", "currentColor");
    svg.append(path);
    return svg;
  };

  function render(d) {
    const pct = d.probability_pct;
    const level = LEVEL[d.risk_level] || LEVEL.average;

    document.getElementById("r-pct").innerHTML = `${Math.round(pct)}<small>%</small>`;
    document.getElementById("r-pct").setAttribute("aria-label", `${pct.toFixed(1)} percent`);
    const levelEl = document.getElementById("r-level");
    levelEl.className = `result-level ${level.cls}`;
    document.getElementById("r-level-text").textContent = level.text;

    let sentence = `The model puts the chance of heart disease at ${pct.toFixed(1)}%. That's ${level.say} the average person in its training data (${d.base_rate_pct}%).`;
    if (d.flagged === true) sentence += " It is above the level the model uses to flag someone for follow-up.";
    document.getElementById("r-sentence").textContent = sentence;

    const bar = document.getElementById("r-bar");
    bar.classList.toggle("is-higher", d.risk_level === "higher");
    bar.style.width = "0%";
    requestAnimationFrame(() => { bar.style.width = `${Math.min(100, Math.max(0.5, pct))}%`; });
    document.getElementById("r-avg").style.left = `${d.base_rate_pct}%`;
    const avgLabel = document.getElementById("r-avg-label");
    avgLabel.style.left = `${d.base_rate_pct}%`;
    avgLabel.textContent = `Average ${d.base_rate_pct}%`;

    const warnings = document.getElementById("r-warnings");
    warnings.replaceChildren(...(d.warnings || []).map((w) => {
      const p = document.createElement("p");
      p.className = "warn-msg";
      p.textContent = w.message;
      return p;
    }));

    const list = document.getElementById("r-factors");
    const factors = d.top_factors || [];
    if (!factors.length) {
      const li = document.createElement("li");
      li.textContent = "Every answer matches the most typical one in the data, so nothing moved the estimate.";
      list.replaceChildren(li);
    } else {
      list.replaceChildren(...factors.map((f) => {
        const li = document.createElement("li");
        const name = document.createElement("span");
        const strong = document.createElement("span");
        strong.className = "factor-name";
        strong.textContent = `${f.label}: ${typeof f.value === "number" ? fmt(f.value) : f.value}`;
        const detail = document.createElement("span");
        detail.className = "factor-detail";
        detail.textContent = `Typical answer: ${typeof f.typical === "number" ? fmt(f.typical) : f.typical}`;
        name.append(strong, detail);
        const eff = document.createElement("span");
        eff.className = "factor-effect";
        const mag = Math.abs(f.effect_pct_points);
        const magText = mag < 0.1 ? "under 0.1" : mag.toFixed(1);
        eff.textContent = `${f.direction === "up" ? "raises" : "lowers"} by ${magText} pts`;
        li.append(arrow(f.direction), name, eff);
        return li;
      }));
    }

    if (perf && perf.test) {
      const t = perf.test;
      document.getElementById("r-trust").innerHTML =
        `Very little. Shown 2 people it had never seen, one with heart disease and one without, ` +
        `the model ranks the right one higher only <strong>${Math.round(t.roc_auc * 100)}%</strong> of the time. ` +
        `A coin toss manages 50%. Every estimate it gives falls between ` +
        `${Math.round(t.probability_range[0] * 100)}% and ${Math.round(t.probability_range[2] * 100)}%, ` +
        `so the differences above are noise, not insight. <a href="/performance">See how well it works</a>.`;
    }

    result.hidden = false;
    result.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    result.focus({ preventScroll: true });
  }
})();
