/* Interactive Frontend Controller — Adaptive Ensemble Fraud Detection Dashboard */

(function () {
  "use strict";

  /* ------------------------------------------------------------------
     Constants & palette (mirrors CSS variables for Chart.js canvases)
     ------------------------------------------------------------------ */
  const C = {
    brand: "#0F766E",
    emerald: "#059669",
    mint: "#ECFDF5",
    slate600: "#475569",
    slate500: "#64748B",
    slate400: "#94A3B8",
    slate300: "#CBD5E1",
    danger: "#DC2626",
    warn: "#D97706",
    navy: "#0F172A",
    border: "#E2E8F0",
  };

  const SUDDEN_DRIFT_BATCH = 7;
  const GRADUAL_START_BATCH = 13;

  const MODEL_LABELS = {
    logistic_regression: "Logistic Regression",
    random_forest: "Random Forest",
    xgboost: "XGBoost",
    lightgbm: "LightGBM",
    catboost: "CatBoost",
    static_equal_ensemble: "Static Equal-Weight Ensemble",
    adaptive_ensemble: "Proposed Adaptive Ensemble",
    ablation_retrain_only: "E7a: Selective Retraining Only",
    ablation_weighting_only: "E7b: Dynamic Weighting Only",
  };

  const EXP_LABELS = {
    E1_clean: "E1 Clean",
    E2_missing_10: "E2a 10% Miss",
    E2_missing_20: "E2b 20% Miss",
    E2_missing_30: "E2c 30% Miss",
    E3_noise: "E3 Feat+Lbl Noise",
    E4_drift: "E4 Concept Drift",
    E5_combined: "E5 Noise+Drift",
    E7_ablation_combined: "E7 Ablation (E5)",
  };

  const EXP_GROUPS = {
    E1_clean: ["E1 · Clean Baseline", "Clean sequential stream — no injected noise or drift"],
    E2_missing_10: ["E2a · Missing Value Robustness (10%)", "10% injected missing-feature rate (MCAR + MAR)"],
    E2_missing_20: ["E2b · Missing Value Robustness (20%)", "20% injected missing-feature rate (MCAR + MAR)"],
    E2_missing_30: ["E2c · Missing Value Robustness (30%)", "30% injected missing-feature rate (MCAR + MAR)"],
    E3_noise: ["E3 · Feature & Label Noise", "Gaussian corruption, heavy-tailed outliers, 3% label noise"],
    E4_drift: ["E4 · Sudden & Gradual Concept Drift", "Sudden smurfing shift @ B7, gradual ATO shift B13–B19"],
    E5_combined: ["E5 · Combined Corruption + Drift", "Missing values + feature & label noise + sudden and gradual drift"],
    E7_ablation_combined: ["E7 · Ablation Study (on E5 stream)", "Isolates selective retraining vs dynamic weighting (E5 rows shown for reference)"],
  };

  const BENCH_FILTERS = {
    all: {
      exps: ["E1_clean", "E2_missing_10", "E2_missing_20", "E2_missing_30", "E3_noise", "E4_drift", "E5_combined", "E7_ablation_combined"],
      caption:
        "E6 comprehensive comparison: all seven models across every experiment, plus the E7 ablation. Δ PR-AUC is measured against the Static Equal-Weight Ensemble in the same experiment.",
    },
    noise: {
      exps: ["E1_clean", "E2_missing_10", "E2_missing_20", "E2_missing_30", "E3_noise"],
      caption:
        "Stationary streams with data corruption only. All ensembles stay near-optimal; the adaptive ensemble matches static baselines without spurious retraining.",
    },
    drift: {
      exps: ["E4_drift", "E5_combined", "E7_ablation_combined"],
      caption:
        "Non-stationary streams. Static models collapse after the sudden drift at B7, while the Proposed Adaptive Ensemble recovers. The E7 ablation attributes most of the gain to drift-triggered selective retraining.",
    },
  };

  const MODEL_ORDER = [
    "adaptive_ensemble",
    "static_equal_ensemble",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
    "logistic_regression",
  ];

  const SECTION_IDS = ["overview", "simulator", "dynamics", "tester", "benchmarks"];
  const SECTION_TITLES = {
    overview: "Overview & KPIs",
    simulator: "Live Drift Simulator",
    dynamics: "Ensemble Dynamics",
    tester: "Interactive Fraud Tester",
    benchmarks: "E1–E7 Benchmarks",
  };

  /* ------------------------------------------------------------------
     State
     ------------------------------------------------------------------ */
  let dashboardCache = null;
  let presetsCache = null;
  let timelineMetric = "pr_auc";
  let activeTimelineData = [];
  let activeWeightsData = [];
  let activeDriftBatches = new Set();
  let timelineChart = null;
  let weightsChart = null;
  let benchmarkChart = null;
  let autoPlayTimer = null;
  let stepInFlight = false;
  let benchFilter = "all";
  let liveMode = false;

  let activeSectionId = "overview";
  let focusMode = false;
  let programmaticScroll = false;
  let programmaticTimer = null;

  const $ = (id) => document.getElementById(id);

  /* ------------------------------------------------------------------
     Formatting helpers
     ------------------------------------------------------------------ */
  function fmtNum(val, digits = 4) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(digits);
  }

  function fmtInt(val) {
    if (val === null || val === undefined) return "--";
    return Number(val).toLocaleString();
  }

  function fmtSigned(val, digits = 3) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    return `${n >= 0 ? "+" : "−"}${Math.abs(n).toFixed(digits)}`;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  /* ------------------------------------------------------------------
     Chart.js setup: global defaults + drift annotation plugin
     ------------------------------------------------------------------ */
  const driftZonesPlugin = {
    id: "driftZones",
    beforeDatasetsDraw(chart, _args, opts) {
      if (!opts || opts.enabled !== true) return;
      const labels = chart.data.labels || [];
      const x = chart.scales.x;
      const area = chart.chartArea;
      if (!x || !area || labels.length === 0) return;
      const ctx = chart.ctx;
      const step = labels.length > 1 ? x.getPixelForValue(1) - x.getPixelForValue(0) : area.right - area.left;
      const idx = (b) => labels.indexOf(`B${b}`);

      ctx.save();
      ctx.font = "600 10px 'Segoe UI', system-ui, sans-serif";

      const gs = idx(GRADUAL_START_BATCH);
      if (gs >= 0) {
        const x0 = Math.max(area.left, x.getPixelForValue(gs) - step / 2);
        const x1 = Math.min(area.right, x.getPixelForValue(labels.length - 1) + step / 2);
        ctx.fillStyle = "rgba(217, 119, 6, 0.09)";
        ctx.fillRect(x0, area.top, x1 - x0, area.bottom - area.top);
        ctx.fillStyle = C.warn;
        ctx.textAlign = "left";
        ctx.fillText("Gradual drift", x0 + 4, area.top + 11);
      }

      const sd = idx(SUDDEN_DRIFT_BATCH);
      if (sd >= 0) {
        const px = x.getPixelForValue(sd);
        ctx.strokeStyle = C.danger;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(px, area.top);
        ctx.lineTo(px, area.bottom);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = C.danger;
        ctx.textAlign = "left";
        ctx.fillText("Sudden drift", px + 4, area.top + 11);
      }
      ctx.restore();
    },
  };

  function configureChartDefaults() {
    Chart.register(driftZonesPlugin);
    Chart.defaults.font.family = "'Inter', 'Segoe UI', system-ui, sans-serif";
    Chart.defaults.color = C.slate600;
    Chart.defaults.borderColor = C.border;
    Chart.defaults.plugins.tooltip.backgroundColor = C.navy;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.cornerRadius = 8;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
  }

  /* ------------------------------------------------------------------
     KPIs, highlights & drift status
     ------------------------------------------------------------------ */
  function setDriftBadge(statusText) {
    const pill = $("drift-status-pill");
    const kpiStatus = $("kpi-drift-status");
    pill.classList.remove("status-drift", "status-warning", "status-stable");
    kpiStatus.classList.remove("is-drift", "is-warning", "is-stable");

    if (statusText === "DRIFT DETECTED") {
      pill.classList.add("status-drift");
      kpiStatus.classList.add("is-drift");
    } else if (statusText === "WARNING") {
      pill.classList.add("status-warning");
      kpiStatus.classList.add("is-warning");
    } else {
      pill.classList.add("status-stable");
      kpiStatus.classList.add("is-stable");
    }
    $("drift-status-label").textContent = `DRIFT MONITOR: ${statusText}`;
    kpiStatus.textContent = statusText;
  }

  function setSourcePill(text, isLive) {
    const pill = $("overview-source-pill");
    pill.textContent = text;
    pill.classList.toggle("is-live", Boolean(isLive));
  }

  function renderKPIsFromBenchmark(data) {
    const k = data.kpis;
    $("kpi-total-tx").textContent = fmtInt(k.total_transactions);
    $("kpi-total-tx-sub").textContent = "E5 benchmark (20 sequential batches)";
    $("kpi-detected-frauds").textContent = fmtInt(k.detected_frauds);
    $("kpi-detected-sub").textContent = `TP: ${fmtInt(k.true_positives)} | FP: ${fmtInt(k.false_positives)}`;
    setDriftBadge(k.drift_events_triggered > 0 ? "ADAPTED" : "STABLE");
    $("kpi-drift-sub").textContent = `${k.drift_events_triggered} confirmed drift triggers handled`;
    $("kpi-pr-auc").textContent = fmtNum(k.adaptive_pr_auc, 4);
    $("kpi-pr-auc-sub").textContent = `Static Ensemble: ${fmtNum(k.static_pr_auc, 4)} (${fmtSigned(k.adaptive_pr_auc - k.static_pr_auc, 4)})`;
    $("kpi-f1").textContent = fmtNum(k.adaptive_f1, 4);
    $("kpi-f1-sub").textContent = `Static Ensemble: ${fmtNum(k.static_f1, 4)}`;
    $("benchmark-meta-pill").textContent = `Scale: ${data.metadata.dataset_scale} (${fmtInt(k.total_transactions)} tx)`;
    $("stream-retrains").textContent = `${data.metadata.e5_headline_metrics.adaptive_ensemble.retrain_events} events (E5 full run)`;
    setSourcePill("Source: Full Benchmark Run", false);
  }

  function renderHighlights(data) {
    const s = data.experiment_summary;
    const get = (exp, model) => {
      const row = s.find((r) => r.experiment === exp && r.model === model);
      return row ? Number(row.mean_pr_auc) : NaN;
    };
    $("hl-e5-gain").textContent = fmtSigned(get("E5_combined", "adaptive_ensemble") - get("E5_combined", "static_equal_ensemble"), 3);
    $("hl-e4-gain").textContent = fmtSigned(get("E4_drift", "adaptive_ensemble") - get("E4_drift", "static_equal_ensemble"), 3);
    $("hl-ablation").textContent = fmtSigned(get("E5_combined", "adaptive_ensemble") - get("E7_ablation_combined", "ablation_weighting_only"), 3);

    const pre = data.timeline.filter((d) => d.batch_id < SUDDEN_DRIFT_BATCH).map((d) => d.adaptive_pr_auc);
    const preMean = pre.length ? pre.reduce((a, b) => a + b, 0) / pre.length : 0.9;
    const recovered = data.timeline.find((d) => d.batch_id > SUDDEN_DRIFT_BATCH && d.adaptive_pr_auc >= 0.95 * preMean);
    if (recovered) {
      const n = recovered.batch_id - SUDDEN_DRIFT_BATCH;
      $("hl-recovery").textContent = `${n} batch${n === 1 ? "" : "es"}`;
      $("hl-recovery-label").textContent = `To recover ≥95% of pre-drift PR-AUC after sudden drift (B${SUDDEN_DRIFT_BATCH} → B${recovered.batch_id})`;
    } else {
      $("hl-recovery").textContent = "n/a";
    }
  }

  function renderKPIsFromLiveState(state, latest) {
    $("kpi-total-tx").textContent = fmtInt(state.total_tx_processed);
    $("kpi-total-tx-sub").textContent = `Live replay: Batch ${state.current_batch_id} / ${state.max_batch_id}`;
    $("kpi-detected-frauds").textContent = fmtInt(state.total_frauds_detected);
    $("kpi-detected-sub").textContent = `Live threshold: ${fmtNum(state.decision_threshold, 3)}`;
    setDriftBadge(state.drift_status);
    $("kpi-drift-sub").textContent = `${state.confirmed_drifts_count} drifts | ${state.retrain_events_count} selective retrains`;
    setSourcePill(`Source: Live Replay (Batch ${state.current_batch_id})`, true);
    updateStreamProgress(state);

    if (!latest) return;
    $("kpi-pr-auc").textContent = fmtNum(latest.adaptive_pr_auc, 4);
    $("kpi-pr-auc-sub").textContent = `Live mean: ${fmtNum(state.live_mean_pr_auc, 4)} | Static batch: ${fmtNum(latest.static_pr_auc, 4)}`;
    $("kpi-f1").textContent = fmtNum(latest.adaptive_f1, 4);
    $("kpi-f1-sub").textContent = `Live mean F1: ${fmtNum(state.live_mean_f1, 4)} | Static batch: ${fmtNum(latest.static_f1, 4)}`;
    $("stream-batch-id").textContent = `Batch ${latest.batch_id} of ${state.max_batch_id}`;
    $("stream-regime").textContent = latest.regime;
    $("stream-retrains").textContent = `${state.retrain_events_count} selective retrains`;
    let signal = "Stable window (dynamic weights updated)";
    if (latest.drift_detected) signal = `DRIFT (${latest.drift_type}) → retrained ${latest.retrained_models.length} models`;
    else if (latest.warning_detected) signal = `WARNING → selectively adapted ${latest.retrained_models.length} models`;
    $("stream-last-signal").textContent = signal;
  }

  function updateStreamProgress(state) {
    const total = state.max_batch_id - 2;
    const done = Math.max(0, state.next_batch_id - 3);
    const bar = $("stream-progress");
    bar.max = total;
    bar.value = done;
    bar.textContent = `${done} of ${total} batches`;
    $("stream-progress-label").textContent = state.completed
      ? `Replay complete · ${done} / ${total} batches`
      : done === 0
      ? `Warm-started on B0–B2 · 0 / ${total} batches replayed`
      : `Live replay · ${done} / ${total} batches`;
  }

  /* ------------------------------------------------------------------
     Drift event feed
     ------------------------------------------------------------------ */
  function renderDriftFeed(events, highlightNewest) {
    const feed = $("drift-event-feed");
    feed.replaceChildren();
    if (!events || events.length === 0) {
      feed.appendChild(el("li", "log-item log-neutral", "Stream reset to Batch 2. Click 'Step Next Batch' to begin live monitoring."));
      return;
    }
    [...events].reverse().forEach((ev, i) => {
      let cls = "log-ok";
      if (ev.drift_detected) cls = "log-drift";
      else if (ev.warning_detected) cls = "log-warning";
      const retrain = ev.retrained_models && ev.retrained_models.length ? ` | Retrained: [${ev.retrained_models.join(", ")}]` : "";
      const triggers = ev.triggers && ev.triggers.length ? ` | Triggers: ${ev.triggers.join(", ")}` : "";
      const text = `Batch ${ev.batch_id}: ${String(ev.drift_type).toUpperCase()} | PH=${fmtNum(ev.page_hinkley_stat, 3)} | PR-Drop=${fmtNum(ev.pr_auc_drop, 3)} | PSI=${fmtNum(ev.mean_psi, 3)}${triggers}${retrain}`;
      feed.appendChild(el("li", `log-item ${cls}${highlightNewest && i === 0 ? " is-new" : ""}`, text));
    });
  }

  /* ------------------------------------------------------------------
     Charts
     ------------------------------------------------------------------ */
  function timelineDatasets() {
    const isPr = timelineMetric === "pr_auc";
    const adapt = activeTimelineData.map((d) => (isPr ? d.adaptive_pr_auc : d.adaptive_f1));
    const stat = activeTimelineData.map((d) => (isPr ? d.static_pr_auc : d.static_f1));
    const isDrift = activeTimelineData.map((d) => activeDriftBatches.has(d.batch_id));
    return [
      {
        label: `Proposed Adaptive Ensemble (${isPr ? "PR-AUC" : "F1"})`,
        data: adapt,
        borderColor: C.brand,
        backgroundColor: "rgba(5, 150, 105, 0.12)",
        borderWidth: 3,
        tension: 0.22,
        fill: true,
        pointRadius: isDrift.map((d) => (d ? 7 : 3.5)),
        pointHoverRadius: 8,
        pointBackgroundColor: isDrift.map((d) => (d ? C.danger : C.brand)),
        pointBorderColor: isDrift.map((d) => (d ? "#FFFFFF" : C.brand)),
        pointBorderWidth: isDrift.map((d) => (d ? 2 : 1)),
      },
      {
        label: `Static Equal-Weight Ensemble (${isPr ? "PR-AUC" : "F1"})`,
        data: stat,
        borderColor: C.slate500,
        backgroundColor: "rgba(100, 116, 139, 0.05)",
        borderDash: [6, 4],
        borderWidth: 2.2,
        pointRadius: 3,
        pointBackgroundColor: C.slate500,
        tension: 0.22,
        fill: false,
      },
    ];
  }

  function renderTimelineChart() {
    const labels = activeTimelineData.map((d) => `B${d.batch_id}`);
    const isPr = timelineMetric === "pr_auc";
    if (timelineChart) {
      timelineChart.data.labels = labels;
      timelineChart.data.datasets = timelineDatasets();
      timelineChart.options.scales.y.title.text = isPr ? "PR-AUC" : "F1-Score";
      timelineChart.update();
      return;
    }
    timelineChart = new Chart($("timelineChart").getContext("2d"), {
      type: "line",
      data: { labels, datasets: timelineDatasets() },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          y: { min: 0, max: 1.05, title: { display: true, text: "PR-AUC" } },
          x: { title: { display: true, text: "Sequential batch window" } },
        },
        plugins: { legend: { position: "bottom" }, driftZones: { enabled: true } },
      },
    });
  }

  const WEIGHT_SERIES = [
    ["random_forest", "Random Forest", C.navy, [], "circle"],
    ["xgboost", "XGBoost", C.brand, [], "rect"],
    ["lightgbm", "LightGBM", C.emerald, [6, 4], "triangle"],
    ["catboost", "CatBoost", C.slate400, [2, 3], "rectRot"],
  ];

  function weightsDatasets() {
    return WEIGHT_SERIES.map(([key, label, color, dash, point]) => ({
      label,
      data: activeWeightsData.map((d) => d[key]),
      borderColor: color,
      backgroundColor: color,
      borderDash: dash,
      borderWidth: 2.4,
      pointStyle: point,
      pointRadius: 3.5,
      tension: 0.22,
    }));
  }

  function renderWeightsChart() {
    const labels = activeWeightsData.map((d) => `B${d.batch_id}`);
    if (weightsChart) {
      weightsChart.data.labels = labels;
      weightsChart.data.datasets = weightsDatasets();
      weightsChart.update();
      return;
    }
    weightsChart = new Chart($("weightsChart").getContext("2d"), {
      type: "line",
      data: { labels, datasets: weightsDatasets() },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          y: { min: 0, max: 0.85, title: { display: true, text: "Dynamic ensemble weight" } },
          x: { title: { display: true, text: "Sequential batch window" } },
        },
        plugins: {
          legend: { position: "bottom" },
          driftZones: { enabled: true },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${(c.parsed.y * 100).toFixed(1)}%` } },
        },
      },
    });
  }

  function renderBenchmarkChart(data) {
    const s = data.experiment_summary;
    const exps = ["E1_clean", "E2_missing_10", "E2_missing_20", "E2_missing_30", "E3_noise", "E4_drift", "E5_combined"];
    const lookup = (exp, model) => {
      const row = s.find((r) => r.experiment === exp && r.model === model);
      return row ? Number(row.mean_pr_auc) : 0;
    };
    const series = [
      ["Logistic Regression", "logistic_regression", C.slate300],
      ["Static XGBoost", "xgboost", C.slate400],
      ["Static Equal-Weight Ensemble", "static_equal_ensemble", C.slate600],
      ["Proposed Adaptive Ensemble", "adaptive_ensemble", C.brand],
    ];
    if (benchmarkChart) benchmarkChart.destroy();
    benchmarkChart = new Chart($("benchmarkChart").getContext("2d"), {
      type: "bar",
      data: {
        labels: exps.map((k) => EXP_LABELS[k] || k),
        datasets: series.map(([label, key, color]) => ({
          label,
          data: exps.map((e) => lookup(e, key)),
          backgroundColor: color,
          borderRadius: 4,
          maxBarThickness: 26,
        })),
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.05, title: { display: true, text: "Mean batch PR-AUC" } } },
        plugins: {
          legend: { position: "bottom" },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(4)}` } },
        },
      },
    });
  }

  /* ------------------------------------------------------------------
     Confusion matrices & tabbed benchmark table
     ------------------------------------------------------------------ */
  function renderConfusionMatrices(data) {
    const grid = $("confusion-matrix-grid");
    grid.replaceChildren();
    ["adaptive_ensemble", "static_equal_ensemble", "ablation_retrain_only", "ablation_weighting_only"].forEach((mk) => {
      const cm = data.confusion_matrices[mk];
      if (!cm) return;
      const entry = el("div", `cm-entry${mk === "adaptive_ensemble" ? " is-adaptive" : ""}`);
      entry.appendChild(el("div", "cm-entry-title", MODEL_LABELS[mk] || mk));
      const counts = el("div", "cm-counts");
      [["TP", cm.tp, "cm-good"], ["FP", cm.fp, "cm-bad"], ["FN", cm.fn, "cm-bad"], ["TN", cm.tn, ""]].forEach(([k, v, cls]) => {
        const pill = el("div", `cm-pill ${cls}`.trim());
        pill.appendChild(el("span", null, k));
        pill.appendChild(el("strong", null, fmtInt(v)));
        counts.appendChild(pill);
      });
      entry.appendChild(counts);
      grid.appendChild(entry);
    });
  }

  function rowsForExperiment(summary, exp) {
    const byModel = (e, m) => summary.find((r) => r.experiment === e && r.model === m);
    if (exp === "E7_ablation_combined") {
      const out = [];
      const fullRef = byModel("E5_combined", "adaptive_ensemble");
      if (fullRef) out.push({ ...fullRef, ref: true });
      ["ablation_retrain_only", "ablation_weighting_only"].forEach((m) => {
        const r = byModel(exp, m);
        if (r) out.push({ ...r, ablation: true });
      });
      const staticRef = byModel("E5_combined", "static_equal_ensemble");
      if (staticRef) out.push({ ...staticRef, ref: true });
      return { rows: out, baseline: staticRef };
    }
    const rows = MODEL_ORDER.map((m) => byModel(exp, m)).filter(Boolean);
    return { rows, baseline: byModel(exp, "static_equal_ensemble") };
  }

  function countRows(summary, filterKey) {
    return BENCH_FILTERS[filterKey].exps.reduce((acc, exp) => acc + rowsForExperiment(summary, exp).rows.filter((r) => !r.ref).length, 0);
  }

  function buildModelCell(r) {
    const td = el("td");
    td.appendChild(document.createTextNode(MODEL_LABELS[r.model] || r.model));
    if (r.model === "adaptive_ensemble" && !r.ref) td.appendChild(el("span", "badge-proposed", "Proposed"));
    if (r.ref) td.appendChild(el("span", "badge-ref", "Ref. E5"));
    if (r.ablation) td.appendChild(el("span", "badge-ablation", "Ablation"));
    return td;
  }

  function renderBenchmarkTable() {
    if (!dashboardCache) return;
    const summary = dashboardCache.experiment_summary;
    const tbody = $("experiment-table-body");
    tbody.replaceChildren();
    const filter = BENCH_FILTERS[benchFilter];
    $("bench-caption").textContent = filter.caption;

    filter.exps.forEach((exp) => {
      const { rows, baseline } = rowsForExperiment(summary, exp);
      if (!rows.length) return;
      const [title, desc] = EXP_GROUPS[exp] || [exp, ""];
      const gtr = el("tr", "group-row");
      const gtd = el("td");
      gtd.colSpan = 9;
      gtd.appendChild(el("span", "group-title", title));
      gtd.appendChild(el("span", "group-desc", desc));
      gtr.appendChild(gtd);
      tbody.appendChild(gtr);

      const best = Math.max(...rows.map((r) => Number(r.mean_pr_auc)));
      const basePr = baseline ? Number(baseline.mean_pr_auc) : NaN;

      rows.forEach((r) => {
        const classes = [];
        if (r.model === "adaptive_ensemble") classes.push("row-adaptive");
        if (r.model === "static_equal_ensemble") classes.push("row-static");
        if (r.ref) classes.push("row-ref");
        const tr = el("tr", classes.join(" "));
        tr.appendChild(buildModelCell(r));

        const prTd = el("td", "num", fmtNum(r.mean_pr_auc, 4));
        if (Number(r.mean_pr_auc) === best) prTd.appendChild(el("span", "best-mark", "★"));
        tr.appendChild(prTd);

        let deltaTd;
        if (r.model === "static_equal_ensemble") {
          deltaTd = el("td", "num delta-base", "baseline");
        } else {
          const d = Number(r.mean_pr_auc) - basePr;
          const cls = Math.abs(d) < 0.0005 ? "delta-neutral" : d > 0 ? "delta-pos" : "delta-neg";
          deltaTd = el("td", `num ${cls}`, fmtSigned(d, 4));
        }
        tr.appendChild(deltaTd);

        tr.appendChild(el("td", "num", fmtNum(r.mean_f1, 4)));
        tr.appendChild(el("td", "num", fmtNum(r.mean_precision, 4)));
        tr.appendChild(el("td", "num", fmtNum(r.mean_recall, 4)));
        tr.appendChild(el("td", "num", fmtNum(r.mean_roc_auc, 4)));
        tr.appendChild(el("td", "num", `${fmtInt(r.total_tp)} / ${fmtInt(r.total_fp)} / ${fmtInt(r.total_fn)}`));
        tr.appendChild(el("td", "num", `${r.drift_triggers} / ${r.retrain_events}`));
        tbody.appendChild(tr);
      });
    });

    const wrap = tbody.closest(".table-scroll");
    wrap.classList.remove("is-switching");
    void wrap.offsetWidth; // restart the CSS animation
    wrap.classList.add("is-switching");
    wrap.scrollTop = 0;
  }

  function setBenchFilter(key) {
    benchFilter = key;
    document.querySelectorAll(".bench-tab").forEach((t) => {
      const on = t.dataset.filter === key;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", String(on));
    });
    renderBenchmarkTable();
  }

  /* ------------------------------------------------------------------
     Interactive Fraud Tester + XAI
     ------------------------------------------------------------------ */
  function applyTier(node, tier) {
    node.classList.remove("tier-neutral", "tier-low", "tier-medium", "tier-high", "tier-critical");
    const t = String(tier || "").toUpperCase();
    node.classList.add(["LOW", "MEDIUM", "HIGH", "CRITICAL"].includes(t) ? `tier-${t.toLowerCase()}` : "tier-neutral");
    node.textContent = t || "--";
  }

  function renderRiskDrivers(xai) {
    const list = $("xai-driver-list");
    list.replaceChildren();
    if (!xai || !Array.isArray(xai.drivers) || xai.drivers.length === 0) {
      list.appendChild(el("li", "xai-empty", "No explanation available for this prediction."));
      return;
    }
    xai.drivers.forEach((d, i) => {
      const isRisk = d.direction === "risk";
      const dirCls = isRisk ? "is-risk" : "is-protective";
      const li = el("li", `xai-item ${dirCls}`);

      const row = el("div", "xai-row");
      const label = el("span", "xai-label");
      label.appendChild(el("span", "xai-rank", String(i + 1)));
      label.appendChild(document.createTextNode(d.label));
      row.appendChild(label);
      const pts = `${isRisk ? "+" : "−"}${Math.abs(d.impact_pp).toFixed(1)} pts`;
      row.appendChild(el("span", `impact-badge ${dirCls}`, `${isRisk ? "+High Risk" : "−Protective"} · ${pts}`));
      li.appendChild(row);

      const detail = el("div", "xai-detail");
      detail.appendChild(el("span", null, `Value ${d.value_display} vs typical ${d.baseline_display}`));
      detail.appendChild(el("span", null, `Driven by ${d.dominant_model} (w = ${(d.dominant_model_weight * 100).toFixed(1)}%)`));
      li.appendChild(detail);

      const bar = el("progress", `xai-bar ${dirCls}`);
      bar.max = 100;
      bar.value = Math.max(4, Math.round(d.relative_strength * 100));
      bar.textContent = `${Math.round(d.relative_strength * 100)}% relative strength`;
      li.appendChild(bar);
      list.appendChild(li);
    });
    $("xai-method").textContent = `Impact in score points vs typical-transaction baseline (baseline score ${(xai.baseline_score * 100).toFixed(1)}%). ${xai.method}`;
  }

  function renderPredictionResult(res) {
    const pct = Math.round(res.ensemble_risk_score * 1000) / 10;
    const tierKey = String(res.risk_tier).toLowerCase();
    $("pred-score").textContent = `${pct.toFixed(1)}%`;
    applyTier($("pred-tier"), res.risk_tier);

    const meter = $("pred-meter");
    meter.className = `risk-meter meter-${tierKey}`;
    meter.value = Math.max(2, Math.min(100, pct));
    meter.textContent = `${pct.toFixed(1)}%`;

    const card = $("prediction-output");
    card.classList.remove("tier-border-low", "tier-border-medium", "tier-border-high", "tier-border-critical");
    card.classList.add(`tier-border-${tierKey}`);

    $("pred-source").textContent = `Source: ${res.active_model_source}`;
    $("pred-threshold").textContent = `Threshold: ${(res.decision_threshold * 100).toFixed(1)}%`;

    const st = res.static_comparison;
    $("static-pred-score").textContent = `Score: ${(st.static_risk_score * 100).toFixed(1)}%`;
    applyTier($("static-pred-tier"), st.static_risk_tier);

    renderRiskDrivers(res.risk_drivers);

    const tbody = $("model-breakdown-body");
    tbody.replaceChildren();
    Object.keys(res.model_probabilities).forEach((m) => {
      const tr = el("tr");
      tr.appendChild(el("td", null, MODEL_LABELS[m] || m));
      tr.appendChild(el("td", null, `${(res.model_probabilities[m] * 100).toFixed(2)}%`));
      tr.appendChild(el("td", null, `${(res.model_weights[m] * 100).toFixed(1)}%`));
      tbody.appendChild(tr);
    });
  }

  function populateForm(sample) {
    Object.keys(sample).forEach((key) => {
      const input = $(key);
      if (input) input.value = String(sample[key]);
    });
  }

  function setFormStatus(text, isError) {
    const node = $("form-status");
    node.textContent = text;
    node.classList.toggle("is-error", Boolean(isError));
  }

  async function evaluateFormTransaction() {
    const form = $("tx-form");
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }
    const payload = {};
    for (const [k, v] of new FormData(form).entries()) payload[k] = Number(v);

    const btn = $("btn-score-tx");
    btn.disabled = true;
    setFormStatus("Scoring transaction…", false);
    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error(`Prediction failed (HTTP ${resp.status})`);
      renderPredictionResult(await resp.json());
      setFormStatus(`Scored at ${new Date().toLocaleTimeString()}`, false);
    } catch (err) {
      setFormStatus(err.message || "Prediction failed", true);
    } finally {
      btn.disabled = false;
    }
  }

  async function loadPreset(key) {
    if (!presetsCache || !presetsCache[key]) return;
    populateForm(presetsCache[key]);
    await evaluateFormTransaction();
  }

  /* ------------------------------------------------------------------
     Live stream simulator
     ------------------------------------------------------------------ */
  async function stepLiveStream() {
    if (stepInFlight) return;
    stepInFlight = true;
    const btnStep = $("btn-step-batch");
    btnStep.disabled = true;
    try {
      const resp = await fetch("/api/stream/step", { method: "POST" });
      if (!resp.ok) throw new Error(`Stream step failed (HTTP ${resp.status})`);
      const data = await resp.json();
      if (data.completed) {
        stopAutoPlay();
        updateStreamProgress(data.state);
        $("stream-last-signal").textContent = data.message;
        return;
      }
      const st = data.state;
      liveMode = true;
      activeTimelineData = st.timeline;
      activeWeightsData = st.weights_history;
      activeDriftBatches = new Set(st.drift_events.filter((e) => e.drift_detected).map((e) => e.batch_id));
      renderKPIsFromLiveState(st, data.latest_batch);
      renderTimelineChart();
      renderWeightsChart();
      renderDriftFeed(st.drift_events, true);
      if (st.completed) stopAutoPlay();
      await evaluateFormTransaction();
    } catch (err) {
      stopAutoPlay();
      $("stream-last-signal").textContent = err.message || "Stream step failed";
    } finally {
      stepInFlight = false;
      btnStep.disabled = false;
    }
  }

  async function resetLiveStream() {
    stopAutoPlay();
    const resp = await fetch("/api/stream/reset", { method: "POST" });
    if (!resp.ok) return;
    const st = (await resp.json()).state;
    liveMode = true;
    activeTimelineData = [];
    activeWeightsData = [];
    activeDriftBatches = new Set();
    renderTimelineChart();
    renderWeightsChart();
    renderDriftFeed([], false);
    setDriftBadge("STABLE");
    updateStreamProgress(st);
    setSourcePill("Source: Live Replay (warm-start B0–B2)", true);
    $("kpi-total-tx").textContent = fmtInt(st.total_tx_processed);
    $("kpi-total-tx-sub").textContent = "Warm-started on Batches 0–2";
    $("kpi-detected-frauds").textContent = fmtInt(st.total_frauds_detected);
    $("kpi-detected-sub").textContent = "Labelled frauds in warm-start window";
    $("kpi-drift-sub").textContent = "0 drifts | 0 selective retrains";
    $("kpi-pr-auc").textContent = "--";
    $("kpi-pr-auc-sub").textContent = "Step a batch to measure live PR-AUC";
    $("kpi-f1").textContent = "--";
    $("kpi-f1-sub").textContent = "Step a batch to measure live F1";
    $("stream-batch-id").textContent = "Batch 2 (Warm-Start Ready)";
    $("stream-regime").textContent = "Regime A: Classic Fraud Baseline";
    $("stream-retrains").textContent = "0 selective retrains";
    $("stream-last-signal").textContent = "Stream reset — click Step Next Batch";
  }

  function stopAutoPlay() {
    if (autoPlayTimer) {
      clearInterval(autoPlayTimer);
      autoPlayTimer = null;
    }
    const btn = $("btn-autoplay");
    btn.textContent = "Auto-Play Stream";
    btn.classList.remove("is-playing");
  }

  function toggleAutoPlay() {
    if (autoPlayTimer) {
      stopAutoPlay();
      return;
    }
    const btn = $("btn-autoplay");
    btn.textContent = "Pause Stream";
    btn.classList.add("is-playing");
    stepLiveStream();
    autoPlayTimer = setInterval(stepLiveStream, 1800);
  }

  /* ------------------------------------------------------------------
     Sticky section navigation, active highlighting & focus mode
     ------------------------------------------------------------------ */
  function stickyOffset() {
    const banner = document.querySelector(".disclaimer-banner");
    const nav = $("section-nav");
    const bannerH = banner && getComputedStyle(banner).position === "sticky" ? banner.offsetHeight : 0;
    return bannerH + (nav ? nav.offsetHeight : 0);
  }

  function setActiveSection(id) {
    if (!SECTION_IDS.includes(id)) return;
    activeSectionId = id;
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      const on = tab.dataset.section === id;
      tab.classList.toggle("active", on);
      if (on) tab.setAttribute("aria-current", "true");
      else tab.removeAttribute("aria-current");
    });
    document.querySelectorAll(".nav-section").forEach((s) => s.classList.toggle("is-focused", s.id === id));
    $("focus-current-label").textContent = `${SECTION_IDS.indexOf(id) + 1} / ${SECTION_IDS.length} · ${SECTION_TITLES[id]}`;
  }

  function scrollToSection(id) {
    const target = $(id);
    if (!target) return;
    const offset = stickyOffset();
    const rect = target.getBoundingClientRect();
    const absTop = rect.top + window.scrollY;
    const available = window.innerHeight - offset;
    let top = absTop - offset - 16;
    if (focusMode && rect.height < available - 40) {
      top = absTop - offset - (available - rect.height) / 2;
    }
    programmaticScroll = true;
    clearTimeout(programmaticTimer);
    setActiveSection(id);
    window.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
    programmaticTimer = setTimeout(() => {
      programmaticScroll = false;
    }, 1000);
  }

  function detectActiveSection() {
    if (programmaticScroll) return;
    const offset = stickyOffset();
    let current = SECTION_IDS[0];
    if (focusMode) {
      // Section spanning the vertical centre of the visible area
      const centreY = offset + (window.innerHeight - offset) / 2;
      let bestDist = Infinity;
      SECTION_IDS.forEach((id) => {
        const r = $(id).getBoundingClientRect();
        const dist = centreY < r.top ? r.top - centreY : centreY > r.bottom ? centreY - r.bottom : 0;
        if (dist < bestDist) {
          bestDist = dist;
          current = id;
        }
      });
    } else {
      const line = offset + 48;
      SECTION_IDS.forEach((id) => {
        if ($(id).getBoundingClientRect().top - line <= 0) current = id;
      });
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
        current = SECTION_IDS[SECTION_IDS.length - 1];
      }
    }
    if (current !== activeSectionId) setActiveSection(current);
  }

  function setFocusMode(on) {
    focusMode = on;
    document.body.classList.toggle("focus-mode", on);
    const btn = $("btn-focus-mode");
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
    $("focus-controller").setAttribute("aria-hidden", String(!on));
    if (on) scrollToSection(activeSectionId);
  }

  function shiftSection(delta) {
    const i = SECTION_IDS.indexOf(activeSectionId);
    const next = SECTION_IDS[Math.min(SECTION_IDS.length - 1, Math.max(0, i + delta))];
    scrollToSection(next);
  }

  function bindNavigation() {
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.addEventListener("click", (evt) => {
        evt.preventDefault();
        scrollToSection(tab.dataset.section);
        if (history.replaceState) history.replaceState(null, "", `#${tab.dataset.section}`);
      });
    });

    document.querySelectorAll(".nav-section").forEach((section) => {
      section.addEventListener("click", (evt) => {
        if (focusMode && !section.classList.contains("is-focused")) {
          evt.preventDefault();
          scrollToSection(section.id);
        }
      });
    });

    $("btn-focus-mode").addEventListener("click", () => setFocusMode(!focusMode));
    $("focus-exit").addEventListener("click", () => setFocusMode(false));
    $("focus-prev").addEventListener("click", () => shiftSection(-1));
    $("focus-next").addEventListener("click", () => shiftSection(1));

    document.addEventListener("keydown", (evt) => {
      if (!focusMode) return;
      const tag = (evt.target && evt.target.tagName) || "";
      if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
      if (evt.key === "Escape") setFocusMode(false);
      else if (evt.key === "ArrowRight") {
        evt.preventDefault();
        shiftSection(1);
      } else if (evt.key === "ArrowLeft") {
        evt.preventDefault();
        shiftSection(-1);
      }
    });

    let ticking = false;
    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        requestAnimationFrame(() => {
          detectActiveSection();
          ticking = false;
        });
      },
      { passive: true }
    );
    window.addEventListener("scrollend", () => {
      if (programmaticScroll) {
        clearTimeout(programmaticTimer);
        programmaticScroll = false;
      }
    });
    window.addEventListener("resize", detectActiveSection, { passive: true });
  }

  /* ------------------------------------------------------------------
     Event wiring & initialisation
     ------------------------------------------------------------------ */
  function bindEvents() {
    bindNavigation();

    $("toggle-prauc").addEventListener("click", () => {
      timelineMetric = "pr_auc";
      $("toggle-prauc").classList.add("active");
      $("toggle-f1").classList.remove("active");
      renderTimelineChart();
    });
    $("toggle-f1").addEventListener("click", () => {
      timelineMetric = "f1";
      $("toggle-f1").classList.add("active");
      $("toggle-prauc").classList.remove("active");
      renderTimelineChart();
    });

    $("btn-step-batch").addEventListener("click", stepLiveStream);
    $("btn-autoplay").addEventListener("click", toggleAutoPlay);
    $("btn-reset-stream").addEventListener("click", resetLiveStream);

    $("btn-preset-normal").addEventListener("click", () => loadPreset("normal"));
    $("btn-preset-classic").addEventListener("click", () => loadPreset("classic_fraud"));
    $("btn-preset-drifted").addEventListener("click", () => loadPreset("drifted_micro_fraud"));

    $("tx-form").addEventListener("submit", (evt) => {
      evt.preventDefault();
      evaluateFormTransaction();
    });

    document.querySelectorAll(".bench-tab").forEach((tab) => {
      tab.addEventListener("click", () => setBenchFilter(tab.dataset.filter));
    });
  }

  async function initDashboard() {
    bindEvents();
    const initialHash = window.location.hash.replace("#", "");
    if (SECTION_IDS.includes(initialHash)) setActiveSection(initialHash);

    if (typeof Chart === "undefined") {
      $("bench-caption").textContent = "Chart.js failed to load (offline?). Charts are unavailable; tables and APIs still work.";
    } else {
      configureChartDefaults();
    }

    const [dashResp, presetResp] = await Promise.all([fetch("/api/dashboard-data"), fetch("/api/presets")]);
    if (!dashResp.ok || !presetResp.ok) throw new Error("Failed to load dashboard data");
    dashboardCache = await dashResp.json();
    presetsCache = (await presetResp.json()).presets;

    const st = dashboardCache.live_state;
    if (st && st.live_mode_active && st.timeline.length) {
      // Server already has an in-progress live replay: restore it
      liveMode = true;
      activeTimelineData = st.timeline;
      activeWeightsData = st.weights_history;
      activeDriftBatches = new Set(st.drift_events.filter((e) => e.drift_detected).map((e) => e.batch_id));
    } else {
      activeTimelineData = dashboardCache.timeline;
      activeWeightsData = dashboardCache.weights_history;
      activeDriftBatches = new Set(dashboardCache.drift_events.filter((e) => e.drift_detected).map((e) => e.batch_id));
    }

    renderKPIsFromBenchmark(dashboardCache);
    renderHighlights(dashboardCache);
    if (liveMode) {
      renderKPIsFromLiveState(st, st.timeline[st.timeline.length - 1]);
      renderDriftFeed(st.drift_events, false);
    } else {
      renderDriftFeed(dashboardCache.drift_events, false);
    }

    if (typeof Chart !== "undefined") {
      renderTimelineChart();
      renderWeightsChart();
      renderBenchmarkChart(dashboardCache);
    }
    renderConfusionMatrices(dashboardCache);
    ["all", "noise", "drift"].forEach((k) => {
      $(`count-${k}`).textContent = String(countRows(dashboardCache.experiment_summary, k));
    });
    renderBenchmarkTable();

    // Pre-fill the drifted micro-fraud preset so the Static vs Adaptive contrast is visible immediately
    populateForm(presetsCache.drifted_micro_fraud);
    await evaluateFormTransaction();
    detectActiveSection();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initDashboard().catch((err) => {
      console.error("Dashboard initialization failed:", err);
      setFormStatus("Dashboard failed to initialise — check that the server artifacts exist.", true);
    });
  });
})();
