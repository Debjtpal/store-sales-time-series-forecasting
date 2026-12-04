const charts = {};

function fmtNum(val) {

  if (val === null || val === undefined || Number.isNaN(Number(val))) return "â€”";

  return Number(val).toLocaleString(undefined, { maximumFractionDigits: 2 });

}

function makeOrReplaceChart(id, config) {

  if (charts[id]) charts[id].destroy();

  const ctx = document.getElementById(id).getContext("2d");

  charts[id] = new Chart(ctx, config);

}

async function apiGet(url) {

  const res = await fetch(url);

  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);

  return res.json();

}

// Tabs

document.querySelectorAll(".tab").forEach((btn) => {

  btn.addEventListener("click", () => {

    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));

    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));

    btn.classList.add("active");

    document.getElementById(btn.dataset.tab).classList.add("active");

  });

});

// File upload drag & drop

const fileInput = document.getElementById("file-input");

const dropzone = document.getElementById("dropzone");

const selectedLabel = document.getElementById("selected-files-label");

const btnUploadRun = document.getElementById("btn-upload-run");

let selectedFiles = [];

function updateSelectedFiles(files) {

  selectedFiles = Array.from(files || []);

  selectedLabel.textContent = selectedFiles.length

    ? selectedFiles.map((f) => `${f.name} (${(f.size / 1024).toFixed(1)} KB)`).join(", ")

    : "No files selected";

  btnUploadRun.disabled = selectedFiles.length === 0;

}

fileInput.addEventListener("change", (e) => updateSelectedFiles(e.target.files));

dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {

  e.preventDefault();

  dropzone.classList.remove("dragover");

  updateSelectedFiles(e.dataTransfer.files);

});

async function runSample(dataset) {

  const statusEl = document.getElementById("run-status");

  statusEl.textContent = `Running MLOps pipeline on ${dataset} sample Excel...`;

  try {

    const res = await fetch(`/api/pipeline/run-sample?dataset=${dataset}`, { method: "POST" });

    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || "Pipeline failed");

    statusEl.textContent = data.duplicate
      ? `Duplicate upload detected. Existing run ${data.run_id} was reused.`
      : `Queued pipeline run ${data.run_id}. The workers are processing it.`;
    await refreshAll();

  } catch (err) {

    statusEl.textContent = `Error: ${err.message}`;

  }

}

btnUploadRun.addEventListener("click", async () => {

  if (!selectedFiles.length) return;

  const statusEl = document.getElementById("run-status");

  statusEl.textContent = "Uploading to Azure Blob Storage & running full pipeline...";

  btnUploadRun.disabled = true;

  try {

    const fd = new FormData();

    selectedFiles.forEach((f) => fd.append("files", f));

    const res = await fetch("/api/upload", { method: "POST", body: fd });

    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || "Upload failed");

    statusEl.textContent = data.duplicate
      ? `Duplicate upload detected. Existing run ${data.run_id} was reused.`
      : `Queued pipeline run ${data.run_id}. The workers are processing it.`;
    renderUploadMetrics(data.upload_metrics);

    await refreshAll();

  } catch (err) {

    statusEl.textContent = `Error: ${err.message}`;

  } finally {

    btnUploadRun.disabled = false;

  }

});

document.getElementById("btn-run-raw").addEventListener("click", () => runSample("raw"));

document.getElementById("btn-run-dirty").addEventListener("click", () => runSample("dirty"));

async function loadHealth() {

  try {

    const h = await apiGet("/api/health");

    const b = document.getElementById("badge-blob");

    const c = document.getElementById("badge-cosmos");

    b.textContent = h.azurite_blob.connected ? "Azurite Blob: Connected" : "Azurite Blob: Offline";

    b.className = `pill ${h.azurite_blob.connected ? "pill-ok" : "pill-err"}`;

    c.textContent = h.cosmos_db.connected ? "Cosmos DB: Connected" : "Cosmos DB: Offline";

    c.className = `pill ${h.cosmos_db.connected ? "pill-ok" : "pill-err"}`;

    if (h.cosmos_db.ui_url) {

      document.getElementById("cosmos-ui-link").href = h.cosmos_db.ui_url;

    }

    const lc = h.cosmos_db.layer_counts || {};

    document.getElementById("kpi-cosmos-counts").textContent =

      `${lc.bronze_layer ?? 0} / ${lc.silver_layer ?? 0} / ${lc.gold_layer ?? 0}`;

  } catch (e) {

    console.warn("Health check failed:", e);

  }

}

async function loadFilters() {

  try {

    const data = await apiGet("/api/forecast/filters");

    const sSel = document.getElementById("filter-store");

    const fSel = document.getElementById("filter-family");

    sSel.innerHTML = `<option value="">All Stores</option>` +

      data.stores.map((s) => `<option value="${s}">Store ${s}</option>`).join("");

    fSel.innerHTML = `<option value="">All Families</option>` +

      data.families.map((f) => `<option value="${f}">${f}</option>`).join("");

  } catch {}

}

async function loadForecast() {

  const store = document.getElementById("filter-store").value;

  const family = document.getElementById("filter-family").value;

  const qs = new URLSearchParams();

  if (store) qs.set("store_nbr", store);

  if (family) qs.set("family", family);

  const data = await apiGet(`/api/forecast?${qs.toString()}`);

  const hist = data.historical || [];

  const fut = data.future || [];

  const labels = [...hist.map((r) => r.date), ...fut.map((r) => r.date)];

  const actualSeries = [...hist.map((r) => r.actual_sales), ...fut.map(() => null)];

  const valTestPredSeries = [

    ...hist.map((r) => (r.split === "train" ? null : r.predicted_sales)),

    ...fut.map(() => null),

  ];

  const trainPredSeries = [

    ...hist.map((r) => (r.split === "train" ? r.predicted_sales : null)),

    ...fut.map(() => null),

  ];

  const futureSeries = [...hist.map(() => null), ...fut.map((r) => r.predicted_sales)];

  makeOrReplaceChart("chart-forecast", {

    type: "line",

    data: {

      labels,

      datasets: [

        { label: "Actual Sales", data: actualSeries, borderColor: "#e2e8f0", borderWidth: 2, pointRadius: 0, tension: 0.2 },

        { label: "Train Fit (70%)", data: trainPredSeries, borderColor: "#64748b", borderDash: [4, 4], borderWidth: 1.5, pointRadius: 0 },

        { label: "Val/Test Predicted (20%+10%)", data: valTestPredSeries, borderColor: "#38bdf8", borderWidth: 2, pointRadius: 0, tension: 0.2 },

        { label: "14-Day XGBoost Forecast", data: futureSeries, borderColor: "#34d399", borderWidth: 2.5, pointRadius: 2.5, tension: 0.25 },

      ],

    },

    options: {

      responsive: true,

      maintainAspectRatio: false,

      interaction: { mode: "index", intersect: false },

      plugins: { legend: { labels: { color: "#cbd5e1" } } },

      scales: {

        x: { ticks: { color: "#94a3b8", maxTicksLimit: 14 }, grid: { color: "rgba(51,65,85,0.35)" } },

        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.35)" } },

      },

    },

  });

  const tbody = document.querySelector("#table-family-forecast tbody");

  tbody.innerHTML = (data.family_summary || []).slice(0, 15).map((r) =>

    `<tr><td>${r.family}</td><td>${fmtNum(r.test_actual_sales)}</td><td>${fmtNum(r.test_predicted_sales)}</td><td class="text-green">${fmtNum(r.future_forecast_sales)}</td></tr>`

  ).join("");

}

document.getElementById("btn-apply-forecast").addEventListener("click", loadForecast);

document.getElementById("predict-form").addEventListener("submit", async (e) => {

  e.preventDefault();

  const fd = new FormData(e.target);

  const payload = {

    date: fd.get("date"),

    store_nbr: Number(fd.get("store_nbr")),

    family: fd.get("family"),

    onpromotion: Number(fd.get("onpromotion")),

    dcoilwtico: Number(fd.get("dcoilwtico")),

    transactions: Number(fd.get("transactions")),

    is_holiday: Number(fd.get("is_holiday")),

  };

  const out = document.getElementById("predict-result");

  try {

    const res = await fetch("/api/forecast/predict", {

      method: "POST",

      headers: { "Content-Type": "application/json" },

      body: JSON.stringify(payload),

    });

    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || "Prediction error");

    out.innerHTML = `Predicted Sales for <strong>Store ${data.store_nbr} / ${data.family}</strong> on <strong>${data.date}</strong>: <span class="text-green" style="font-size:1.15rem;font-weight:700">${fmtNum(data.predicted_sales)}</span>`;

  } catch (err) {

    out.textContent = `Error: ${err.message}`;

  }

});

async function loadModelMetrics() {

  const data = await apiGet("/api/model/metrics");

  const testM = data.metrics?.test || {};

  document.getElementById("kpi-test-r2").textContent = `RÂ² ${testM.r2 ?? "â€”"}`;

  document.getElementById("kpi-test-rmse").textContent = `RMSE ${testM.rmse ?? "â€”"} | RMSLE ${testM.rmsle ?? "â€”"}`;

  const splits = ["train", "validation", "test"];

  const labels = { train: "Train (70%)", validation: "Validation (20%)", test: "Test (10%)" };

  document.getElementById("split-cards").innerHTML = splits.map((sp) => {

    const m = data.metrics?.[sp] || {};

    const s = data.splits?.[sp] || {};

    return `

      <div class="split-card">

        <h3><span>${labels[sp]}</span><span class="pill pill-ok">${s.pct ?? 0}% (${fmtNum(s.rows)} rows)</span></h3>

        <div class="muted" style="margin-bottom:0.5rem">${s.date_min || "â€”"} &rarr; ${s.date_max || "â€”"}</div>

        <div class="metric-row"><span>RÂ²</span><strong>${m.r2 ?? "â€”"}</strong></div>

        <div class="metric-row"><span>Accuracy (100 - WAPE)</span><strong class="text-green">${m.accuracy_pct ?? "â€”"}%</strong></div>

        <div class="metric-row"><span>RMSE</span><strong>${fmtNum(m.rmse)}</strong></div>

        <div class="metric-row"><span>MAE</span><strong>${fmtNum(m.mae)}</strong></div>

        <div class="metric-row"><span>RMSLE</span><strong>${m.rmsle ?? "â€”"}</strong></div>

        <div class="metric-row"><span>WAPE (%)</span><strong>${m.wape_pct ?? "â€”"}%</strong></div>

        <div class="metric-row"><span>MAPE (%)</span><strong>${m.mape_pct ?? "â€”"}%</strong></div>

      </div>`;

  }).join("");

  const fi = (data.feature_importance || []).slice(0, 12);

  makeOrReplaceChart("chart-fi", {

    type: "bar",

    data: {

      labels: fi.map((x) => x.feature),

      datasets: [{ label: "XGBoost Gain Importance", data: fi.map((x) => x.importance), backgroundColor: "#38bdf8" }],

    },

    options: {

      indexAxis: "y",

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { display: false } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#cbd5e1" } } },

    },

  });

  document.querySelector("#table-silver-corr tbody").innerHTML = (data.silver_correlations || [])

    .slice(0, 15)

    .map((r) => `<tr><td>${r.feature}</td><td>${r.pearson_r}</td><td>${r.abs_r}</td></tr>`)

    .join("");

}

async function loadEDA() {

  const eda = await apiGet("/api/eda/summary");

  const fc = (eda.feature_correlations || []).slice(0, 12);

  makeOrReplaceChart("chart-corr", {

    type: "bar",

    data: {

      labels: fc.map((x) => x.feature),

      datasets: [

        { label: "Pearson r", data: fc.map((x) => x.pearson_r), backgroundColor: "#818cf8" },

        { label: "Spearman r", data: fc.map((x) => x.spearman_r), backgroundColor: "#34d399" },

      ],

    },

    options: {

      indexAxis: "y",

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { labels: { color: "#cbd5e1" } } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#cbd5e1" } } },

    },

  });

  const mt = eda.monthly_trend || [];

  makeOrReplaceChart("chart-monthly", {

    type: "line",

    data: {

      labels: mt.map((x) => x.ym),

      datasets: [{ label: "Monthly Total Sales", data: mt.map((x) => x.total_sales), borderColor: "#fbbf24", tension: 0.25 }],

    },

    options: {

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { labels: { color: "#cbd5e1" } } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } },

    },

  });

  const dow = eda.day_of_week_seasonality || [];

  makeOrReplaceChart("chart-dow", {

    type: "bar",

    data: {

      labels: dow.map((x) => x.day_name),

      datasets: [{ label: "Mean Sales by Day", data: dow.map((x) => x.mean_sales), backgroundColor: "#38bdf8" }],

    },

    options: {

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { display: false } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } },

    },

  });

  const mat = eda.correlation_matrix || { columns: [], values: {} };

  const cols = mat.columns || [];

  let html = "<table><thead><tr><th>Feature</th>" + cols.map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";

  for (const r of cols) {

    html += `<tr><td><strong>${r}</strong></td>`;

    for (const c of cols) {

      const v = mat.values?.[r]?.[c] ?? 0;

      const alpha = Math.min(0.55, Math.abs(v) * 0.7);

      const bg = v >= 0 ? `rgba(56,189,248,${alpha})` : `rgba(248,113,113,${alpha})`;

      html += `<td style="background:${bg}">${v.toFixed(2)}</td>`;

    }

    html += "</tr>";

  }

  html += "</tbody></table>";

  document.getElementById("corr-matrix-wrap").innerHTML = html;

}

async function loadRemovedReport() {

  const rep = await apiGet("/api/reports/removed-data");

  document.getElementById("kpi-clean-rows").textContent = `${fmtNum(rep.cleaned_rows)} / ${fmtNum(rep.raw_rows)}`;

  document.getElementById("kpi-retention").textContent = `Retention: ${rep.retention_pct}%`;

  document.getElementById("kpi-removed-rows").textContent = fmtNum(rep.total_removed_rows);

  const bd = rep.removal_breakdown || {};

  const keys = Object.keys(bd);

  makeOrReplaceChart("chart-removed", {

    type: "bar",

    data: {

      labels: keys,

      datasets: [{ label: "Removed Rows", data: keys.map((k) => bd[k]), backgroundColor: "#f87171" }],

    },

    options: {

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { display: false } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } },

    },

  });

  document.getElementById("cleaning-stats-box").textContent = JSON.stringify(

    {

      run_id: rep.run_id,

      raw_rows: rep.raw_rows,

      cleaned_rows: rep.cleaned_rows,

      total_removed_rows: rep.total_removed_rows,

      retention_pct: rep.retention_pct,

      removal_breakdown: rep.removal_breakdown,

      auxiliary_cleaning: rep.auxiliary_cleaning,

    },

    null,

    2

  );

  document.querySelector("#table-removed-samples tbody").innerHTML = (rep.sample_removed_records || [])

    .slice(0, 40)

    .map((r) => `<tr><td>${r.date ?? ""}</td><td>${r.store_nbr ?? ""}</td><td>${r.family ?? ""}</td><td>${r.sales ?? ""}</td><td class="text-amber">${r.removal_reason}</td></tr>`)

    .join("");

}

async function loadCosmosAndBlob() {

  const overview = await apiGet("/api/cosmos/layers");

  const layers = overview.layers || {};

  document.getElementById("cosmos-layer-summary").innerHTML = Object.values(layers).map((l) => `

    <div class="split-card">

      <h3><span>${l.container}</span><span class="pill pill-ok">${fmtNum(l.document_count)} docs</span></h3>

      <div class="muted">Database: ${overview.database}</div>

    </div>`).join("");

  const layer = document.getElementById("cosmos-layer-select").value;

  const q = await apiGet(`/api/cosmos/${layer}?limit=12`);

  document.getElementById("cosmos-docs-pre").textContent = JSON.stringify(q.documents, null, 2);

  const blobs = await apiGet("/api/blob/files");

  document.querySelector("#table-blobs tbody").innerHTML = (blobs.files || []).map((b) =>

    `<tr><td>${b.container}</td><td>${b.name}</td><td>${fmtNum(b.size_bytes)}</td><td>${b.last_modified || ""}</td></tr>`

  ).join("");

}

document.getElementById("btn-query-cosmos").addEventListener("click", loadCosmosAndBlob);

function renderUploadMetrics(metrics) {
  if (!metrics) return;
  const rows = Object.entries({
    "Endpoint latency": `${fmtNum(metrics.latency_ms)} ms`,
    "Latency p50 / p95 / p99": `${fmtNum(metrics.latency_percentiles_ms?.p50)} / ${fmtNum(metrics.latency_percentiles_ms?.p95)} / ${fmtNum(metrics.latency_percentiles_ms?.p99)} ms`,
    "Computation time": `${fmtNum(metrics.computation_time_ms)} ms`,
    "CPU time": `${fmtNum(metrics.cpu_time_ms)} ms`,
    "CPU utilization": `${fmtNum(metrics.cpu_utilization_pct)}%`,
    "Bytes received": fmtNum(metrics.bytes_received),
    "Input rows": fmtNum(metrics.input_rows_total),
  });
  document.getElementById("upload-performance-summary").innerHTML = rows
    .map(([label, value]) => `<div class="metric-row"><span>${label}</span><strong>${value}</strong></div>`).join("");
}

function renderBenchmark(data) {
  const summary = document.getElementById("benchmark-summary");
  const stats = data.statistics || {};
  const cards = [
    ["Duration p50 / p95 / p99 (ms)", stats.duration_ms],
    ["CPU time p50 / p95 / p99 (ms)", stats.cpu_time_ms],
    ["CPU utilization p50 / p95 / p99 (%)", stats.cpu_utilization_pct],
    ["Rows processed p50 / p95 / p99", stats.rows_processed],
  ];
  summary.innerHTML = cards.map(([label, values]) => `<div class="split-card"><h3>${label}</h3><div class="metric-row"><span>Average</span><strong>${fmtNum(stats.averages?.[label.startsWith("Duration") ? "duration_ms" : label.startsWith("CPU time") ? "cpu_time_ms" : label.startsWith("CPU utilization") ? "cpu_utilization_pct" : "rows_processed"])}</strong></div><div class="metric-row"><span>p50</span><strong>${fmtNum(values?.p50)}</strong></div><div class="metric-row"><span>p95</span><strong>${fmtNum(values?.p95)}</strong></div><div class="metric-row"><span>p99</span><strong>${fmtNum(values?.p99)}</strong></div></div>`).join("");
  document.querySelector("#benchmark-runs tbody").innerHTML = (data.runs || []).map((run, i) => {
    const p = run.performance || {};
    return `<tr><td>${i + 1}</td><td>${run.state}</td><td>${fmtNum(p.duration_ms)}</td><td>${fmtNum(p.cpu_time_ms)}</td><td>${p.cpu_utilization_pct == null ? "—" : `${fmtNum(p.cpu_utilization_pct)}%`}</td><td>${fmtNum(p.rows_processed)}</td></tr>`;
  }).join("");
  document.getElementById("benchmark-status").textContent = `Benchmark ${data.benchmark_id}: ${data.state} · ${stats.completed_runs || 0}/5 runs measured`;
}

document.getElementById("btn-find-average").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const status = document.getElementById("benchmark-status");
  button.disabled = true;
  status.textContent = "Queueing five pipeline runs…";
  try {
    const start = await fetch("/api/pipeline/benchmark", { method: "POST" });
    const first = await start.json();
    if (!start.ok) throw new Error(first.detail || "Could not start benchmark");
    status.textContent = `Benchmark ${first.benchmark_id} queued. Monitoring five runs…`;
    let result;
    do {
      await new Promise((resolve) => setTimeout(resolve, 5000));
      result = await apiGet(`/api/pipeline/benchmark/${first.benchmark_id}`);
      renderBenchmark(result);
    } while (result.state === "running");
    if (result.state === "failed") status.textContent += " · One or more runs failed; see worker logs.";
    else status.textContent += result.gold_persisted ? " · Results saved to Gold." : " · Results saved to the report Blob.";
  } catch (err) {
    status.textContent = `Benchmark error: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});

async function loadMonitoring() {

  const status = document.getElementById("monitoring-status");

  const cards = document.getElementById("layer-usage-cards");

  try {

    const data = await apiGet("/api/monitoring/layers");

    const layers = data.layers || {};

    cards.innerHTML = Object.entries(layers).map(([name, layer]) => `

      <div class="split-card">

        <h3><span>${name[0].toUpperCase() + name.slice(1)} Layer</span><span class="pill ${layer.available ? "pill-ok" : "pill-warn"}">${layer.available ? "Online" : "Unavailable"}</span></h3>

        <div class="metric-row"><span>Cosmos documents</span><strong>${layer.available ? fmtNum(layer.document_count) : "—"}</strong></div>

        <div class="metric-row"><span>Estimated payload size</span><strong>${layer.available ? `${fmtNum(layer.estimated_document_mib)} MiB` : "—"}</strong></div>

        <div class="muted">Sampled ${fmtNum(layer.sample_documents || 0)} of ${fmtNum(layer.document_count || 0)} documents</div>

      </div>`).join("");

    status.textContent = `Last refreshed ${new Date(data.generated_at).toLocaleTimeString()} · Prometheus scrapes every 15 seconds`;

  } catch (err) {

    status.textContent = `Monitoring data unavailable: ${err.message}`;

    cards.innerHTML = "";

  }

}

function renderSubmissionInsights(data) {

  const acc = data.accuracy_summary || {};

  const hold = acc.holdout_test_metrics || {};

  const live = acc.live_submission_metrics;

  const kpis = data.business_insights?.executive_kpis || {};

  const recs = data.business_insights?.recommendations || [];

  const banner = document.getElementById("sub-accuracy-banner");

  const liveHtml = live

    ? `<span class="pill pill-ok">Live Submission Testing Accuracy: ${live.accuracy_pct}% (WAPE ${live.wape_pct}%, RÂ² ${live.r2}, RMSLE ${live.rmsle})</span>`

    : `<span class="pill pill-ok">Holdout Test (10%) Accuracy: ${hold.accuracy_pct ?? "â€”"}% (WAPE ${hold.wape_pct ?? "â€”"}%, RÂ² ${hold.r2 ?? "â€”"}, RMSLE ${hold.rmsle ?? "â€”"}, RMSE ${fmtNum(hold.rmse)})</span>`;

  banner.innerHTML = `

    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.4rem;">

      ${liveHtml}

      <span class="muted">Window: <strong>${acc.date_min || "â€”"} &rarr; ${acc.date_max || "â€”"}</strong> | Scored Rows: <strong>${fmtNum(acc.matched_test_rows)}</strong> (Trained Scope: ${fmtNum(acc.in_trained_store_scope_rows)})</span>

    </div>

    <div class="muted">${acc.note || ""}</div>

  `;

  document.getElementById("insights-kpi-row").innerHTML = `

    <div class="kpi">

      <span class="kpi-label">Total Predicted Volume</span>

      <strong class="text-green">${fmtNum(kpis.total_predicted_sales)}</strong>

      <small class="muted">${kpis.horizon_days || 0} days / ${kpis.unique_stores || 0} stores</small>

    </div>

    <div class="kpi">

      <span class="kpi-label">Avg Daily Sales (Peak Day)</span>

      <strong>${fmtNum(kpis.avg_daily_sales)}</strong>

      <small class="muted">Peak: ${kpis.peak_day?.date || "â€”"} (${fmtNum(kpis.peak_day?.sales)})</small>

    </div>

    <div class="kpi">

      <span class="kpi-label">Promo &amp; Weekend Lift</span>

      <strong class="text-amber">${kpis.promo_lift_pct >= 0 ? "+" : ""}${kpis.promo_lift_pct ?? 0}%</strong>

      <small class="muted">Weekend: ${kpis.weekend_lift_pct >= 0 ? "+" : ""}${kpis.weekend_lift_pct ?? 0}% | Payday: ${kpis.payday_lift_pct >= 0 ? "+" : ""}${kpis.payday_lift_pct ?? 0}%</small>

    </div>

    <div class="kpi">

      <span class="kpi-label">Pareto Top-20% Stores Share</span>

      <strong>${kpis.pareto_top20_stores_share_pct ?? 0}%</strong>

      <small class="muted">Trained-Store Trend: ${kpis.projected_volume_change_pct >= 0 ? "+" : ""}${kpis.projected_volume_change_pct ?? 0}% vs recent 16d</small>

    </div>

  `;

  document.getElementById("insights-recommendations").innerHTML = recs.map((r) => `

    <div class="rec-item impact-${r.impact}">

      <div class="rec-head"><span>${r.category}</span><span class="pill ${r.impact === "High" ? "pill-ok" : "pill-warn"}">${r.impact} Impact</span></div>

      <div class="rec-title">${r.title}</div>

      <div class="rec-detail">${r.detail}</div>

    </div>

  `).join("");

  const daily = data.business_insights?.daily_forecast || [];

  makeOrReplaceChart("chart-sub-daily", {

    type: "bar",

    data: {

      labels: daily.map((d) => d.date_str),

      datasets: [{

        label: "Predicted Total Daily Sales",

        data: daily.map((d) => d.predicted_sales),

        backgroundColor: daily.map((d) => (d.is_payday ? "#34d399" : d.is_weekend ? "#38bdf8" : "#818cf8")),

      }],

    },

    options: {

      responsive: true,

      maintainAspectRatio: false,

      plugins: { legend: { labels: { color: "#cbd5e1" } } },

      scales: { x: { ticks: { color: "#94a3b8" } }, y: { ticks: { color: "#94a3b8" } } },

    },

  });

  document.querySelector("#table-insights-families tbody").innerHTML = (data.business_insights?.top_families || [])

    .map((f) => `<tr><td>${f.family}</td><td>${fmtNum(f.predicted_sales)}</td><td>${f.share_pct}%</td><td class="${f.lift_vs_hist_pct >= 0 ? "text-green" : "text-amber"}">${f.lift_vs_hist_pct >= 0 ? "+" : ""}${f.lift_vs_hist_pct}%</td></tr>`)

    .join("");

  document.querySelector("#table-insights-stores tbody").innerHTML = (data.business_insights?.top_stores || [])

    .map((s) => `<tr><td>Store ${s.store_nbr}</td><td>${s.city}</td><td>${s.type}</td><td>${fmtNum(s.predicted_sales)}</td><td>${s.share_pct}%</td></tr>`)

    .join("");

  document.querySelector("#table-sub-samples tbody").innerHTML = (data.sample_predictions || [])

    .map((p) => `<tr><td>${p.id}</td><td>${p.date}</td><td>${p.store_nbr}</td><td>${p.family}</td><td>${p.onpromotion}</td><td class="text-green">${fmtNum(p.sales)}</td></tr>`)

    .join("");

}

async function loadSubmissionInsights() {

  try {

    const data = await apiGet("/api/submission/latest");

    renderSubmissionInsights(data);

  } catch (err) {

    document.getElementById("sub-accuracy-banner").textContent = `No submission evaluation yet: ${err.message}`;

  }

}

document.getElementById("btn-score-default-sub").addEventListener("click", async () => {

  const banner = document.getElementById("sub-accuracy-banner");

  banner.textContent = "Scoring workspace sample_submission.csv (28,512 rows) with XGBoost...";

  try {

    const res = await fetch("/api/submission/evaluate", { method: "POST" });

    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || "Scoring failed");

    renderSubmissionInsights(data);

    await loadCosmosAndBlob();

  } catch (err) {

    banner.textContent = `Error: ${err.message}`;

  }

});

document.getElementById("btn-score-uploaded-sub").addEventListener("click", async () => {

  const inp = document.getElementById("sub-file-input");

  const banner = document.getElementById("sub-accuracy-banner");

  if (!inp.files.length) {

    banner.textContent = "Select a submission CSV file first, or click 'Score sample_submission.csv'.";

    return;

  }

  banner.textContent = "Uploading & scoring custom submission CSV with XGBoost...";

  try {

    const fd = new FormData();

    fd.append("submission_file", inp.files[0]);

    const res = await fetch("/api/submission/evaluate", { method: "POST", body: fd });

    const data = await res.json();

    if (!res.ok) throw new Error(data.detail || "Scoring failed");

    renderSubmissionInsights(data);

    await loadCosmosAndBlob();

  } catch (err) {

    banner.textContent = `Error: ${err.message}`;

  }

});

async function refreshAll() {

  await loadHealth();

  await loadFilters();

  await Promise.allSettled([

    loadForecast(),

    loadSubmissionInsights(),

    loadModelMetrics(),

    loadEDA(),

    loadRemovedReport(),

    loadCosmosAndBlob(),

    loadMonitoring(),

  ]);

}

refreshAll();

window.setInterval(loadMonitoring, 30000);

