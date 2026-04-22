const BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request(path, options = {}) {
  const method = (options.method || "GET").toUpperCase();
  // Cache-bust GETs (batch listing is polling-like; some browsers cache aggressively)
  const url = `${BASE_URL}${path}${method === "GET" ? (path.includes("?") ? "&" : "?") + `_ts=${Date.now()}` : ""}`;

  const res = await fetch(url, { cache: "no-store", ...options });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    const detail =
      typeof err.detail === "string" ? err.detail : JSON.stringify(err.detail);
    throw new Error(detail || "Request failed");
  }
  return res.json();
}

// POST /upload/dataset  — multipart form with dataset file
export async function uploadDataset(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/upload/dataset", { method: "POST", body: form });
}

// POST /rules/{sessionId} — optional rules attachment (PDF/CSV/TXT)
export async function uploadRules(sessionId, file) {
  const form = new FormData();
  form.append("file", file);
  return request(`/rules/${sessionId}`, { method: "POST", body: form });
}

// POST /process/{sessionId}?batch_name=batch_0.csv — trigger ML pipeline
export async function detectIssues(datasetId, batchName = null) {
  const qs = batchName ? `?batch_name=${encodeURIComponent(batchName)}` : "";
  return request(`/process/${datasetId}${qs}`, {
    method: "POST",
  });
}

// POST /fixes/{sessionId}  — apply selected fixes
// Body: { dataset_id, selections: [{ row, column, value }], auto_apply_unreviewed }
export async function applyFixes(datasetId, selections, options = {}) {
  const payload = {
    dataset_id: datasetId,
    auto_apply_unreviewed:
      options.auto_apply_unreviewed ?? options.autoApplyUnreviewed ?? true,
    selections: Object.entries(selections || {}).map(([key, value]) => {
      const [row, column] = key.split("_");
      return { row: parseInt(row), column, value };
    }),
  };
  return request(`/fixes/${datasetId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

// POST /fixes/{sessionId}/preview — preview fixes without committing
export async function previewFixes(datasetId, selections, options = {}) {
  const payload = {
    dataset_id: datasetId,
    auto_apply_unreviewed:
      options.auto_apply_unreviewed ?? options.autoApplyUnreviewed ?? true,
    selections: Object.entries(selections || {}).map(([key, value]) => {
      const [row, column] = key.split("_");
      return { row: parseInt(row), column, value };
    }),
  };
  return request(`/fixes/${datasetId}/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

// Kafka helpers
export async function startKafkaConsumer() {
  return request("/kafka/consume/start", { method: "POST" });
}

export async function listKafkaBatches() {
  return request("/kafka/batches");
}

export async function getKafkaBatch(batchName, limit = 200) {
  return request(`/kafka/batches/${encodeURIComponent(batchName)}?limit=${limit}`);
}

// POST /kafka  — produce df_final/df_current/df_raw to Kafka
export async function sendToKafka(datasetId) {
  return request("/kafka", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_id: datasetId }),
  });
}

// Helper: export cleaned CSV from fixes response data
export function exportCSV(rows, filename = "cleaned_data.csv") {
  if (!rows?.length) return;
  const headers = Object.keys(rows[0]);
  const csv = [
    headers.join(","),
    ...rows.map((r) =>
      headers.map((h) => JSON.stringify(r[h] ?? "")).join(",")
    ),
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
