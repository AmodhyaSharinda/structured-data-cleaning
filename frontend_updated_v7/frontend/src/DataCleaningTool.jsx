import { useState, useRef, useEffect } from "react";
import {
  uploadDataset,
  uploadRules,
  detectIssues,
  applyFixes,
  previewFixes,
  sendToKafka,
  startKafkaConsumer,
  listKafkaBatches,
  getKafkaBatch,
  exportCSV,
} from "./api";

// ─── Demo data ──────────────────────────
const DEMO_DATA = [
  { id: 1, name: "Alice",  age: 29,   salary: 72000, department: "Engineering", score: 88 },
  { id: 2, name: "Bob",    age: null,  salary: 68000, department: "Marketing",   score: 91 },
  { id: 3, name: "Carol",  age: 34,   salary: -5000,  department: "Finance",     score: 77 },
  { id: 4, name: "",       age: 27,   salary: 85000, department: "Engineering", score: 200 },
  { id: 5, name: "Eve",    age: 300,  salary: 91000, department: "UNKNOWN",     score: 84 },
  { id: 6, name: "Frank",  age: 42,   salary: 63000, department: "Marketing",   score: 79 },
  { id: 7, name: "Grace",  age: 31,   salary: null,  department: "Finance",     score: null },
];

const DEMO_ISSUES = [
  { row: 1, column: "age",        issueType: "missing", currentValue: null,     mlSuggestion: 31,         alternatives: [29, 34],           capSuggestion: null, xaiExplanation: "Median age for Engineering dept is 31. Nearby rows suggest 29–34 range." },
  { row: 2, column: "salary",     issueType: "outlier", currentValue: -5000,    mlSuggestion: 68000,      alternatives: [63000, 72000],      capSuggestion: 0,    xaiExplanation: "Salary cannot be negative. RF model predicts ~68k based on Finance + age 34." },
  { row: 3, column: "name",       issueType: "missing", currentValue: "",       mlSuggestion: null,       alternatives: [],                 capSuggestion: null, xaiExplanation: "No prediction available for name columns." },
  { row: 4, column: "age",        issueType: "outlier", currentValue: 300,      mlSuggestion: 35,         alternatives: [34, 42],           capSuggestion: 65,   xaiExplanation: "Age 300 exceeds max (65). LIME: Marketing + mid-salary implies ~35 years." },
  { row: 4, column: "department", issueType: "invalid", currentValue: "UNKNOWN",mlSuggestion: "Marketing",alternatives: ["Finance","Engineering"], capSuggestion: null, xaiExplanation: "SHAP: salary 91k + score 84 matches Engineering or Marketing pattern." },
  { row: 5, column: "score",      issueType: "outlier", currentValue: 200,      mlSuggestion: 88,         alternatives: [85, 91],           capSuggestion: 100,  xaiExplanation: "Score max is 100. RF regression predicts 88 based on Engineering dept." },
  { row: 6, column: "salary",     issueType: "missing", currentValue: null,     mlSuggestion: 71000,      alternatives: [63000, 68000],     capSuggestion: null, xaiExplanation: "Finance dept + age 31 median salary is ~71k." },
  { row: 6, column: "score",      issueType: "missing", currentValue: null,     mlSuggestion: 82,         alternatives: [79, 84],           capSuggestion: null, xaiExplanation: "Score imputed from dept + salary. Confidence: moderate." },
];

const TYPE_COLORS = {
  missing: { border: "#f59e0b", badge: "#f59e0b22", label: "#fbbf24" },
  outlier: { border: "#ef4444", badge: "#ef444422", label: "#f87171" },
  invalid: { border: "#a855f7", badge: "#a855f722", label: "#c084fc" },
};

const STEPS = ["UPLOAD", "PREVIEW", "DETECT", "REVIEW", "EXPORT"];

// ──────────────────────────────────────────

export default function DataCleaningTool() {
  const [step, setStep] = useState(0);
  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState(null);

  const [datasetId, setDatasetId] = useState(null);
  const [previewData, setPreviewData] = useState(null);
  const [issues, setIssues] = useState(null);
  // Quality scores are computed as:
  // total_score = completeness_score + validity_score + consistency_score
  // We keep BEFORE (after detection) and AFTER (after applying fixes) separately.
  const [qualityScore, setQualityScore] = useState(64); // BEFORE fixes
  const [qualityScoreAfter, setQualityScoreAfter] = useState(null); // AFTER fixes
  const [qualityReportBefore, setQualityReportBefore] = useState(null);
  const [qualityReportAfter, setQualityReportAfter] = useState(null);
  const [autoAppliedCount, setAutoAppliedCount] = useState(0);
  const [finalData, setFinalData] = useState(null);
  const [kafkaStatus, setKafkaStatus] = useState(null);
  const [consumerStatus, setConsumerStatus] = useState(null);
  const [batches, setBatches] = useState([]);
  const [refreshingBatches, setRefreshingBatches] = useState(false);
  const [batchesRefreshedAt, setBatchesRefreshedAt] = useState(null);
  const [selectedBatch, setSelectedBatch] = useState(null);
  const [batchPreview, setBatchPreview] = useState(null);
  const [batchMeta, setBatchMeta] = useState(null);

  const [selections, setSelections] = useState({});
  const [expandedIdx, setExpandedIdx] = useState(null);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [rulesFile, setRulesFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  // Auto-fix controls
  // - If enabled, backend can auto-apply ML/rule-based defaults for UNREVIEWED issues.
  // - Additionally, when the user is inactive for a configured time and hasn't selected
  //   any fixes, we generate an *auto-fix preview* and ask for Approve/Rollback.
  const [autoApplyUnreviewed, setAutoApplyUnreviewed] = useState(true);
  const [idleAutoFixSeconds, setIdleAutoFixSeconds] = useState(60);
  const [idleRemaining, setIdleRemaining] = useState(null);
  const [autoFixPreview, setAutoFixPreview] = useState(null);
  const [showAutoFixModal, setShowAutoFixModal] = useState(false);
  const [autoFixSuppressed, setAutoFixSuppressed] = useState(false);

  const lastActivityRef = useRef(Date.now());
  const autoFixInFlightRef = useRef(false);

  const fileInputRef = useRef();
  const rulesInputRef = useRef();

  const selKey = (row, col) => `${row}_${col}`;
  const getSelection = (issue) => selections[selKey(issue.row, issue.column)];

  const activeData = (batchPreview && batchPreview.length > 0)
    ? batchPreview
    : (previewData && previewData.length > 0 ? previewData : DEMO_DATA);
  const activeIssues = issues && issues.length > 0 ? issues : DEMO_ISSUES;

  const scoreBefore = Number.isFinite(Number(qualityScore)) ? Number(qualityScore) : null;
  const scoreAfter = Number.isFinite(Number(qualityScoreAfter)) ? Number(qualityScoreAfter) : scoreBefore;
  const scoreDelta = (scoreBefore != null && scoreAfter != null) ? (scoreAfter - scoreBefore) : null;

  
  // ── Step handlers ──────────────────────────
  async function handleFileSelected(file) {
    if (!file) return;
    setUploadedFile(file);
    setProcessing(true);
    setError(null);

    try {
      const res = await uploadDataset(file);
      const newSessionId = res.session_id; // use local variable
      setDatasetId(newSessionId);          // store in state for future

      setPreviewData(res.Actual_rows);
      setBatchPreview(null);
      setBatchMeta(null);
      setSelectedBatch(null);
      setStep(1);

      // Upload rules immediately if already attached
      if (rulesFileRef.current && newSessionId) {
        console.log("Uploading rules automatically with datasetId:", newSessionId);
        await uploadRules(newSessionId, rulesFileRef.current);
        console.log("Rules uploaded successfully");
      }
      
    } catch (err) {
      console.error("Upload failed:", err);
    } finally {
      setProcessing(false);
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    setIsDragging(false);
    handleFileSelected(e.dataTransfer.files[0]);
  }

  const rulesFileRef = useRef(null);

  const handleRulesAttach = (file) => {
    if (!file) return;
    rulesFileRef.current = file; // store in ref
    setRulesFile(file);
    console.log("Rules file attached:", file.name);
  };

  function handleLoadDemo() {
    setPreviewData(DEMO_DATA);
    setDatasetId("demo");
    setStep(1);
  }

  async function handleDetect(batchNameOverride = null) {
    setProcessing(true);
    setError(null);
    try {
      const batchToProcess = batchNameOverride !== null ? batchNameOverride : selectedBatch;
      const res = await detectIssues(datasetId || "demo", batchToProcess);
      // Prefer fixes (they contain ML suggestion + alternatives); fallback to issues
      const raw = (res?.fixes && Array.isArray(res.fixes) && res.fixes.length)
        ? res.fixes
        : (res?.issues || DEMO_ISSUES);

      // Normalize snake_case -> camelCase (UI expects camelCase)
      const normalized = (raw || []).map((it) => ({
        row: it.row,
        column: it.column,
        issueType: it.issueType ?? it.issue_type,
        currentValue: it.currentValue ?? it.current_value,
        ruleViolated: it.ruleViolated ?? it.rule_violated,
        mlSuggestion: it.mlSuggestion ?? it.ml_suggestion,
        alternatives: it.alternatives ?? [],
        capSuggestion: it.capSuggestion ?? it.cap_suggestion,
        xaiExplanation: it.xaiExplanation ?? it.xai_explanation,
      }));

      setIssues(normalized.length ? normalized : DEMO_ISSUES);
      // BEFORE fixes
      if (res.quality_score !== undefined) setQualityScore(res.quality_score);
      if (res.quality_report) setQualityReportBefore(res.quality_report);
      // reset AFTER-fix view (new detection scope)
      setQualityScoreAfter(null);
      setQualityReportAfter(null);
      setAutoAppliedCount(0);
      setAutoFixPreview(null);
      setShowAutoFixModal(false);
      setAutoFixSuppressed(false);
      setIdleRemaining(null);
      lastActivityRef.current = Date.now();
      // reset selection + auto-fix preview state (new review scope)
      setSelections({});
      setExpandedIdx(null);
      setAutoFixPreview(null);
      setShowAutoFixModal(false);
      setAutoFixSuppressed(false);
      setIdleRemaining(null);
      lastActivityRef.current = Date.now();
      if (res.rows) setPreviewData(res.rows);
      setStep(3);
    } catch (e) {
      console.warn("Detection failed, using demo issues:", e.message);
      setIssues(DEMO_ISSUES);
      setStep(3);
    } finally {
      setProcessing(false);
    }
  }

  async function handleApplyFixes() {
    setProcessing(true);
    setError(null);
    try {
      const res = await applyFixes(datasetId || "demo", selections, { autoApplyUnreviewed });
      setFinalData(res.rows && res.rows.length ? res.rows : activeData);

      // Prefer the new detailed response (before/after). Fallback to legacy fields.
      if (res.quality_score_before !== undefined) setQualityScore(res.quality_score_before);
      if (res.quality_report_before) setQualityReportBefore(res.quality_report_before);

      const afterScore =
        res.quality_score_after !== undefined
          ? res.quality_score_after
          : (res.quality_score !== undefined ? res.quality_score : null);
      if (afterScore !== null) setQualityScoreAfter(afterScore);

      const afterReport = res.quality_report_after || res.quality_report || null;
      if (afterReport) setQualityReportAfter(afterReport);

      const rawAutoCount = Number(res?.auto_applied_count ?? 0);
      const maxExpectedAuto = Math.max(0, (Array.isArray(issues) ? issues.length : 0) - Object.keys(selections || {}).length);
      const safeAutoCount = Number.isFinite(rawAutoCount)
        ? Math.max(0, Math.min(rawAutoCount, maxExpectedAuto || rawAutoCount))
        : 0;
      setAutoAppliedCount(safeAutoCount);
      // Close any pending auto-fix preview
      setShowAutoFixModal(false);
      setAutoFixPreview(null);
      setAutoFixSuppressed(false);
      setStep(4);
    } catch (e) {
      // Client-side fallback
      const fixed = activeData.map((row, i) => {
        const newRow = { ...row };
        activeIssues.forEach(issue => {
          if (issue.row === i) {
            const k = selKey(issue.row, issue.column);
            if (selections[k] !== undefined) newRow[issue.column] = selections[k];
            else if (autoApplyUnreviewed && issue.mlSuggestion !== null) newRow[issue.column] = issue.mlSuggestion;
          }
        });
        return newRow;
      });
      setFinalData(fixed);
      setStep(4);
    } finally { setProcessing(false); }
  }

  async function handleKafka() {
    setKafkaStatus("sending");
    try {
      await sendToKafka(datasetId || "demo");
      setKafkaStatus("sent");
    } catch (e) { setKafkaStatus("error"); }
  }


  // ── Kafka (real-time batch ingest) ──────────────────────────
  async function refreshBatches() {
    setRefreshingBatches(true);
    try {
      const res = await listKafkaBatches();
      setBatches(res?.batches || []);
      setBatchesRefreshedAt(new Date());
    } catch (e) {
      console.warn("Failed to list batches:", e.message);
      setError(`Refresh batches failed: ${e.message}`);
    } finally {
      setRefreshingBatches(false);
    }
  }

  useEffect(() => {
    if (!datasetId || datasetId === "demo") return;
    refreshBatches();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  async function handleStartConsumer() {
    setConsumerStatus("starting");
    try {
      await startKafkaConsumer();
      setConsumerStatus("running");
      await refreshBatches();
    } catch (e) {
      console.warn("Consumer start failed:", e.message);
      setConsumerStatus("error");
    }
  }

  async function handleRefreshBatches() {
    await refreshBatches();
  }

  async function handleSelectBatch(name) {
    if (!name) {
      setSelectedBatch(null);
      setBatchPreview(null);
      setBatchMeta(null);
      return;
    }
    setSelectedBatch(name);
    setProcessing(true);
    try {
      const res = await getKafkaBatch(name, 200);
      setBatchPreview(res?.rows || []);
      setBatchMeta(res || null);
    } catch (e) {
      console.warn("Failed to load batch:", e.message);
      setBatchPreview(null);
      setBatchMeta(null);
    } finally {
      setProcessing(false);
    }
  }

  function getNextBatchName(current, list) {
    const arr = Array.isArray(list) ? list : [];
    if (!arr.length) return null;
    if (!current) return arr[0];
    const idx = arr.indexOf(current);
    if (idx >= 0 && idx < arr.length - 1) return arr[idx + 1];
    return null;
  }

  // After cleaning one batch, jump to the next batch and process it.
  async function handleProcessNextBatch() {
    if (!datasetId || datasetId === "demo") return;

    setProcessing(true);
    setError(null);
    try {
      // Always refresh first (new batches may have arrived)
      const res = await listKafkaBatches();
      const list = res?.batches || [];
      setBatches(list);
      setBatchesRefreshedAt(new Date());

      const next = getNextBatchName(selectedBatch, list);
      if (!next) {
        setError("No next batch available yet. Wait for the consumer to write the next batch and click Refresh batches.");
        return;
      }

      // Reset per-batch state
      setSelections({});
      setExpandedIdx(null);
      setIssues(null);
      setFinalData(null);
      setQualityScoreAfter(null);
      setQualityReportAfter(null);
      setAutoAppliedCount(0);
      // Re-arm auto-fill for the next batch review cycle.
      setAutoFixPreview(null);
      setShowAutoFixModal(false);
      setAutoFixSuppressed(false);
      setIdleRemaining(null);
      lastActivityRef.current = Date.now();

      // Load + process next batch
      await handleSelectBatch(next);
      await handleDetect(next);
    } catch (e) {
      setError(`Next batch failed: ${e.message}`);
    } finally {
      setProcessing(false);
    }
  }

  // ── Auto-fix preview (inactivity) ──────────────────────────
  async function runAutoFixPreview(trigger = "idle") {
    if (!datasetId || datasetId === "demo") return;
    if (!autoApplyUnreviewed) return;
    if (autoFixInFlightRef.current) return;

    autoFixInFlightRef.current = true;
    setProcessing(true);
    setError(null);

    try {
      const res = await previewFixes(datasetId, selections, {
        autoApplyUnreviewed: true,
      });
      setAutoFixPreview(res);
      setShowAutoFixModal(true);
      // Once a preview is generated, pause the timer until the user acts.
      setAutoFixSuppressed(true);
      console.log(`Auto-fix preview generated (${trigger}).`);
    } catch (e) {
      setError(`Auto-fix preview failed: ${e.message}`);
      // Don't spam retry loops
      setAutoFixSuppressed(true);
    } finally {
      setProcessing(false);
      autoFixInFlightRef.current = false;
    }
  }

  // Track user activity during REVIEW step so we only auto-preview when the user is truly idle.
  useEffect(() => {
    if (step !== 3) return;
    const bump = () => {
      lastActivityRef.current = Date.now();
    };
    window.addEventListener("pointerdown", bump);
    window.addEventListener("keydown", bump);
    window.addEventListener("mousemove", bump);
    window.addEventListener("touchstart", bump);
    return () => {
      window.removeEventListener("pointerdown", bump);
      window.removeEventListener("keydown", bump);
      window.removeEventListener("mousemove", bump);
      window.removeEventListener("touchstart", bump);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step]);

  // Countdown: if user is inactive and no fix is selected, generate an auto-fix preview.
  useEffect(() => {
    if (step !== 3) {
      setIdleRemaining(null);
      return;
    }

    // Only run this logic when auto-apply is enabled.
    if (!autoApplyUnreviewed) {
      setIdleRemaining(null);
      return;
    }

    // If user already selected any fix, do not auto-apply.
    if (Object.keys(selections).length > 0) {
      setIdleRemaining(null);
      return;
    }

    // If we already showed a preview and user dismissed it, don't nag.
    if (autoFixSuppressed || showAutoFixModal) {
      setIdleRemaining(null);
      return;
    }

    // Demo mode has no backend preview.
    if (!datasetId || datasetId === "demo") {
      setIdleRemaining(null);
      return;
    }

    const tick = () => {
      const elapsed = (Date.now() - lastActivityRef.current) / 1000;
      const remain = Math.max(0, Math.ceil(idleAutoFixSeconds - elapsed));
      setIdleRemaining(remain);
      if (remain <= 0 && !autoFixInFlightRef.current) {
        runAutoFixPreview("idle");
      }
    };

    tick();
    const interval = setInterval(tick, 1000);
    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, datasetId, autoApplyUnreviewed, idleAutoFixSeconds, selections, autoFixSuppressed, showAutoFixModal]);

  function handleExportCSV() {
    exportCSV(finalData, uploadedFile ? uploadedFile.name.replace(/\.\w+$/, "_cleaned.csv") : "cleaned_data.csv");
  }

  function handleReset() {
    setStep(0); setSelections({}); setPreviewData(null); setIssues(null);
    setDatasetId(null); setFinalData(null); setUploadedFile(null);
    setRulesFile(null); setKafkaStatus(null); setConsumerStatus(null);
    setBatches([]); setRefreshingBatches(false); setBatchesRefreshedAt(null);
    setSelectedBatch(null); setBatchPreview(null); setBatchMeta(null);
    setQualityScore(64);
    setQualityScoreAfter(null);
    setQualityReportBefore(null);
    setQualityReportAfter(null);
    setAutoAppliedCount(0);
    setError(null); setExpandedIdx(null);

    // Auto-fix UI defaults
    setAutoApplyUnreviewed(true);
    setIdleAutoFixSeconds(60);
    setIdleRemaining(null);
    setAutoFixPreview(null);
    setShowAutoFixModal(false);
    setAutoFixSuppressed(false);
    lastActivityRef.current = Date.now();
  }


  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div style={{ minHeight: "100vh", background: "#080b14", fontFamily: "'IBM Plex Mono','Courier New',monospace", color: "#e2e8f0" }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=Syne:wght@600;700;800&display=swap');
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: #0d1117; }
        ::-webkit-scrollbar-thumb { background: #2d3748; border-radius: 3px; }

        .btn-primary {
          background: linear-gradient(135deg,#6366f1,#8b5cf6); color:#fff; border:none;
          padding:10px 22px; border-radius:6px; cursor:pointer; font-family:inherit;
          font-size:13px; font-weight:500; letter-spacing:.5px; transition:all .2s;
        }
        .btn-primary:hover:not(:disabled) { transform:translateY(-1px); box-shadow:0 4px 20px rgba(99,102,241,.45); }
        .btn-primary:disabled { opacity:.45; cursor:not-allowed; }
        .btn-ghost {
          background:transparent; color:#94a3b8; border:1px solid #1e293b;
          padding:8px 16px; border-radius:6px; cursor:pointer; font-family:inherit;
          font-size:12px; transition:all .2s;
        }
        .btn-ghost:hover { border-color:#4f46e5; color:#a5b4fc; }
        .card { background:#0d1117; border:1px solid #1e293b; border-radius:10px; padding:24px; }
        .fade-in { animation:fadeIn .35s ease; }
        @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
        .spin-anim { animation:spin .8s linear infinite; display:inline-block; }
        @keyframes spin { to{transform:rotate(360deg)} }
        .issue-card { cursor:pointer; border-radius:8px; border:1px solid #1e293b; transition:all .2s; }
        .issue-card:hover { border-color:#374151 !important; }
        .fix-btn {
          border:1px solid #1e293b; border-radius:6px; padding:7px 13px;
          cursor:pointer; font-family:inherit; font-size:12px;
          transition:all .15s; background:transparent; color:#94a3b8;
        }
        .fix-btn.active { border-color:#6366f1; color:#a5b4fc; background:#1a1a3e; }
        .fix-btn:hover:not(.active) { border-color:#374151; color:#e2e8f0; }
        .fix-btn.danger { color:#ef4444; }
        .fix-btn.danger.active { border-color:#ef4444; background:#1f1010; color:#ef4444; }
        table { width:100%; border-collapse:collapse; font-size:12px; }
        th { color:#475569; font-weight:500; text-align:left; padding:8px 12px; border-bottom:1px solid #1e293b; letter-spacing:.5px; font-size:11px; }
        td { padding:8px 12px; border-bottom:1px solid #0f172a; }
        tr:last-child td { border-bottom:none; }
        .drop-zone { transition:border-color .2s, background .2s; }
        .drop-zone.dragging { border-color:#6366f1 !important; background:#0d1030 !important; }
        .progress-bar { height:3px; background:#1e293b; border-radius:2px; overflow:hidden; }
        .progress-fill { height:100%; background:linear-gradient(90deg,#6366f1,#8b5cf6); width:40%; animation:slide 1s ease-in-out infinite alternate; border-radius:2px; }
        @keyframes slide { from{transform:translateX(-100%)} to{transform:translateX(250%)} }
        .step-track { display:flex; align-items:center; gap:6px; }
        .step-dot { width:7px; height:7px; border-radius:50%; transition:background .3s; }
        .step-line { width:18px; height:1px; background:#1e293b; }
      `}</style>

      {/* ── Header ── */}
      <header style={{ background:"#0d1117", borderBottom:"1px solid #1e293b", padding:"13px 32px", display:"flex", alignItems:"center", justifyContent:"space-between", position:"sticky", top:0, zIndex:10 }}>
        <div style={{ display:"flex", alignItems:"center", gap:10 }}>
          <div style={{ width:28, height:28, background:"linear-gradient(135deg,#6366f1,#8b5cf6)", borderRadius:6, display:"flex", alignItems:"center", justifyContent:"center", fontSize:14 }}>⬡</div>
          <span style={{ fontFamily:"'Syne',sans-serif", fontWeight:800, fontSize:15, letterSpacing:.5 }}>STREAMCLEAN</span>
          <span style={{ color:"#2d3748", fontSize:11, marginLeft:2 }}>/ structured streaming quality</span>
          {datasetId && datasetId !== "demo" && (
            <span style={{ fontSize:10, background:"#1a3a1a", color:"#6ee7b7", padding:"2px 8px", borderRadius:4, letterSpacing:.5 }}>
              LIVE · {datasetId}
            </span>
          )}
        </div>
        <div className="step-track">
          {STEPS.map((s, i) => (
            <div key={s} style={{ display:"flex", alignItems:"center", gap:6 }}>
              {i > 0 && <div className="step-line" />}
              <div style={{ display:"flex", alignItems:"center", gap:5 }}>
                <div className="step-dot" style={{ background: step >= i ? "#6366f1" : "#1e293b" }} />
                <span style={{ fontSize:10, color: step >= i ? "#a5b4fc" : "#374151", letterSpacing:1 }}>{s}</span>
              </div>
            </div>
          ))}
        </div>
      </header>

      <main style={{ padding:"32px", maxWidth:1200, margin:"0 auto" }}>

        {/* ── Error banner ── */}
        {error && (
          <div style={{ marginBottom:20, padding:"10px 16px", background:"#1f0f0f", border:"1px solid #ef444455", borderRadius:8, fontSize:12, color:"#f87171", display:"flex", justifyContent:"space-between" }}>
            <span>⚠ {error}</span>
            <button onClick={() => setError(null)} style={{ background:"none", border:"none", color:"#f87171", cursor:"pointer" }}>✕</button>
          </div>
        )}

        {/* Auto-fix preview modal (Approve / Rollback) */}
        {showAutoFixModal && autoFixPreview && (
          <div
            style={{
              position: "fixed",
              inset: 0,
              background: "rgba(0,0,0,.65)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: 18,
              zIndex: 50,
            }}
            onClick={() => {
              // Clicking backdrop does nothing; user must choose Approve/Rollback
            }}
          >
            <div
              className="card"
              style={{ maxWidth: 720, width: "100%", borderColor: "#334155", padding: 22 }}
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12 }}>
                <div>
                  <div style={{ fontSize: 10, color: "#475569", letterSpacing: 1 }}>AUTO-FIX PREVIEW</div>
                  <div style={{ fontFamily: "'Syne',sans-serif", fontWeight: 800, fontSize: 20, marginTop: 6 }}>
                    ⏱ No activity detected — suggested fixes ready
                  </div>
                  <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 8, lineHeight: 1.7 }}>
                    We didn’t detect user activity for <span style={{ color: "#fbbf24" }}>{idleAutoFixSeconds}s</span> and no fixes were selected.
                    A <span style={{ color: "#a5b4fc" }}>non-destructive preview</span> was generated.
                    Choose <b>Approve</b> to apply, or <b>Rollback</b> to discard and review manually.
                  </div>
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, marginTop: 16 }}>
                <div style={{ border: "1px solid #1e293b", borderRadius: 10, padding: 12 }}>
                  <div style={{ fontSize: 10, color: "#475569", letterSpacing: 1 }}>BEFORE</div>
                  <div style={{ fontSize: 22, fontFamily: "'Syne',sans-serif", fontWeight: 800, marginTop: 6 }}>
                    {Number.isFinite(Number(autoFixPreview.quality_score_before)) ? Number(autoFixPreview.quality_score_before).toFixed(1) + "%" : "--"}
                  </div>
                  <div style={{ fontSize: 11, color: "#64748b", marginTop: 4 }}>quality score</div>
                </div>
                <div style={{ border: "1px solid #1e293b", borderRadius: 10, padding: 12 }}>
                  <div style={{ fontSize: 10, color: "#475569", letterSpacing: 1 }}>AFTER (PREVIEW)</div>
                  <div style={{ fontSize: 22, fontFamily: "'Syne',sans-serif", fontWeight: 800, marginTop: 6, color: "#6ee7b7" }}>
                    {Number.isFinite(Number(autoFixPreview.quality_score_after)) ? Number(autoFixPreview.quality_score_after).toFixed(1) + "%" : "--"}
                  </div>
                  <div style={{ fontSize: 11, color: "#64748b", marginTop: 4 }}>quality score</div>
                </div>
                <div style={{ border: "1px solid #1e293b", borderRadius: 10, padding: 12 }}>
                  <div style={{ fontSize: 10, color: "#475569", letterSpacing: 1 }}>AUTO FIXES</div>
                  <div style={{ fontSize: 22, fontFamily: "'Syne',sans-serif", fontWeight: 800, marginTop: 6, color: "#fbbf24" }}>
                    {autoFixPreview.auto_applied_count ?? 0}
                  </div>
                  <div style={{ fontSize: 11, color: "#64748b", marginTop: 4 }}>cells / rows</div>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "flex-end", gap: 10, marginTop: 18, flexWrap: "wrap" }}>
                <button
                  className="btn-ghost"
                  onClick={() => {
                    setShowAutoFixModal(false);
                    setAutoFixPreview(null);
                    // Keep suppression ON so it doesn't auto-trigger again immediately
                    setAutoFixSuppressed(true);
                    setIdleRemaining(null);
                    lastActivityRef.current = Date.now();
                  }}
                >
                  ↩ Rollback (discard preview)
                </button>
                <button
                  className="btn-primary"
                  onClick={handleApplyFixes}
                  disabled={processing}
                  title="Apply the previewed fixes (will commit changes)"
                >
                  {processing ? <span className="spin-anim">◌</span> : "✅ Approve & Apply"}
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ══════════════ STEP 0 — UPLOAD ══════════════ */}
        {step === 0 && (
          <div className="fade-in" style={{ display:"grid", gridTemplateColumns:"1fr 1fr", gap:28 }}>
            <div>
              <div style={{ fontSize:10, color:"#475569", letterSpacing:2, marginBottom:12 }}>STRUCTURED DATA PIPELINE</div>
              <h1 style={{ fontFamily:"'Syne',sans-serif", fontWeight:800, fontSize:34, lineHeight:1.15, marginBottom:14 }}>
                Structured Data<br />
                <span style={{ color:"#6366f1" }}>Cleaning Tool</span>
              </h1>
              <p style={{ color:"#64748b", fontSize:13, lineHeight:1.85, marginBottom:32, maxWidth:420 }}>
                Upload your dataset. The ML pipeline connects to your FastAPI backend to detect anomalies, missing values, and rule violations — then suggests fixes with XAI explanations.
              </p>
              <div style={{ display:"flex", flexDirection:"column", gap:14 }}>
                {[
                  ["🔍", "Issue Detection",    "Missing values, outliers & constraint violations",        "/processing"],
                  ["🤖", "ML-Powered Fixes",   "Random Forest with SHAP + LIME explanations",            "/fixes"],
                  ["📡", "Kafka Streaming",    "Stream cleaned batches in real-time",                    "/kafka"],
                  ["📋", "Rule Engine",        "Upload business rules as PDF / CSV",                     "/rules"],
                ].map(([icon, title, desc, route]) => (
                  <div key={title} style={{ display:"flex", gap:12, alignItems:"flex-start" }}>
                    <span style={{ fontSize:16, marginTop:1 }}>{icon}</span>
                    <div>
                      <div style={{ fontSize:13, fontWeight:600, color:"#e2e8f0" }}>{title}</div>
                      <div style={{ fontSize:11, color:"#475569" }}>{desc} <span style={{ color:"#374151" }}>→ {route}</span></div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ display:"flex", flexDirection:"column", gap:14 }}>
              {/* Drop zone */}
              <div
                className={`card drop-zone ${isDragging ? "dragging" : ""}`}
                style={{ flex:1, border:"2px dashed #1e293b", textAlign:"center", cursor:"pointer", minHeight:180, display:"flex", flexDirection:"column", alignItems:"center", justifyContent:"center", gap:10 }}
                onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <input ref={fileInputRef} type="file" accept=".csv,.xlsx,.xls" style={{ display:"none" }} onChange={e => handleFileSelected(e.target.files[0])} />
                <div style={{ fontSize:34 }}>📂</div>
                <div style={{ fontWeight:600, fontSize:14 }}>Drop your dataset here</div>
                <div style={{ fontSize:12, color:"#475569" }}>CSV, XLSX, XLS — or click to browse</div>
                {uploadedFile && <div style={{ fontSize:11, color:"#6ee7b7" }}>✓ {uploadedFile.name}</div>}
                <div style={{ display:"flex", gap:10, marginTop:4 }}>
                  <button
                    className="btn-primary"
                    disabled={processing}
                    onClick={e => { e.stopPropagation(); fileInputRef.current?.click(); }}
                  >
                    {processing ? <span className="spin-anim">◌</span> : "Browse File →"}
                  </button>
                  <button
                    className="btn-ghost"
                    onClick={e => { e.stopPropagation(); handleLoadDemo(); }}
                  >
                    Load Demo
                  </button>
                </div>
              </div>

              {/* Rules */}
              <div className="card" style={{ border:"2px dashed #1e293b" }}>
                <div style={{ fontSize:11, color:"#475569", letterSpacing:1, marginBottom:8 }}>RULES DOCUMENT — OPTIONAL</div>
                <div style={{ fontSize:12, color:"#64748b", marginBottom:10 }}>
                  Attach a PDF, CSV, or TXT with business validation rules → <span style={{ color:"#374151" }}>/rules</span>
                </div>
                {rulesFile
                  ? <div style={{ fontSize:12, color:"#6ee7b7" }}>✓ {rulesFile.name} attached</div>
                  : (
                    <button className="btn-ghost" style={{ width:"100%" }} onClick={() => rulesInputRef.current?.click()}>
                      + Attach Rules File
                    </button>
                  )
                }
                <input ref={rulesInputRef} type="file" accept=".pdf,.csv,.txt" style={{ display:"none" }} onChange={e => handleRulesAttach(e.target.files[0])} />
              </div>
            </div>
          </div>
        )}

        {/* ══════════════ STEP 1 — PREVIEW ══════════════ */}
        {step === 1 && (
          <div className="fade-in">
            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"flex-start", marginBottom:24 }}>
              <div>
                <div style={{ fontSize:11, color:"#475569", letterSpacing:1, marginBottom:6 }}>DATASET PREVIEW</div>
                <h2 style={{ fontFamily:"'Syne',sans-serif", fontWeight:700, fontSize:22 }}>
                  {uploadedFile?.name || "Uploaded dataset"}
                </h2>
                <div style={{ fontSize:12, color:"#64748b", marginTop:4 }}>
                  {(batchMeta?.shape?.rows ?? activeData.length)} rows · {(batchMeta?.shape?.columns ?? Object.keys(activeData[0]).length)} columns
                  {uploadedFile && ` · ${(uploadedFile.size / 1024).toFixed(1)} KB`}
                  {datasetId && datasetId !== "demo" && <span style={{ color:"#6ee7b7", marginLeft:8 }}>id: {datasetId}</span>}
                </div>
              </div>
              <button className="btn-primary" onClick={handleDetect} disabled={processing}>
                {processing ? (
                  <span style={{ display:"flex", alignItems:"center", gap:6 }}>
                    <span className="spin-anim">◌</span> Analyzing…
                  </span>
                ) : (selectedBatch ? "🔍 Detect Issues (Batch) →" : "🔍 Detect Issues →")}
              </button>
            </div>

            
            {/* Kafka real-time batches */}
            {datasetId && datasetId !== "demo" && (
              <div className="card" style={{ marginBottom:18 }}>
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", flexWrap:"wrap", gap:10 }}>
                  <div>
                    <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginBottom:6 }}>REAL-TIME BATCHES (KAFKA)</div>
                    <div style={{ fontSize:12, color:"#94a3b8" }}>
                      1) Start consumer → 2) Send dataset to Kafka → 3) Refresh & select a batch → 4) Detect issues
                    </div>
                  </div>
                  <div style={{ display:"flex", gap:10, flexWrap:"wrap" }}>
                    <button className="btn-ghost" onClick={handleStartConsumer} disabled={consumerStatus === "starting"}>
                      {consumerStatus === "running" ? "✓ Consumer running" : consumerStatus === "starting" ? "Starting…" : consumerStatus === "error" ? "⚠ Consumer error" : "▶ Start consumer"}
                    </button>
                    <button className="btn-ghost" onClick={handleKafka} disabled={kafkaStatus === "sending"}>
                      {kafkaStatus === "sent" ? "✓ Sent to Kafka" : kafkaStatus === "sending" ? "Sending…" : kafkaStatus === "error" ? "⚠ Kafka Error" : "📡 Send dataset to Kafka"}
                    </button>
                    <button className="btn-ghost" onClick={handleRefreshBatches} disabled={refreshingBatches}>
                      {refreshingBatches ? "Refreshing…" : "↻ Refresh batches"}
                    </button>
                  </div>
                </div>

                <div style={{ display:"flex", alignItems:"center", gap:12, marginTop:14, flexWrap:"wrap" }}>
                  <div style={{ fontSize:11, color:"#64748b" }}>Select batch:</div>
                  {batchesRefreshedAt && (
                    <div style={{ fontSize:11, color:"#64748b" }}>
                      Updated {batchesRefreshedAt.toLocaleTimeString()}
                    </div>
                  )}
                  <select
                    value={selectedBatch || ""}
                    onChange={(e) => handleSelectBatch(e.target.value)}
                    style={{
                      padding:"10px 12px",
                      background:"#0b1020",
                      color:"#e2e8f0",
                      border:"1px solid #1e293b",
                      borderRadius:8,
                      minWidth:220
                    }}
                  >
                    <option value="">(process full dataset)</option>
                    {(batches || []).map((b) => (
                      <option key={b} value={b}>{b}</option>
                    ))}
                  </select>

                  {selectedBatch && batchMeta?.shape && (
                    <div style={{ fontSize:11, color:"#94a3b8" }}>
                      Loaded <span style={{ color:"#e2e8f0" }}>{selectedBatch}</span> · {batchMeta.shape.rows} rows · {batchMeta.shape.columns} cols
                    </div>
                  )}
                </div>
              </div>
            )}
<div className="card" style={{ overflowX:"auto" }}>
              <table>
                <thead>
                  <tr>{Object.keys(activeData[0]).map(k => <th key={k}>{k.toUpperCase()}</th>)}</tr>
                </thead>
                <tbody>
                  {activeData.map((row, i) => (
                    <tr key={i} style={{ background: i % 2 === 0 ? "transparent" : "#080b14" }}>
                      {Object.values(row).map((v, j) => (
                        <td key={j}>
                          {v === null
                            ? <span style={{ color:"#ef4444", fontSize:11 }}>NULL</span>
                            : v === ""
                            ? <span style={{ color:"#ef4444", fontSize:11 }}>EMPTY</span>
                            : <span style={{ color:"#e2e8f0" }}>{String(v)}</span>
                          }
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {processing && (
              <div style={{ textAlign:"center", marginTop:28, color:"#64748b" }}>
                <div style={{ fontSize:12, marginBottom:10 }}>Running ML pipeline via POST /processing…</div>
                <div className="progress-bar"><div className="progress-fill" /></div>
              </div>
            )}
          </div>
        )}

        {/* ══════════════ STEP 3 — REVIEW ══════════════ */}
        {step === 3 && (
          <div className="fade-in">
            {/* Stats row */}
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr 1fr auto", gap:14, marginBottom:26 }}>
              {[
                ["TOTAL",    activeIssues.length,                                        "#6366f1"],
                ["MISSING",  activeIssues.filter(i => i.issueType === "missing").length, "#f59e0b"],
                ["OUTLIERS", activeIssues.filter(i => i.issueType === "outlier").length, "#ef4444"],
                ["INVALID",  activeIssues.filter(i => i.issueType === "invalid").length, "#a855f7"],
              ].map(([label, val, color]) => (
                <div key={label} className="card" style={{ textAlign:"center", borderColor: color + "33" }}>
                  <div style={{ fontSize:26, fontFamily:"'Syne',sans-serif", fontWeight:800, color }}>{val}</div>
                  <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginTop:4 }}>{label}</div>
                </div>
              ))}
              {/* Quality arc */}
              <div className="card" style={{ display:"flex", alignItems:"center", gap:14, paddingLeft:20, paddingRight:20 }}>
                <svg width="58" height="58" viewBox="0 0 60 60">
                  <circle cx="30" cy="30" r="24" fill="none" stroke="#1e293b" strokeWidth="5" />
                  <circle cx="30" cy="30" r="24" fill="none" stroke="#f59e0b" strokeWidth="5"
                    strokeDasharray={`${2 * Math.PI * 24}`}
                    strokeDashoffset={`${2 * Math.PI * 24 * (1 - qualityScore / 100)}`}
                    strokeLinecap="round" transform="rotate(-90 30 30)"
                    style={{ transition:"stroke-dashoffset 1s ease" }}
                  />
                  <text x="30" y="35" textAnchor="middle" fill="#f59e0b" fontSize="12" fontFamily="IBM Plex Mono" fontWeight="600">
                    {qualityScore}%
                  </text>
                </svg>
                <div>
                  <div style={{ fontSize:10, color:"#475569", letterSpacing:1 }}>QUALITY</div>
                  <div style={{ fontSize:12, color:"#e2e8f0", fontWeight:600 }}>Score</div>
                </div>
              </div>
            </div>

            {/* Quality breakdown (computed from detected issues)
                total_score = completeness_score + validity_score + consistency_score */}
            {qualityReportBefore && (
              <div className="card" style={{ marginBottom:18, padding:18 }}>
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"baseline", gap:10, flexWrap:"wrap" }}>
                  <div style={{ fontSize:10, color:"#475569", letterSpacing:1 }}>
                    QUALITY BREAKDOWN (from detected issues)
                  </div>
                  <div style={{ fontSize:11, color:"#94a3b8" }}>
                    total = completeness + validity + consistency
                  </div>
                </div>

                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:12, marginTop:12 }}>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Completeness</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>
                      {qualityReportBefore?.completeness?.score}/40 · missing {qualityReportBefore?.completeness?.missing_count}
                    </div>
                  </div>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Validity</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>
                      {qualityReportBefore?.validity?.score}/40 · outlier/invalid {qualityReportBefore?.validity?.outlier_count}
                    </div>
                  </div>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Consistency</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>
                      {qualityReportBefore?.consistency?.score}/20 · dup rows {qualityReportBefore?.consistency?.duplicate_rows}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* Auto-fix controls */}
            <div className="card" style={{ marginBottom:18, padding:18 }}>
              <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", gap:12, flexWrap:"wrap" }}>
                <div>
                  <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginBottom:6 }}>
                    AUTO-FIX OPTIONS
                  </div>
                  <label style={{ display:"flex", gap:10, alignItems:"center", cursor:"pointer", userSelect:"none" }}>
                    <input
                      type="checkbox"
                      checked={autoApplyUnreviewed}
                      onChange={(e) => {
                        const v = e.target.checked;
                        setAutoApplyUnreviewed(v);
                        // If disabled, also dismiss/stop any pending preview logic.
                        if (!v) {
                          setShowAutoFixModal(false);
                          setAutoFixPreview(null);
                          setAutoFixSuppressed(false);
                          setIdleRemaining(null);
                        } else {
                          // reset timer baseline
                          setAutoFixSuppressed(false);
                          lastActivityRef.current = Date.now();
                        }
                      }}
                      style={{ width:16, height:16 }}
                    />
                    <span style={{ fontSize:12, color:"#e2e8f0", fontWeight:600 }}>
                      Auto-apply ML fixes for unreviewed issues
                    </span>
                  </label>
                  <div style={{ fontSize:11, color:"#64748b", marginTop:6, lineHeight:1.6 }}>
                    When enabled, if you don’t choose a fix for an issue, the backend falls back to:
                    <span style={{ color:"#a5b4fc" }}> ML suggestion</span> → cap → first alternative.
                  </div>
                </div>

                <div style={{ display:"flex", flexDirection:"column", gap:8, minWidth:260 }}>
                  <div style={{ display:"flex", alignItems:"center", justifyContent:"space-between", gap:10 }}>
                    <span style={{ fontSize:11, color:"#94a3b8" }}>Idle auto-fix preview</span>
                    <div style={{ display:"flex", alignItems:"center", gap:8 }}>
                      <input
                        type="number"
                        min={10}
                        max={600}
                        step={5}
                        value={idleAutoFixSeconds}
                        disabled={!autoApplyUnreviewed}
                        onChange={(e) => {
                          const n = Math.max(10, Math.min(600, Number(e.target.value || 60)));
                          setIdleAutoFixSeconds(n);
                          lastActivityRef.current = Date.now();
                          setAutoFixSuppressed(false);
                        }}
                        style={{ width:90, background:"#080b14", border:"1px solid #1e293b", borderRadius:6, padding:"6px 8px", color:"#e2e8f0", fontFamily:"inherit", fontSize:12 }}
                        title="Seconds of inactivity before generating an auto-fix preview"
                      />
                      <span style={{ fontSize:11, color:"#475569" }}>seconds</span>
                    </div>
                  </div>

                  <div style={{ display:"flex", gap:10, justifyContent:"flex-end", flexWrap:"wrap" }}>
                    {autoFixSuppressed && autoApplyUnreviewed && Object.keys(selections).length === 0 && (
                      <button
                        className="btn-ghost"
                        onClick={() => {
                          setAutoFixSuppressed(false);
                          lastActivityRef.current = Date.now();
                        }}
                      >Re-enable auto preview</button>
                    )}

                    <button
                      className="btn-ghost"
                      disabled={!autoApplyUnreviewed || processing}
                      onClick={() => {
                        setAutoFixSuppressed(false);
                        lastActivityRef.current = Date.now();
                        runAutoFixPreview("manual");
                      }}
                      title="Generate an auto-fix preview (won't commit until you approve)"
                    >Preview auto-fix</button>
                  </div>

                  {autoApplyUnreviewed && Object.keys(selections).length === 0 && idleRemaining != null && !autoFixSuppressed && !showAutoFixModal && (
                    <div style={{ fontSize:11, color:"#475569", textAlign:"right" }}>
                      ⏱ Auto-fix preview in <span style={{ color:"#fbbf24" }}>{idleRemaining}s</span> (no activity detected)
                    </div>
                  )}
                </div>
              </div>
            </div>

            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:14 }}>
              <div style={{ fontSize:11, color:"#475569", letterSpacing:1 }}>ISSUES & SUGGESTED FIXES</div>
              <div style={{ fontSize:11, color:"#475569" }}>{Object.keys(selections).length} / {activeIssues.length} reviewed</div>
            </div>

            {/* Issue list */}
            <div style={{ display:"flex", flexDirection:"column", gap:8, marginBottom:24 }}>
              {activeIssues.map((issue, idx) => {
                const colors  = TYPE_COLORS[issue.issueType] || TYPE_COLORS.missing;
                const sel     = getSelection(issue);
                const isOpen  = expandedIdx === idx;

                return (
                  <div key={idx} className="issue-card"
                    style={{ border:`1px solid ${isOpen ? colors.border + "55" : "#1e293b"}`, background: isOpen ? "#0d1117" : "#080b14" }}>
                    {/* Row header */}
                    <div
                      style={{ padding:"13px 18px", display:"grid", gridTemplateColumns:"80px 130px 1fr auto auto", gap:14, alignItems:"center", cursor:"pointer" }}
                      onClick={() => setExpandedIdx(isOpen ? null : idx)}
                    >
                      <span style={{ fontSize:10, background: colors.badge, color: colors.label, padding:"3px 8px", borderRadius:4, letterSpacing:1, fontWeight:600, textAlign:"center" }}>
                        {String(issue.issueType ?? "").toUpperCase()}
                      </span>
                      <span style={{ fontSize:12, color:"#94a3b8" }}>
                        row {issue.row} · <span style={{ color:"#e2e8f0" }}>{issue.column}</span>
                      </span>
                      <span style={{ fontSize:12, color:"#475569" }}>
                        current:{" "}
                        <span style={{ color:"#f87171" }}>
                          {issue.currentValue === null ? "NULL" : issue.currentValue === "" ? "EMPTY" : String(issue.currentValue)}
                        </span>
                        {issue.mlSuggestion !== null && (
                          <> → ml: <span style={{ color:"#6ee7b7" }}>{String(issue.mlSuggestion)}</span></>
                        )}
                      </span>
                      {sel !== undefined && <span style={{ fontSize:10, color:"#6ee7b7", letterSpacing:1 }}>✓ SET</span>}
                      <span style={{ color:"#374151", fontSize:11 }}>{isOpen ? "▲" : "▼"}</span>
                    </div>

                    {/* Expanded panel */}
                    {isOpen && (
                      <div className="fade-in" style={{ padding:"0 18px 18px", borderTop:"1px solid #1e293b" }}>
                        {/* XAI */}
                        <div style={{ margin:"14px 0", padding:"10px 14px", background:"#0a0f1a", borderRadius:6, borderLeft:`3px solid ${colors.border}` }}>
                          <div style={{ fontSize:10, color: colors.label, letterSpacing:1, marginBottom:5 }}>🧠 XAI EXPLANATION</div>
                          <div style={{ fontSize:12, color:"#94a3b8", lineHeight:1.75 }}>{issue.xaiExplanation}</div>
                        </div>
                        {/* Fix options */}
                        <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginBottom:10 }}>SELECT A FIX</div>
                        <div style={{ display:"flex", flexWrap:"wrap", gap:8 }}>
                          {issue.mlSuggestion !== null && (
                            <button
                              className={`fix-btn ${sel === issue.mlSuggestion ? "active" : ""}`}
                              onClick={() => setSelections(s => ({ ...s, [selKey(issue.row, issue.column)]: issue.mlSuggestion }))}
                            >🤖 ML: <strong>{String(issue.mlSuggestion)}</strong></button>
                          )}
                          {issue.capSuggestion !== null && (
                            <button
                              className={`fix-btn ${sel === issue.capSuggestion ? "active" : ""}`}
                              onClick={() => setSelections(s => ({ ...s, [selKey(issue.row, issue.column)]: issue.capSuggestion }))}
                            >📌 Cap: <strong>{String(issue.capSuggestion)}</strong></button>
                          )}
                          {issue.alternatives.map((alt, ai) => {
                            const method =
                              typeof alt === "object" && alt !== null
                                ? (alt.method || "alternative")
                                : "alternative";

                            const rawValue =
                              typeof alt === "object" && alt !== null
                                ? (alt.value ?? JSON.stringify(alt))
                                : alt;

                            const formattedValue =
                              (typeof rawValue === "number" && ["mean","median","q25","q75"].includes(String(method).toLowerCase()))
                                ? rawValue.toFixed(1)
                                : String(rawValue);

                            const isActive = sel === rawValue;

                            return (
                              <button
                                key={ai}
                                className={`fix-btn ${isActive ? "active" : ""}`}
                                onClick={() =>
                                  setSelections(s => ({
                                    ...s,
                                    [selKey(issue.row, issue.column)]: rawValue
                                  }))
                                }
                              >
                                ≈ <strong>{`${String(method).toLowerCase()} - ${formattedValue}`}</strong>
                                {alt?.confidence && (
                                  <span style={{ marginLeft: 6, opacity: 0.6 }}>
                                    ({Math.round(alt.confidence * 100)}%)
                                  </span>
                                )}
                              </button>
                            );
                          })}
                          <button
                            className={`fix-btn ${sel === "KEEP" ? "active" : ""}`}
                            onClick={() => setSelections(s => ({ ...s, [selKey(issue.row, issue.column)]: "KEEP" }))}
                            title="Do not change this cell (useful when auto-fix is enabled)"
                          >⏸ Keep</button>
                          <button
                            className={`fix-btn danger ${sel === "DELETE" ? "active" : ""}`}
                            onClick={() => setSelections(s => ({ ...s, [selKey(issue.row, issue.column)]: "DELETE" }))}
                          >🗑 Delete row</button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center" }}>
              <button className="btn-ghost" onClick={() => setStep(1)}>← Back to Preview</button>
              <button className="btn-primary" onClick={handleApplyFixes} disabled={processing}>
                {processing
                  ? <span className="spin-anim">◌</span>
                  : `Apply ${Object.keys(selections).length} Fix${Object.keys(selections).length !== 1 ? "es" : ""} →`
                }
              </button>
            </div>
          </div>
        )}

        {/* ══════════════ STEP 4 — EXPORT ══════════════ */}
        {step === 4 && finalData && (
          <div className="fade-in">
            <div style={{ textAlign:"center", marginBottom:32 }}>
              <div style={{ fontSize:46, marginBottom:14 }}>✅</div>
              <h2 style={{ fontFamily:"'Syne',sans-serif", fontWeight:800, fontSize:26, marginBottom:8 }}>Data Cleaned Successfully</h2>
              <div style={{ color:"#64748b", fontSize:13 }}>
                Applied {Object.keys(selections).length} manual fix{Object.keys(selections).length !== 1 ? "es" : ""}
                {autoAppliedCount ? ` + ${autoAppliedCount} auto-applied fix${autoAppliedCount !== 1 ? "es" : ""}` : ""}
                {" "}via POST /fixes
              </div>
            </div>

            {/* Summary cards */}
            <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:14, marginBottom:26 }}>
              {[
                [
                  "QUALITY SCORE",
                  scoreAfter != null ? `${scoreAfter.toFixed(1)}%` : "--",
                  (qualityReportAfter?.color || "#6ee7b7"),
                  scoreDelta != null && scoreBefore != null && scoreAfter != null
                    ? `${scoreDelta >= 0 ? "▲" : "▼"} ${Math.abs(scoreDelta).toFixed(1)} (from ${scoreBefore.toFixed(1)} → ${scoreAfter.toFixed(1)})${qualityReportAfter?.grade ? ` · ${qualityReportAfter.grade}` : ""}`
                    : (qualityReportAfter?.grade || "computed as completeness + validity + consistency"),
                ],
                ["MANUALLY FIXED", Object.keys(selections).length,                  "#a5b4fc", "your selections"],
                ["AUTO-APPLIED",   autoAppliedCount || 0,                           "#fbbf24", "ML / rule defaults"],
              ].map(([label, val, color, sub]) => (
                <div key={label} className="card" style={{ textAlign:"center" }}>
                  <div style={{ fontSize:30, fontFamily:"'Syne',sans-serif", fontWeight:800, color }}>{val}</div>
                  <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginTop:5 }}>{label}</div>
                  <div style={{ fontSize:11, color:"#374151", marginTop:4 }}>{sub}</div>
                </div>
              ))}
            </div>

            {qualityReportAfter && (
              <div className="card" style={{ marginBottom:22, padding:18, borderColor:"#1e293b" }}>
                <div style={{ fontSize:10, color:"#475569", letterSpacing:1, marginBottom:10 }}>
                  QUALITY AFTER FIXES
                </div>
                <div style={{ display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:12 }}>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Completeness</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>{qualityReportAfter?.completeness?.score}/40</div>
                  </div>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Validity</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>{qualityReportAfter?.validity?.score}/40</div>
                  </div>
                  <div style={{ border:"1px solid #1e293b", borderRadius:8, padding:12 }}>
                    <div style={{ fontSize:11, color:"#e2e8f0", fontWeight:600 }}>Consistency</div>
                    <div style={{ fontSize:12, color:"#94a3b8", marginTop:4 }}>{qualityReportAfter?.consistency?.score}/20</div>
                  </div>
                </div>
              </div>
            )}

            {/* Cleaned table */}
            <div className="card" style={{ overflowX:"auto", marginBottom:22 }}>
              <div style={{ fontSize:11, color:"#475569", letterSpacing:1, marginBottom:14 }}>CLEANED DATASET</div>
              <table>
                <thead><tr>{Object.keys(finalData[0]).map(k => <th key={k}>{k.toUpperCase()}</th>)}</tr></thead>
                <tbody>
                  {finalData.map((row, i) => (
                    <tr key={i} style={{ background: i % 2 === 0 ? "transparent" : "#080b14" }}>
                      {Object.values(row).map((v, j) => (
                        <td key={j} style={{ color: v === null ? "#ef4444" : "#e2e8f0" }}>
                          {v === null ? <span style={{ color:"#ef4444" }}>NULL</span> : String(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Action buttons */}
            <div style={{ display:"flex", gap:12, justifyContent:"center", flexWrap:"wrap" }}>
              <button className="btn-primary" onClick={handleExportCSV}>
                ⬇ Export CSV
              </button>

              {selectedBatch && datasetId && datasetId !== "demo" && (
                <button
                  className="btn-primary"
                  style={{ background: "linear-gradient(135deg,#0e7490,#06b6d4)" }}
                  onClick={handleProcessNextBatch}
                  disabled={processing}
                  title="Load the next Kafka batch and run issue detection"
                >
                  {processing ? <span className="spin-anim">◌</span> : "➡ Process Next Batch"}
                </button>
              )}

              <button className="btn-ghost" onClick={handleReset}>Start New</button>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
