import { useCallback, useEffect, useRef, useState } from "react";
import { supabase } from "./supabaseClient";

interface Box {
  label: string;
  confidence: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

interface PrecisionMetrics {
  p50_ms: number;
  p95_ms?: number;
  fps: number;
  memory_kb?: number;
}

interface BenchmarkStats {
  memory_reduction_pct: number;
  top1_agreement_pct: number;
  fp32: PrecisionMetrics;
  int8: PrecisionMetrics;
}

interface DriftEntry {
  id: number;
  kind: "supabase" | "live" | "demo";
  alert: boolean;
  text: string;
}

type ThemeMode = "dark" | "light";

const THEME_STORAGE_KEY = "edge-vision-theme-v1";
const LOGICAL_CANVAS_W = 420;
const LOGICAL_CANVAS_H = 200;
const FALLBACK_BENCHMARK: BenchmarkStats = {
  memory_reduction_pct: 75,
  top1_agreement_pct: 99.1,
  fp32: { p50_ms: 38.6, p95_ms: 46.2, fps: 26, memory_kb: 3.0 },
  int8: { p50_ms: 14.2, p95_ms: 17.8, fps: 70, memory_kb: 0.75 },
};

const INITIAL_BOXES: Box[] = [
  { label: "PCB_CHIP", confidence: 0.96, x: 48, y: 45, w: 120, h: 90 },
  { label: "SOLDER_JOINT", confidence: 0.91, x: 240, y: 100, w: 140, h: 82 },
];

function getSystemTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "dark";
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Storage access unavailable
  }
  return getSystemTheme();
}

function applyThemeToDocument(mode: ThemeMode | null) {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (mode === "light" || mode === "dark") {
    document.documentElement.dataset.theme = mode;
    if (meta) meta.content = mode;
  } else {
    delete document.documentElement.dataset.theme;
    if (meta) meta.content = "light dark";
  }
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamTimerRef = useRef<number | null>(null);
  const entryIdRef = useRef(1);

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [precision, setPrecision] = useState<"int8" | "fp32">("int8");
  const [boxes, setBoxes] = useState<Box[]>(INITIAL_BOXES);
  const [fps, setFps] = useState(70);
  const [psi, setPsi] = useState(0.08);
  const [driftAlert, setDriftAlert] = useState(false);
  const [bench, setBench] = useState<BenchmarkStats | null>(null);
  const [benchSource, setBenchSource] = useState<"live" | "demo">("demo");
  const [driftLog, setDriftLog] = useState<DriftEntry[]>([]);
  const [dataSource, setDataSource] = useState("Standalone demo mode (Supabase fallback active)");
  const [wsActive, setWsActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState("Ready for inference frames.");

  const appendLog = useCallback((entry: Omit<DriftEntry, "id">) => {
    const id = entryIdRef.current++;
    setDriftLog((prev) => [{ id, ...entry }, ...prev]);
  }, []);

  const loadBenchmark = useCallback(async () => {
    try {
      const r = await fetch("/api/v1/benchmark");
      if (r.ok) {
        const d = await r.json();
        if (d) {
          setBench(d);
          setBenchSource("live");
          setDataSource("Connected to FastAPI backend on :8000");
          setStatusMessage("Benchmark refreshed from live profiler.");
          return;
        }
      }
    } catch {
      // Standalone GitHub Pages / Capacitor demo mode
    }
    setBench(FALLBACK_BENCHMARK);
    setBenchSource("demo");
    setDataSource("Standalone demo mode (Supabase fallback active)");
    setStatusMessage("Loaded reference FP32 vs. INT8 benchmark profile.");
  }, []);

  // Keep theme in sync with other tabs and OS preference when no override is stored
  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: light)");
    const handleMediaChange = () => {
      try {
        const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
        if (saved !== "light" && saved !== "dark") {
          setTheme(getSystemTheme());
        }
      } catch {
        setTheme(getSystemTheme());
      }
    };
    const handleStorage = (event: StorageEvent) => {
      if (event.key !== THEME_STORAGE_KEY) return;
      if (event.newValue === "light" || event.newValue === "dark") {
        applyThemeToDocument(event.newValue);
        setTheme(event.newValue);
      } else {
        applyThemeToDocument(null);
        setTheme(getSystemTheme());
      }
    };
    media.addEventListener("change", handleMediaChange);
    window.addEventListener("storage", handleStorage);
    return () => {
      media.removeEventListener("change", handleMediaChange);
      window.removeEventListener("storage", handleStorage);
    };
  }, []);

  const toggleTheme = () => {
    const target: ThemeMode = theme === "dark" ? "light" : "dark";
    const system = getSystemTheme();
    try {
      if (target === system) {
        window.localStorage.removeItem(THEME_STORAGE_KEY);
        applyThemeToDocument(null);
      } else {
        window.localStorage.setItem(THEME_STORAGE_KEY, target);
        applyThemeToDocument(target);
      }
    } catch {
      applyThemeToDocument(target);
    }
    setTheme(target);
  };

  // Initial benchmark + Supabase history read
  useEffect(() => {
    void loadBenchmark();

    supabase
      .from("edge_vision_events")
      .select("precision_mode,fps,psi_score,drift_detected,created_at")
      .order("id", { ascending: false })
      .limit(3)
      .then(({ data }) => {
        if (data?.length) {
          setDriftLog(
            data.map((ev) => ({
              id: entryIdRef.current++,
              kind: "supabase",
              alert: Boolean(ev.drift_detected),
              text: `[supabase] ${String(ev.precision_mode).toUpperCase()} | FPS=${ev.fps} | PSI=${ev.psi_score} | drift=${ev.drift_detected}`,
            })),
          );
        }
      })
      .then(undefined, () => {
        // Ignore offline Supabase fetch failures gracefully
      });
  }, [loadBenchmark]);

  // Cleanup WebSocket or demo stream timer on unmount
  useEffect(() => {
    return () => {
      if (streamTimerRef.current !== null) {
        window.clearInterval(streamTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  // Draw crisp HiDPI bounding-box overlay canvas matching monograph tokens
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const styles = getComputedStyle(document.documentElement);
    const bgInset = styles.getPropertyValue("--bg-inset").trim() || "#0d0d0a";
    const ruleColor = styles.getPropertyValue("--rule").trim() || "#2f2d25";
    const ruleStrong = styles.getPropertyValue("--rule-strong").trim() || "#4a463b";
    const inkMuted = styles.getPropertyValue("--ink-muted").trim() || "#a39e91";
    const sageColor = styles.getPropertyValue("--accent").trim() || "#7f8f7d";
    const copperColor = styles.getPropertyValue("--copper").trim() || "#c86d3b";

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = LOGICAL_CANVAS_W * dpr;
    canvas.height = LOGICAL_CANVAS_H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background plane
    ctx.fillStyle = bgInset;
    ctx.fillRect(0, 0, LOGICAL_CANVAS_W, LOGICAL_CANVAS_H);

    // Subtle orthogonal calibration crosshairs
    ctx.strokeStyle = ruleColor;
    ctx.lineWidth = 1;
    ctx.strokeRect(10.5, 10.5, LOGICAL_CANVAS_W - 21, LOGICAL_CANVAS_H - 21);

    ctx.beginPath();
    ctx.moveTo(LOGICAL_CANVAS_W / 2 + 0.5, 10);
    ctx.lineTo(LOGICAL_CANVAS_W / 2 + 0.5, LOGICAL_CANVAS_H - 10);
    ctx.moveTo(10, LOGICAL_CANVAS_H / 2 + 0.5);
    ctx.lineTo(LOGICAL_CANVAS_W - 10, LOGICAL_CANVAS_H / 2 + 0.5);
    ctx.stroke();

    // Corner registration ticks
    const tick = 10;
    ctx.strokeStyle = ruleStrong;
    ctx.beginPath();
    ctx.moveTo(10.5, 10.5 + tick);
    ctx.lineTo(10.5, 10.5);
    ctx.lineTo(10.5 + tick, 10.5);
    ctx.moveTo(LOGICAL_CANVAS_W - 10.5 - tick, 10.5);
    ctx.lineTo(LOGICAL_CANVAS_W - 10.5, 10.5);
    ctx.lineTo(LOGICAL_CANVAS_W - 10.5, 10.5 + tick);
    ctx.moveTo(10.5, LOGICAL_CANVAS_H - 10.5 - tick);
    ctx.lineTo(10.5, LOGICAL_CANVAS_H - 10.5);
    ctx.lineTo(10.5 + tick, LOGICAL_CANVAS_H - 10.5);
    ctx.moveTo(LOGICAL_CANVAS_W - 10.5 - tick, LOGICAL_CANVAS_H - 10.5);
    ctx.lineTo(LOGICAL_CANVAS_W - 10.5, LOGICAL_CANVAS_H - 10.5);
    ctx.lineTo(LOGICAL_CANVAS_W - 10.5, LOGICAL_CANVAS_H - 10.5 - tick);
    ctx.stroke();

    // Frame coordinate header
    ctx.fillStyle = inkMuted;
    ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.fillText(`FRAME ${LOGICAL_CANVAS_W}x${LOGICAL_CANVAS_H} / ${precision.toUpperCase()}`, 18, 26);

    // Detection bounding boxes
    const boxColor = driftAlert ? copperColor : sageColor;
    for (const b of boxes) {
      const clampedX = Math.max(12, Math.min(b.x, LOGICAL_CANVAS_W - 40));
      const clampedY = Math.max(32, Math.min(b.y, LOGICAL_CANVAS_H - 30));
      const clampedW = Math.min(b.w, LOGICAL_CANVAS_W - clampedX - 12);
      const clampedH = Math.min(b.h, LOGICAL_CANVAS_H - clampedY - 12);

      ctx.strokeStyle = boxColor;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(clampedX, clampedY, clampedW, clampedH);

      const labelText = `${b.label} ${Math.round(b.confidence * 100)}%`;
      ctx.font = '10px "IBM Plex Mono", ui-monospace, monospace';
      const textWidth = ctx.measureText(labelText).width;
      const tagY = Math.max(12, clampedY - 15);
      ctx.fillStyle = boxColor;
      ctx.fillRect(clampedX, tagY, textWidth + 10, 15);

      ctx.fillStyle = bgInset;
      ctx.fillText(labelText, clampedX + 5, tagY + 11);
    }
  }, [boxes, driftAlert, precision, theme]);

  const sendSampleFrame = useCallback(async () => {
    setBusy(true);
    const features = Array.from({ length: 256 }, () => (Math.random() - 0.5) * 0.8);
    try {
      const res = await fetch("/api/v1/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features, precision }),
      });
      if (res.ok) {
        const d = await res.json();
        const nextFps = Math.round(1000 / Math.max(0.001, d.latency_ms));
        const nextPsi = Number(d.drift?.psi ?? 0);
        const nextAlert = Boolean(d.drift?.drift_detected);
        setBoxes(d.boxes ?? []);
        setFps(nextFps);
        setPsi(nextPsi);
        setDriftAlert(nextAlert);
        setDataSource("Connected to FastAPI backend on :8000");
        setStatusMessage(`Live inference complete (${precision.toUpperCase()}, ${nextFps} FPS).`);
        setBusy(false);
        return;
      }
    } catch {
      // Standalone GitHub Pages / Capacitor demo mode
    }

    const latency = precision === "int8" ? 14.2 : 38.6;
    setBoxes([
      {
        label: "PCB_CHIP",
        confidence: 0.91 + Math.random() * 0.07,
        x: 30 + Math.random() * 110,
        y: 38 + Math.random() * 48,
        w: 115,
        h: 82,
      },
      {
        label: "SOLDER_JOINT",
        confidence: 0.87 + Math.random() * 0.08,
        x: 205 + Math.random() * 75,
        y: 80 + Math.random() * 28,
        w: 122,
        h: 78,
      },
    ]);
    const calcFps = Math.round(1000 / latency);
    setFps(calcFps);
    setPsi(0.08);
    setDriftAlert(false);
    setStatusMessage(`Demo frame inferred (${precision.toUpperCase()}, ${calcFps} FPS).`);
    try {
      await supabase.from("edge_vision_events").insert({
        precision_mode: precision,
        fps: calcFps,
        latency_ms: latency,
        psi_score: 0.08,
        drift_detected: false,
        retrain_triggered: false,
      });
    } catch {
      // Ignore offline Supabase insert failures
    }
    setBusy(false);
  }, [precision]);

  const stopStream = useCallback(() => {
    if (streamTimerRef.current !== null) {
      window.clearInterval(streamTimerRef.current);
      streamTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setWsActive(false);
    setStatusMessage("Stream paused.");
  }, []);

  const toggleStream = useCallback(() => {
    if (wsActive) {
      stopStream();
      return;
    }

    const startDemoLoop = () => {
      setWsActive(true);
      setDataSource("Demo stream loop active (backend :8000 offline)");
      setStatusMessage("Streaming simulated frames every 1.8 s.");
      void sendSampleFrame();
      streamTimerRef.current = window.setInterval(() => {
        void sendSampleFrame();
      }, 1800);
    };

    try {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
      const socket = new WebSocket(wsUrl);
      let opened = false;

      socket.onopen = () => {
        opened = true;
        wsRef.current = socket;
        setWsActive(true);
        setDataSource("WebSocket stream active on /ws/stream");
        setStatusMessage("Connected to live /ws/stream endpoint.");
        streamTimerRef.current = window.setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) {
            const features = Array.from({ length: 256 }, () => (Math.random() - 0.5) * 0.8);
            socket.send(JSON.stringify({ features, precision }));
          }
        }, 1200);
      };

      socket.onmessage = (event) => {
        try {
          const d = JSON.parse(event.data);
          setBoxes(d.boxes ?? []);
          setFps(Math.round(d.fps ?? 1000 / Math.max(0.001, d.latency_ms ?? 14)));
          setPsi(Number(d.drift?.psi ?? 0));
          setDriftAlert(Boolean(d.drift?.drift_detected));
        } catch {
          // Ignore malformed payloads
        }
      };

      socket.onerror = () => {
        if (!opened) {
          socket.close();
          startDemoLoop();
        }
      };

      socket.onclose = () => {
        if (opened) {
          stopStream();
        }
      };
    } catch {
      startDemoLoop();
    }
  }, [precision, sendSampleFrame, stopStream, wsActive]);

  const simulateDrift = async () => {
    setBusy(true);
    const confidences = Array.from({ length: 25 }, () => 0.28);
    try {
      const res = await fetch("/api/v1/drift/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confidences }),
      });
      if (res.ok) {
        const d = await res.json();
        const nextPsi = Number(d.drift?.psi ?? 0);
        const nextAlert = Boolean(d.drift?.drift_detected);
        setPsi(nextPsi);
        setDriftAlert(nextAlert);
        setDataSource("Connected to FastAPI backend on :8000");
        if (d.retrain?.markdown_report) {
          appendLog({
            kind: "live",
            alert: true,
            text: String(d.retrain.markdown_report),
          });
        }
        setStatusMessage(`Concept drift detected (PSI ${nextPsi.toFixed(2)}). LoRA re-export triggered.`);
        setBusy(false);
        return;
      }
    } catch {
      // Standalone GitHub Pages / Capacitor demo mode
    }

    setPsi(0.44);
    setDriftAlert(true);
    setStatusMessage("Simulated drift alert (PSI 0.44). Automated LoRA retrain queued.");
    try {
      await supabase.from("edge_vision_events").insert({
        precision_mode: precision,
        fps: 70,
        latency_ms: 14.1,
        psi_score: 0.44,
        drift_detected: true,
        retrain_triggered: true,
      });
    } catch {
      // Ignore offline Supabase insert failures
    }
    appendLog({
      kind: "demo",
      alert: true,
      text: [
        "Automated Drift Retrain Report (Persisted to Supabase Postgres)",
        "  ADWIN/PSI Alert : PSI=0.44 (>0.25 threshold)",
        "  Action          : Packaged 128 edge frames -> LoRA PEFT fine-tune -> INT8 ONNX export",
        "  Result          : INT8 p50=14.1 ms | Top-1 Agreement=99.1%",
      ].join("\n"),
    });
    setBusy(false);
  };

  const resetWatchdog = () => {
    setPsi(0.08);
    setDriftAlert(false);
    setStatusMessage("Watchdog window reset to baseline distribution (PSI 0.08).");
  };

  const clearLog = () => {
    setDriftLog([]);
    setStatusMessage("Console log cleared.");
  };

  const activeBench = bench ?? FALLBACK_BENCHMARK;
  const maxLatency = Math.max(activeBench.fp32.p50_ms, activeBench.int8.p50_ms, 0.001);
  const fp32BarPct = Math.max(4, Math.round((activeBench.fp32.p50_ms / maxLatency) * 100));
  const int8BarPct = Math.max(4, Math.round((activeBench.int8.p50_ms / maxLatency) * 100));
  const psiMeterPct = Math.min(100, Math.max(2, Math.round((psi / 0.5) * 100)));

  return (
    <>
      <a className="skip-link" href="#main">
        Skip to content
      </a>

      <header className="site-header">
        <div className="container header-inner">
          <a href="#top" className="wordmark">
            <span className={`wordmark-mark${driftAlert ? " is-alert" : ""}`} aria-hidden="true" />
            <span>Edge Vision MLOps</span>
          </a>

          <nav aria-label="Section navigation">
            <ul className="nav-list">
              <li>
                <a href="#telemetry">01 Telemetry</a>
              </li>
              <li>
                <a href="#profiler">02 Profiler</a>
              </li>
              <li>
                <a href="#watchdog">03 Watchdog</a>
              </li>
            </ul>
          </nav>

          <div className="header-actions">
            <button
              type="button"
              className="theme-btn"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to warm paper theme" : "Switch to dark theme"}
            >
              {theme === "dark" ? "Paper" : "Dark"}
            </button>
            <a href="https://satyamkumar.me/" className="header-back-link">
              satyamkumar.me
            </a>
          </div>
        </div>
      </header>

      <main id="main">
        <section id="top" className="masthead" aria-labelledby="page-title">
          <div className="container">
            <div className="masthead-kicker reveal">
              <span>00 / Optical Inspection Monograph</span>
              <span className={`status-badge${driftAlert ? " is-alert" : ""}`}>
                <span className="status-square" aria-hidden="true" />
                {driftAlert ? "Drift Alert" : "In-Distribution"}
              </span>
            </div>

            <div className="masthead-grid reveal reveal-delay-1">
              <h1 id="page-title" className="masthead-title">
                Edge Vision <em>MLOps</em>
              </h1>
              <p className="masthead-lead">
                Low-latency FP32 vs. INT8 inference profiling, PSI and ADWIN concept-drift detection, and automated
                LoRA INT8 re-export pipelines.
              </p>
            </div>

            <div className="ledger-strip reveal reveal-delay-2" aria-label="Live telemetry summary">
              <div className="ledger-cell">
                <span className="ledger-label">Throughput</span>
                <span className="ledger-value is-sage">{fps} FPS</span>
              </div>
              <div className="ledger-cell">
                <span className="ledger-label">Drift Index (PSI)</span>
                <span className={`ledger-value${driftAlert ? " is-copper" : ""}`}>{psi.toFixed(2)}</span>
              </div>
              <div className="ledger-cell">
                <span className="ledger-label">Precision Mode</span>
                <span className="ledger-value">{precision.toUpperCase()}</span>
              </div>
              <div className="ledger-cell">
                <span className="ledger-label">Watchdog State</span>
                <span className={`ledger-value${driftAlert ? " is-copper" : " is-sage"}`}>
                  {driftAlert ? "Alert" : "Nominal"}
                </span>
              </div>
            </div>
          </div>
        </section>

        <section id="telemetry" className="band" aria-labelledby="telemetry-title">
          <div className="container">
            <div className="section-header">
              <div>
                <span className="section-index">01 / Live Inference</span>
                <h2 id="telemetry-title" className="section-title">
                  Bounding-box <em>canvas</em>
                </h2>
              </div>
              <p className="section-note">{wsActive ? "Stream active" : "Manual trigger mode"}</p>
            </div>

            <div className="workspace-grid reveal reveal-delay-1">
              <div className="canvas-pane">
                <div className="pane-bar">
                  <h3 className="pane-title">Optical Frame Overlay</h3>
                  <span className="mono tabular" style={{ fontSize: "0.7rem", color: "var(--ink-muted)" }}>
                    {boxes.length} {boxes.length === 1 ? "detection" : "detections"}
                  </span>
                </div>

                <figure style={{ margin: 0, display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                  <div className={`canvas-frame${driftAlert ? " is-alert" : ""}`}>
                    <canvas
                      ref={canvasRef}
                      width={LOGICAL_CANVAS_W}
                      height={LOGICAL_CANVAS_H}
                      className="telemetry-canvas"
                      role="img"
                      aria-label={`Inference bounding box canvas showing ${boxes.length} detections in ${precision.toUpperCase()} mode`}
                    />
                  </div>
                  <figcaption className="canvas-caption">
                    <span>Endpoint: /api/v1/infer &amp; /ws/stream</span>
                    <span>Threshold: PSI 0.25</span>
                  </figcaption>
                </figure>
              </div>

              <div className="controls-pane">
                <div className="field-group">
                  <label htmlFor="precision-select" className="field-label">
                    Quantization Precision
                  </label>
                  <select
                    id="precision-select"
                    value={precision}
                    onChange={(e) => setPrecision(e.target.value as "int8" | "fp32")}
                    className="mono-select"
                  >
                    <option value="int8">INT8 Quantized (ONNX)</option>
                    <option value="fp32">FP32 Baseline</option>
                  </select>
                </div>

                <div className="action-stack" role="group" aria-label="Inference and drift controls">
                  <button type="button" className="btn btn-primary" onClick={sendSampleFrame} disabled={busy}>
                    <span>Stream Frame</span>
                    <span className="btn-idx">01</span>
                  </button>
                  <button type="button" className="btn" onClick={toggleStream}>
                    <span>{wsActive ? "Pause Stream Loop" : "Start WS / Demo Stream"}</span>
                    <span className="btn-idx">02</span>
                  </button>
                  <button type="button" className="btn btn-copper" onClick={simulateDrift} disabled={busy}>
                    <span>Simulate Concept Drift</span>
                    <span className="btn-idx">03</span>
                  </button>
                </div>

                <div className="detections-list" aria-label="Current bounding box detections">
                  <span className="field-label">Active Detections</span>
                  {boxes.map((b, idx) => (
                    <div key={`${b.label}-${idx}`} className="detection-row">
                      <div>
                        <div>{b.label}</div>
                        <div className="detection-meta tabular">
                          x={Math.round(b.x)} y={Math.round(b.y)} w={Math.round(b.w)} h={Math.round(b.h)}
                        </div>
                      </div>
                      <span className={`detection-conf${driftAlert ? " is-alert" : ""}`}>
                        {Math.round(b.confidence * 100)}%
                      </span>
                    </div>
                  ))}
                </div>

                <p className="status-line" role="status" aria-live="polite">
                  {dataSource}
                  <br />
                  {statusMessage}
                </p>
              </div>
            </div>
          </div>
        </section>

        <section id="profiler" className="band band-plane" aria-labelledby="profiler-title">
          <div className="container">
            <div className="section-header">
              <div>
                <span className="section-index">02 / Quantization Benchmark</span>
                <h2 id="profiler-title" className="section-title">
                  FP32 vs. <em>INT8</em> profiler
                </h2>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <span className="section-note">
                  Source: {benchSource === "live" ? "live /api/v1/benchmark" : "reference fallback profile"}
                </span>
                <button type="button" className="btn btn-inline" onClick={() => void loadBenchmark()}>
                  Refresh
                </button>
              </div>
            </div>

            <div className="profiler-summary reveal">
              <div className="summary-block">
                <span className="ledger-label">Memory Reduction</span>
                <span className="summary-value">{activeBench.memory_reduction_pct}%</span>
                <p className="summary-detail">
                  Tensor footprint reduced from {activeBench.fp32.memory_kb ?? 3.0} KB (FP32) to{" "}
                  {activeBench.int8.memory_kb ?? 0.75} KB (INT8)
                </p>
              </div>
              <div className="summary-block">
                <span className="ledger-label">Top-1 Agreement</span>
                <span className="summary-value">{activeBench.top1_agreement_pct}%</span>
                <p className="summary-detail">
                  Label parity measured across quantized INT8 calibration output
                </p>
              </div>
            </div>

            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Precision</th>
                    <th scope="col">p50 Latency</th>
                    <th scope="col">p95 Latency</th>
                    <th scope="col">Throughput</th>
                    <th scope="col">Tensor Size</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className={precision === "fp32" ? "is-selected" : undefined}>
                    <td>
                      <span className="precision-tag">FP32</span>
                    </td>
                    <td>{activeBench.fp32.p50_ms} ms</td>
                    <td>{activeBench.fp32.p95_ms !== undefined ? `${activeBench.fp32.p95_ms} ms` : "n/a"}</td>
                    <td>{activeBench.fp32.fps} FPS</td>
                    <td>{activeBench.fp32.memory_kb ?? 3.0} KB</td>
                  </tr>
                  <tr className={precision === "int8" ? "is-selected" : undefined}>
                    <td>
                      <span className="precision-tag is-sage">INT8</span>
                    </td>
                    <td>{activeBench.int8.p50_ms} ms</td>
                    <td>{activeBench.int8.p95_ms !== undefined ? `${activeBench.int8.p95_ms} ms` : "n/a"}</td>
                    <td>{activeBench.int8.fps} FPS</td>
                    <td>{activeBench.int8.memory_kb ?? 0.75} KB</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="bar-chart" aria-label="p50 latency comparison">
              <div className="bar-row">
                <span>FP32 p50 Latency</span>
                <div className="bar-track" aria-hidden="true">
                  <div className="bar-fill" style={{ width: `${fp32BarPct}%` }} />
                </div>
                <span className="tabular" style={{ textAlign: "right" }}>
                  {activeBench.fp32.p50_ms} ms
                </span>
              </div>
              <div className="bar-row">
                <span>INT8 p50 Latency</span>
                <div className="bar-track" aria-hidden="true">
                  <div className="bar-fill is-sage" style={{ width: `${int8BarPct}%` }} />
                </div>
                <span className="tabular" style={{ textAlign: "right" }}>
                  {activeBench.int8.p50_ms} ms
                </span>
              </div>
            </div>
          </div>
        </section>

        <section id="watchdog" className="band" aria-labelledby="watchdog-title">
          <div className="container">
            <div className="section-header">
              <div>
                <span className="section-index">03 / StreamGuard Watchdog</span>
                <h2 id="watchdog-title" className="section-title">
                  Drift &amp; LoRA retrain <em>console</em>
                </h2>
              </div>
              <p className="section-note">PSI threshold: 0.25 (ADWIN confirmation)</p>
            </div>

            <div className="watchdog-panel reveal">
              <div className="watchdog-top">
                <div>
                  <span className="ledger-label">Population Stability Index</span>
                  <div className={`ledger-value${driftAlert ? " is-copper" : " is-sage"}`} style={{ marginTop: "0.2rem" }}>
                    PSI {psi.toFixed(2)} / {driftAlert ? "Retrain Triggered" : "Within Distribution"}
                  </div>
                </div>
                <span className={`status-badge${driftAlert ? " is-alert" : ""}`}>
                  <span className="status-square" aria-hidden="true" />
                  {driftAlert ? "Above 0.25 Limit" : "Nominal Window"}
                </span>
              </div>

              <div className="psi-meter" role="meter" aria-label="PSI drift level" aria-valuemin={0} aria-valuemax={0.5} aria-valuenow={psi}>
                <div
                  className={`bar-fill${driftAlert ? " is-copper" : " is-sage"}`}
                  style={{ width: `${psiMeterPct}%` }}
                />
                <span className="psi-threshold" title="Drift alert threshold (PSI 0.25)" />
              </div>
              <div className="psi-scale">
                <span>0.00</span>
                <span>0.25 Trigger</span>
                <span>0.50</span>
              </div>

              <div className="watchdog-actions">
                <button type="button" className="btn btn-inline btn-copper" onClick={simulateDrift} disabled={busy}>
                  Trigger Drift &amp; LoRA Re-Export
                </button>
                <button type="button" className="btn btn-inline" onClick={resetWatchdog}>
                  Reset Baseline Window
                </button>
                <button type="button" className="btn btn-inline" onClick={clearLog}>
                  Clear Log
                </button>
              </div>
            </div>

            <div className="console-header">
              <span>Event Ledger ({driftLog.length})</span>
              <span>Supabase edge_vision_events + /api/v1/drift/simulate</span>
            </div>
            <div className="console-list" role="log" aria-label="Drift and retraining event log">
              {driftLog.length > 0 ? (
                driftLog.map((entry, idx) => (
                  <div key={entry.id} className={`console-entry${entry.alert ? " is-alert" : ""}`}>
                    <span className="console-idx">{String(idx + 1).padStart(2, "0")}</span>
                    <pre className="console-pre">{entry.text}</pre>
                  </div>
                ))
              ) : (
                <div className="console-empty">
                  No drift or Supabase events recorded yet. Trigger a frame stream or concept drift simulation above.
                </div>
              )}
            </div>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <div className="container footer-inner">
          <div>
            <span className="wordmark">
              <span className={`wordmark-mark${driftAlert ? " is-alert" : ""}`} aria-hidden="true" />
              <span>Edge Vision MLOps</span>
            </span>
            <p className="footer-note">
              Satyam Kumar / Static edge delivery / Supabase Postgres fallback
            </p>
          </div>

          <ul className="footer-links">
            <li>
              <a href="https://satyamkumar.me/">Portfolio</a>
            </li>
            <li>
              <a href="https://satyamkumar.me/privacy.html">Privacy Policy</a>
            </li>
            <li>
              <a href="https://satyamkumar.me/terms.html">Terms of Service</a>
            </li>
            <li>
              <a
                href="https://github.com/Satyamjha108/edge-vision-mlops"
                target="_blank"
                rel="noopener noreferrer"
              >
                GitHub
              </a>
            </li>
          </ul>
        </div>
      </footer>
    </>
  );
}
