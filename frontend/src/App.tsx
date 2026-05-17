import { useEffect, useRef, useState } from "react";
import axios from "axios";

const API_URL = "http://localhost:8000";

interface ClaimResult {
  claim: string;
  verdict: "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE";
  confidence: number;
}

interface QueryResponse {
  question: string;
  answer: string;
  sources: string[];
  hallucination_verdict: "PASS" | "WARN" | "FAIL" | "DISABLED";
  support_rate: number;
  should_refuse: boolean;
  reason: string;
  claim_results: ClaimResult[];
  model: string;
  usage: { prompt_tokens: number; completion_tokens: number };
}

const TICKERS = ["All", "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"];

const EXAMPLE_QUERIES = [
  "What were Apple's biggest risk factors in fiscal year 2025?",
  "What was NVIDIA's data center revenue growth in 2025?",
  "How did Microsoft describe its AI strategy in its most recent 10-K?",
  "What supply chain risks did Amazon highlight in 2024?",
  "How did Google's advertising revenue perform in 2025?",
];

const PIPELINE_STEPS = [
  { icon: "01", label: "Retrieve", desc: "Vector search across indexed SEC chunks." },
  { icon: "02", label: "Rerank", desc: "MMR diversifies the context before generation." },
  { icon: "03", label: "Answer", desc: "Grounded response generated from retrieved text." },
  { icon: "04", label: "Verify", desc: "NLI checks each claim for support or conflict." },
];

const verdictConfig = {
  PASS: {
    label: "Verified",
    dot: "#22c55e",
    bg: "var(--verdict-pass-bg)",
    text: "var(--verdict-pass-text)",
    border: "var(--verdict-pass-border)",
  },
  WARN: {
    label: "Partially Verified",
    dot: "#eab308",
    bg: "var(--verdict-warn-bg)",
    text: "var(--verdict-warn-text)",
    border: "var(--verdict-warn-border)",
  },
  FAIL: {
    label: "Hallucination Detected",
    dot: "#ef4444",
    bg: "var(--verdict-fail-bg)",
    text: "var(--verdict-fail-text)",
    border: "var(--verdict-fail-border)",
  },
  DISABLED: {
    label: "Scoring Disabled",
    dot: "#6b7280",
    bg: "var(--verdict-disabled-bg)",
    text: "var(--verdict-disabled-text)",
    border: "var(--verdict-disabled-border)",
  },
};

const claimConfig = {
  SUPPORTED: { icon: "✓", color: "var(--claim-supported)" },
  CONTRADICTED: { icon: "✕", color: "var(--claim-contradicted)" },
  UNVERIFIABLE: { icon: "?", color: "var(--claim-unverifiable)" },
};

export default function App() {
  const [dark, setDark] = useState(true);
  const [page, setPage] = useState<"home" | "app">("home");
  const [question, setQuestion] = useState("");
  const [ticker, setTicker] = useState("All");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadingStep, setLoadingStep] = useState(0);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!loading) {
      setLoadingStep(0);
      return;
    }

    const interval = setInterval(() => {
      setLoadingStep((s) => (s + 1) % PIPELINE_STEPS.length);
    }, 1100);

    return () => clearInterval(interval);
  }, [loading]);

  const handleQuery = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await axios.post<QueryResponse>(`${API_URL}/query`, {
        question,
        ...(ticker !== "All" && { ticker_filter: ticker }),
        top_k: 8,
      });

      setResult(response.data);
    } catch (err: any) {
      const detail = err?.response?.data?.detail;
      if (Array.isArray(detail)) {
        setError(detail.map((d: any) => d.msg).join(", "));
      } else {
        setError(detail || "Could not reach the API. Make sure it is running on port 8000.");
      }
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleQuery();
    }
  };

  const verdict = result ? verdictConfig[result.hallucination_verdict] : null;

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
          --transition: 220ms cubic-bezier(.2,.8,.2,1);
          --radius-xl: 28px;
          --radius-lg: 22px;
          --radius-md: 16px;
          --shadow-soft: 0 24px 80px rgba(0,0,0,.22);
          --shadow-glow: 0 0 0 1px rgba(124,110,247,.16), 0 20px 50px rgba(124,110,247,.12);
        }

        .theme-dark {
          --bg: #07070d;
          --bg2: rgba(16, 16, 24, 0.78);
          --bg3: rgba(24, 24, 34, 0.82);
          --panel: rgba(18, 18, 27, 0.88);
          --border: rgba(57, 255, 20, 0.14);
          --border2: rgba(57, 255, 20, 0.22);

          --text: #b8ffbf;
          --text2: #7cff86;
          --text3: #42c95a;

          --accent: #39ff14;
          --accent2: #7dff9f;
          --accent-glow: rgba(57, 255, 20, 0.18);

          --grid: rgba(57, 255, 20, 0.05);

          --verdict-pass-bg: rgba(34, 197, 94, 0.08);
          --verdict-pass-text: #7dff9f;
          --verdict-pass-border: rgba(57, 255, 20, 0.18);

          --verdict-warn-bg: rgba(234, 179, 8, 0.08);
          --verdict-warn-text: #d8ff6a;
          --verdict-warn-border: rgba(234, 255, 90, 0.18);

          --verdict-fail-bg: rgba(239, 68, 68, 0.08);
          --verdict-fail-text: #ff8a8a;
          --verdict-fail-border: rgba(255, 90, 90, 0.18);

          --verdict-disabled-bg: rgba(107, 114, 128, 0.08);
          --verdict-disabled-text: #9ca3af;
          --verdict-disabled-border: rgba(107, 114, 128, 0.18);

          --claim-supported: #7dff9f;
          --claim-contradicted: #ff8a8a;
          --claim-unverifiable: #d8ff6a;

          --chip-bg: rgba(57, 255, 20, 0.08);
          --chip-text: #b8ffbf;
          --chip-border: rgba(57, 255, 20, 0.2);
        }
          .theme-dark .hero-title,
          .theme-dark .brand-title,
          .theme-dark .composer-title,
          .theme-dark .tool-title,
          .theme-dark .section-title,
          .theme-dark .verdict-title,
          .theme-dark .stack-name,
          .theme-dark .pipeline-label,
          .theme-dark .claim-text,
          .theme-dark .answer-text,
          .theme-dark .metric-num {
            color: var(--text);
          }

          .theme-dark .hero-copy,
          .theme-dark .brand-sub,
          .theme-dark .composer-meta,
          .theme-dark .tool-sub,
          .theme-dark .stack-desc,
          .theme-dark .pipeline-desc,
          .theme-dark .claim-meta,
          .theme-dark .metric-label,
          .theme-dark .hint,
          .theme-dark .verdict-right {
            color: var(--text2);
          }

        .theme-light {
          --bg: #f4f5ff;
          --bg2: rgba(255,255,255,0.82);
          --bg3: rgba(248,248,255,0.9);
          --panel: rgba(255,255,255,0.92);
          --border: rgba(15,23,42,0.08);
          --border2: rgba(15,23,42,0.14);
          --text: #101224;
          --text2: #5c627a;
          --text3: #8d92a8;
          --accent: #5b4ef0;
          --accent2: #7c6ef7;
          --accent-glow: rgba(91,78,240,0.12);
          --grid: rgba(15,23,42,0.03);
          --verdict-pass-bg: #f0fdf4;
          --verdict-pass-text: #16a34a;
          --verdict-pass-border: #bbf7d0;
          --verdict-warn-bg: #fefce8;
          --verdict-warn-text: #ca8a04;
          --verdict-warn-border: #fef08a;
          --verdict-fail-bg: #fef2f2;
          --verdict-fail-text: #dc2626;
          --verdict-fail-border: #fecaca;
          --verdict-disabled-bg: #f9fafb;
          --verdict-disabled-text: #6b7280;
          --verdict-disabled-border: #e5e7eb;
          --claim-supported: #16a34a;
          --claim-contradicted: #dc2626;
          --claim-unverifiable: #ca8a04;
          --chip-bg: rgba(91,78,240,0.08);
          --chip-text: #5b4ef0;
          --chip-border: rgba(91,78,240,0.18);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        html, body, #root { min-height: 100%; }
        body {
          background: var(--bg);
          color: var(--text);
          font-family: Inter, system-ui, sans-serif;
          overflow-x: hidden;
        }

        .mono { font-family: "JetBrains Mono", monospace; }
        .brand { font-family: Inter, system-ui, sans-serif; letter-spacing: -0.04em; }

        .app-shell {
          min-height: 100vh;
          background:
            radial-gradient(circle at top right, rgba(124,110,247,0.14), transparent 30%),
            radial-gradient(circle at bottom left, rgba(6,182,212,0.08), transparent 28%),
            var(--bg);
          position: relative;
        }

        .grid-bg {
          position: fixed;
          inset: 0;
          pointer-events: none;
          opacity: .9;
          background-image:
            linear-gradient(var(--grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--grid) 1px, transparent 1px);
          background-size: 42px 42px;
          mask-image: linear-gradient(to bottom, rgba(0,0,0,.9), transparent 92%);
        }

        .topbar {
          position: sticky;
          top: 0;
          z-index: 20;
          height: 72px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 0 28px;
          border-bottom: 1px solid var(--border);
          backdrop-filter: blur(18px);
          background: color-mix(in srgb, var(--bg) 74%, transparent);
        }

        .brand-wrap {
          display: flex;
          align-items: center;
          gap: 14px;
          cursor: pointer;
        }

        .brand-mark {
          width: 38px;
          height: 38px;
          border-radius: 14px;
          display: grid;
          place-items: center;
          background: linear-gradient(135deg, var(--accent), var(--accent2));
          box-shadow: var(--shadow-glow);
          color: #fff;
          font-weight: 800;
          font-size: 14px;
        }

        .brand-copy {
          display: grid;
          gap: 3px;
        }

        .brand-title {
          font-weight: 800;
          font-size: 14px;
          letter-spacing: -0.03em;
        }

        .brand-sub {
          font-size: 12px;
          color: var(--text3);
        }

        .top-actions {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .ghost-btn, .solid-btn, .chip-btn, .ticker-btn, .example-btn {
          border: none;
          outline: none;
          cursor: pointer;
          transition: transform var(--transition), border-color var(--transition), background var(--transition), color var(--transition), opacity var(--transition);
        }

        .ghost-btn {
          height: 40px;
          padding: 0 14px;
          border-radius: 12px;
          background: var(--bg3);
          color: var(--text2);
          border: 1px solid var(--border);
          font-size: 13px;
        }
        .ghost-btn:hover { transform: translateY(-1px); border-color: var(--border2); color: var(--text); }

        .solid-btn {
          height: 40px;
          padding: 0 16px;
          border-radius: 12px;
          background: linear-gradient(135deg, var(--accent), var(--accent2));
          color: #fff;
          font-weight: 700;
          font-size: 13px;
          box-shadow: var(--shadow-glow);
        }
        .solid-btn:hover { transform: translateY(-1px); }

        .theme-toggle {
          width: 40px;
          padding: 0;
          display: grid;
          place-items: center;
        }

        .workspace {
          max-width: 1360px;
          margin: 0 auto;
          padding: 28px;
          display: grid;
          gap: 24px;
        }

        .home-grid, .app-grid {
          display: grid;
          gap: 24px;
        }

        .home-grid {
          grid-template-columns: minmax(0, 1.2fr) minmax(320px, .8fr);
          align-items: start;
          min-height: calc(100vh - 120px);
          padding-top: 18px;
        }

        .hero-panel, .side-panel, .composer, .result-panel, .mini-panel, .loading-panel, .error-panel {
          background: var(--panel);
          border: 1px solid var(--border);
          box-shadow: var(--shadow-soft);
          backdrop-filter: blur(18px);
        }

        .hero-panel {
          border-radius: var(--radius-xl);
          padding: 34px;
          position: relative;
          overflow: hidden;
        }

        .hero-panel::before {
          content: "";
          position: absolute;
          inset: -2px;
          background:
            radial-gradient(circle at top left, rgba(124,110,247,.22), transparent 26%),
            radial-gradient(circle at bottom right, rgba(6,182,212,.12), transparent 24%);
          pointer-events: none;
        }

        .hero-label {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 8px 12px;
          border-radius: 999px;
          border: 1px solid var(--border2);
          background: color-mix(in srgb, var(--bg3) 80%, transparent);
          font-size: 12px;
          color: var(--text2);
          position: relative;
          z-index: 1;
        }

        .dot-live {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          background: #22c55e;
          box-shadow: 0 0 0 6px rgba(34,197,94,.14);
        }

        .hero-title {
          position: relative;
          z-index: 1;
          margin-top: 28px;
          font-size: clamp(44px, 5.8vw, 80px);
          line-height: .94;
          letter-spacing: -0.06em;
          max-width: 10ch;
          font-weight: 800;
        }

        .hero-title .accent {
          background: linear-gradient(135deg, var(--accent), #06b6d4);
          -webkit-background-clip: text;
          background-clip: text;
          -webkit-text-fill-color: transparent;
        }

        .hero-copy {
          position: relative;
          z-index: 1;
          margin-top: 20px;
          max-width: 62ch;
          color: var(--text2);
          font-size: 16px;
          line-height: 1.7;
        }

        .hero-actions {
          position: relative;
          z-index: 1;
          margin-top: 28px;
          display: flex;
          gap: 12px;
          flex-wrap: wrap;
        }

        .metric-row {
          position: relative;
          z-index: 1;
          margin-top: 34px;
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 12px;
        }

        .metric {
          padding: 18px 16px;
          border-radius: 18px;
          border: 1px solid var(--border);
          background: color-mix(in srgb, var(--bg3) 82%, transparent);
        }

        .metric-num {
          font-size: 24px;
          font-weight: 800;
          letter-spacing: -0.05em;
        }

        .metric-label {
          margin-top: 6px;
          font-size: 11px;
          letter-spacing: .12em;
          text-transform: uppercase;
          color: var(--text3);
        }

        .side-panel {
          border-radius: var(--radius-xl);
          padding: 22px;
          display: grid;
          gap: 16px;
          position: sticky;
          top: 92px;
        }

        .rail-title {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          font-weight: 700;
          letter-spacing: -0.03em;
        }

        .rail-kicker {
          font-size: 11px;
          text-transform: uppercase;
          letter-spacing: .15em;
          color: var(--text3);
        }

        .pill-row {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .pill {
          padding: 7px 12px;
          border-radius: 999px;
          border: 1px solid var(--chip-border);
          background: var(--chip-bg);
          color: var(--chip-text);
          font-size: 12px;
          font-weight: 600;
        }

        .stack-list {
          display: grid;
          gap: 10px;
        }

        .stack-item {
          padding: 14px 14px 14px 16px;
          border-radius: 16px;
          border: 1px solid var(--border);
          background: var(--bg3);
          display: grid;
          gap: 6px;
        }

        .stack-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
        }

        .stack-name {
          font-size: 13px;
          font-weight: 700;
        }

        .stack-desc {
          font-size: 12px;
          color: var(--text2);
          line-height: 1.55;
        }

        .app-grid {
          grid-template-columns: minmax(300px, 340px) minmax(0, 1fr);
          align-items: start;
        }

        .left-rail {
          display: grid;
          gap: 18px;
          position: sticky;
          top: 92px;
        }

        .tool-card {
          border-radius: var(--radius-xl);
          padding: 20px;
          background: var(--panel);
          border: 1px solid var(--border);
          backdrop-filter: blur(18px);
          box-shadow: var(--shadow-soft);
        }

        .tool-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          margin-bottom: 14px;
        }

        .tool-title {
          font-size: 13px;
          font-weight: 800;
          letter-spacing: .08em;
          text-transform: uppercase;
          color: var(--text3);
        }

        .tool-sub {
          font-size: 12px;
          color: var(--text3);
        }

        .ticker-grid {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .ticker-btn {
          min-height: 36px;
          padding: 0 12px;
          border-radius: 12px;
          border: 1px solid var(--border);
          background: var(--bg3);
          color: var(--text2);
          font-size: 12px;
          font-weight: 700;
        }
        .ticker-btn:hover { transform: translateY(-1px); border-color: var(--border2); color: var(--text); }
        .ticker-btn.selected {
          background: linear-gradient(135deg, var(--accent), var(--accent2));
          color: #fff;
          border-color: transparent;
          box-shadow: var(--shadow-glow);
        }

        .examples {
          display: grid;
          gap: 8px;
        }

        .example-btn {
          width: 100%;
          text-align: left;
          padding: 12px 14px;
          border-radius: 14px;
          border: 1px solid transparent;
          background: transparent;
          color: var(--text2);
          line-height: 1.45;
        }
        .example-btn:hover {
          background: var(--accent-glow);
          border-color: var(--border2);
          color: var(--text);
          transform: translateX(2px);
        }

        .query-surface {
          display: grid;
          gap: 18px;
        }

        .composer {
          border-radius: var(--radius-xl);
          padding: 22px;
          display: grid;
          gap: 16px;
        }

        .composer-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 14px;
          flex-wrap: wrap;
        }

        .composer-title {
          font-size: 18px;
          font-weight: 800;
          letter-spacing: -0.04em;
        }

        .composer-meta {
          font-size: 12px;
          color: var(--text3);
        }

        .query-box {
          border-radius: 22px;
          border: 1px solid var(--border);
          background:
            linear-gradient(180deg, color-mix(in srgb, var(--bg3) 78%, transparent), transparent),
            var(--bg3);
          padding: 18px;
          transition: border-color var(--transition), transform var(--transition);
        }

        .query-box:focus-within {
          border-color: color-mix(in srgb, var(--accent) 60%, var(--border));
          transform: translateY(-1px);
        }

        .query-input {
          width: 100%;
          border: none;
          outline: none;
          resize: none;
          background: transparent;
          color: var(--text);
          font-size: 15px;
          line-height: 1.7;
          min-height: 112px;
          font-family: Inter, system-ui, sans-serif;
        }

        .query-input::placeholder { color: var(--text3); }

        .composer-foot {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 14px;
          flex-wrap: wrap;
        }

        .hint {
          font-size: 11px;
          color: var(--text3);
          letter-spacing: .08em;
          text-transform: uppercase;
        }

        .search-btn {
          min-height: 44px;
          padding: 0 18px;
          border-radius: 14px;
          background: linear-gradient(135deg, var(--accent), var(--accent2));
          color: #fff;
          font-weight: 800;
          box-shadow: var(--shadow-glow);
        }
        .search-btn:hover { transform: translateY(-1px); }
        .search-btn:disabled { opacity: .5; cursor: not-allowed; transform: none; }

        .loading-panel, .error-panel, .result-panel {
          border-radius: var(--radius-xl);
          padding: 22px;
        }

        .loading-panel {
          display: grid;
          gap: 18px;
          text-align: left;
        }

        .loading-track {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .loading-step {
          padding: 8px 12px;
          border-radius: 12px;
          border: 1px solid var(--border);
          background: var(--bg3);
          font-size: 12px;
          color: var(--text2);
        }
        .loading-step.active {
          color: var(--text);
          border-color: color-mix(in srgb, var(--accent) 45%, var(--border));
          background: var(--accent-glow);
        }

        .loading-bar {
          height: 3px;
          border-radius: 999px;
          background: var(--border);
          overflow: hidden;
        }

        .loading-bar-fill {
          height: 100%;
          width: 42%;
          border-radius: inherit;
          background: linear-gradient(90deg, var(--accent), #06b6d4);
          animation: move 1.05s infinite ease-in-out;
        }

        @keyframes move {
          0% { transform: translateX(-120%); }
          100% { transform: translateX(260%); }
        }

        .error-panel {
          background: var(--verdict-fail-bg);
          border: 1px solid var(--verdict-fail-border);
          color: var(--verdict-fail-text);
          font-size: 13px;
          line-height: 1.6;
        }

        .result-panel {
          display: grid;
          gap: 18px;
        }

        .verdict-banner {
          border-radius: 18px;
          border: 1px solid;
          padding: 16px 18px;
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 12px;
          flex-wrap: wrap;
        }

        .verdict-left {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .verdict-dot {
          width: 10px;
          height: 10px;
          border-radius: 50%;
          box-shadow: 0 0 0 6px rgba(255,255,255,0.03);
        }

        .verdict-title {
          font-size: 15px;
          font-weight: 800;
          letter-spacing: -.03em;
        }

        .verdict-right {
          display: flex;
          flex-wrap: wrap;
          gap: 14px;
          font-size: 12px;
          color: var(--text2);
        }

        .answer-block, .claims-block {
          border-radius: 22px;
          border: 1px solid var(--border);
          background: color-mix(in srgb, var(--bg2) 78%, transparent);
          padding: 18px;
        }

        .section-head {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 12px;
          flex-wrap: wrap;
          margin-bottom: 14px;
        }

        .section-title {
          font-size: 13px;
          letter-spacing: .12em;
          text-transform: uppercase;
          color: var(--text3);
          font-weight: 800;
        }

        .source-tags {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
        }

        .source-tag, .mini-tag {
          border: 1px solid var(--chip-border);
          background: var(--chip-bg);
          color: var(--chip-text);
          border-radius: 999px;
          padding: 6px 10px;
          font-size: 11px;
          font-family: "JetBrains Mono", monospace;
        }

        .answer-text {
          white-space: pre-wrap;
          line-height: 1.8;
          font-size: 15px;
          color: var(--text);
        }

        .result-foot {
          margin-top: 16px;
          padding-top: 16px;
          border-top: 1px solid var(--border);
          display: flex;
          gap: 12px;
          flex-wrap: wrap;
          font-size: 12px;
          color: var(--text3);
        }

        .claim-list {
          display: grid;
          gap: 10px;
        }

        .claim-item {
          display: grid;
          grid-template-columns: auto 1fr;
          gap: 12px;
          padding: 14px;
          border-radius: 16px;
          background: var(--bg3);
          border: 1px solid var(--border);
        }

        .claim-icon {
          width: 26px;
          height: 26px;
          border-radius: 8px;
          display: grid;
          place-items: center;
          font-size: 12px;
          font-weight: 900;
          flex-shrink: 0;
        }

        .claim-text {
          font-size: 14px;
          line-height: 1.6;
          margin-bottom: 4px;
        }

        .claim-meta {
          font-size: 11px;
          color: var(--text3);
          letter-spacing: .04em;
        }

        .split-home {
          display: grid;
          gap: 18px;
        }

        .pipeline-grid {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 12px;
        }

        .pipeline-card {
          padding: 18px;
          border-radius: 18px;
          border: 1px solid var(--border);
          background: var(--bg2);
        }

        .pipeline-icon {
          width: 34px;
          height: 34px;
          border-radius: 12px;
          display: grid;
          place-items: center;
          font-size: 12px;
          font-weight: 800;
          color: var(--accent2);
          background: var(--accent-glow);
          margin-bottom: 14px;
        }

        .pipeline-label {
          font-weight: 800;
          letter-spacing: -.03em;
          margin-bottom: 8px;
        }

        .pipeline-desc {
          color: var(--text2);
          font-size: 13px;
          line-height: 1.6;
        }

        @media (max-width: 1120px) {
          .home-grid, .app-grid {
            grid-template-columns: 1fr;
          }
          .left-rail, .side-panel {
            position: static;
          }
          .metric-row, .pipeline-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
          }
        }

        @media (max-width: 720px) {
          .workspace { padding: 16px; }
          .topbar { padding: 0 16px; }
          .hero-panel, .tool-card, .composer, .result-panel, .answer-block, .claims-block, .loading-panel, .error-panel, .side-panel {
            border-radius: 22px;
          }
          .hero-title {
            max-width: 12ch;
            font-size: 44px;
          }
          .metric-row, .pipeline-grid {
            grid-template-columns: 1fr;
          }
          .top-actions {
            gap: 8px;
          }
        }
      `}</style>

      <div className={dark ? "theme-dark app-shell" : "theme-light app-shell"}>
        <div className="grid-bg" />

        <header className="topbar">
          <div
            className="brand-wrap"
            onClick={() => setPage("home")}
            role="button"
            tabIndex={0}
          >
            <div className="brand-mark">R</div>
            <div className="brand-copy">
              <div className="brand-title">RAG·SEC</div>
              <div className="brand-sub">Verified answers from SEC filings</div>
            </div>
          </div>

          <div className="top-actions">
            <button className="ghost-btn" onClick={() => setPage("home")}>Overview</button>
            <button className="ghost-btn" onClick={() => setPage("app")}>Query</button>
            <button className="ghost-btn theme-toggle" onClick={() => setDark(!dark)}>
              {dark ? "☀" : "◑"}
            </button>
            <button className="solid-btn" onClick={() => setPage("app")}>Launch App →</button>
          </div>
        </header>

        <main className="workspace">
          {page === "home" ? (
            <section className="home-grid">
              <div className="hero-panel">
                <div className="hero-label">
                  <span className="dot-live" />
                  Live · 4,975 vectors · 15 SEC 10-K filings
                </div>

                <h1 className="hero-title">
                  Ask the filings.
                  <br />
                  Get the <span className="accent">ground truth.</span>
                </h1>

                <p className="hero-copy">
                  A research interface for SEC filings that feels more like an analyst workbench than a standard SaaS landing page.
                  It retrieves evidence, generates grounded answers, and verifies claims sentence by sentence.
                </p>

                <div className="hero-actions">
                  <button className="solid-btn" onClick={() => setPage("app")}>Start querying →</button>
                  <a
                    className="ghost-btn"
                    href="https://github.com/GaganShivanna/rag-sec-filings"
                    target="_blank"
                    rel="noreferrer"
                    style={{ textDecoration: "none", display: "inline-flex", alignItems: "center" }}
                  >
                    View on GitHub
                  </a>
                </div>

                <div className="metric-row">
                  <div className="metric">
                    <div className="metric-num">4,975</div>
                    <div className="metric-label">Vectors indexed</div>
                  </div>
                  <div className="metric">
                    <div className="metric-num">15</div>
                    <div className="metric-label">10-K filings</div>
                  </div>
                  <div className="metric">
                    <div className="metric-num">5</div>
                    <div className="metric-label">Companies</div>
                  </div>
                  <div className="metric">
                    <div className="metric-num">NLI</div>
                    <div className="metric-label">Claim verification</div>
                  </div>
                </div>
              </div>

              <aside className="side-panel">
                <div>
                  <div className="rail-kicker">Pipeline</div>
                  <div className="rail-title">How answers are built</div>
                </div>

                <div className="stack-list">
                  {PIPELINE_STEPS.map((step) => (
                    <div key={step.icon} className="stack-item">
                      <div className="stack-top">
                        <div className="stack-name">{step.label}</div>
                        <div className="mini-tag">{step.icon}</div>
                      </div>
                      <div className="stack-desc">{step.desc}</div>
                    </div>
                  ))}
                </div>

                <div>
                  <div className="rail-kicker" style={{ marginBottom: 10 }}>Tech stack</div>
                  <div className="pill-row">
                    {["Python", "FastAPI", "Pinecone", "OpenAI", "GPT-4o-mini", "DeBERTa", "React", "TypeScript"].map((t) => (
                      <span key={t} className="pill">{t}</span>
                    ))}
                  </div>
                </div>
              </aside>
            </section>
          ) : (
            <section className="app-grid">
              <div className="left-rail">
                <div className="tool-card">
                  <div className="tool-head">
                    <div>
                      <div className="tool-title">Scope</div>
                      <div className="tool-sub">Choose which filing universe to search</div>
                    </div>
                    <div className="mini-tag">2023–2025</div>
                  </div>

                  <div className="ticker-grid">
                    {TICKERS.map((t) => (
                      <button
                        key={t}
                        onClick={() => setTicker(t)}
                        className={`ticker-btn ${ticker === t ? "selected" : ""}`}
                      >
                        {t}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="tool-card">
                  <div className="tool-head">
                    <div>
                      <div className="tool-title">Examples</div>
                      <div className="tool-sub">Good prompts to start with</div>
                    </div>
                  </div>

                  <div className="examples">
                    {EXAMPLE_QUERIES.map((q) => (
                      <button
                        key={q}
                        className="example-btn"
                        onClick={() => {
                          setQuestion(q);
                          textareaRef.current?.focus();
                        }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="tool-card">
                  <div className="tool-head">
                    <div>
                      <div className="tool-title">System</div>
                      <div className="tool-sub">Model and verification stack</div>
                    </div>
                  </div>

                  <div className="stack-list">
                    <div className="stack-item">
                      <div className="stack-name">Grounded generation</div>
                      <div className="stack-desc">Answers are constrained to retrieved filing context.</div>
                    </div>
                    <div className="stack-item">
                      <div className="stack-name">Claim verification</div>
                      <div className="stack-desc">Each sentence is scored for support, contradiction, or uncertainty.</div>
                    </div>
                  </div>
                </div>
              </div>

              <div className="query-surface">
                <div className="composer">
                  <div className="composer-top">
                    <div>
                      <div className="composer-title">SEC Filing Query</div>
                      <div className="composer-meta">
                        AAPL · MSFT · GOOGL · AMZN · NVDA
                      </div>
                    </div>
                    <div className="mini-tag mono">Press Enter to search</div>
                  </div>

                  <div className="query-box">
                    <textarea
                      ref={textareaRef}
                      className="query-input"
                      value={question}
                      onChange={(e) => setQuestion(e.target.value)}
                      onKeyDown={handleKeyDown}
                      placeholder="Ask a question about SEC filings..."
                      rows={4}
                    />
                  </div>

                  <div className="composer-foot">
                    <div className="hint mono">Shift + Enter for a new line</div>
                    <button
                      className="search-btn"
                      onClick={handleQuery}
                      disabled={loading || !question.trim()}
                    >
                      {loading ? "Searching..." : "Search filings →"}
                    </button>
                  </div>
                </div>

                {error && <div className="error-panel">⚠ {error}</div>}

                {loading && (
                  <div className="loading-panel">
                    <div className="loading-track">
                      {PIPELINE_STEPS.map((step, i) => (
                        <div key={step.icon} className={`loading-step ${i === loadingStep ? "active" : ""}`}>
                          {step.label}
                        </div>
                      ))}
                    </div>
                    <div className="loading-bar">
                      <div className="loading-bar-fill" />
                    </div>
                    <div className="tool-sub">{PIPELINE_STEPS[loadingStep].desc}</div>
                  </div>
                )}

                {result && verdict && (
                  <div className="result-panel">
                    <div
                      className="verdict-banner"
                      style={{
                        background: verdict.bg,
                        borderColor: verdict.border,
                        color: verdict.text,
                      }}
                    >
                      <div className="verdict-left">
                        <div className="verdict-dot" style={{ background: verdict.dot }} />
                        <div className="verdict-title">{verdict.label}</div>
                      </div>
                      <div className="verdict-right">
                        <span>Support: {(result.support_rate * 100).toFixed(0)}%</span>
                        <span>{result.reason}</span>
                      </div>
                    </div>

                    <div className="answer-block">
                      <div className="section-head">
                        <div className="section-title">Answer</div>
                        <div className="source-tags">
                          {result.sources.map((s) => (
                            <span key={s} className="source-tag">{s}</span>
                          ))}
                        </div>
                      </div>

                      <div className="answer-text">{result.answer}</div>

                      <div className="result-foot">
                        <span>model: {result.model}</span>
                        <span>prompt tokens: {result.usage?.prompt_tokens ?? 0}</span>
                        <span>completion tokens: {result.usage?.completion_tokens ?? 0}</span>
                      </div>
                    </div>

                    {result.claim_results.length > 0 && (
                      <div className="claims-block">
                        <div className="section-head">
                          <div className="section-title">Claim Verification</div>
                          <div className="tool-sub">DeBERTa NLI · sentence-level</div>
                        </div>

                        <div className="claim-list">
                          {result.claim_results.map((cr, i) => {
                            const cfg = claimConfig[cr.verdict];
                            return (
                              <div key={i} className="claim-item">
                                <div
                                  className="claim-icon"
                                  style={{
                                    background: `${cfg.color}18`,
                                    color: cfg.color,
                                    border: `1px solid ${cfg.color}40`,
                                  }}
                                >
                                  {cfg.icon}
                                </div>
                                <div>
                                  <div className="claim-text">{cr.claim}</div>
                                  <div className="claim-meta mono">
                                    {cr.verdict} · confidence {(cr.confidence * 100).toFixed(1)}%
                                  </div>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>
          )}
        </main>
      </div>
    </>
  );
}