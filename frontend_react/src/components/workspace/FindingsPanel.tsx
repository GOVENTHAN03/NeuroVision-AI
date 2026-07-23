import { useEffect, useState } from "react";
import {
  AlertTriangle,
  BadgeCheck,
  Box,
  Check,
  Cpu,
  FileDown,
  Loader2,
  Ruler,
  ScanSearch,
  ShieldCheck,
  X,
} from "lucide-react";
import { useAppStore } from "../../store/appStore";
import { generatePdfReport } from "../../lib/report";
import type { AnalysisResult, ScanRow, Severity } from "../../lib/data";

const LEVEL: Record<Severity, { bar: string; text: string }> = {
  high: { bar: "from-rose-500 to-rose-400 shadow-[0_0_12px_-1px_rgba(244,63,94,0.8)]", text: "text-rose-300" },
  mod: { bar: "from-amber-500 to-amber-400 shadow-[0_0_12px_-1px_rgba(245,158,11,0.7)]", text: "text-amber-300" },
  low: { bar: "from-cyan-400 to-teal-300 shadow-[0_0_12px_-1px_rgba(34,211,238,0.7)]", text: "text-cyan-300" },
};

function Bars({ result }: { result: AnalysisResult }) {
  const threshold = useAppStore((s) => s.threshold);
  const [on, setOn] = useState(false);
  useEffect(() => {
    setOn(false);
    const t = window.setTimeout(() => setOn(true), 60);
    return () => window.clearTimeout(t);
  }, [result]);
  return (
    <div className="space-y-3">
      {result.probabilities.map((p, i) => {
        const suppressed = p.value < threshold;
        return (
          <div key={p.label} className={`transition-opacity duration-300 ${suppressed ? "opacity-30" : ""}`}>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[12px] text-slate-300 flex items-center gap-1.5">
                {p.label}
                {suppressed && <span className="font-mono text-[9px] text-slate-600">below τ</span>}
              </span>
              <span className={`font-mono text-[11.5px] font-medium ${LEVEL[p.level].text}`}>
                {(p.value * 100).toFixed(1)}%
              </span>
            </div>
            <div className="h-[7px] rounded-full bg-white/[0.05] overflow-hidden">
              <div
                className={`h-full rounded-full bg-gradient-to-r bar-fill ${LEVEL[p.level].bar}`}
                style={{ width: on ? `${p.value * 100}%` : "0%", transitionDelay: `${i * 110}ms` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function Skeleton() {
  return (
    <div className="space-y-4 animate-fade-up">
      <div className="skeleton h-9 w-2/3" />
      <div className="skeleton h-28" />
      <div className="space-y-2.5 pt-1">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="skeleton h-4" style={{ width: `${92 - i * 13}%` }} />
        ))}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <div className="skeleton h-20" />
        <div className="skeleton h-20" />
      </div>
      <div className="skeleton h-11" />
    </div>
  );
}

export default function FindingsPanel({ scan }: { scan: ScanRow | null }) {
  const status = useAppStore((s) => s.status);
  const result = useAppStore((s) => s.result);
  const hitl = useAppStore((s) => s.hitl);
  const setHitl = useAppStore((s) => s.setHitl);
  const user = useAppStore((s) => s.user);
  const threshold = useAppStore((s) => s.threshold);
  const pushToast = useAppStore((s) => s.pushToast);
  const [hitlAt, setHitlAt] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);

  const stamp = () =>
    new Date().toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });

  const handleHitl = (next: "verified" | "rejected") => {
    if (hitl === next) {
      setHitl("pending");
      setHitlAt(null);
      return;
    }
    setHitl(next);
    setHitlAt(stamp());
    pushToast(
      next === "verified" ? "Finding verified — attestation added to report" : "Finding rejected — routed to active-learning queue",
      next === "verified" ? "success" : "error"
    );
  };

  const handleExport = async () => {
    if (!result) return;
    setExporting(true);
    try {
      await generatePdfReport({ scan, result, user, hitl, hitlAt, threshold });
      pushToast("PDF report generated and downloaded", "success");
    } catch {
      pushToast("Report generation failed", "error");
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="glass rounded-2xl p-5 h-full flex flex-col gap-5">
      <div className="flex items-center justify-between">
        <h2 className="font-display font-semibold text-white">Diagnostic Findings</h2>
        {status === "done" && (
          <span className="font-mono text-[10px] text-slate-500">
            {(result!.inferenceMs / 1000).toFixed(2)}s · CUDA:0
          </span>
        )}
      </div>

      {status === "idle" && (
        <div className="flex-1 grid place-items-center text-center py-10 animate-fade-up">
          <div>
            <div className="mx-auto grid place-items-center w-16 h-16 rounded-2xl border-2 border-dashed border-cyan-400/25 bg-cyan-400/[0.04] text-cyan-400/70 mb-4">
              <ScanSearch className="w-7 h-7" strokeWidth={1.5} />
            </div>
            <p className="text-sm font-semibold text-slate-300">Awaiting analysis</p>
            <p className="text-[12px] text-slate-500 mt-1.5 max-w-[220px] leading-relaxed">
              Configure the model zoo, then press{" "}
              <span className="text-cyan-300">Run AI Analysis</span> to surface findings.
            </p>
          </div>
        </div>
      )}

      {status === "running" && <Skeleton />}

      {status === "done" && result && (
        <div className="flex-1 min-h-0 flex flex-col gap-5 overflow-y-auto pr-1 -mr-1">
          {/* Accuracy badge */}
          <div className="flex flex-wrap items-center gap-2 animate-fade-up">
            <span className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-400/40 text-emerald-300 font-mono text-[11px] font-semibold shadow-[0_0_22px_-4px_rgba(52,211,153,0.7)]">
              <BadgeCheck className="w-3.5 h-3.5" />
              Trained Accuracy {result.accuracy.toFixed(1)}%
            </span>
            <span className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-full bg-violet-500/10 border border-violet-400/30 text-violet-300 font-mono text-[10px]">
              <Cpu className="w-3 h-3" /> {result.model}
            </span>
          </div>

          {/* Primary finding */}
          <div className="rounded-xl border border-rose-400/30 bg-rose-500/[0.07] p-4 shadow-[inset_0_0_30px_-18px_rgba(244,63,94,0.8)] animate-fade-up" style={{ animationDelay: "80ms" }}>
            <div className="flex items-center justify-between mb-2">
              <span className="flex items-center gap-1.5 font-mono text-[9.5px] font-bold tracking-[0.2em] text-rose-300">
                <AlertTriangle className="w-3.5 h-3.5" /> PRIMARY FINDING
              </span>
              <span className="px-2 py-0.5 rounded-full bg-rose-500/20 border border-rose-400/40 text-[9.5px] font-mono font-bold text-rose-200 tracking-wider">
                {result.severity === "high" ? "HIGH PRIORITY" : "MODERATE"}
              </span>
            </div>
            <p className="text-[13.5px] font-semibold text-rose-100 leading-snug">{result.primaryFinding}</p>
            <p className="text-[11.5px] text-rose-300/60 mt-1.5">{result.region}</p>
            <div className="flex items-end justify-between mt-3 pt-3 border-t border-rose-400/15">
              <span className="font-mono text-[10px] text-rose-300/50">MODEL CERTAINTY</span>
              <span className="font-display text-2xl font-bold text-rose-200">
                {(result.certainty * 100).toFixed(1)}
                <span className="text-sm text-rose-300/60">%</span>
              </span>
            </div>
          </div>

          {/* Probability breakdown */}
          <div className="animate-fade-up" style={{ animationDelay: "140ms" }}>
            <div className="flex items-center justify-between mb-3">
              <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500">
                Probability Breakdown
              </span>
              <span className="font-mono text-[9.5px] text-slate-600">τ = {(threshold * 100).toFixed(0)}%</span>
            </div>
            <Bars result={result} />
          </div>

          {/* Volumetrics */}
          <div className="grid grid-cols-2 gap-3 animate-fade-up" style={{ animationDelay: "200ms" }}>
            <div className="rounded-xl border border-white/[0.08] bg-slate-950/50 p-3.5 hover:border-cyan-400/30 hover:scale-[1.03] transition-all duration-300">
              <div className="flex items-center gap-1.5 text-slate-500 mb-2">
                <Box className="w-3.5 h-3.5 text-cyan-400" />
                <span className="text-[9.5px] font-mono uppercase tracking-[0.14em]">Lesion Volume</span>
              </div>
              <div className="font-display text-xl font-bold text-white">
                {result.lesionVolume}
                <span className="text-[11px] font-normal text-slate-500"> cm³</span>
              </div>
              <div className="font-mono text-[9.5px] text-emerald-400 mt-0.5">within ROI-01 mask</div>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-slate-950/50 p-3.5 hover:border-cyan-400/30 hover:scale-[1.03] transition-all duration-300">
              <div className="flex items-center gap-1.5 text-slate-500 mb-2">
                <Ruler className="w-3.5 h-3.5 text-cyan-400" />
                <span className="text-[9.5px] font-mono uppercase tracking-[0.14em]">Max Diameter</span>
              </div>
              <div className="font-display text-xl font-bold text-white">
                {result.maxDiameter}
                <span className="text-[11px] font-normal text-slate-500"> mm</span>
              </div>
              <div className="font-mono text-[9.5px] text-slate-500 mt-0.5">transverse plane</div>
            </div>
          </div>
          {result.dice && (
            <div className="font-mono text-[10px] text-slate-500 -mt-2 animate-fade-up" style={{ animationDelay: "230ms" }}>
              SEG QUALITY · Dice <span className="text-emerald-300">{result.dice.toFixed(2)}</span> · HD95{" "}
              <span className="text-emerald-300">{result.hd95?.toFixed(1)}mm</span>
            </div>
          )}

          {/* Human-in-the-loop */}
          <div className="animate-fade-up" style={{ animationDelay: "260ms" }}>
            <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500">
              Human-in-the-Loop
            </span>
            <div className="grid grid-cols-2 gap-3 mt-2.5">
              <button
                onClick={() => handleHitl("verified")}
                className={`h-10 rounded-xl border text-[12.5px] font-semibold flex items-center justify-center gap-2 transition-all duration-300 active:scale-[0.97] ${
                  hitl === "verified"
                    ? "bg-emerald-500/90 text-[#031a10] border-emerald-400 shadow-[0_0_28px_-4px_rgba(52,211,153,0.8)]"
                    : "border-emerald-400/30 bg-emerald-500/[0.07] text-emerald-300 hover:bg-emerald-500/15 hover:shadow-[0_0_20px_-4px_rgba(52,211,153,0.6)]"
                }`}
              >
                <Check className="w-4 h-4" /> Verify Finding
              </button>
              <button
                onClick={() => handleHitl("rejected")}
                className={`h-10 rounded-xl border text-[12.5px] font-semibold flex items-center justify-center gap-2 transition-all duration-300 active:scale-[0.97] ${
                  hitl === "rejected"
                    ? "bg-rose-500/90 text-white border-rose-400 shadow-[0_0_28px_-4px_rgba(244,63,94,0.8)]"
                    : "border-rose-400/30 bg-rose-500/[0.07] text-rose-300 hover:bg-rose-500/15 hover:shadow-[0_0_20px_-4px_rgba(244,63,94,0.6)]"
                }`}
              >
                <X className="w-4 h-4" /> Reject Finding
              </button>
            </div>
            {hitl !== "pending" && (
              <div
                className={`mt-2.5 flex items-center gap-2 px-3 py-2 rounded-lg border font-mono text-[10.5px] animate-fade-up ${
                  hitl === "verified"
                    ? "border-emerald-400/25 bg-emerald-500/[0.06] text-emerald-300"
                    : "border-rose-400/25 bg-rose-500/[0.06] text-rose-300"
                }`}
              >
                <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
                {hitl === "verified" ? "VERIFIED" : "REJECTED"} · {user?.name} · {hitlAt}
              </div>
            )}
          </div>

          {/* Export */}
          <button
            onClick={handleExport}
            disabled={exporting}
            className="mt-auto w-full h-12 rounded-xl font-semibold text-[13px] flex items-center justify-center gap-2.5 border border-cyan-400/40 bg-gradient-to-r from-cyan-500/15 to-emerald-500/15 text-cyan-200 hover:from-cyan-500/25 hover:to-emerald-500/25 hover:shadow-[0_0_36px_-6px_rgba(34,211,238,0.7)] active:scale-[0.98] transition-all duration-300 disabled:opacity-60"
          >
            {exporting ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" /> Compiling report…
              </>
            ) : (
              <>
                <FileDown className="w-4 h-4" /> Generate PDF Report
              </>
            )}
          </button>
        </div>
      )}
    </div>
  );
}
