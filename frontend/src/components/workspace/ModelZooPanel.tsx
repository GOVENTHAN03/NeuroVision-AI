import {
  Brain,
  ChevronDown,
  Cpu,
  FlaskConical,
  Loader2,
  Radiation,
  ScanLine,
  ShieldCheck,
  SlidersHorizontal,
  Timer,
  Zap,
} from "lucide-react";
import { useAppStore } from "../../store/appStore";
import { MODEL_ZOO, MODALITY_LABEL, type Modality, type Task } from "../../lib/data";
import type { ReactNode } from "react";

const TASKS: { id: Task; label: string }[] = [
  { id: "classification", label: "Classification" },
  { id: "segmentation", label: "Segmentation" },
];

const MOD_ICONS: Record<Modality, ReactNode> = {
  MRI: <Brain className="w-3.5 h-3.5" />,
  CT: <ScanLine className="w-3.5 h-3.5" />,
  XR: <Radiation className="w-3.5 h-3.5" />,
};

function Field({
  label,
  icon,
  children,
}: {
  label: string;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <label className="block">
      <span className="flex items-center gap-1.5 text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500 mb-1.5">
        {icon} {label}
      </span>
      <div className="relative">
        {children}
        <ChevronDown className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-600" />
      </div>
    </label>
  );
}

const selectCls =
  "w-full h-11 appearance-none rounded-xl bg-slate-950/60 border border-white/[0.09] px-3.5 pr-9 text-[13px] text-slate-100 outline-none cursor-pointer hover:border-white/20 focus:border-cyan-400/60 focus:shadow-[0_0_18px_-4px_rgba(34,211,238,0.5)] transition-all duration-300 [&>option]:bg-slate-900";

function Toggle({
  label,
  on,
  onClick,
  tint,
}: {
  label: string;
  on: boolean;
  onClick: () => void;
  tint: string;
}) {
  return (
    <button
      onClick={onClick}
      className={`w-full flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[12px] transition-all duration-300 ${
        on
          ? "border-cyan-400/30 bg-cyan-400/[0.06] text-slate-200"
          : "border-white/[0.07] bg-white/[0.02] text-slate-500 hover:text-slate-400"
      }`}
    >
      <span className="flex items-center gap-2">
        <span className={`w-1.5 h-1.5 rounded-full ${on ? tint : "bg-slate-700"}`} />
        {label}
      </span>
      <span
        className={`relative w-8 h-[18px] rounded-full transition-colors duration-300 ${on ? "bg-cyan-400/70 shadow-[0_0_10px_rgba(34,211,238,0.6)]" : "bg-slate-700/70"}`}
      >
        <span
          className={`absolute top-[2px] w-[14px] h-[14px] rounded-full bg-white transition-all duration-300 ${on ? "left-[16px]" : "left-[2px]"}`}
        />
      </span>
    </button>
  );
}

export default function ModelZooPanel() {
  const task = useAppStore((s) => s.task);
  const modality = useAppStore((s) => s.modality);
  const modelId = useAppStore((s) => s.modelId);
  const threshold = useAppStore((s) => s.threshold);
  const overlays = useAppStore((s) => s.overlays);
  const status = useAppStore((s) => s.status);
  const progress = useAppStore((s) => s.progress);
  const step = useAppStore((s) => s.step);
  const setTask = useAppStore((s) => s.setTask);
  const setModality = useAppStore((s) => s.setModality);
  const setModelId = useAppStore((s) => s.setModelId);
  const setThreshold = useAppStore((s) => s.setThreshold);
  const toggleOverlay = useAppStore((s) => s.toggleOverlay);
  const runAnalysis = useAppStore((s) => s.runAnalysis);

  const models = MODEL_ZOO[modality];
  const active = models.find((m) => m.id === modelId) ?? models[0];

  return (
    <div className="glass rounded-2xl p-5 space-y-5 h-full">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-cyan-400" />
          <h2 className="font-display font-semibold text-white">Model Zoo</h2>
        </div>
        <span className="flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-violet-500/15 border border-violet-400/30 text-violet-300 font-mono text-[10px] font-semibold">
          <Cpu className="w-3 h-3" /> v4.2
        </span>
      </div>

      {/* Task */}
      <Field label="Clinical Task" icon={<FlaskConical className="w-3 h-3" />}>
        <select value={task} onChange={(e) => setTask(e.target.value as Task)} className={selectCls}>
          {TASKS.map((t) => (
            <option key={t.id} value={t.id}>
              {t.label}
            </option>
          ))}
        </select>
      </Field>

      {/* Modality */}
      <Field label="Imaging Modality" icon={<ShieldCheck className="w-3 h-3" />}>
        <select value={modality} onChange={(e) => setModality(e.target.value as Modality)} className={selectCls}>
          {(Object.keys(MODALITY_LABEL) as Modality[]).map((m) => (
            <option key={m} value={m}>
              {MODALITY_LABEL[m]}
            </option>
          ))}
        </select>
      </Field>

      {/* Foundation model */}
      <Field label="Foundation Model" icon={<Cpu className="w-3 h-3" />}>
        <select value={modelId} onChange={(e) => setModelId(e.target.value)} className={selectCls}>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label} · {m.params}
            </option>
          ))}
        </select>
      </Field>

      {/* Active model card */}
      <div className="rounded-xl border border-violet-400/25 bg-violet-500/[0.06] p-4 animate-fade-up" key={active.id}>
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            {MOD_ICONS[modality]}
            <span className="font-display font-semibold text-[14px] text-white">{active.label}</span>
          </div>
          <span className="px-1.5 py-0.5 rounded bg-violet-500/25 border border-violet-400/40 text-[9px] font-mono font-bold tracking-[0.14em] text-violet-200">
            {active.foundation ? "FOUNDATION" : "CUSTOM"}
          </span>
        </div>
        <p className="text-[11px] text-slate-500 leading-snug">{active.trainedOn}</p>
        <div className="flex items-center justify-between mt-3">
          <span className="font-mono text-[10px] text-slate-500">
            PARAMS <span className="text-slate-300">{active.params}</span>
          </span>
          <span className="font-mono text-[10px] text-emerald-300">
            {active.accuracy.toFixed(2)}% ACC
          </span>
        </div>
      </div>

      {/* Threshold */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500">
            Confidence Threshold · τ
          </span>
          <span className="font-mono text-[11px] text-cyan-300">{(threshold * 100).toFixed(0)}%</span>
        </div>
        <input
          type="range"
          min={5}
          max={95}
          value={threshold * 100}
          onChange={(e) => setThreshold(+e.target.value / 100)}
          className="slider w-full"
        />
        <p className="text-[10px] text-slate-600 mt-1.5">Suppresses reported findings below τ</p>
      </div>

      {/* Overlays */}
      <div className="space-y-2">
        <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500">
          Explainability Overlays
        </span>
        <Toggle label="Grad-CAM Heatmap" on={overlays.gradcam} onClick={() => toggleOverlay("gradcam")} tint="bg-cyan-400" />
        <Toggle label="ROI Bounding Box" on={overlays.bbox} onClick={() => toggleOverlay("bbox")} tint="bg-rose-400" />
        <Toggle label="Uncertainty Field" on={overlays.uncertainty} onClick={() => toggleOverlay("uncertainty")} tint="bg-violet-400" />
      </div>

      {/* Run */}
      <div className="pt-1">
        <button
          onClick={runAnalysis}
          disabled={status === "running"}
          className={`group relative w-full h-12 rounded-xl font-semibold text-[13.5px] flex items-center justify-center gap-2.5 transition-all duration-300 active:scale-[0.98] ${
            status === "running"
              ? "border border-cyan-400/40 bg-cyan-400/10 text-cyan-300 cursor-wait"
              : "text-[#04121b] bg-gradient-to-r from-cyan-400 via-sky-400 to-cyan-400 bg-[length:200%_100%] hover:bg-right hover:shadow-[0_0_44px_-6px_rgba(34,211,238,0.9)]"
          }`}
        >
          {status === "running" ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {progress}% · RUNNING
            </>
          ) : (
            <>
              <Zap className="w-4 h-4" />
              {status === "done" ? "Re-Run AI Analysis" : "Run AI Analysis"}
            </>
          )}
        </button>
        <div className="flex items-center justify-between mt-2.5 font-mono text-[10px] text-slate-600">
          <span className="flex items-center gap-1.5 min-w-0">
            <Timer className="w-3 h-3 shrink-0" />
            <span className="truncate">{status === "running" ? step : "≈1.8s on A100-80G · CUDA:0"}</span>
          </span>
          <span className="text-slate-700 shrink-0">weights cached</span>
        </div>
      </div>
    </div>
  );
}
