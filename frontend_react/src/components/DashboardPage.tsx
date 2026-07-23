import { useRef, useState, type DragEvent } from "react";
import {
  Activity,
  Bone,
  Brain,
  ChevronRight,
  Clock3,
  Cpu,
  FileScan,
  Gauge,
  HardDrive,
  ListChecks,
  Radiation,
  ScanLine,
  UploadCloud,
  X,
  Zap,
} from "lucide-react";
import TopNav from "./TopNav";
import { useAppStore } from "../store/appStore";
import { ACTIVE_PIPELINES, type Modality, type ScanStatus } from "../lib/data";

const MOD_ICON: Record<Modality, React.ReactNode> = {
  MRI: <Brain className="w-3.5 h-3.5" />,
  CT: <ScanLine className="w-3.5 h-3.5" />,
  XR: <Radiation className="w-3.5 h-3.5" />,
};

const MOD_STYLE: Record<Modality, string> = {
  MRI: "text-violet-300 bg-violet-500/10 border-violet-400/25",
  CT: "text-cyan-300 bg-cyan-500/10 border-cyan-400/25",
  XR: "text-sky-300 bg-sky-500/10 border-sky-400/25",
};

const STATUS_STYLE: Record<ScanStatus, { dot: string; label: string }> = {
  anomaly: { dot: "bg-rose-400 shadow-[0_0_8px_2px_rgba(251,113,133,0.6)]", label: "Anomaly" },
  review: { dot: "bg-amber-400 shadow-[0_0_8px_2px_rgba(251,191,36,0.5)]", label: "Review" },
  normal: { dot: "bg-emerald-400 shadow-[0_0_8px_2px_rgba(52,211,153,0.5)]", label: "Normal" },
  queued: { dot: "bg-slate-500 animate-blink", label: "Queued" },
};

function confidencePill(c: number | null) {
  if (c === null)
    return (
      <span className="font-mono text-[12px] text-slate-600">––</span>
    );
  const pct = c * 100;
  const cls =
    pct >= 90
      ? "text-emerald-300 bg-emerald-500/10 border-emerald-400/30"
      : pct >= 78
        ? "text-amber-300 bg-amber-500/10 border-amber-400/30"
        : "text-rose-300 bg-rose-500/10 border-rose-400/30";
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11.5px] font-mono font-medium ${cls}`}>
      <span className="w-1.5 h-1.5 rounded-full bg-current" />
      {pct.toFixed(1)}%
    </span>
  );
}

export default function DashboardPage() {
  const user = useAppStore((s) => s.user);
  const scans = useAppStore((s) => s.scans);
  const query = useAppStore((s) => s.query);
  const modalityFilter = useAppStore((s) => s.modalityFilter);
  const setModalityFilter = useAppStore((s) => s.setModalityFilter);
  const openStudy = useAppStore((s) => s.openStudy);
  const upload = useAppStore((s) => s.upload);
  const ingestFile = useAppStore((s) => s.ingestFile);
  const cancelUpload = useAppStore((s) => s.cancelUpload);
  const pushToast = useAppStore((s) => s.pushToast);

  const [drag, setDrag] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const hour = new Date().getHours();
  const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
  const today = new Date().toLocaleDateString("en-US", {
    weekday: "long",
    month: "long",
    day: "numeric",
    year: "numeric",
  });

  const q = query.trim().toLowerCase();
  const filtered = scans.filter(
    (s) =>
      (modalityFilter === "ALL" || s.modality === modalityFilter) &&
      (!q ||
        s.id.toLowerCase().includes(q) ||
        s.finding.toLowerCase().includes(q) ||
        s.modality.toLowerCase().includes(q))
  );

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    ingestFile(f ? f.name : "study_batch_4412.dcm");
  };

  const stats = [
    { icon: <FileScan className="w-5 h-5" />, tint: "text-cyan-400 bg-cyan-500/10 border-cyan-400/20", label: "Studies Processed · 24h", value: String(scans.length + 139), trend: "+12% vs avg", trendTint: "text-emerald-400" },
    { icon: <Zap className="w-5 h-5" />, tint: "text-violet-400 bg-violet-500/10 border-violet-400/20", label: "Avg. Inference Latency", value: "1.24s", trend: "−0.18s", trendTint: "text-emerald-400" },
    { icon: <Cpu className="w-5 h-5" />, tint: "text-emerald-400 bg-emerald-500/10 border-emerald-400/20", label: "GPU Nodes Online", value: "3 / 3", trend: "A100-80G cluster", trendTint: "text-slate-500" },
    { icon: <ListChecks className="w-5 h-5" />, tint: "text-amber-400 bg-amber-500/10 border-amber-400/20", label: "Pending HITL Review", value: String(scans.filter((s) => s.status === "review" || s.status === "queued").length), trend: "2 high priority", trendTint: "text-rose-400" },
  ];

  return (
    <div className="min-h-screen">
      <TopNav />
      <main className="max-w-[1440px] mx-auto px-4 sm:px-6 py-8 space-y-7">
        {/* Welcome */}
        <div className="flex flex-wrap items-end justify-between gap-4 animate-fade-up">
          <div>
            <h1 className="font-display text-[26px] sm:text-3xl font-bold tracking-tight text-white">
              {greeting}, {user?.name?.split(" ").slice(0, 2).join(" ")}
            </h1>
            <p className="text-sm text-slate-500 mt-1 flex items-center gap-2">
              <Clock3 className="w-3.5 h-3.5" /> {today} · Dept. of Radiology & Neuroimaging
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <span className="flex items-center gap-2 px-3.5 py-1.5 rounded-full border border-emerald-400/25 bg-emerald-500/[0.07] text-emerald-300 text-[11.5px] font-mono">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-blink" />
              ALL SYSTEMS NOMINAL
            </span>
            <span className="hidden sm:flex items-center gap-2 px-3.5 py-1.5 rounded-full border border-white/[0.08] bg-slate-900/60 text-slate-400 text-[11.5px] font-mono">
              <HardDrive className="w-3.5 h-3.5" /> PACS · SYNCED
            </span>
          </div>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {stats.map((s, i) => (
            <div
              key={i}
              className="glass rounded-2xl p-5 hover:scale-[1.02] hover:border-cyan-400/25 transition-all duration-300 cursor-default animate-fade-up"
              style={{ animationDelay: `${i * 70}ms` }}
            >
              <div className="flex items-center justify-between mb-4">
                <span className={`grid place-items-center w-10 h-10 rounded-xl border ${s.tint}`}>{s.icon}</span>
                <span className={`text-[10.5px] font-mono ${s.trendTint}`}>{s.trend}</span>
              </div>
              <div className="font-display text-2xl font-bold text-white tracking-tight">{s.value}</div>
              <div className="text-[11px] text-slate-500 mt-0.5">{s.label}</div>
            </div>
          ))}
        </div>

        <div className="grid lg:grid-cols-3 gap-6 items-start">
          {/* Left column: upload + table */}
          <div className="lg:col-span-2 space-y-6">
            {/* Upload zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDrag(true);
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={onDrop}
              onClick={() => fileRef.current?.click()}
              className={`group relative rounded-2xl border-2 border-dashed p-8 sm:p-10 text-center cursor-pointer transition-all duration-300 animate-fade-up ${
                drag
                  ? "border-cyan-400 bg-cyan-400/[0.07] shadow-[0_0_60px_-10px_rgba(34,211,238,0.6)] scale-[1.01]"
                  : "border-cyan-400/25 bg-slate-900/40 hover:border-cyan-400/60 hover:bg-cyan-400/[0.04] hover:shadow-[0_0_40px_-10px_rgba(34,211,238,0.45)]"
              }`}
              style={{ animationDelay: "280ms" }}
            >
              <input
                ref={fileRef}
                type="file"
                className="hidden"
                accept=".dcm,.nii,.nii.gz,.mha,.zip"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) ingestFile(f.name);
                  e.target.value = "";
                }}
              />
              {upload ? (
                <div className="max-w-md mx-auto">
                  <div className="flex items-center justify-between mb-3">
                    <span className="flex items-center gap-2 text-sm text-cyan-300 font-mono truncate">
                      <FileScan className="w-4 h-4 animate-blink" /> {upload.name}
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        cancelUpload();
                        pushToast("Upload cancelled", "info");
                      }}
                      className="text-slate-500 hover:text-rose-400 transition-colors"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                  <div className="h-2 rounded-full bg-white/[0.06] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-violet-500 transition-all duration-200"
                      style={{ width: `${upload.progress}%` }}
                    />
                  </div>
                  <div className="flex justify-between mt-2 text-[11px] font-mono text-slate-500">
                    <span>De-identifying DICOM headers…</span>
                    <span className="text-cyan-300">{upload.progress}%</span>
                  </div>
                </div>
              ) : (
                <>
                  <div className="mx-auto grid place-items-center w-14 h-14 rounded-2xl bg-cyan-500/10 border border-cyan-400/25 text-cyan-300 mb-4 group-hover:scale-110 group-hover:shadow-[0_0_30px_-4px_rgba(34,211,238,0.7)] transition-all duration-300">
                    <UploadCloud className="w-7 h-7" strokeWidth={1.6} />
                  </div>
                  <h3 className="font-display text-lg font-semibold text-white">
                    Upload New Study <span className="text-cyan-400">( DICOM / NIfTI )</span>
                  </h3>
                  <p className="text-[13px] text-slate-500 mt-1.5">
                    Drag & drop imaging files, or click to browse · .dcm .nii.gz .mha supported
                  </p>
                  <p className="text-[10.5px] font-mono text-slate-600 mt-3 uppercase tracking-[0.18em]">
                    Auto de-identification · AES-256 at rest
                  </p>
                </>
              )}
            </div>

            {/* Recent scans table */}
            <div className="glass rounded-2xl overflow-hidden animate-fade-up" style={{ animationDelay: "360ms" }}>
              <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 border-b border-white/[0.06]">
                <div className="flex items-center gap-3">
                  <h2 className="font-display font-semibold text-white">Recent Scans</h2>
                  <span className="px-2 py-0.5 rounded-md bg-cyan-500/10 border border-cyan-400/20 text-cyan-300 text-[11px] font-mono">
                    {filtered.length}
                  </span>
                </div>
                <div className="flex items-center gap-1.5 p-1 rounded-full bg-slate-950/60 border border-white/[0.06]">
                  {(["ALL", "MRI", "CT", "XR"] as const).map((m) => (
                    <button
                      key={m}
                      onClick={() => setModalityFilter(m)}
                      className={`px-3 py-1 rounded-full text-[11px] font-mono font-medium transition-all duration-300 ${
                        modalityFilter === m
                          ? "bg-cyan-400/15 text-cyan-300 border border-cyan-400/30 shadow-[0_0_14px_-2px_rgba(34,211,238,0.6)]"
                          : "text-slate-500 hover:text-slate-300 border border-transparent"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left min-w-[720px]">
                  <thead>
                    <tr className="text-[10px] font-mono uppercase tracking-[0.16em] text-slate-600 border-b border-white/[0.05]">
                      <th className="px-5 py-3 font-medium">Patient ID</th>
                      <th className="px-4 py-3 font-medium">Modality</th>
                      <th className="px-4 py-3 font-medium">Primary Finding</th>
                      <th className="px-4 py-3 font-medium">Model Confidence</th>
                      <th className="px-4 py-3 font-medium">Status</th>
                      <th className="px-4 py-3 font-medium">Date</th>
                      <th className="px-4 py-3" />
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((s) => (
                      <tr
                        key={s.id}
                        onClick={() => openStudy(s.id)}
                        className="group border-b border-white/[0.04] hover:bg-white/[0.035] cursor-pointer transition-colors duration-200"
                      >
                        <td className="px-5 py-3.5">
                          <span className="font-mono text-[13px] text-cyan-300 group-hover:text-cyan-200">
                            {s.id}
                          </span>
                          <span className="block text-[10px] text-slate-600">{s.name}</span>
                        </td>
                        <td className="px-4 py-3.5">
                          <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-mono font-medium ${MOD_STYLE[s.modality]}`}>
                            {MOD_ICON[s.modality]} {s.modality}
                          </span>
                        </td>
                        <td className="px-4 py-3.5 max-w-[260px]">
                          <span className={`text-[13px] leading-snug block truncate ${s.status === "queued" ? "text-slate-500 italic" : "text-slate-300"}`}>
                            {s.finding}
                          </span>
                        </td>
                        <td className="px-4 py-3.5">{confidencePill(s.confidence)}</td>
                        <td className="px-4 py-3.5">
                          <span className="flex items-center gap-2 text-[11.5px] text-slate-400">
                            <span className={`w-2 h-2 rounded-full ${STATUS_STYLE[s.status].dot}`} />
                            {STATUS_STYLE[s.status].label}
                          </span>
                        </td>
                        <td className="px-4 py-3.5">
                          <span className="text-[11.5px] font-mono text-slate-500 whitespace-nowrap">{s.date}</span>
                        </td>
                        <td className="px-4 py-3.5 pr-5">
                          <ChevronRight className="w-4 h-4 text-slate-600 group-hover:text-cyan-300 group-hover:translate-x-1 transition-all duration-300" />
                        </td>
                      </tr>
                    ))}
                    {filtered.length === 0 && (
                      <tr>
                        <td colSpan={7} className="px-5 py-10 text-center text-[13px] text-slate-500">
                          No studies match the current filter.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Right column: active pipeline */}
          <div className="glass rounded-2xl p-5 animate-fade-up" style={{ animationDelay: "420ms" }}>
            <div className="flex items-center justify-between mb-5">
              <div>
                <h2 className="font-display font-semibold text-white">Active Pipeline</h2>
                <p className="text-[11px] text-slate-500 mt-0.5">Models resident in GPU memory</p>
              </div>
              <span className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-violet-500/10 border border-violet-400/25 text-violet-300 text-[10.5px] font-mono">
                <Cpu className="w-3 h-3" /> 3×A100
              </span>
            </div>

            <div className="space-y-3.5">
              {ACTIVE_PIPELINES.map((p, i) => (
                <div
                  key={p.name}
                  className="group rounded-xl border border-white/[0.07] bg-slate-950/40 p-4 hover:border-cyan-400/30 hover:scale-[1.02] hover:shadow-[0_0_30px_-10px_rgba(34,211,238,0.5)] transition-all duration-300 animate-fade-up"
                  style={{ animationDelay: `${460 + i * 70}ms` }}
                >
                  <div className="flex items-start justify-between gap-2 mb-1.5">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-display font-semibold text-[14px] text-white truncate">{p.name}</span>
                        <span className="px-1.5 py-0.5 rounded bg-violet-500/20 border border-violet-400/30 text-[9px] font-mono font-semibold text-violet-300 tracking-wider">
                          AI
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-500 mt-0.5">{p.target}</div>
                    </div>
                    <span
                      className={`flex items-center gap-1.5 text-[10px] font-mono shrink-0 ${p.status === "ACTIVE" ? "text-emerald-400" : "text-slate-500"}`}
                    >
                      <span className={`w-1.5 h-1.5 rounded-full ${p.status === "ACTIVE" ? "bg-emerald-400 animate-blink" : "bg-slate-600"}`} />
                      {p.status}
                    </span>
                  </div>

                  {/* sparkline */}
                  <div className="flex items-end gap-1 h-7 my-3">
                    {[42, 68, 51, 90, 63, 78, 100].map((h0, j) => (
                      <div
                        key={j}
                        className="flex-1 rounded-sm bg-gradient-to-t from-cyan-500/20 to-cyan-400/70 group-hover:to-violet-400/80 transition-all duration-500 animate-pulse-glow"
                        style={{
                          height: `${h0}%`,
                          animationDelay: `${j * 160 + i * 200}ms`,
                        }}
                      />
                    ))}
                  </div>

                  <div className="flex items-center justify-between text-[10.5px] font-mono text-slate-500 mb-1.5">
                    <span className="flex items-center gap-1.5">
                      <Gauge className="w-3 h-3" /> VRAM · {p.device}
                    </span>
                    <span>
                      {p.callsPerMin} infer/min ·{" "}
                      <span className="text-cyan-300">{p.vram}%</span>
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-white/[0.05] overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-1000 ${p.vram > 60 ? "bg-gradient-to-r from-cyan-400 to-violet-500" : "bg-gradient-to-r from-emerald-400 to-cyan-400"}`}
                      style={{ width: `${p.vram}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-5 flex items-center justify-between rounded-xl border border-emerald-400/20 bg-emerald-500/[0.05] px-4 py-3">
              <span className="flex items-center gap-2 text-[11.5px] text-emerald-300">
                <Activity className="w-3.5 h-3.5" /> Autoscale policy engaged
              </span>
              <span className="text-[10px] font-mono text-emerald-400/70">k8s · gpu-pool-eu</span>
            </div>
            <div className="mt-3 flex items-center gap-2 text-[10.5px] font-mono text-slate-600">
              <Bone className="w-3 h-3" /> Weights signed · SHA-256 verified before load
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
