import { ArrowLeft, Brain, Radiation, ScanLine, ShieldCheck } from "lucide-react";
import Logo from "../Logo";
import ModelZooPanel from "./ModelZooPanel";
import Viewport from "./Viewport";
import FindingsPanel from "./FindingsPanel";
import { useAppStore } from "../../store/appStore";

const MOD_CHIP = {
  MRI: { icon: Brain, cls: "text-violet-300 bg-violet-500/10 border-violet-400/25" },
  CT: { icon: ScanLine, cls: "text-cyan-300 bg-cyan-500/10 border-cyan-400/25" },
  XR: { icon: Radiation, cls: "text-sky-300 bg-sky-500/10 border-sky-400/25" },
} as const;

export default function StudyWorkspacePage() {
  const backToDashboard = useAppStore((s) => s.backToDashboard);
  const scans = useAppStore((s) => s.scans);
  const selectedScanId = useAppStore((s) => s.selectedScanId);
  const status = useAppStore((s) => s.status);
  const user = useAppStore((s) => s.user);
  const scan = scans.find((s) => s.id === selectedScanId) ?? null;
  const chip = scan ? MOD_CHIP[scan.modality] : null;
  const ChipIcon = chip?.icon;

  return (
    <div className="h-screen flex flex-col overflow-hidden">
      {/* Slim workspace header */}
      <header className="h-14 shrink-0 border-b border-white/[0.06] bg-[#070a12]/85 backdrop-blur-xl flex items-center gap-3 px-3 sm:px-4">
        <button
          onClick={backToDashboard}
          className="flex items-center gap-2 h-9 px-3 rounded-xl border border-white/[0.08] bg-slate-900/60 text-slate-300 text-[12.5px] font-medium hover:text-cyan-300 hover:border-cyan-400/40 hover:shadow-[0_0_18px_-4px_rgba(34,211,238,0.5)] transition-all duration-300"
        >
          <ArrowLeft className="w-4 h-4" />
          <span className="hidden sm:inline">Studies</span>
        </button>

        <div className="hidden lg:block">
          <Logo compact={false} />
        </div>

        <div className="flex items-center gap-2 min-w-0 ml-1">
          <span className="font-mono text-[13px] text-cyan-300 truncate">{scan?.id ?? "PT-0000"}</span>
          {chip && ChipIcon && (
            <span className={`hidden sm:inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border font-mono text-[10.5px] ${chip.cls}`}>
              <ChipIcon className="w-3 h-3" /> {scan!.modality}
            </span>
          )}
          <span className="hidden md:block font-mono text-[10.5px] text-slate-600 truncate">{scan?.date}</span>
        </div>

        <div className="ml-auto flex items-center gap-2.5">
          <span
            className={`hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full border font-mono text-[10px] ${
              status === "running"
                ? "border-cyan-400/40 bg-cyan-500/10 text-cyan-300"
                : status === "done"
                  ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-300"
                  : "border-white/[0.08] bg-slate-900/60 text-slate-500"
            }`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${status === "running" ? "bg-cyan-300" : status === "done" ? "bg-emerald-400" : "bg-slate-500"} animate-blink`} />
            {status === "running" ? "INFERENCE" : status === "done" ? "FINDINGS READY" : "STANDBY"}
          </span>
          <span className="hidden md:flex items-center gap-1.5 font-mono text-[10px] text-slate-600">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400/70" /> {user?.name}
          </span>
        </div>
      </header>

      {/* Three-column work surface */}
      <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-4 p-3 sm:p-4 overflow-y-auto lg:overflow-hidden">
        <aside className="order-2 lg:order-1 lg:w-[292px] xl:w-[308px] shrink-0 lg:overflow-y-auto lg:min-h-0">
          <ModelZooPanel />
        </aside>

        <section className="order-1 lg:order-2 flex-1 min-w-0 flex flex-col min-h-[540px] lg:min-h-0">
          <Viewport />
        </section>

        <aside className="order-3 lg:w-[320px] xl:w-[346px] shrink-0 lg:overflow-y-auto lg:min-h-0">
          <FindingsPanel scan={scan} />
        </aside>
      </div>
    </div>
  );
}
