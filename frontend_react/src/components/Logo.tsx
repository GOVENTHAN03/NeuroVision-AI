import { BrainCircuit } from "lucide-react";

export default function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-3 select-none">
      <div className="relative grid place-items-center w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-400/20 to-violet-500/20 border border-cyan-400/30 shadow-[0_0_24px_-4px_rgba(34,211,238,0.5)]">
        <BrainCircuit className="w-5 h-5 text-cyan-300" strokeWidth={1.8} />
        <span className="absolute -top-1 -right-1 w-2.5 h-2.5 rounded-full bg-emerald-400 border-2 border-[#070a12] animate-blink" />
      </div>
      {!compact && (
        <div className="leading-tight">
          <div className="font-display font-bold text-[15px] tracking-tight text-white">
            NeuroVision <span className="text-cyan-400">AI</span>
          </div>
          <div className="text-[10px] font-mono uppercase tracking-[0.22em] text-slate-500">
            Clinical Imaging
          </div>
        </div>
      )}
    </div>
  );
}
