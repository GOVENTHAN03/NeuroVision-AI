import { CheckCircle2, Info, XCircle, X } from "lucide-react";
import { useAppStore } from "../store/appStore";

const ICONS = {
  success: <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />,
  error: <XCircle className="w-4 h-4 text-rose-400 shrink-0" />,
  info: <Info className="w-4 h-4 text-cyan-400 shrink-0" />,
};

const BORDER = {
  success: "border-emerald-400/30 shadow-[0_0_30px_-8px_rgba(52,211,153,0.5)]",
  error: "border-rose-400/30 shadow-[0_0_30px_-8px_rgba(251,113,133,0.5)]",
  info: "border-cyan-400/30 shadow-[0_0_30px_-8px_rgba(34,211,238,0.5)]",
};

export default function Toasts() {
  const toasts = useAppStore((s) => s.toasts);
  const dismiss = useAppStore((s) => s.dismissToast);
  return (
    <div className="fixed bottom-5 right-5 z-[100] flex flex-col gap-2 w-[340px] max-w-[calc(100vw-2rem)]">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`glass rounded-xl px-4 py-3 flex items-start gap-3 border ${BORDER[t.kind]} animate-fade-up`}
        >
          <span className="mt-0.5">{ICONS[t.kind]}</span>
          <p className="text-[13px] leading-snug text-slate-200 flex-1">{t.message}</p>
          <button
            onClick={() => dismiss(t.id)}
            className="text-slate-500 hover:text-white transition-colors"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
}
