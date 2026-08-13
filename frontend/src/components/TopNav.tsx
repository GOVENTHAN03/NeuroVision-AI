import { useEffect, useRef, useState } from "react";
import {
  Bell,
  ChevronDown,
  LogOut,
  Search,
  Sparkles,
  TriangleAlert,
  UserRound,
  ListChecks,
} from "lucide-react";
import Logo from "./Logo";
import { useAppStore } from "../store/appStore";

const NOTIFICATIONS = [
  {
    icon: <TriangleAlert className="w-4 h-4 text-rose-400" />,
    title: "High-priority finding queued",
    body: "PT-8412 · GBM probability 0.94 requires HITL review",
    time: "2m",
  },
  {
    icon: <Sparkles className="w-4 h-4 text-violet-400" />,
    title: "Model update available",
    body: "SwinUNETR v4.3 → +0.4 Dice on BraTS 2023",
    time: "1h",
  },
  {
    icon: <ListChecks className="w-4 h-4 text-emerald-400" />,
    title: "Batch inference complete",
    body: "14 CT studies processed · 3 flagged for review",
    time: "3h",
  },
];

export default function TopNav() {
  const user = useAppStore((s) => s.user);
  const query = useAppStore((s) => s.query);
  const setQuery = useAppStore((s) => s.setQuery);
  const logout = useAppStore((s) => s.logout);
  const [openNotif, setOpenNotif] = useState(false);
  const [openMenu, setOpenMenu] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const initials = (user?.name ?? "D C")
    .replace(/^Dr\.\s*/i, "")
    .split(" ")
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (e.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
        e.preventDefault();
        searchRef.current?.focus();
      }
      if (e.key === "Escape") {
        setOpenMenu(false);
        setOpenNotif(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b border-white/[0.06] bg-[#070a12]/80 backdrop-blur-xl">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center gap-4">
        <Logo />

        <div className="flex-1 hidden md:flex justify-center">
          <div className="relative w-full max-w-xl group">
            <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500 group-focus-within:text-cyan-400 transition-colors" />
            <input
              ref={searchRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search patients, studies, findings…"
              className="w-full h-10 rounded-full bg-slate-900/60 border border-white/[0.08] pl-11 pr-16 text-sm text-slate-200 placeholder:text-slate-600 outline-none focus:border-cyan-400/50 focus:shadow-[0_0_24px_-6px_rgba(34,211,238,0.5)] transition-all duration-300"
            />
            <kbd className="absolute right-4 top-1/2 -translate-y-1/2 font-mono text-[10px] text-slate-500 border border-white/10 rounded-md px-1.5 py-0.5 bg-white/[0.03]">
              /
            </kbd>
          </div>
        </div>

        <div className="flex items-center gap-2 ml-auto md:ml-0 relative">
          <button
            onClick={() => {
              setOpenNotif((v) => !v);
              setOpenMenu(false);
            }}
            className="relative grid place-items-center w-10 h-10 rounded-full border border-white/[0.08] bg-slate-900/60 text-slate-400 hover:text-cyan-300 hover:border-cyan-400/40 transition-all duration-300"
          >
            <Bell className="w-[18px] h-[18px]" />
            <span className="absolute top-2 right-2.5 w-2 h-2 rounded-full bg-rose-400 shadow-[0_0_8px_2px_rgba(251,113,133,0.7)] animate-blink" />
          </button>

          <button
            onClick={() => {
              setOpenMenu((v) => !v);
              setOpenNotif(false);
            }}
            className="flex items-center gap-2.5 pl-1.5 pr-2.5 py-1.5 rounded-full border border-white/[0.08] bg-slate-900/60 hover:border-cyan-400/40 transition-all duration-300"
          >
            <span className="relative grid place-items-center w-8 h-8 rounded-full bg-gradient-to-br from-cyan-500 to-violet-600 text-[11px] font-bold text-white">
              {initials}
              <span className="absolute -bottom-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-emerald-400 border-2 border-[#070a12]" />
            </span>
            <span className="hidden lg:block text-left leading-tight">
              <span className="block text-[13px] font-semibold text-slate-100">{user?.name}</span>
              <span className="block text-[10px] text-slate-500">{user?.role}</span>
            </span>
            <ChevronDown
              className={`w-3.5 h-3.5 text-slate-500 transition-transform duration-300 ${openMenu ? "rotate-180" : ""}`}
            />
          </button>

          {(openNotif || openMenu) && (
            <div
              className="fixed inset-0 z-40 cursor-default"
              onClick={() => {
                setOpenMenu(false);
                setOpenNotif(false);
              }}
            />
          )}

          {openNotif && (
            <div className="absolute right-14 top-14 z-50 w-[340px] glass rounded-2xl p-2 shadow-2xl animate-fade-up">
              <div className="px-3 py-2 text-[10px] font-mono uppercase tracking-[0.2em] text-slate-500">
                Notifications
              </div>
              {NOTIFICATIONS.map((n, i) => (
                <div
                  key={i}
                  className="flex gap-3 px-3 py-2.5 rounded-xl hover:bg-white/[0.04] transition-colors cursor-pointer"
                >
                  <div className="mt-0.5 grid place-items-center w-8 h-8 rounded-lg bg-white/[0.04] border border-white/[0.06]">
                    {n.icon}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-[13px] font-medium text-slate-200 truncate">{n.title}</p>
                      <span className="font-mono text-[10px] text-slate-600 shrink-0">{n.time}</span>
                    </div>
                    <p className="text-[11.5px] text-slate-500 leading-snug">{n.body}</p>
                  </div>
                </div>
              ))}
            </div>
          )}

          {openMenu && (
            <div className="absolute right-0 top-14 z-50 w-56 glass rounded-2xl p-2 shadow-2xl animate-fade-up">
              <div className="px-3 py-2.5 border-b border-white/[0.06] mb-1">
                <p className="text-[13px] font-semibold text-slate-100">{user?.name}</p>
                <p className="text-[11px] text-slate-500 font-mono truncate">{user?.email}</p>
              </div>
              <button className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-[13px] text-slate-300 hover:bg-white/[0.05] hover:text-white transition-colors">
                <UserRound className="w-4 h-4 text-slate-500" /> Clinician Profile
              </button>
              <button className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-[13px] text-slate-300 hover:bg-white/[0.05] hover:text-white transition-colors">
                <ListChecks className="w-4 h-4 text-slate-500" /> Reading Worklist
              </button>
              <button
                onClick={logout}
                className="w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-[13px] text-rose-300/90 hover:bg-rose-500/10 hover:text-rose-300 transition-colors"
              >
                <LogOut className="w-4 h-4" /> Sign Out
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
