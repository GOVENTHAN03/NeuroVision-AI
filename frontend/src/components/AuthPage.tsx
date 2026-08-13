import { useState, type FormEvent } from "react";
import {
  BrainCircuit,
  Eye,
  EyeOff,
  Fingerprint,
  KeyRound,
  Loader2,
  Lock,
  Mail,
  ShieldCheck,
  Stethoscope,
  UserRound,
} from "lucide-react";
import { useAppStore } from "../store/appStore";

const ROLES = ["Radiologist", "Neurologist", "Oncologist", "ER Physician", "Research Fellow"];

export default function AuthPage() {
  const login = useAppStore((s) => s.login);
  const pushToast = useAppStore((s) => s.pushToast);
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState(ROLES[0]);
  const [showPw, setShowPw] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [shakeKey, setShakeKey] = useState(0);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const emailOk = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email.trim());
    if (!emailOk || password.length < 6 || (mode === "signup" && name.trim().length < 2)) {
      setError(
        !emailOk
          ? "Enter a valid institutional email address."
          : password.length < 6
            ? "Password must be at least 6 characters."
            : "Please enter your full name."
      );
      setShakeKey((k) => k + 1);
      return;
    }
    setError("");
    setLoading(true);
    window.setTimeout(() => {
      const derived =
        mode === "signup" && name.trim()
          ? name.trim()
          : "Dr. " +
            email
              .split("@")[0]
              .replace(/[._\-0-9]+/g, " ")
              .trim()
              .replace(/\b\w/g, (c) => c.toUpperCase());
      const displayName = /^dr\.?\s/i.test(derived) ? derived.replace(/^dr\.?\s/i, "Dr. ") : `Dr. ${derived}`;
      login({ name: displayName, email: email.trim(), role });
      pushToast(`Secure session established — welcome, ${displayName}`, "success");
    }, 1200);
  };


  const inputCls =
    "w-full h-11 rounded-xl bg-slate-950/60 border border-white/[0.09] pl-11 pr-11 text-sm text-slate-100 placeholder:text-slate-600 outline-none focus:border-cyan-400/60 focus:shadow-[0_0_20px_-4px_rgba(34,211,238,0.45)] transition-all duration-300";

  return (
    <div className="relative min-h-screen flex items-center justify-center px-4 py-12 overflow-hidden">
      {/* Glowing orbs */}
      <div className="pointer-events-none absolute w-[560px] h-[560px] rounded-full bg-cyan-500/25 blur-[130px] animate-float" />
      <div className="pointer-events-none absolute -bottom-40 -right-32 w-[440px] h-[440px] rounded-full bg-violet-600/20 blur-[120px]" />
      <div className="pointer-events-none absolute top-16 left-10 text-slate-500 hidden lg:flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.25em]">
        <ShieldCheck className="w-4 h-4 text-emerald-400/70" /> Restricted access · Authorized personnel only
      </div>

      <div key={shakeKey} className={`relative w-full max-w-md ${shakeKey ? "animate-shake" : ""}`}>
        <div className="glass rounded-3xl p-8 sm:p-10 shadow-[0_40px_120px_-30px_rgba(2,132,199,0.35)] animate-fade-up">
          {/* Brand */}
          <div className="flex flex-col items-center text-center mb-8">
            <div className="relative grid place-items-center w-16 h-16 rounded-2xl bg-gradient-to-br from-cyan-400/20 to-violet-500/20 border border-cyan-400/30 shadow-[0_0_40px_-6px_rgba(34,211,238,0.6)] mb-4">
              <BrainCircuit className="w-8 h-8 text-cyan-300" strokeWidth={1.6} />
            </div>
            <h1 className="font-display text-2xl font-bold tracking-tight text-white">
              NeuroVision <span className="text-cyan-400">AI</span>
            </h1>
            <p className="text-[13px] text-slate-500 mt-1.5">
              Clinical imaging intelligence · secure clinician gateway
            </p>
          </div>

          {/* Mode tabs */}
          <div className="relative grid grid-cols-2 gap-1 p-1 rounded-xl bg-slate-950/70 border border-white/[0.07] mb-7">
            <span
              className={`absolute top-1 bottom-1 w-[calc(50%-4px)] rounded-lg bg-gradient-to-r from-cyan-500/25 to-cyan-400/10 border border-cyan-400/30 transition-all duration-300 ${mode === "signin" ? "left-1" : "left-[calc(50%+2px)]"}`}
            />
            {(["signin", "signup"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setMode(m);
                  setError("");
                }}
                className={`relative z-10 h-9 rounded-lg text-[13px] font-semibold transition-all duration-300 ${mode === m ? "text-cyan-300" : "text-slate-500 hover:text-slate-300"}`}
              >
                {m === "signin" ? "Sign In" : "Create Account"}
              </button>
            ))}
          </div>

          <form onSubmit={submit} className="space-y-4">
            {mode === "signup" && (
              <div className="relative animate-fade-up">
                <UserRound className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-600" />
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Full name"
                  className={inputCls}
                />
              </div>
            )}
            <div className="relative">
              <Mail className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-600" />
              <input
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="attending@hospital.org"
                type="email"
                className={inputCls}
              />
            </div>
            <div className="relative">
              <Lock className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-600" />
              <input
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password (6+ characters)"
                type={showPw ? "text" : "password"}
                className={inputCls}
              />
              <button
                type="button"
                onClick={() => setShowPw((v) => !v)}
                className="absolute right-4 top-1/2 -translate-y-1/2 text-slate-600 hover:text-cyan-300 transition-colors"
              >
                {showPw ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
            {mode === "signup" && (
              <div className="relative animate-fade-up">
                <Stethoscope className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-600 pointer-events-none" />
                <select
                  value={role}
                  onChange={(e) => setRole(e.target.value)}
                  className={`${inputCls} appearance-none pr-11 cursor-pointer [&>option]:bg-slate-900`}
                >
                  {ROLES.map((r) => (
                    <option key={r}>{r}</option>
                  ))}
                </select>
                <KeyRound className="absolute right-4 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-700 rotate-90 pointer-events-none" />
              </div>
            )}

            {error && (
              <p className="text-[12px] text-rose-400 flex items-center gap-1.5 animate-fade-up">
                <ShieldCheck className="w-3.5 h-3.5 shrink-0" /> {error}
              </p>
            )}

            <button
              type="submit"
              disabled={loading}
              className="group relative w-full h-12 rounded-xl font-semibold text-[14px] text-[#03121a] bg-gradient-to-r from-cyan-400 to-sky-500 hover:shadow-[0_0_36px_-4px_rgba(34,211,238,0.8)] active:scale-[0.98] transition-all duration-300 disabled:opacity-70 disabled:cursor-not-allowed flex items-center justify-center gap-2.5"
            >
              {loading ? (
                <>
                  <Loader2 className="w-[18px] h-[18px] animate-spin" /> Verifying credentials…
                </>
              ) : (
                <>
                  <Lock className="w-[16px] h-[16px]" />
                  {mode === "signin" ? "Authenticate Securely" : "Create Secure Account"}
                </>
              )}
            </button>
          </form>

          {/* Compliance strip */}
          <div className="mt-7 pt-5 border-t border-white/[0.07] flex items-center justify-center gap-x-4 gap-y-2 flex-wrap">
            {[
              { icon: <ShieldCheck className="w-3.5 h-3.5" />, label: "HIPAA Compliant" },
              { icon: <KeyRound className="w-3.5 h-3.5" />, label: "E2E Encryption" },
              { icon: <Fingerprint className="w-3.5 h-3.5" />, label: "SSO Ready" },
            ].map((c, i) => (
              <span key={i} className="flex items-center gap-1.5 text-[11px] font-mono text-slate-500">
                <span className="text-emerald-400/80">{c.icon}</span>
                {c.label}
              </span>
            ))}
          </div>
        </div>

        <p className="text-center text-[11px] text-slate-600 mt-6 font-mono">
          Demo mode · any valid email + 6-char password grants access
        </p>
      </div>
    </div>
  );
}
