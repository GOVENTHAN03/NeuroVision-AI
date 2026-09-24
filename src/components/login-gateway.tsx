"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import {
  BrainCircuit,
  KeyIcon,
  LockIcon,
  MailIcon,
  ShieldIcon,
  Spinner,
  UserIcon,
} from "./icons";
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

type Tab = "signin" | "create";

function nameFromEmail(email: string): string {
  const prefix = email.split("@")[0];
  return prefix
    .split(/[._-]+/)
    .filter(Boolean)
    .map((p) => p[0].toUpperCase() + p.slice(1))
    .join(" ");
}

export function LoginGateway() {
  const router = useRouter();
  const { user, login: authLogin, register: authRegister } = useAuth();
  const [tab, setTab] = useState<Tab>("signin");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Already signed in? Go straight to the workspace.
  useEffect(() => {
    if (user) router.replace("/dashboard");
  }, [user, router]);

  const submit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (busy) return;
    setError(null);

    const em = email.trim().toLowerCase();
    if (!EMAIL_RE.test(em)) {
      setError("Enter a valid institutional email.");
      return;
    }
    if (password.length < 6) {
      setError("Password must be at least 6 characters.");
      return;
    }

    setBusy(true);
    try {
      if (tab === "create") {
        if (name.trim().length < 2) {
          setError("Please enter your full name.");
          setBusy(false);
          return;
        }
        if (password.length < 8) {
          setError("Password must be at least 8 characters.");
          setBusy(false);
          return;
        }
        await authRegister(name.trim(), em, password);
      } else {
        await authLogin(em, password);
      }
      router.push("/dashboard");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed. Please try again.");
    } finally {
      setBusy(false);
    }
  };

  const fillDemo = () => {
    setTab("signin");
    setEmail("demo@neurovision.ai");
    setPassword("neurovision!24");
    setError(null);
  };

  return (
    <div className="relative flex min-h-screen items-center justify-center overflow-hidden px-4 py-10">
      {/* ambient background */}
      <div className="grid-bg pointer-events-none absolute inset-0" />
      <div className="pointer-events-none absolute -left-40 -top-40 h-[480px] w-[480px] rounded-full bg-cyan-400/[0.07] blur-[120px]" />
      <div className="pointer-events-none absolute -bottom-40 -right-40 h-[480px] w-[480px] rounded-full bg-violet-400/[0.08] blur-[120px]" />
      <div className="pointer-events-none absolute inset-x-0 top-0 h-24 animate-scan bg-gradient-to-b from-transparent via-cyan-400/[0.04] to-transparent" />
      <div className="pointer-events-none absolute left-1/2 top-1/2 h-[560px] w-[560px] -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/[0.03]" />
      <div className="pointer-events-none absolute left-1/2 top-1/2 h-[760px] w-[760px] -translate-x-1/2 -translate-y-1/2 rounded-full border border-white/[0.02]" />

      <div className="relative w-full max-w-[430px] animate-fade-up">
        {/* logo */}
        <div className="mb-7 flex flex-col items-center">
          <div className="relative">
            <div className="absolute inset-0 rounded-full bg-cyan-400/20 blur-2xl" />
            <BrainCircuit id="nvlg-login" className="relative h-16 w-16 drop-shadow-[0_0_18px_rgba(34,211,238,0.55)]" />
          </div>
          <h1 className="mt-4 text-2xl font-bold tracking-tight text-slate-100">
            NeuroVision <span className="text-cyan-300 text-glow-cyan">AI</span>
          </h1>
          <p className="mt-1 font-mono text-[9px] tracking-[0.34em] text-slate-500">
            CLINICIAN GATEWAY
          </p>
        </div>

        <div className="glass-strong rounded-2xl p-6 shadow-2xl shadow-black/50 sm:p-7">
          {/* tabs */}
          <div className="mb-5 grid grid-cols-2 gap-1 rounded-lg border border-white/[0.06] bg-black/30 p-1">
            {(
              [
                ["signin", "Sign In"],
                ["create", "Create Account"],
              ] as [Tab, string][]
            ).map(([t, label]) => (
              <button
                key={t}
                type="button"
                onClick={() => {
                  setTab(t);
                  setError(null);
                }}
                className={`h-9 rounded-md text-xs font-semibold transition-all duration-200 ${
                  tab === t
                    ? "border border-cyan-400/50 bg-cyan-400/10 text-cyan-300 glow-cyan"
                    : "border border-transparent text-slate-500 hover:text-slate-300"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <form onSubmit={submit} className="flex flex-col gap-4">
            {tab === "create" && (
              <Field label="Full name" icon={<UserIcon className="h-4 w-4" />}>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Dr. Jane Okafor"
                  autoComplete="name"
                  className="nv-input"
                />
              </Field>
            )}
            <Field label="Institutional email" icon={<MailIcon className="h-4 w-4" />}>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="j.okafor@hospital.org"
                autoComplete="email"
                className="nv-input"
              />
            </Field>
            <Field label="Password" icon={<LockIcon className="h-4 w-4" />}>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••••••"
                autoComplete={tab === "signin" ? "current-password" : "new-password"}
                className="nv-input"
              />
            </Field>

            {error && (
              <div className="animate-fade-in rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2.5 text-[11px] leading-relaxed text-rose-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={busy}
              className="mt-1 flex h-11 items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-cyan-400 to-cyan-300 text-sm font-bold text-slate-950 shadow-[0_0_26px_rgba(34,211,238,0.35)] transition-all duration-200 hover:scale-[1.01] hover:from-cyan-300 hover:to-cyan-200 disabled:opacity-60"
            >
              {busy ? (
                <>
                  <Spinner className="h-4 w-4 animate-spin" />
                  <span className="animate-breathe">
                    {tab === "signin" ? "Authenticating…" : "Provisioning account…"}
                  </span>
                </>
              ) : tab === "signin" ? (
                "Access Clinical Workspace"
              ) : (
                "Create Secure Account"
              )}
            </button>
          </form>

          {tab === "signin" && (
            <div className="mt-4 rounded-lg border border-dashed border-white/10 bg-white/[0.02] p-3">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-[10px] font-semibold tracking-wide text-slate-400">DEMO CLINICIAN</p>
                  <p className="mt-0.5 truncate font-mono text-[10px] text-slate-500">
                    demo@neurovision.ai · neurovision!24
                  </p>
                </div>
                <button
                  type="button"
                  onClick={fillDemo}
                  className="shrink-0 rounded-md border border-violet-400/40 bg-violet-400/10 px-2.5 py-1.5 text-[10px] font-semibold text-violet-300 transition hover:bg-violet-400/20"
                >
                  Use demo access
                </button>
              </div>
            </div>
          )}

          {/* compliance badges */}
          <div className="mt-5 border-t border-white/[0.06] pt-4">
            <p className="mb-2.5 text-center font-mono text-[8px] tracking-[0.3em] text-slate-600">
              SECURED BY
            </p>
            <div className="flex items-center justify-center gap-2">
              <Badge icon={<ShieldIcon className="h-3.5 w-3.5" />} label="HIPAA Compliant" />
              <Badge icon={<LockIcon className="h-3.5 w-3.5" />} label="E2E Encryption" />
              <Badge icon={<KeyIcon className="h-3.5 w-3.5" />} label="SSO Ready" />
            </div>
          </div>
        </div>

        <p className="mt-5 text-center font-mono text-[9px] tracking-[0.2em] text-slate-600">
          NEUROVISION AI · v2.4.1 · CONNECTED TO BACKEND
        </p>
      </div>
    </div>
  );
}

function Field({
  label,
  icon,
  children,
}: {
  label: string;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <label className="block">
      <span className="mb-1.5 block font-mono text-[9px] font-semibold tracking-[0.2em] text-slate-500">
        {label.toUpperCase()}
      </span>
      <span className="relative block">
        <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-slate-600">
          {icon}
        </span>
        {children}
      </span>
    </label>
  );
}

function Badge({ icon, label }: { icon: React.ReactNode; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-2.5 py-1.5 font-mono text-[9px] tracking-wide text-slate-400">
      <span className="text-cyan-400/80">{icon}</span>
      {label}
    </span>
  );
}
