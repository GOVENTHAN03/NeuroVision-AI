"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import { getAbstentionMetrics, type AbstentionMetrics } from "@/lib/api";
import { Sidebar } from "@/components/sidebar";
import { Spinner } from "@/components/icons";

const CATEGORY_META: Record<string, { label: string; color: string; bgColor: string }> = {
  ABSTAINED_LOW_CONFIDENCE: {
    label: "Low Confidence",
    color: "#f59e0b",
    bgColor: "rgba(245,158,11,0.1)",
  },
  ABSTAINED_INVALID_INPUT: {
    label: "Invalid Input",
    color: "#ef4444",
    bgColor: "rgba(239,68,68,0.1)",
  },
  ABSTAINED_IMPLAUSIBLE_FINDING: {
    label: "Implausible Finding",
    color: "#a855f7",
    bgColor: "rgba(168,85,247,0.1)",
  },
  ABSTAINED_AMBIGUOUS: {
    label: "Ambiguous",
    color: "#3b82f6",
    bgColor: "rgba(59,130,246,0.1)",
  },
};

export default function MetricsPage() {
  const router = useRouter();
  const { user, loading: authLoading } = useAuth();
  const [metrics, setMetrics] = useState<AbstentionMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (authLoading) return;
    if (!user) {
      router.replace("/login");
      return;
    }
    getAbstentionMetrics()
      .then(setMetrics)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [user, authLoading, router]);

  if (authLoading || loading) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Spinner className="h-8 w-8 animate-spin text-cyan-400" />
      </div>
    );
  }

  if (!user) return null;

  const totalAbstained = metrics
    ? Object.values(metrics.breakdown).reduce((a, b) => a + b, 0)
    : 0;

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="ml-[68px] flex-1 px-8 py-8">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-2xl font-bold text-slate-100">
            Audit Metrics — Safe Abstention Engine v2.0
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Live computed telemetry across all analyzed studies
          </p>
        </div>

        {error && (
          <div className="mb-6 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}

        {metrics && (
          <>
            {/* Hero Stats */}
            <div className="mb-8 grid grid-cols-1 gap-6 md:grid-cols-3">
              <StatCard
                label="Total Analyses"
                value={metrics.total_analyses.toLocaleString()}
                icon={
                  <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21 7.5l-2.25-1.313M21 7.5v2.25m0-2.25l-2.25 1.313M3 7.5l2.25-1.313M3 7.5l2.25 1.313M3 7.5v2.25m9 3l2.25-1.313M12 12.75l-2.25-1.313M12 12.75V15m0 6.75l2.25-1.313M12 21.75V19.5m0 2.25l-2.25-1.313m0-16.875L12 2.25l2.25 1.313M21 14.25v2.25l-2.25 1.313m-13.5 0L3 16.5v-2.25" />
                  </svg>
                }
                accent="cyan"
              />
              <StatCard
                label="Abstention Rate"
                value={`${metrics.abstention_rate_pct}%`}
                icon={
                  <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z" />
                  </svg>
                }
                accent="amber"
                sub={`${metrics.abstained_count} cases abstained`}
              />
              <StatCard
                label="Reportable Rate"
                value={`${metrics.reportable_rate_pct}%`}
                icon={
                  <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                }
                accent="emerald"
                sub={`${metrics.reportable_count} cases reportable`}
              />
            </div>

            {/* Abstention Breakdown */}
            <div className="glass rounded-xl p-6">
              <h2 className="mb-6 text-lg font-semibold text-slate-200">
                Abstention Categories
              </h2>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
                {Object.entries(metrics.breakdown).map(([key, count]) => {
                  const meta = CATEGORY_META[key];
                  const pct = totalAbstained > 0 ? ((count / totalAbstained) * 100).toFixed(1) : "0";
                  return (
                    <div
                      key={key}
                      className="rounded-lg border border-white/[0.06] p-4"
                      style={{ background: meta?.bgColor }}
                    >
                      <p className="text-xs font-semibold text-slate-400">{meta?.label || key}</p>
                      <p className="mt-2 text-2xl font-bold" style={{ color: meta?.color }}>
                        {count}
                      </p>
                      <div className="mt-3 h-1.5 rounded-full bg-white/10">
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{
                            width: `${pct}%`,
                            background: meta?.color,
                          }}
                        />
                      </div>
                      <p className="mt-1 text-[10px] text-slate-500">{pct}% of abstentions</p>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Donut Chart */}
            <div className="mt-6 glass rounded-xl p-6">
              <h2 className="mb-4 text-lg font-semibold text-slate-200">Distribution</h2>
              <div className="flex items-center justify-center gap-12">
                <DonutChart breakdown={metrics.breakdown} total={totalAbstained} />
                <div className="space-y-3">
                  {Object.entries(metrics.breakdown).map(([key, count]) => {
                    const meta = CATEGORY_META[key];
                    const pct = totalAbstained > 0 ? ((count / totalAbstained) * 100).toFixed(1) : "0";
                    return (
                      <div key={key} className="flex items-center gap-3">
                        <span
                          className="h-3 w-3 rounded-full"
                          style={{ background: meta?.color }}
                        />
                        <span className="text-sm text-slate-300">{meta?.label}</span>
                        <span className="ml-auto font-mono text-sm text-slate-400">{pct}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* System Info */}
            <div className="mt-6 glass rounded-xl p-6">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <span className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.5)]" />
                    <span className="text-sm font-semibold text-emerald-400">
                      {metrics.status === "healthy" ? "Healthy" : metrics.status}
                    </span>
                  </span>
                  <span className="text-xs text-slate-500">|</span>
                  <span className="text-xs text-slate-400">
                    {metrics.audit_policy || "NeuroVision Safe Abstention Engine v2.0"}
                  </span>
                </div>
                <span className="text-xs text-slate-500">
                  Last updated: {new Date().toLocaleString()}
                </span>
              </div>
            </div>
          </>
        )}

        {!metrics && !error && (
          <div className="glass rounded-xl p-12 text-center">
            <p className="text-slate-400">No metrics data available yet.</p>
            <p className="mt-1 text-xs text-slate-500">
              Analyze some studies to see abstention telemetry.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}

function StatCard({
  label,
  value,
  icon,
  accent,
  sub,
}: {
  label: string;
  value: string;
  icon: React.ReactNode;
  accent: "cyan" | "amber" | "emerald";
  sub?: string;
}) {
  const colors = {
    cyan: "text-cyan-400 border-cyan-400/20 shadow-[0_0_20px_rgba(34,211,238,0.08)]",
    amber: "text-amber-400 border-amber-400/20 shadow-[0_0_20px_rgba(245,158,11,0.08)]",
    emerald: "text-emerald-400 border-emerald-400/20 shadow-[0_0_20px_rgba(52,211,153,0.08)]",
  };
  return (
    <div className={`glass rounded-xl border p-6 ${colors[accent]}`}>
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold tracking-wider text-slate-400">{label}</span>
        {icon}
      </div>
      <p className="mt-3 text-3xl font-bold">{value}</p>
      {sub && <p className="mt-1 text-xs text-slate-500">{sub}</p>}
    </div>
  );
}

function DonutChart({
  breakdown,
  total,
}: {
  breakdown: AbstentionMetrics["breakdown"];
  total: number;
}) {
  const size = 180;
  const strokeWidth = 24;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;

  const entries = Object.entries(breakdown);
  let cumulative = 0;

  if (total === 0) {
    return (
      <svg width={size} height={size}>
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(255,255,255,0.05)"
          strokeWidth={strokeWidth}
        />
        <text x={size / 2} y={size / 2} textAnchor="middle" dominantBaseline="middle" fill="#64748b" fontSize="14">
          No data
        </text>
      </svg>
    );
  }

  return (
    <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
      {entries.map(([key, count]) => {
        const pct = count / total;
        const offset = circumference * (1 - cumulative / total);
        cumulative += count;
        const meta = CATEGORY_META[key];
        return (
          <circle
            key={key}
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={meta?.color || "#666"}
            strokeWidth={strokeWidth}
            strokeDasharray={`${circumference * pct} ${circumference * (1 - pct)}`}
            strokeDashoffset={-offset + circumference}
            strokeLinecap="round"
            style={{ transition: "stroke-dasharray 0.5s ease" }}
          />
        );
      })}
      <text
        x={size / 2}
        y={size / 2}
        textAnchor="middle"
        dominantBaseline="middle"
        fill="#e2e8f0"
        fontSize="22"
        fontWeight="bold"
        style={{ transform: "rotate(90deg)", transformOrigin: "center" }}
      >
        {total}
      </text>
    </svg>
  );
}
