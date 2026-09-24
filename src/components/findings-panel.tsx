"use client";

import { useEffect, useState } from "react";
import type { AiModel } from "@/lib/models";
import type { FindingDTO, StudyDTO } from "@/lib/types";
import { buildPdf } from "@/lib/report";
import {
  ActivityIcon,
  CheckIcon,
  FileIcon,
  ShieldIcon,
  Spinner,
  TargetIcon,
  XIcon,
} from "./icons";

interface Props {
  finding: FindingDTO | null;
  model: AiModel | null;
  study: StudyDTO | null;
  recent: FindingDTO[];
  error: string | null;
  onValidate: (status: "approved" | "rejected" | "pending", note?: string) => Promise<void>;
  onSelectRecent: (f: FindingDTO) => void;
}

export function FindingsPanel({ finding, model, study, recent, error, onValidate, onSelectRecent }: Props) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);

  useEffect(() => {
    setNote("");
  }, [finding?.id]);

  const validate = async (status: "approved" | "rejected" | "pending") => {
    if (!finding) return;
    setBusy(true);
    try {
      await onValidate(status, note.trim() || undefined);
      setNote("");
    } finally {
      setBusy(false);
    }
  };

  const makePdf = async () => {
    if (!finding || !model || !study) return;
    setPdfBusy(true);
    try {
      await buildPdf({ study, model, finding });
    } catch {
      /* download failure is non-fatal */
    } finally {
      setPdfBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      {/* ── header ── */}
      <div className="glass flex items-center justify-between rounded-xl px-4 py-3">
        <div className="flex items-center gap-2">
          <ActivityIcon className="h-4 w-4 text-cyan-400" />
          <h2 className="text-[10px] font-semibold tracking-[0.22em] text-slate-400">AI FINDINGS</h2>
        </div>
        {finding && (
          <StatusPill status={finding.status} />
        )}
      </div>

      {error && (
        <div className="animate-fade-up rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2.5 text-[11px] text-rose-300">
          {error}
        </div>
      )}

      {/* ── main result ── */}
      <div className="glass rounded-xl p-4">
        {!finding ? (
          <div className="flex flex-col items-center py-10 text-center">
            <span className="mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-white/10 bg-white/[0.03] text-slate-600">
              <TargetIcon className="h-6 w-6" />
            </span>
            <p className="text-xs font-medium text-slate-400">No inference on this study yet</p>
            <p className="mt-1 max-w-[220px] text-[11px] leading-relaxed text-slate-600">
              Select a model from the Model Zoo and run the pipeline to generate a diagnostic read.
            </p>
          </div>
        ) : (
          <div key={finding.id} className="animate-fade-up">
            {/* primary finding + certainty ring */}
            <div className="flex items-start gap-4">
              <div className="min-w-0 flex-1">
                <p className="text-[9px] font-semibold tracking-[0.2em] text-slate-500">PRIMARY FINDING</p>
                <h3 className="mt-1 text-lg font-bold leading-snug text-slate-100">{finding.primaryFinding}</h3>
                <p className="mt-1 font-mono text-[10px] text-slate-500">
                  {model ? `${model.name} · ${model.framework}` : finding.modelKey}
                </p>
                <p className="mt-2.5 inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-1 font-mono text-[10px] text-slate-400">
                  <TargetIcon className="h-3 w-3 text-rose-400" />
                  {finding.region}
                </p>
              </div>
              <CertaintyRing value={finding.certainty} />
            </div>

            {/* probability breakdown / metrics */}
            {finding.probabilities && Object.keys(finding.probabilities).length > 0 ? (
              <div className="mt-4">
                <p className="mb-2 text-[9px] font-semibold tracking-[0.2em] text-slate-500">
                  PROBABILITY BREAKDOWN
                </p>
                <div className="flex flex-col gap-1.5">
                  {Object.entries(finding.probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([label, p], i) => (
                      <ProbBar key={label} label={label} value={p} top={i === 0} />
                    ))}
                </div>
              </div>
            ) : (
              finding.metrics && (
                <div className="mt-4">
                  <p className="mb-2 text-[9px] font-semibold tracking-[0.2em] text-slate-500">
                    PIPELINE FIDELITY METRICS
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(finding.metrics).map(([k, v]) => (
                      <div
                        key={k}
                        className="rounded-lg border border-violet-400/20 bg-violet-400/[0.05] px-2.5 py-2"
                      >
                        <p className="text-[9px] tracking-wide text-slate-500">{k}</p>
                        <p className="mt-0.5 font-mono text-xs text-violet-200">{v}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )
            )}

            {/* volumetrics */}
            <div className="mt-4 grid grid-cols-2 gap-2">
              <Metric
                label="Lesion volume"
                value={finding.lesionVolumeCm3 > 0 ? finding.lesionVolumeCm3.toFixed(1) : "0.0"}
                unit="cm³"
              />
              <Metric
                label="Max diameter"
                value={finding.maxDiameterMm > 0 ? String(finding.maxDiameterMm) : "0"}
                unit="mm"
              />
            </div>

            {/* human-in-the-loop */}
            <div className="mt-4 rounded-lg border border-white/[0.07] bg-black/20 p-3">
              <p className="mb-2 flex items-center gap-1.5 text-[9px] font-semibold tracking-[0.2em] text-slate-500">
                <ShieldIcon className="h-3.5 w-3.5 text-cyan-400" />
                HUMAN-IN-THE-LOOP VALIDATION
              </p>

              {finding.status === "pending" ? (
                <>
                  <input
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder="Optional reviewer note…"
                    className="mb-2.5 h-9 w-full rounded-md border border-white/10 bg-white/[0.04] px-2.5 text-[11px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-400/50"
                  />
                  <div className="flex gap-2">
                    <button
                      onClick={() => validate("approved")}
                      disabled={busy}
                      className="flex h-9 flex-1 items-center justify-center gap-1.5 rounded-md border border-emerald-400/40 bg-emerald-400/10 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-400/20 disabled:opacity-50"
                    >
                      <CheckIcon className="h-3.5 w-3.5" />
                      Approve
                    </button>
                    <button
                      onClick={() => validate("rejected")}
                      disabled={busy}
                      className="flex h-9 flex-1 items-center justify-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 text-xs font-semibold text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                    >
                      <XIcon className="h-3.5 w-3.5" />
                      Reject
                    </button>
                  </div>
                </>
              ) : (
                <div>
                  <p className="text-[11px] text-slate-300">
                    <span
                      className={
                        finding.status === "approved" ? "text-emerald-300" : "text-rose-300"
                      }
                    >
                      {finding.status === "approved" ? "Approved" : "Rejected"}
                    </span>{" "}
                    by <span className="text-slate-200">{finding.validatedByName}</span>
                  </p>
                  <p className="mt-0.5 font-mono text-[9px] text-slate-600">
                    {finding.validatedAt ? new Date(finding.validatedAt).toLocaleString() : ""}
                  </p>
                  {finding.note && (
                    <p className="mt-1.5 rounded-md bg-white/[0.03] px-2 py-1.5 text-[10px] italic leading-relaxed text-slate-400">
                      “{finding.note}”
                    </p>
                  )}
                  <button
                    onClick={() => validate("pending")}
                    disabled={busy}
                    className="mt-2 rounded-md border border-white/10 px-2.5 py-1.5 text-[10px] text-slate-400 transition hover:border-white/25 hover:text-slate-200 disabled:opacity-50"
                  >
                    {busy ? "Updating…" : "Reopen review"}
                  </button>
                </div>
              )}
            </div>

            {/* PDF */}
            <button
              onClick={makePdf}
              disabled={pdfBusy}
              className="mt-4 flex h-11 w-full items-center justify-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-400/[0.08] text-sm font-semibold text-cyan-300 transition-all duration-200 hover:bg-cyan-400/15 disabled:opacity-60"
            >
              {pdfBusy ? <Spinner className="h-4 w-4 animate-spin" /> : <FileIcon className="h-4 w-4" />}
              Compile Clinical PDF Report
            </button>
            <p className="mt-2 text-center font-mono text-[8px] tracking-[0.14em] text-slate-600">
              AI DECISION SUPPORT · NOT A SUBSTITUTE FOR CLINICAL JUDGMENT
            </p>
          </div>
        )}
      </div>

      {/* ── recent runs ── */}
      {recent.length > 0 && (
        <div className="glass rounded-xl p-3.5">
          <p className="mb-2 text-[9px] font-semibold tracking-[0.22em] text-slate-500">
            RECENT RUNS · {study?.code ?? "STUDY"}
          </p>
          <div className="flex flex-col gap-1">
            {recent.map((f) => (
              <button
                key={f.id}
                onClick={() => onSelectRecent(f)}
                className={`flex items-center gap-2.5 rounded-md px-2 py-1.5 text-left transition ${
                  finding?.id === f.id ? "bg-white/[0.06]" : "hover:bg-white/[0.04]"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    f.status === "approved"
                      ? "bg-emerald-400"
                      : f.status === "rejected"
                        ? "bg-rose-500"
                        : "bg-amber-400"
                  }`}
                />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono text-[10px] text-slate-400">{f.modelKey}</span>
                  <span className="block truncate text-[10px] text-slate-500">{f.primaryFinding}</span>
                </span>
                <span className="shrink-0 font-mono text-[10px] text-cyan-300/90">
                  {(f.certainty * 100).toFixed(1)}%
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/* ── pieces ────────────────────────────────────────────── */

function StatusPill({ status }: { status: FindingDTO["status"] }) {
  const map = {
    pending: { cls: "border-amber-400/40 bg-amber-400/10 text-amber-300", label: "PENDING REVIEW" },
    approved: { cls: "border-emerald-400/40 bg-emerald-400/10 text-emerald-300", label: "APPROVED" },
    rejected: { cls: "border-rose-500/40 bg-rose-500/10 text-rose-300", label: "REJECTED" },
  }[status];
  return (
    <span className={`rounded-full border px-2.5 py-1 font-mono text-[9px] font-semibold tracking-[0.12em] ${map.cls}`}>
      {map.label}
    </span>
  );
}

function CertaintyRing({ value }: { value: number }) {
  const r = 30;
  const circ = 2 * Math.PI * r;
  const [p, setP] = useState(0);
  useEffect(() => {
    const t = requestAnimationFrame(() => setP(value));
    return () => cancelAnimationFrame(t);
  }, [value]);
  return (
    <div className="relative h-20 w-20 shrink-0">
      <svg viewBox="0 0 80 80" className="h-full w-full -rotate-90">
        <circle cx="40" cy="40" r={r} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="5" />
        <circle
          cx="40"
          cy="40"
          r={r}
          fill="none"
          stroke="url(#certGrad)"
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={`${circ * p} ${circ}`}
          className="transition-all duration-1000 ease-out"
        />
        <defs>
          <linearGradient id="certGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#22d3ee" />
            <stop offset="1" stopColor="#a78bfa" />
          </linearGradient>
        </defs>
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="font-mono text-base font-bold text-slate-100">
          {(value * 100).toFixed(1)}
        </span>
        <span className="font-mono text-[8px] tracking-[0.18em] text-slate-500">CERT</span>
      </div>
    </div>
  );
}

function ProbBar({ label, value, top }: { label: string; value: number; top: boolean }) {
  const [w, setW] = useState(0);
  useEffect(() => {
    const t = requestAnimationFrame(() => setW(Math.max(value * 100, 2)));
    return () => cancelAnimationFrame(t);
  }, [value]);
  return (
    <div className="group flex items-center gap-2">
      <span className={`w-24 truncate text-[10px] ${top ? "font-semibold text-slate-200" : "text-slate-500"}`}>
        {label}
      </span>
      <div className="h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-white/[0.05]">
        <div
          className={`h-full rounded-full transition-all duration-700 ease-out ${
            top
              ? "bg-gradient-to-r from-cyan-400 to-violet-400 shadow-[0_0_10px_rgba(34,211,238,0.5)]"
              : "bg-violet-400/40"
          }`}
          style={{ width: `${w}%` }}
        />
      </div>
      <span className={`w-12 text-right font-mono text-[10px] ${top ? "text-cyan-300" : "text-slate-500"}`}>
        {(value * 100).toFixed(1)}%
      </span>
    </div>
  );
}

function Metric({ label, value, unit }: { label: string; value: string; unit: string }) {
  return (
    <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] px-3 py-2.5">
      <p className="text-[9px] tracking-[0.14em] text-slate-500">{label.toUpperCase()}</p>
      <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
        {value}
        <span className="ml-1 text-[10px] font-normal text-slate-500">{unit}</span>
      </p>
    </div>
  );
}
