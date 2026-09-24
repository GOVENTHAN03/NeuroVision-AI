"use client";

import { useEffect, useRef, useState } from "react";
import { MODEL_GROUPS, type AiModel } from "@/lib/models";
import type { StudyDTO } from "@/lib/types";
import {
  ChevronDown,
  CubeIcon,
  ImageIcon,
  LayersIcon,
  PlayIcon,
  PlusIcon,
  Spinner,
} from "./icons";

interface Props {
  selectedKey: string;
  onSelect: (key: string) => void;
  onRun: () => void;
  running: boolean;
  runningStage: string;
  studies: StudyDTO[];
  activeStudyId: string | null;
  onStudySelect: (id: string) => void;
  onCreateStudy: (data: {
    patientName: string;
    age: number;
    sex: string;
    modality: string;
  }) => Promise<void>;
}

export function ModelZoo({
  selectedKey,
  onSelect,
  onRun,
  running,
  runningStage,
  studies,
  activeStudyId,
  onStudySelect,
  onCreateStudy,
}: Props) {
  const [open, setOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [form, setForm] = useState({ patientName: "", age: 54, sex: "M", modality: "MRI T1w · Brain" });
  const [createBusy, setCreateBusy] = useState(false);
  const [formErr, setFormErr] = useState<string | null>(null);
  const dropRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => {
      if (dropRef.current && !dropRef.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDoc);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const selected = MODEL_GROUPS.flatMap((g) => g.models).find((m) => m.key === selectedKey) ?? null;

  const submitStudy = async () => {
    if (form.patientName.trim().length < 2) {
      setFormErr("Enter the patient name.");
      return;
    }
    setCreateBusy(true);
    setFormErr(null);
    try {
      await onCreateStudy({
        patientName: form.patientName,
        age: form.age,
        sex: form.sex,
        modality: form.modality,
      });
      setCreating(false);
      setForm({ patientName: "", age: 54, sex: "M", modality: "MRI T1w · Brain" });
    } catch (e) {
      setFormErr(e instanceof Error ? e.message : "Failed to create study.");
    } finally {
      setCreateBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      {/* ── studies ── */}
      <section className="glass rounded-xl p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <h2 className="text-[10px] font-semibold tracking-[0.22em] text-slate-500">ACTIVE STUDIES</h2>
          <button
            onClick={() => setCreating((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] font-medium transition ${
              creating
                ? "border-white/25 text-slate-300"
                : "border-cyan-400/40 bg-cyan-400/10 text-cyan-300 hover:bg-cyan-400/20"
            }`}
          >
            <PlusIcon className="h-3 w-3" />
            {creating ? "Close" : "New Study"}
          </button>
        </div>

        <div className="flex flex-col gap-1.5">
          {studies.map((s) => {
            const active = s.id === activeStudyId;
            return (
              <button
                key={s.id}
                onClick={() => onStudySelect(s.id)}
                className={`group rounded-lg border p-2.5 text-left transition-all duration-200 ${
                  active
                    ? "border-cyan-400/40 bg-cyan-400/[0.07] glow-cyan"
                    : "border-white/[0.06] bg-white/[0.02] hover:border-white/15 hover:bg-white/[0.04]"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className={`font-mono text-[11px] font-semibold ${active ? "text-cyan-300" : "text-slate-300"}`}>
                    {s.code}
                  </span>
                  <span className="font-mono text-[9px] text-slate-500">
                    {s.age}Y · {s.sex}
                  </span>
                </div>
                <div className="mt-0.5 truncate text-xs text-slate-400">{s.patientName}</div>
                <div className="mt-1 truncate font-mono text-[9px] tracking-wide text-slate-600">{s.modality}</div>
              </button>
            );
          })}
        </div>

        {creating && (
          <div className="mt-3 animate-fade-up rounded-lg border border-white/10 bg-black/20 p-3">
            <label className="mb-1 block text-[9px] font-semibold tracking-[0.18em] text-slate-500">PATIENT</label>
            <input
              value={form.patientName}
              onChange={(e) => setForm({ ...form, patientName: e.target.value })}
              placeholder="e.g. J. Mbeki"
              className="mb-2.5 h-9 w-full rounded-md border border-white/10 bg-white/[0.04] px-2.5 text-xs text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-400/50"
            />
            <div className="mb-2.5 grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[9px] font-semibold tracking-[0.18em] text-slate-500">AGE</label>
                <input
                  type="number"
                  min={0}
                  max={119}
                  value={form.age}
                  onChange={(e) => setForm({ ...form, age: Number(e.target.value) })}
                  className="h-9 w-full rounded-md border border-white/10 bg-white/[0.04] px-2.5 font-mono text-xs text-slate-200 outline-none focus:border-cyan-400/50"
                />
              </div>
              <div>
                <label className="mb-1 block text-[9px] font-semibold tracking-[0.18em] text-slate-500">SEX</label>
                <div className="flex h-9 gap-1">
                  {(["M", "F"] as const).map((s) => (
                    <button
                      key={s}
                      onClick={() => setForm({ ...form, sex: s })}
                      className={`flex-1 rounded-md border font-mono text-xs transition ${
                        form.sex === s
                          ? "border-cyan-400/50 bg-cyan-400/15 text-cyan-300"
                          : "border-white/10 text-slate-500 hover:text-slate-300"
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            <label className="mb-1 block text-[9px] font-semibold tracking-[0.18em] text-slate-500">MODALITY</label>
            <select
              value={form.modality}
              onChange={(e) => setForm({ ...form, modality: e.target.value })}
              className="mb-3 h-9 w-full rounded-md border border-white/10 bg-white/[0.04] px-2 font-mono text-[11px] text-slate-300 outline-none focus:border-cyan-400/50"
            >
              <option className="bg-[#0b101c]">MRI T1w · Brain</option>
              <option className="bg-[#0b101c]">MRI T2w · Brain</option>
              <option className="bg-[#0b101c]">CT · Brain (NC)</option>
            </select>
            {formErr && <p className="mb-2 text-[10px] text-rose-400">{formErr}</p>}
            <button
              onClick={submitStudy}
              disabled={createBusy}
              className="flex h-9 w-full items-center justify-center gap-2 rounded-md bg-cyan-400/90 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60"
            >
              {createBusy && <Spinner className="h-3.5 w-3.5 animate-spin" />}
              {createBusy ? "Importing volume…" : "Create study"}
            </button>
          </div>
        )}
      </section>

      {/* ── model zoo ── */}
      <section className="glass rounded-xl p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <h2 className="text-[10px] font-semibold tracking-[0.22em] text-slate-500">MODEL ZOO</h2>
          <span className="font-mono text-[9px] text-slate-600">17 REGISTERED</span>
        </div>

        <div ref={dropRef} className="relative">
          <button
            onClick={() => setOpen((v) => !v)}
            className={`flex w-full items-center gap-2.5 rounded-lg border p-2.5 text-left transition-all duration-200 ${
              open
                ? "border-cyan-400/50 bg-cyan-400/[0.06] glow-cyan"
                : "border-white/[0.08] bg-white/[0.03] hover:border-white/20"
            }`}
          >
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-violet-400/30 bg-violet-400/10 text-violet-300">
              {selected?.inputType === "3d-volume" ? <CubeIcon className="h-4 w-4" /> : <ImageIcon className="h-4 w-4" />}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium text-slate-100">
                {selected ? selected.name : "Select model"}
              </span>
              <span className="block truncate font-mono text-[10px] text-slate-500">
                {selected ? `${selected.key} · ${selected.taskLabel}` : "choose from registry"}
              </span>
            </span>
            <ChevronDown
              className={`h-4 w-4 shrink-0 text-slate-500 transition-transform duration-200 ${open ? "rotate-180" : ""}`}
            />
          </button>

          {open && (
            <div className="glass-strong absolute z-30 mt-2 max-h-80 w-full animate-fade-in overflow-y-auto rounded-lg p-1.5 shadow-2xl shadow-black/60">
              {MODEL_GROUPS.map((group) => (
                <div key={group.id}>
                  <div className="flex items-center justify-between px-2 pb-1 pt-2">
                    <span className="text-[9px] font-semibold tracking-[0.16em] text-slate-500">
                      {group.label.toUpperCase()}
                    </span>
                    <span className="font-mono text-[9px] text-slate-600">{group.models.length}</span>
                  </div>
                  {group.models.map((m) => {
                    const active = m.key === selectedKey;
                    return (
                      <button
                        key={m.key}
                        onClick={() => {
                          onSelect(m.key);
                          setOpen(false);
                        }}
                        className={`flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left transition ${
                          active
                            ? "border-l-2 border-cyan-400 bg-cyan-400/10 text-cyan-200"
                            : "border-l-2 border-transparent text-slate-300 hover:bg-white/[0.05]"
                        }`}
                      >
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-xs font-medium">{m.name}</span>
                          <span className="block truncate font-mono text-[9px] text-slate-500">
                            {m.key} · {m.taskLabel}
                          </span>
                        </span>
                        {m.inputType === "3d-volume" ? (
                          <CubeIcon className="h-3.5 w-3.5 shrink-0 text-slate-600" />
                        ) : (
                          <ImageIcon className="h-3.5 w-3.5 shrink-0 text-slate-600" />
                        )}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* ── detail card ── */}
        {selected && (
          <div key={selected.key} className="mt-3 animate-fade-up rounded-lg border border-white/[0.07] bg-white/[0.02] p-3">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">{selected.name}</h3>
                <p className="font-mono text-[10px] text-slate-500">{selected.key}</p>
              </div>
              <span
                className={`mt-0.5 inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[9px] tracking-wide ${
                  selected.inputType === "3d-volume"
                    ? "border-violet-400/30 bg-violet-400/10 text-violet-300"
                    : "border-cyan-400/30 bg-cyan-400/10 text-cyan-300"
                }`}
              >
                {selected.inputType === "3d-volume" ? "3D VOL" : "2D IMG"}
              </span>
            </div>

            <div className="mt-2.5 flex flex-wrap gap-1.5">
              <Chip tone="violet">{selected.framework}</Chip>
              <Chip tone="cyan">{selected.taskLabel}</Chip>
              <Chip tone="slate">{selected.inputLabel}</Chip>
            </div>

            <p className="mt-2.5 text-[11px] leading-relaxed text-slate-400">{selected.description}</p>

            {selected.classes.length > 0 && (
              <div className="mt-3">
                <p className="mb-1.5 text-[9px] font-semibold tracking-[0.18em] text-slate-500">OUTPUT CLASSES</p>
                <div className="flex flex-wrap gap-1">
                  {selected.classes.map((c) => (
                    <span
                      key={c}
                      className="rounded border border-white/[0.08] bg-white/[0.03] px-1.5 py-0.5 font-mono text-[9px] text-slate-400"
                    >
                      {c}
                    </span>
                  ))}
                </div>
              </div>
            )}
            {selected.classes.length === 0 && selected.metrics && (
              <div className="mt-3">
                <p className="mb-1.5 text-[9px] font-semibold tracking-[0.18em] text-slate-500">REPORTED METRICS</p>
                <div className="flex flex-wrap gap-1">
                  {selected.metrics.map((m) => (
                    <span
                      key={m}
                      className="rounded border border-violet-400/20 bg-violet-400/[0.06] px-1.5 py-0.5 font-mono text-[9px] text-violet-300/90"
                    >
                      {m}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* ── run button ── */}
        <button
          onClick={onRun}
          disabled={running}
          className={
            running
              ? "mt-3 flex h-11 w-full animate-pulse-ring items-center justify-center gap-2.5 rounded-lg border border-violet-400/40 bg-violet-500/10 text-sm font-semibold text-violet-200"
              : "mt-3 flex h-11 w-full items-center justify-center gap-2.5 rounded-lg bg-gradient-to-r from-cyan-400 to-cyan-300 text-sm font-bold text-slate-950 shadow-[0_0_24px_rgba(34,211,238,0.35)] transition-all duration-200 hover:scale-[1.015] hover:from-cyan-300 hover:to-cyan-200 active:scale-[0.99]"
          }
        >
          {running ? (
            <>
              <Spinner className="h-4 w-4 animate-spin text-violet-300" />
              <span className="animate-breathe">{runningStage}…</span>
            </>
          ) : (
            <>
              <PlayIcon className="h-4 w-4" />
              Run Inference
            </>
          )}
        </button>
      </section>

      {/* ── registry footer ── */}
      <section className="glass rounded-xl p-3.5">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-md border border-cyan-400/30 bg-cyan-400/10 text-cyan-300">
            <LayersIcon className="h-4 w-4" />
          </span>
          <div className="min-w-0">
            <p className="text-[11px] font-medium text-slate-300">Clinical model registry</p>
            <p className="font-mono text-[9px] text-slate-600">17 MODELS · 2 INPUT MODALITIES · v2.4.1</p>
          </div>
        </div>
      </section>
    </div>
  );
}

function Chip({ tone, children }: { tone: "violet" | "cyan" | "slate"; children: React.ReactNode }) {
  const cls =
    tone === "violet"
      ? "border-violet-400/30 bg-violet-400/10 text-violet-300"
      : tone === "cyan"
        ? "border-cyan-400/30 bg-cyan-400/10 text-cyan-300"
        : "border-white/10 bg-white/[0.04] text-slate-400";
  return (
    <span className={`rounded-full border px-2 py-0.5 font-mono text-[9px] tracking-wide ${cls}`}>
      {children}
    </span>
  );
}
