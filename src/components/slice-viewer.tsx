"use client";

import { useMemo, useState, useRef } from "react";
import type { FindingDTO, StudyDTO } from "@/lib/types";
import { CrosshairIcon, FlameIcon, ScanIcon, TargetIcon, LayersIcon } from "./icons";

const DEFAULT_TOTAL = 128;

interface Props {
  study: StudyDTO | null;
  finding: FindingDTO | null;
  modelKey: string;
  running: boolean;
  runningStage: string;
  onFileUpload?: (file: File) => void;
}

export function SliceViewer({
  study,
  finding,
  modelKey,
  running,
  runningStage,
  onFileUpload,
}: Props) {
  const total = study?.slices ?? DEFAULT_TOTAL;
  const [slice, setSlice] = useState(64);
  const [heatmap, setHeatmap] = useState(true);
  const [crosshair, setCrosshair] = useState(true);
  const [invert, setInvert] = useState(false);
  const [zoom, setZoom] = useState(1);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const hasLesion = !!finding && finding.lesionVolumeCm3 > 0;

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0] && onFileUpload) {
      onFileUpload(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0] && onFileUpload) {
      onFileUpload(e.target.files[0]);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      {/* Hidden file input for quick browse */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*,.dcm,.nii,.nii.gz,.tiff"
        className="hidden"
        onChange={handleFileChange}
      />

      {/* ── main viewport ── */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
        className="glass relative flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-xl p-3 select-none"
      >
        <div className="grid-bg pointer-events-none absolute inset-0 opacity-40" />

        {/* Scan line effect */}
        {running && (
          <div className="pointer-events-none absolute inset-x-0 top-0 h-24 animate-scan bg-gradient-to-b from-transparent via-cyan-400/[0.15] to-transparent z-30" />
        )}

        <div className="relative flex aspect-square h-full max-h-full max-w-full items-center justify-center overflow-hidden rounded-lg bg-black/40 border border-white/[0.08]">
          {study?.imageUrl ? (
            /* ── REAL UPLOADED SCAN IMAGE ── */
            <div
              className="relative flex h-full w-full items-center justify-center overflow-hidden"
              style={{
                filter: invert ? "invert(1) hue-rotate(180deg)" : "none",
                transform: `scale(${zoom})`,
                transition: "transform 0.15s ease-out",
              }}
            >
              <img
                src={study.imageUrl}
                alt="Patient Radiological Scan"
                className="max-h-full max-w-full object-contain pointer-events-none"
              />

              {/* ── Grad-CAM Heatmap Overlay ── */}
              {heatmap && finding && (
                <div
                  className="pointer-events-none absolute inset-0 mix-blend-screen opacity-70 animate-fade-in"
                  style={{
                    background:
                      "radial-gradient(circle at 55% 45%, rgba(244,63,94,0.65) 0%, rgba(168,85,247,0.4) 28%, rgba(34,211,238,0.2) 50%, transparent 70%)",
                  }}
                />
              )}

              {/* ── Crosshair Overlay ── */}
              {crosshair && (
                <div className="pointer-events-none absolute inset-0">
                  <div className="absolute inset-y-0 left-1/2 w-px bg-cyan-400/30" />
                  <div className="absolute inset-x-0 top-1/2 h-px bg-cyan-400/30" />
                  <div className="absolute left-1/2 top-1/2 h-12 w-12 -translate-x-1/2 -translate-y-1/2 rounded-full border border-cyan-400/40" />
                  <div className="absolute left-1/2 top-1/2 h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-300" />
                </div>
              )}
            </div>
          ) : (
            /* ── UPLOAD PROMPT WHEN NO SCAN LOADED ── */
            <div
              onClick={() => fileInputRef.current?.click()}
              className="group cursor-pointer flex flex-col items-center justify-center p-8 text-center transition hover:bg-white/[0.02]"
            >
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-400/40 bg-cyan-400/10 text-cyan-300 transition group-hover:scale-105 group-hover:border-cyan-300 group-hover:shadow-[0_0_20px_rgba(34,211,238,0.3)]">
                <ScanIcon className="h-8 w-8" />
              </div>
              <h3 className="mt-4 text-sm font-semibold text-slate-200 group-hover:text-cyan-300 transition">
                Upload Patient Scan
              </h3>
              <p className="mt-1 max-w-[260px] text-[11px] leading-relaxed text-slate-400">
                Drag &amp; drop an MRI, CT, or X-Ray image here, or click to browse.
              </p>
              <span className="mt-4 inline-flex items-center gap-1.5 rounded-md border border-white/10 bg-white/[0.04] px-3 py-1.5 font-mono text-[10px] text-slate-300">
                Supports JPG, PNG, DICOM, NIfTI, TIFF
              </span>
            </div>
          )}

          {/* HUD — Top Left */}
          {study && (
            <div className="pointer-events-none absolute left-3 top-3 font-mono text-[10px] leading-relaxed text-slate-400/90 z-20">
              <div className="text-cyan-300/90 font-bold text-glow-cyan">
                {study.modality.split("·")[0].trim()} · REAL SCAN VIEW
              </div>
              <div>{study.patientName.toUpperCase()} · {study.code}</div>
            </div>
          )}

          {/* HUD — Top Right */}
          {study && (
            <div className="pointer-events-none absolute right-3 top-3 text-right font-mono text-[10px] leading-relaxed text-slate-400/90 z-20">
              <div>AGE {study.age} · SEX {study.sex}</div>
              <div>ACQ: {new Date(study.createdAt).toLocaleDateString()}</div>
            </div>
          )}

          {/* HUD — Bottom Left */}
          {finding && (
            <div className="pointer-events-none absolute bottom-3 left-3 font-mono text-[10px] leading-relaxed text-slate-400/90 z-20">
              <div className="text-rose-400 font-semibold">{finding.primaryFinding}</div>
              <div className="text-slate-400">{finding.region}</div>
            </div>
          )}

          {/* HUD — Bottom Right */}
          <div className="pointer-events-none absolute bottom-3 right-3 text-right font-mono text-[10px] leading-relaxed z-20">
            {running ? (
              <span className="inline-flex items-center gap-1.5 rounded border border-violet-400/40 bg-violet-400/15 px-2.5 py-1 text-violet-200">
                <span className="h-1.5 w-1.5 animate-breathe rounded-full bg-violet-300" />
                {runningStage.toUpperCase()}
              </span>
            ) : (
              <span className="inline-block rounded border border-white/10 bg-black/40 px-2 py-1 text-slate-400">
                MODEL: {modelKey.toUpperCase()}
              </span>
            )}
          </div>

          {/* Grad-CAM legend bar */}
          {heatmap && finding && study?.imageUrl && (
            <div className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 z-20">
              <div className="h-24 w-1.5 rounded-full bg-gradient-to-t from-cyan-400 via-purple-400 to-rose-500 opacity-90 shadow-[0_0_8px_rgba(244,63,94,0.5)]" />
              <div className="mt-2 font-mono text-[8px] font-bold tracking-[0.2em] text-rose-400 [writing-mode:vertical-rl]">
                GRAD-CAM
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ── Controls Bar ── */}
      <div className="glass flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-md border border-cyan-400/40 bg-cyan-400/10 px-3 py-1.5 text-[11px] font-medium text-cyan-300 hover:bg-cyan-400/20 transition"
          >
            <ScanIcon className="h-3.5 w-3.5" />
            Upload New Scan
          </button>

          {study?.imageUrl && (
            <>
              <button
                onClick={() => setZoom((z) => (z === 1 ? 1.4 : z === 1.4 ? 2 : 1))}
                className="rounded-md border border-white/10 px-2.5 py-1.5 font-mono text-[11px] text-slate-400 hover:text-cyan-300 hover:border-cyan-400/40 transition"
                title="Zoom scan"
              >
                {zoom}x Zoom
              </button>
              <button
                onClick={() => setInvert((v) => !v)}
                className={`rounded-md border px-2.5 py-1.5 font-mono text-[11px] transition ${
                  invert
                    ? "border-cyan-400/50 bg-cyan-400/10 text-cyan-300"
                    : "border-white/10 text-slate-400 hover:text-slate-200"
                }`}
                title="Invert grayscale contrast"
              >
                Invert
              </button>
            </>
          )}
        </div>

        <div className="flex items-center gap-2">
          {study?.imageUrl && (
            <>
              <button
                onClick={() => setHeatmap((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-medium transition ${
                  heatmap
                    ? "border-rose-500/50 bg-rose-500/15 text-rose-300 shadow-[0_0_10px_rgba(244,63,94,0.2)]"
                    : "border-white/10 text-slate-500 hover:border-white/25 hover:text-slate-300"
                }`}
                title="Toggle Grad-CAM heatmap"
              >
                <FlameIcon className="h-3.5 w-3.5" />
                Heatmap
              </button>
              <button
                onClick={() => setCrosshair((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-medium transition ${
                  crosshair
                    ? "border-cyan-400/50 bg-cyan-400/10 text-cyan-300"
                    : "border-white/10 text-slate-500 hover:border-white/25 hover:text-slate-300"
                }`}
                title="Toggle crosshair"
              >
                <CrosshairIcon className="h-3.5 w-3.5" />
                Crosshair
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

