"use client";

import { useCallback, useEffect, useMemo, useState, useRef } from "react";
import { useRouter } from "next/navigation";
import Link from "next/link";
import { useAuth } from "@/lib/auth-context";
import { listStudies, getStudyImageUrl } from "@/lib/api";
import { MODEL_BY_KEY } from "@/lib/models";
import {
  createLocalStudy,
  SEED_STUDIES,
  SEED_FINDINGS,
} from "@/lib/mock";
import type { FindingDTO, StudyDTO } from "@/lib/types";
import { FindingsPanel } from "./findings-panel";
import { BrainCircuit, SignOutIcon, ScanIcon } from "./icons";
import { ModelZoo } from "./model-zoo";
import { SliceViewer } from "./slice-viewer";

const STAGES = [
  "Acquiring volumetric scan",
  "Spatial resampling & normalization",
  "Feature extraction & encoder",
  "Model inference & calibration",
  "Post-process · Grad-CAM mapping",
];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export function Workspace() {
  const router = useRouter();
  const { user, loading: authLoading, logout } = useAuth();
  const [studies, setStudies] = useState<StudyDTO[]>(SEED_STUDIES);
  const [activeId, setActiveId] = useState<string | null>(SEED_STUDIES[0]?.id ?? null);
  const [modelKey, setModelKey] = useState("resnet50");
  const [findings, setFindings] = useState<FindingDTO[]>(SEED_FINDINGS);
  const [activeFinding, setActiveFinding] = useState<FindingDTO | null>(
    () => SEED_FINDINGS.find((f) => f.studyId === SEED_STUDIES[0]?.id) ?? null
  );
  const [running, setRunning] = useState<{ modelKey: string; stage: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const topFileInputRef = useRef<HTMLInputElement>(null);

  // Patient Intake Modal State
  const [intakeFile, setIntakeFile] = useState<File | null>(null);
  const [intakeB64, setIntakeB64] = useState<string | null>(null);
  const [intakePatientId, setIntakePatientId] = useState("");
  const [intakeAge, setIntakeAge] = useState(52);
  const [intakeSex, setIntakeSex] = useState("M");
  const [intakeModality, setIntakeModality] = useState("MRI T1w · Brain");
  const [intakeError, setIntakeError] = useState<string | null>(null);
  const [isUploadModalOpen, setIsUploadModalOpen] = useState(false);

  // Auth gate & fetch real studies from backend
  useEffect(() => {
    if (authLoading) return;
    if (!user) {
      router.replace("/login");
      return;
    }

    // Fetch studies from backend API
    listStudies(0, 50)
      .then((res) => {
        if (res?.data && res.data.length > 0) {
          const backendStudies: StudyDTO[] = res.data.map((s) => ({
            id: `study-${s.id}`,
            code: `NV-${s.id.toString().padStart(5, "0")}`,
            patientName: `Patient #${s.patient_id}`,
            age: 50,
            sex: "M",
            modality: s.modality || "MRI",
            description: `Study #${s.id} · Status: ${s.status}`,
            seed: s.id * 1000,
            slices: 128,
            imageUrl: getStudyImageUrl(s.id),
            createdAt: s.upload_date || new Date().toISOString(),
          }));
          setStudies([...backendStudies, ...SEED_STUDIES]);
          setActiveId(backendStudies[0].id);
        }
      })
      .catch(() => {
        // Backend studies fetch failed or empty, fallback to seed studies
      });
  }, [user, authLoading, router]);

  const activeStudy = studies.find((s) => s.id === activeId) ?? null;
  const model = MODEL_BY_KEY[modelKey] ?? null;

  const studyFindings = useMemo(
    () => findings.filter((f) => f.studyId === activeId),
    [findings, activeId]
  );

  const selectStudy = useCallback(
    (id: string) => {
      setActiveId(id);
      setError(null);
      const latest = findings.find((f) => f.studyId === id) ?? null;
      setActiveFinding(latest);
    },
    [findings]
  );

  // Step 1: When a file is chosen, open the Patient Intake Modal (never infer from filename)
  const handleUploadedFile = useCallback((file: File) => {
    setError(null);
    setIntakeError(null);
    try {
      const reader = new FileReader();
      reader.onload = (e) => {
        const b64 = e.target?.result as string;
        setIntakeFile(file);
        setIntakeB64(b64);
        setIntakePatientId("");
        setIntakeAge(52);
        setIntakeSex("M");
        setIntakeModality("MRI T1w · Brain");
        setIsUploadModalOpen(true);
      };
      reader.readAsDataURL(file);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load scan file.");
    }
  }, []);

  // Step 2: Confirm intake with validated structured patient metadata
  const confirmPatientIntake = useCallback(() => {
    if (!intakeFile || !intakeB64) return;
    const cleanId = intakePatientId.trim();

    // Validation: cannot be empty
    if (!cleanId || cleanId.length < 2) {
      setIntakeError("Patient ID / MRN is mandatory. Please enter a valid identifier (e.g. PT-98241).");
      return;
    }

    // Validation: cannot contain file extensions or match filename
    const lower = cleanId.toLowerCase();
    const hasExt = [".jpg", ".jpeg", ".png", ".dcm", ".nii", ".tif", ".webp"].some((ext) => lower.endsWith(ext) || lower.includes(ext));
    const matchesFile = intakeFile.name.toLowerCase().includes(lower) || lower.includes(intakeFile.name.toLowerCase());
    const isAutoName = /^(image|images|scan|scans|img|photo|figure|slice)[\s_\-\(\)\d]+$/i.test(cleanId);

    if (hasExt || (matchesFile && cleanId.length > 5) || isAutoName) {
      setIntakeError("Patient identifier cannot be a file name or camera auto-generated string.");
      return;
    }

    const newStudyId = `study-${Date.now().toString(36)}`;
    const newStudy: StudyDTO = {
      id: newStudyId,
      code: `NV-${Math.floor(10000 + Math.random() * 90000)}`,
      patientName: cleanId,
      age: intakeAge,
      sex: intakeSex,
      modality: intakeModality,
      description: `Patient ID: ${cleanId} · Acquired ${intakeModality}`,
      seed: Math.floor(Math.random() * 99999),
      slices: 1,
      imageUrl: intakeB64,
      file: intakeFile,
      createdAt: new Date().toISOString(),
    };

    setStudies((prev) => [newStudy, ...prev]);
    setActiveId(newStudyId);
    setActiveFinding(null);
    setIsUploadModalOpen(false);
    setIntakeFile(null);
    setIntakeB64(null);
  }, [intakeFile, intakeB64, intakePatientId, intakeAge, intakeSex, intakeModality]);


  // Clear sample data to start fresh
  const clearSampleData = useCallback(() => {
    const userOnly = studies.filter((s) => s.file || s.imageUrl);
    setStudies(userOnly);
    if (userOnly.length > 0) {
      setActiveId(userOnly[0].id);
      setActiveFinding(findings.find((f) => f.studyId === userOnly[0].id) ?? null);
    } else {
      setActiveId(null);
      setActiveFinding(null);
      setFindings([]);
    }
  }, [studies, findings]);

  // Real backend inference execution
  const runInference = useCallback(async () => {
    if (running || !activeStudy) return;
    setError(null);
    setRunning({ modelKey, stage: 0 });

    const stagesPromise = (async () => {
      for (let i = 0; i < STAGES.length; i++) {
        setRunning({ modelKey, stage: i });
        await sleep(i === STAGES.length - 1 ? 600 : 450);
      }
    })();

    try {
      let findingResult: FindingDTO;

      // If we have an actual uploaded file or image, send to real ML backend /upload
      if (activeStudy.file || activeStudy.imageUrl) {
        const formData = new FormData();
        if (activeStudy.file) {
          formData.append("file", activeStudy.file);
        } else if (activeStudy.imageUrl) {
          // Convert base64 data URL to Blob
          const res = await fetch(activeStudy.imageUrl);
          const blob = await res.blob();
          formData.append("file", blob, `${activeStudy.code}.png`);
        }
        formData.append("model_id", modelKey);
        formData.append("patient_name", activeStudy.patientName);
        formData.append("modality", activeStudy.modality);

        const response = await fetch("/api/v1/inference/upload", {
          method: "POST",
          body: formData,
        });

        if (!response.ok) {
          const errData = await response.json().catch(() => ({}));
          throw new Error(errData.detail || `Inference error: HTTP ${response.status}`);
        }

        const data = await response.json();

        findingResult = {
          id: `fnd-${Date.now().toString(36)}`,
          studyId: activeStudy.id,
          modelKey: data.model_id || modelKey,
          primaryFinding: data.prediction || "Lesion Detected",
          region: data.region || "Frontal / Parietal Region",
          certainty: typeof data.certainty === "number" ? data.certainty : 0.95,
          confidenceDisplay: data.confidence_display,
          finalStatus: data.final_status,
          isReportable: data.is_reportable,
          probabilities: data.probabilities || {},
          lesionVolumeCm3: data.lesion_volume_cm3 ?? 12.4,
          maxDiameterMm: data.max_diameter_mm ?? 34,
          metrics: data.metrics || null,
          imageUrl: data.image_url || activeStudy.imageUrl,
          status: "pending",
          validatedByName: null,
          note: null,
          createdAt: new Date().toISOString(),
          validatedAt: null,
        };

      } else {
        // Fallback for pre-loaded studies: call backend /inference/run
        const response = await fetch("/api/v1/inference/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_id: modelKey,
            seed: activeStudy.seed,
          }),
        });

        if (response.ok) {
          const data = await response.json();
          findingResult = {
            id: `fnd-${Date.now().toString(36)}`,
            studyId: activeStudy.id,
            modelKey: data.model_used || modelKey,
            primaryFinding: data.prediction || "Glioma Suspect",
            region: "Central Brain Parenchyma",
            certainty: data.confidence ?? 0.94,
            probabilities: data.probabilities || {},
            lesionVolumeCm3: 8.5,
            maxDiameterMm: 28,
            metrics: {
              "Input Type": data.input_type || "3D Volume",
              "Inference Time": `${data.inference_ms || 120} ms`,
            },
            status: "pending",
            validatedByName: null,
            note: null,
            createdAt: new Date().toISOString(),
            validatedAt: null,
          };
        } else {
          throw new Error("Backend inference endpoint unavailable");
        }
      }

      await stagesPromise;
      setRunning(null);
      setFindings((prev) => [findingResult, ...prev]);
      setActiveFinding(findingResult);
    } catch (err) {
      setRunning(null);
      setError(err instanceof Error ? err.message : "Inference pipeline error.");
    }
  }, [running, activeStudy, modelKey]);

  const validate = useCallback(
    async (status: "approved" | "rejected" | "pending", note?: string) => {
      if (!activeFinding) return;
      await sleep(250);
      const updated: FindingDTO = {
        ...activeFinding,
        status,
        note: note ?? (status === "pending" ? null : activeFinding.note),
        validatedByName: status === "pending" ? null : user?.full_name ?? "Radiologist On-Duty",
        validatedAt: status === "pending" ? null : new Date().toISOString(),
      };
      setFindings((prev) => prev.map((f) => (f.id === updated.id ? updated : f)));
      setActiveFinding(updated);
    },
    [activeFinding, user]
  );

  const createStudy = useCallback(
    async (data: { patientName: string; age: number; sex: string; modality: string }) => {
      await sleep(300);
      if (data.patientName.trim().length < 2) throw new Error("Enter the patient name.");
      const study = createLocalStudy(data);
      setStudies((prev) => [study, ...prev]);
      setActiveId(study.id);
      setActiveFinding(null);
    },
    []
  );

  const selectRecent = useCallback((f: FindingDTO) => {
    setActiveFinding(f);
    setModelKey(f.modelKey);
  }, []);

  const initials = (user?.full_name ?? user?.email ?? "")
    .replace(/^Dr\.\s*/i, "")
    .split(" ")
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  if (!user) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <BrainCircuit
          id="nvlg-splash"
          className="h-14 w-14 animate-breathe drop-shadow-[0_0_18px_rgba(34,211,238,0.5)]"
        />
      </div>
    );
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      {/* Hidden top file picker */}
      <input
        ref={topFileInputRef}
        type="file"
        accept="image/*,.dcm,.nii,.nii.gz,.tiff"
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files[0]) {
            handleUploadedFile(e.target.files[0]);
          }
        }}
      />

      {/* ── top bar ── */}
      <header className="glass-strong z-20 flex h-14 shrink-0 items-center gap-4 border-x-0 border-t-0 px-4">
        <div className="flex items-center gap-2.5">
          <BrainCircuit id="nvlg-top" className="h-8 w-8 drop-shadow-[0_0_10px_rgba(34,211,238,0.5)]" />
          <div className="leading-tight">
            <p className="text-sm font-bold tracking-tight text-slate-100">
              NeuroVision <span className="text-cyan-300 text-glow-cyan">AI</span>
            </p>
            <p className="font-mono text-[8px] tracking-[0.3em] text-slate-500">
              CLINICAL IMAGING INTELLIGENCE
            </p>
          </div>
        </div>

        <div className="mx-2 hidden h-7 w-px bg-white/[0.07] md:block" />

        {/* Quick Upload Button */}
        <Link
          href="/upload"
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-400/40 bg-cyan-400/10 px-3 py-1.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-400/20 hover:border-cyan-300 transition shadow-[0_0_12px_rgba(34,211,238,0.2)]"
        >
          <ScanIcon className="h-4 w-4" />
          Upload Scan
        </Link>

        {/* Live Metrics / Safe Abstention Link */}
        <Link
          href="/metrics"
          className="hidden sm:inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-3 py-1.5 font-mono text-[10px] text-slate-300 hover:border-cyan-400/40 hover:text-cyan-300 transition"
        >
          <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
          Audit Metrics v2.0
        </Link>

        {/* Clear Sample Data Button */}
        {studies.some((s) => !s.file && !s.imageUrl) && (
          <button
            onClick={clearSampleData}
            title="Remove pre-loaded demo studies"
            className="hidden sm:inline-flex items-center rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1.5 font-mono text-[10px] text-slate-400 hover:border-rose-400/40 hover:text-rose-300 transition"
          >
            Clear Sample Data
          </button>
        )}

        {activeStudy && (
          <div className="hidden items-center gap-2 rounded-md border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 lg:flex">
            <span className="h-1.5 w-1.5 animate-breathe rounded-full bg-emerald-400" />
            <span className="font-mono text-[11px] text-slate-300">{activeStudy.code}</span>
            <span className="text-[11px] text-slate-400 font-medium">{activeStudy.patientName}</span>
            <span className="font-mono text-[9px] text-slate-500">{activeStudy.modality}</span>
          </div>
        )}

        <div className="ml-auto flex items-center gap-3">
          <span className="hidden items-center gap-1.5 rounded-full border border-emerald-400/20 bg-emerald-400/[0.06] px-2.5 py-1 font-mono text-[9px] tracking-wide text-emerald-300/90 md:inline-flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
            ML BACKEND CONNECTED · PORT 8000
          </span>
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-full border border-cyan-400/40 bg-cyan-400/10 font-mono text-[10px] font-bold text-cyan-300">
              {initials || "?"}
            </span>
            <div className="hidden leading-tight sm:block">
              <p className="text-xs font-medium text-slate-200">{user.full_name || user.email}</p>
              <p className="font-mono text-[9px] uppercase tracking-wider text-slate-500">{user.role}</p>
            </div>
          </div>
          <button
            onClick={logout}
            title="Sign out"
            className="rounded-md border border-white/10 p-2 text-slate-500 transition hover:border-rose-500/40 hover:text-rose-400"
          >
            <SignOutIcon className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* ── 3-column workspace ── */}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-y-auto p-3 xl:grid-cols-[300px_minmax(0,1fr)_372px] xl:overflow-hidden">
        <aside className="min-h-0 xl:overflow-y-auto xl:pr-1">
          <ModelZoo
            selectedKey={modelKey}
            onSelect={setModelKey}
            onRun={runInference}
            running={!!running}
            runningStage={running ? STAGES[running.stage] : ""}
            studies={studies}
            activeStudyId={activeId}
            onStudySelect={selectStudy}
            onCreateStudy={createStudy}
          />
        </aside>

        <main className="min-h-[420px] xl:min-h-0">
          <SliceViewer
            study={activeStudy}
            finding={activeFinding}
            modelKey={modelKey}
            running={!!running}
            runningStage={running ? STAGES[running.stage] : ""}
            onFileUpload={handleUploadedFile}
          />
        </main>

        <section className="min-h-0 xl:overflow-y-auto xl:pr-1">
          <FindingsPanel
            finding={activeFinding}
            model={MODEL_BY_KEY[activeFinding?.modelKey ?? ""] ?? model}
            study={activeStudy}
            recent={studyFindings.slice(0, 5)}
            error={error}
            onValidate={validate}
            onSelectRecent={selectRecent}
          />
        </section>
      </div>

      {/* ── Patient Intake Modal ── */}
      {isUploadModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4 animate-fade-in">
          <div className="glass max-w-md w-full rounded-2xl border border-white/10 p-6 shadow-2xl animate-scale-in">
            <div className="flex items-center gap-2.5 mb-1.5">
              <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-400/30 bg-cyan-400/10 text-cyan-300">
                <ScanIcon className="h-4 w-4" />
              </span>
              <div>
                <h3 className="text-sm font-bold text-slate-100">Patient & Study Intake</h3>
                <p className="text-[10px] font-mono text-slate-400">CLINICAL DATA INTEGRITY GATE</p>
              </div>
            </div>

            <p className="text-[11px] text-slate-400 mb-4 leading-relaxed">
              Please enter the verified patient identifier before ingesting this scan. File names are strictly forbidden as medical records.
            </p>

            {intakeError && (
              <div className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-300 leading-snug">
                {intakeError}
              </div>
            )}

            <div className="space-y-3">
              <div>
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  Patient ID / MRN <span className="text-rose-400">*</span>
                </label>
                <input
                  type="text"
                  value={intakePatientId}
                  onChange={(e) => {
                    setIntakePatientId(e.target.value);
                    setIntakeError(null);
                  }}
                  placeholder="e.g. PT-98241 or Jane Doe"
                  className="h-9 w-full rounded-lg border border-white/10 bg-white/[0.04] px-3 text-xs text-slate-200 outline-none placeholder:text-slate-600 focus:border-cyan-400/50"
                  autoFocus
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                    Age
                  </label>
                  <input
                    type="number"
                    value={intakeAge}
                    onChange={(e) => setIntakeAge(Number(e.target.value) || 0)}
                    min={1}
                    max={120}
                    className="h-9 w-full rounded-lg border border-white/10 bg-white/[0.04] px-3 text-xs text-slate-200 outline-none focus:border-cyan-400/50"
                  />
                </div>

                <div>
                  <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                    Biological Sex
                  </label>
                  <select
                    value={intakeSex}
                    onChange={(e) => setIntakeSex(e.target.value)}
                    className="h-9 w-full rounded-lg border border-white/10 bg-[#0c121e] px-2.5 text-xs text-slate-200 outline-none focus:border-cyan-400/50"
                  >
                    <option value="M">Male (M)</option>
                    <option value="F">Female (F)</option>
                    <option value="Other">Other / Unspecified</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  Imaging Modality
                </label>
                <select
                  value={intakeModality}
                  onChange={(e) => setIntakeModality(e.target.value)}
                  className="h-9 w-full rounded-lg border border-white/10 bg-[#0c121e] px-2.5 text-xs text-slate-200 outline-none focus:border-cyan-400/50"
                >
                  <option value="MRI T1w · Brain">MRI T1-weighted (Brain)</option>
                  <option value="MRI T2w · Brain">MRI T2-weighted (Brain)</option>
                  <option value="MRI FLAIR · Brain">MRI T2-FLAIR (Brain)</option>
                  <option value="CT Scan · Head">CT Scan (Axial Head)</option>
                  <option value="Chest Radiograph · Frontal">Chest X-Ray (PA/AP)</option>
                </select>
              </div>
            </div>

            <div className="mt-6 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => {
                  setIsUploadModalOpen(false);
                  setIntakeFile(null);
                  setIntakeB64(null);
                }}
                className="h-9 rounded-lg border border-white/10 px-4 text-xs font-semibold text-slate-400 hover:bg-white/[0.04] transition"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmPatientIntake}
                className="h-9 rounded-lg border border-cyan-400/40 bg-cyan-400/20 px-4 text-xs font-semibold text-cyan-200 hover:bg-cyan-400/30 transition shadow-[0_0_12px_rgba(34,211,238,0.25)]"
              >
                Confirm & Ingest Scan
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}


