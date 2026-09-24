"use client";

import { useCallback, useState, useRef } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import { createStudy } from "@/lib/api";
import { Sidebar } from "@/components/sidebar";
import { Spinner } from "@/components/icons";

const MODALITIES = [
  { value: "MRI", label: "MRI", icon: "🧠" },
  { value: "CT", label: "CT", icon: "📡" },
  { value: "XR", label: "X-Ray", icon: "☢️" },
];

const ACCEPTED_TYPES = [
  "image/png",
  "image/jpeg",
  "image/webp",
  "application/dicom",
  "application/octet-stream",
];
const MAX_SIZE_MB = 500;

export default function UploadPage() {
  const router = useRouter();
  const { user, loading } = useAuth();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [patientCode, setPatientCode] = useState("");
  const [modality, setModality] = useState("MRI");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<{ id: number; status: string } | null>(null);
  const [dragOver, setDragOver] = useState(false);

  // Validation
  const validations = file
    ? {
        format: ACCEPTED_TYPES.includes(file.type) || file.name.match(/\.(dcm|nii|nii\.gz)$/i) !== null,
        size: file.size <= MAX_SIZE_MB * 1024 * 1024,
        patientId: patientCode.trim().length >= 2,
      }
    : null;

  const allValid = validations && validations.format && validations.size && validations.patientId;

  const handleFile = useCallback((f: File) => {
    setFile(f);
    setError(null);
    setSuccess(null);
    if (f.type.startsWith("image/")) {
      const reader = new FileReader();
      reader.onload = (e) => setPreview(e.target?.result as string);
      reader.readAsDataURL(f);
    } else {
      setPreview(null);
    }
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const f = e.dataTransfer.files[0];
      if (f) handleFile(f);
    },
    [handleFile]
  );

  const handleSubmit = async (analyzeAfter: boolean) => {
    if (!file || !allValid) return;
    setUploading(true);
    setError(null);
    try {
      const study = await createStudy(patientCode.trim(), modality, file);
      setSuccess({ id: study.id, status: study.status });
      if (analyzeAfter) {
        router.push(`/study/${study.id}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <Spinner className="h-8 w-8 animate-spin text-cyan-400" />
      </div>
    );
  }

  if (!user) {
    router.replace("/login");
    return null;
  }

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="ml-[68px] flex-1 px-8 py-8">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-2xl font-bold text-slate-100">Upload New Study</h1>
          <p className="mt-1 text-sm text-slate-400">
            Submit a medical scan for AI-powered analysis
          </p>
        </div>

        <div className="mx-auto max-w-[800px]">
          {/* Upload Zone */}
          <div
            className={`glass relative rounded-xl border-2 border-dashed p-12 text-center transition-all duration-200 ${
              dragOver
                ? "border-cyan-400 bg-cyan-400/5"
                : file
                ? "border-cyan-400/30 bg-cyan-400/[0.02]"
                : "border-white/10 hover:border-white/20"
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
          >
            {file ? (
              <div className="flex flex-col items-center gap-4">
                {preview && (
                  <img
                    src={preview}
                    alt="Preview"
                    className="h-32 w-32 rounded-lg border border-white/10 object-cover"
                  />
                )}
                <div>
                  <p className="text-sm font-semibold text-slate-200">{file.name}</p>
                  <p className="text-xs text-slate-500">
                    {(file.size / (1024 * 1024)).toFixed(2)} MB · {file.type || "Unknown type"}
                  </p>
                </div>
                <button
                  onClick={() => {
                    setFile(null);
                    setPreview(null);
                  }}
                  className="text-xs text-rose-400 hover:text-rose-300"
                >
                  Remove & choose different file
                </button>
              </div>
            ) : (
              <>
                <svg
                  className="mx-auto mb-4 h-12 w-12 text-slate-500"
                  fill="none"
                  viewBox="0 0 24 24"
                  stroke="currentColor"
                  strokeWidth={1}
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    d="M12 16.5V9.75m0 0l3 3m-3-3l-3 3M6.75 19.5a4.5 4.5 0 01-1.41-8.775 5.25 5.25 0 0110.233-2.33 3 3 0 013.758 3.848A3.752 3.752 0 0118 19.5H6.75z"
                  />
                </svg>
                <p className="text-sm font-semibold text-slate-300">
                  Drag & drop your medical scan here
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Supports DICOM, NIfTI, PNG, JPEG · Max {MAX_SIZE_MB}MB
                </p>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-4 rounded-lg bg-gradient-to-r from-cyan-400 to-blue-500 px-6 py-2.5 text-sm font-bold text-white shadow-[0_0_20px_rgba(34,211,238,0.25)] transition hover:scale-[1.02]"
                >
                  Browse Files
                </button>
              </>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.dcm,.nii,.nii.gz"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
              }}
            />
          </div>

          {/* Study Details Form */}
          <div className="glass mt-6 rounded-xl p-6">
            <h2 className="mb-4 text-sm font-semibold text-slate-300">Study Details</h2>
            <div className="space-y-4">
              <div>
                <label className="mb-1.5 block font-mono text-[9px] font-semibold tracking-[0.2em] text-slate-500">
                  PATIENT CODE
                </label>
                <input
                  value={patientCode}
                  onChange={(e) => setPatientCode(e.target.value)}
                  placeholder="e.g. PT-98241"
                  className="nv-input !pl-3"
                />
                <p className="mt-1 text-[10px] text-slate-600">
                  Pseudonymous identifier — never use real patient names
                </p>
              </div>

              <div>
                <label className="mb-2 block font-mono text-[9px] font-semibold tracking-[0.2em] text-slate-500">
                  MODALITY
                </label>
                <div className="flex gap-3">
                  {MODALITIES.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => setModality(m.value)}
                      className={`flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-medium transition ${
                        modality === m.value
                          ? "border-cyan-400/50 bg-cyan-400/10 text-cyan-300"
                          : "border-white/10 text-slate-400 hover:border-white/20"
                      }`}
                    >
                      <span>{m.icon}</span>
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Validation Card */}
          {file && validations && (
            <div className="glass mt-4 rounded-xl p-4">
              <h3 className="mb-3 text-xs font-semibold text-slate-400">Validation</h3>
              <div className="space-y-2">
                <ValidationRow ok={validations.format} label="File format supported" />
                <ValidationRow ok={validations.size} label={`File size under ${MAX_SIZE_MB}MB`} />
                <ValidationRow ok={validations.patientId} label="Patient code provided" />
              </div>
            </div>
          )}

          {/* Error / Success */}
          {error && (
            <div className="mt-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
              {error}
            </div>
          )}
          {success && (
            <div className="mt-4 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
              Study #{success.id} created successfully (Status: {success.status})
            </div>
          )}

          {/* Action Buttons */}
          <div className="mt-6 flex items-center gap-4">
            <button
              onClick={() => handleSubmit(true)}
              disabled={!allValid || uploading}
              className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-cyan-400 to-blue-500 px-8 py-3 text-sm font-bold text-white shadow-[0_0_20px_rgba(34,211,238,0.25)] transition hover:scale-[1.01] disabled:opacity-40 disabled:hover:scale-100"
            >
              {uploading ? (
                <>
                  <Spinner className="h-4 w-4 animate-spin" />
                  Uploading…
                </>
              ) : (
                "Upload & Analyze"
              )}
            </button>
            <button
              onClick={() => handleSubmit(false)}
              disabled={!allValid || uploading}
              className="rounded-lg border border-cyan-400/30 bg-transparent px-6 py-3 text-sm font-semibold text-cyan-300 transition hover:bg-cyan-400/5 disabled:opacity-40"
            >
              Upload Only
            </button>
            <button
              onClick={() => router.push("/dashboard")}
              className="text-sm text-slate-500 hover:text-slate-300"
            >
              Cancel
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}

function ValidationRow({ ok, label }: { ok: boolean; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className={ok ? "text-emerald-400" : "text-rose-400"}>
        {ok ? "✓" : "✗"}
      </span>
      <span className={`text-xs ${ok ? "text-slate-300" : "text-rose-300"}`}>{label}</span>
    </div>
  );
}
