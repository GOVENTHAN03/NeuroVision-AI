"use client";

import { useEffect, useState, useCallback } from "react";
import { useRouter, useParams } from "next/navigation";
import { useAuth } from "@/lib/auth-context";
import {
  getStudy,
  getAnalysis,
  runAnalysis,
  getReview,
  updateReview,
  approveReview,
  getStudyImageUrl,
  getGradcamUrl,
  getReportDownloadUrl,
  type StudyResponse,
  type AnalysisResponse,
  type ReviewResponse,
} from "@/lib/api";
import { Sidebar } from "@/components/sidebar";
import { Spinner } from "@/components/icons";

const DIAGNOSIS_OPTIONS = ["glioma", "meningioma", "pituitary", "normal", "other"];

export default function StudyDetailPage() {
  const router = useRouter();
  const params = useParams();
  const studyId = Number(params.id);
  const { user, loading: authLoading } = useAuth();

  const [study, setStudy] = useState<StudyResponse | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [review, setReview] = useState<ReviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [analyzing, setAnalyzing] = useState(false);
  const [showGradcam, setShowGradcam] = useState(false);
  const [notes, setNotes] = useState("");
  const [diagnosis, setDiagnosis] = useState("");
  const [saving, setSaving] = useState(false);
  const [approving, setApproving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  // Load data
  useEffect(() => {
    if (authLoading || !user || !studyId) return;
    const load = async () => {
      try {
        const s = await getStudy(studyId);
        setStudy(s);
        try {
          const a = await getAnalysis(studyId);
          setAnalysis(a);
          setDiagnosis(a.predicted_class);
        } catch {
          // No analysis yet
        }
        try {
          const r = await getReview(studyId);
          setReview(r);
          if (r.notes) setNotes(r.notes);
          if (r.final_diagnosis) setDiagnosis(r.final_diagnosis);
        } catch {
          // No review yet
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load study");
      } finally {
        setLoading(false);
      }
    };
    load();
  }, [studyId, user, authLoading]);

  const handleRunAnalysis = useCallback(async () => {
    if (analyzing) return;
    setAnalyzing(true);
    setError(null);
    try {
      const a = await runAnalysis(studyId);
      setAnalysis(a);
      setDiagnosis(a.predicted_class);
      setSuccessMsg("AI analysis complete!");
      setTimeout(() => setSuccessMsg(null), 3000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setAnalyzing(false);
    }
  }, [studyId, analyzing]);

  const handleSaveDraft = useCallback(async () => {
    setSaving(true);
    setError(null);
    try {
      const r = await updateReview(studyId, { notes, final_diagnosis: diagnosis });
      setReview(r);
      setSuccessMsg("Draft saved");
      setTimeout(() => setSuccessMsg(null), 2000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Save failed");
    } finally {
      setSaving(false);
    }
  }, [studyId, notes, diagnosis]);

  const handleApprove = useCallback(async () => {
    if (!diagnosis) {
      setError("Please select a final diagnosis before approving.");
      return;
    }
    setApproving(true);
    setError(null);
    try {
      const r = await approveReview(studyId, {
        final_diagnosis: diagnosis,
        notes,
      });
      setReview(r);
      setSuccessMsg("Study approved and finalized!");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Approval failed");
    } finally {
      setApproving(false);
    }
  }, [studyId, diagnosis, notes]);

  if (authLoading || loading) {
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

  const probabilities = analysis?.raw_probabilities || {};
  const tierColor =
    analysis?.confidence_tier === "high"
      ? "text-emerald-400 border-emerald-400/30 bg-emerald-400/10"
      : analysis?.confidence_tier === "medium"
      ? "text-amber-400 border-amber-400/30 bg-amber-400/10"
      : "text-rose-400 border-rose-400/30 bg-rose-400/10";

  return (
    <div className="flex min-h-screen">
      <Sidebar />
      <main className="ml-[68px] flex-1 px-8 py-8">
        {/* Breadcrumb */}
        <div className="mb-6 flex items-center gap-2 text-xs text-slate-500">
          <button onClick={() => router.push("/dashboard")} className="hover:text-slate-300">
            Dashboard
          </button>
          <span>/</span>
          <span className="text-slate-300">Study #{studyId}</span>
        </div>

        {error && (
          <div className="mb-4 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            {error}
          </div>
        )}
        {successMsg && (
          <div className="mb-4 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
            {successMsg}
          </div>
        )}

        {study && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
            {/* Left: Image Viewer (3 cols) */}
            <div className="lg:col-span-3">
              <div className="glass rounded-xl overflow-hidden">
                {/* Image */}
                <div className="relative aspect-square bg-black/40">
                  <img
                    src={getStudyImageUrl(studyId)}
                    alt={`Study #${studyId}`}
                    className="h-full w-full object-contain"
                    onError={(e) => {
                      (e.target as HTMLImageElement).src =
                        "data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNTEyIiBoZWlnaHQ9IjUxMiIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMTAwJSIgaGVpZ2h0PSIxMDAlIiBmaWxsPSIjMGIxMDFjIi8+PHRleHQgeD0iNTAlIiB5PSI1MCUiIGZvbnQtZmFtaWx5PSJJbnRlciIgZm9udC1zaXplPSIxNiIgZmlsbD0iIzQ3NTU2OSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZG9taW5hbnQtYmFzZWxpbmU9Im1pZGRsZSI+Tm8gaW1hZ2UgYXZhaWxhYmxlPC90ZXh0Pjwvc3ZnPg==";
                    }}
                  />
                  {showGradcam && analysis?.gradcam_path && (
                    <img
                      src={getGradcamUrl(studyId)}
                      alt="Grad-CAM overlay"
                      className="absolute inset-0 h-full w-full object-contain mix-blend-screen opacity-70"
                    />
                  )}
                </div>
                {/* Image toolbar */}
                <div className="flex items-center justify-between border-t border-white/[0.06] px-4 py-3">
                  <span className="text-xs text-slate-500">
                    {study.modality} · Study #{study.id} · {study.status}
                  </span>
                  <button
                    onClick={() => setShowGradcam(!showGradcam)}
                    disabled={!analysis?.gradcam_path}
                    className={`rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                      showGradcam
                        ? "bg-cyan-400/20 text-cyan-300"
                        : "border border-white/10 text-slate-400 hover:text-slate-300"
                    } disabled:opacity-30`}
                  >
                    {showGradcam ? "Hide" : "Show"} Grad-CAM
                  </button>
                </div>
              </div>

              {/* Run Analysis button if no analysis */}
              {!analysis && (
                <button
                  onClick={handleRunAnalysis}
                  disabled={analyzing}
                  className="mt-4 flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-cyan-400 to-blue-500 px-6 py-3 text-sm font-bold text-white shadow-[0_0_20px_rgba(34,211,238,0.25)] transition hover:scale-[1.01] disabled:opacity-50"
                >
                  {analyzing ? (
                    <>
                      <Spinner className="h-4 w-4 animate-spin" />
                      Running AI Analysis…
                    </>
                  ) : (
                    "Run AI Analysis"
                  )}
                </button>
              )}
            </div>

            {/* Right: AI Results (2 cols) */}
            <div className="space-y-4 lg:col-span-2">
              {analysis ? (
                <>
                  {/* AI Prediction Card */}
                  <div className="glass rounded-xl p-5">
                    <h3 className="mb-1 text-xs font-semibold tracking-wider text-slate-400">
                      AI PREDICTION
                    </h3>
                    <p className="text-xs text-slate-500">
                      {analysis.model_name} v{analysis.model_version}
                    </p>

                    <div className="mt-4 flex items-center gap-4">
                      <div className="flex-1">
                        <p className="text-2xl font-bold capitalize text-slate-100">
                          {analysis.predicted_class}
                        </p>
                        <span
                          className={`mt-1 inline-block rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${tierColor}`}
                        >
                          {analysis.confidence_tier}
                        </span>
                      </div>
                      {/* Confidence ring */}
                      <div className="relative h-20 w-20">
                        <svg className="h-full w-full -rotate-90" viewBox="0 0 80 80">
                          <circle cx="40" cy="40" r="34" fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="6" />
                          <circle
                            cx="40"
                            cy="40"
                            r="34"
                            fill="none"
                            stroke="#22d3ee"
                            strokeWidth="6"
                            strokeLinecap="round"
                            strokeDasharray={`${213.6 * analysis.confidence_score} ${213.6 * (1 - analysis.confidence_score)}`}
                          />
                        </svg>
                        <span className="absolute inset-0 flex items-center justify-center text-sm font-bold text-cyan-300">
                          {(analysis.confidence_score * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>
                    {analysis.inference_time_ms && (
                      <p className="mt-2 text-[10px] text-slate-500">
                        Inference: {analysis.inference_time_ms.toFixed(0)}ms
                      </p>
                    )}
                  </div>

                  {/* Probability Distribution */}
                  <div className="glass rounded-xl p-5">
                    <h3 className="mb-3 text-xs font-semibold tracking-wider text-slate-400">
                      PROBABILITY DISTRIBUTION
                    </h3>
                    <div className="space-y-3">
                      {Object.entries(probabilities)
                        .sort(([, a], [, b]) => b - a)
                        .map(([cls, prob]) => (
                          <div key={cls}>
                            <div className="flex items-center justify-between text-xs">
                              <span className="capitalize text-slate-300">{cls}</span>
                              <span className="font-mono text-slate-400">
                                {(prob * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="mt-1 h-1.5 rounded-full bg-white/[0.06]">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-blue-500 transition-all duration-500"
                                style={{ width: `${prob * 100}%`, opacity: prob > 0.1 ? 1 : 0.3 }}
                              />
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>
                </>
              ) : (
                <div className="glass rounded-xl p-8 text-center">
                  <p className="text-slate-400">No analysis results yet</p>
                  <p className="mt-1 text-xs text-slate-500">
                    Run the AI analysis to see predictions
                  </p>
                </div>
              )}

              {/* Doctor Review */}
              <div className="glass rounded-xl p-5">
                <h3 className="mb-3 text-xs font-semibold tracking-wider text-slate-400">
                  DOCTOR REVIEW
                </h3>
                <div className="space-y-3">
                  <div>
                    <label className="mb-1 block text-[10px] font-semibold text-slate-500">
                      DOCTOR&apos;S NOTES
                    </label>
                    <textarea
                      value={notes}
                      onChange={(e) => setNotes(e.target.value)}
                      rows={3}
                      placeholder="Add your clinical notes..."
                      className="w-full rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-slate-200 placeholder-slate-600 outline-none focus:border-cyan-400/40"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-[10px] font-semibold text-slate-500">
                      FINAL DIAGNOSIS
                    </label>
                    <select
                      value={diagnosis}
                      onChange={(e) => setDiagnosis(e.target.value)}
                      className="w-full rounded-lg border border-white/10 bg-[#0b0e16] px-3 py-2 text-xs text-slate-200 outline-none focus:border-cyan-400/40"
                    >
                      <option value="">Select diagnosis...</option>
                      {DIAGNOSIS_OPTIONS.map((d) => (
                        <option key={d} value={d}>
                          {d.charAt(0).toUpperCase() + d.slice(1)}
                        </option>
                      ))}
                    </select>
                  </div>
                  {review?.status && (
                    <p className="text-[10px] text-slate-500">
                      Review status:{" "}
                      <span className="font-semibold text-slate-300">{review.status}</span>
                    </p>
                  )}
                  <div className="flex gap-3 pt-1">
                    <button
                      onClick={handleApprove}
                      disabled={approving || !diagnosis}
                      className="flex-1 rounded-lg bg-gradient-to-r from-cyan-400 to-blue-500 px-4 py-2.5 text-xs font-bold text-white transition hover:scale-[1.01] disabled:opacity-40"
                    >
                      {approving ? "Approving…" : "Approve & Finalize"}
                    </button>
                    <button
                      onClick={handleSaveDraft}
                      disabled={saving}
                      className="rounded-lg border border-white/10 px-4 py-2.5 text-xs font-semibold text-slate-400 transition hover:bg-white/[0.03] disabled:opacity-40"
                    >
                      {saving ? "Saving…" : "Save Draft"}
                    </button>
                  </div>
                </div>
              </div>

              {/* Report Actions */}
              {analysis && (
                <div className="glass rounded-xl p-5">
                  <h3 className="mb-3 text-xs font-semibold tracking-wider text-slate-400">
                    REPORTS
                  </h3>
                  <div className="flex gap-3">
                    <a
                      href={getReportDownloadUrl(studyId)}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex-1 rounded-lg border border-white/10 py-2.5 text-center text-xs font-semibold text-slate-400 transition hover:bg-white/[0.03] hover:text-slate-300"
                    >
                      Download PDF Report
                    </a>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
