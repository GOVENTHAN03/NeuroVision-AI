import type { AnalysisResult, ScanRow, Severity } from "./data";
import type { User } from "../store/appStore";

const SEV_RGB: Record<Severity, [number, number, number]> = {
  high: [244, 63, 94],
  mod: [245, 158, 11],
  low: [34, 211, 238],
};

export async function generatePdfReport(opts: {
  scan: ScanRow | null;
  result: AnalysisResult;
  user: User | null;
  hitl: string;
  hitlAt: string | null;
  threshold: number;
}) {
  const { scan, result, user, hitl, hitlAt, threshold } = opts;
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const W = doc.internal.pageSize.getWidth();
  const M = 44;
  let y = 0;

  // ── Header band ──
  doc.setFillColor(7, 10, 18);
  doc.rect(0, 0, W, 86, "F");
  doc.setDrawColor(34, 211, 238);
  doc.setLineWidth(1.4);
  doc.line(0, 86, W, 86);
  doc.setTextColor(34, 211, 238);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(17);
  doc.text("NeuroVision AI", M, 38);
  doc.setTextColor(148, 163, 184);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.text("CLINICAL IMAGING DIAGNOSTIC REPORT", M, 54);
  const ts = new Date();
  doc.setFont("courier", "normal");
  doc.text(`REPORT NVR-${ts.getTime().toString(36).toUpperCase()}`, W - M, 38, { align: "right" });
  doc.text(ts.toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" }), W - M, 54, {
    align: "right",
  });

  y = 118;
  const label = (t: string) => {
    doc.setTextColor(100, 116, 139);
    doc.setFont("courier", "normal");
    doc.setFontSize(8);
    doc.text(t.toUpperCase(), M, y);
    y += 12;
  };
  const rule = () => {
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.7);
    doc.line(M, y, W - M, y);
    y += 18;
  };

  // ── Study meta ──
  label("Study / Patient");
  doc.setFont("helvetica", "bold");
  doc.setTextColor(15, 23, 42);
  doc.setFontSize(11);
  doc.text(`${scan?.id ?? "PT-0000"}  ·  ${scan?.name ?? "Anonymous Study"}`, M, y);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(71, 85, 105);
  y += 15;
  doc.text(`Modality: ${result.modality}    Task: ${result.task}    Acquired: ${scan?.date ?? "—"}`, M, y);
  y += 13;
  doc.text(`Model: ${result.model} (${result.modelParams})    Trained accuracy: ${result.accuracy.toFixed(2)}%    Inference: ${result.inferenceMs}ms`, M, y);
  y += 12;
  rule();

  // ── Primary finding ──
  label("Primary Finding");
  doc.setFillColor(253, 242, 244);
  doc.setDrawColor(...SEV_RGB[result.severity]);
  const findingLines = doc.splitTextToSize(result.primaryFinding, W - M * 2 - 20) as string[];
  const regionLines = doc.splitTextToSize(`Anatomical region: ${result.region}`, W - M * 2 - 20) as string[];
  const boxH = 26 + findingLines.length * 12 + regionLines.length * 11;
  doc.roundedRect(M, y - 12, W - M * 2, boxH, 4, 4, "FD");
  doc.setFont("helvetica", "bold");
  doc.setTextColor(159, 18, 57);
  doc.setFontSize(10.5);
  doc.text(findingLines, M + 10, y + 2);
  y += findingLines.length * 12 + 2;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(136, 19, 55);
  doc.text(regionLines, M + 10, y);
  y += regionLines.length * 11 + 6;
  doc.setFont("courier", "normal");
  doc.setFontSize(8.5);
  doc.text(`MODEL CERTAINTY ${(result.certainty * 100).toFixed(1)}%`, M + 10, y);
  y += 26;

  // ── Differential probabilities ──
  label("Differential Probability Breakdown");
  result.probabilities.forEach((p) => {
    const [r, g, b] = SEV_RGB[p.level];
    const suppressed = p.value < threshold;
    doc.setFont("helvetica", "normal");
    doc.setFontSize(9.5);
    doc.setTextColor(suppressed ? 148 : 51, suppressed ? 163 : 65, suppressed ? 184 : 85);
    doc.text(p.label + (suppressed ? "  (below τ)" : ""), M, y + 7);
    doc.setFont("courier", "normal");
    doc.setTextColor(r, g, b);
    doc.text(`${(p.value * 100).toFixed(1)}%`, W - M, y + 7, { align: "right" });
    doc.setFillColor(241, 245, 249);
    doc.roundedRect(M, y + 12, W - M * 2, 5, 2, 2, "F");
    doc.setFillColor(r, g, b);
    doc.roundedRect(M, y + 12, (W - M * 2) * p.value, 5, 2, 2, "F");
    y += 27;
  });
  y += 6;

  // ── Volumetrics ──
  label("Quantitative Volumetrics");
  doc.setDrawColor(226, 232, 240);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(M, y - 10, (W - M * 2 - 10) / 2, 52, 4, 4, "FD");
  doc.roundedRect(M + (W - M * 2 - 10) / 2 + 10, y - 10, (W - M * 2 - 10) / 2, 52, 4, 4, "FD");
  doc.setFont("courier", "normal");
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  doc.text("TOTAL LESION VOLUME", M + 12, y + 6);
  doc.text("MAX TRANSVERSE DIAMETER", M + (W - M * 2 - 10) / 2 + 22, y + 6);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(8, 145, 178);
  doc.text(`${result.lesionVolume} cm³`, M + 12, y + 26);
  doc.text(`${result.maxDiameter} mm`, M + (W - M * 2 - 10) / 2 + 22, y + 26);
  y += 66;
  if (result.dice) {
    doc.setFont("courier", "normal");
    doc.setFontSize(8.5);
    doc.setTextColor(100, 116, 139);
    doc.text(`Segmentation quality — Dice ${result.dice.toFixed(2)} · HD95 ${result.hd95?.toFixed(1)}mm · threshold τ=${threshold.toFixed(2)}`, M, y);
    y += 18;
  }

  // ── HITL ──
  rule();
  label("Human-in-the-Loop Attestation");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  if (hitl === "verified") doc.setTextColor(4, 120, 87);
  else if (hitl === "rejected") doc.setTextColor(190, 18, 60);
  else doc.setTextColor(180, 83, 9);
  doc.text(
    hitl === "verified"
      ? `✓ VERIFIED by ${user?.name ?? "Attending Clinician"}${hitlAt ? ` · ${hitlAt}` : ""}`
      : hitl === "rejected"
        ? `✗ REJECTED by ${user?.name ?? "Attending Clinician"}${hitlAt ? ` · ${hitlAt}` : ""}`
        : "PENDING — awaits attending radiologist attestation",
    M,
    y
  );
  y += 24;

  // ── Footer ──
  doc.setDrawColor(34, 211, 238);
  doc.setLineWidth(1);
  doc.line(M, y, M + 180, y);
  doc.setFont("courier", "normal");
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  doc.text(`${user?.name ?? "Clinician"} · ${user?.role ?? "Radiology"}`, M, y + 14);
  doc.setFontSize(7.5);
  doc.setTextColor(148, 163, 184);
  doc.text(
    "AI-assisted findings are probabilistic and must be correlated clinically. Not a substitute for professional diagnosis.",
    M,
    y + 30
  );
  doc.text("NeuroVision AI · HIPAA compliant · AES-256 · FDA 510(k) pending — research use only", M, y + 42);

  doc.save(`NeuroVision_${scan?.id ?? "STUDY"}_Report.pdf`);
}
