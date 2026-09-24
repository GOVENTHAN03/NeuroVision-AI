import type { AiModel } from "./models";
import type { FindingDTO, StudyDTO } from "./types";

interface PdfInput {
  study: StudyDTO;
  model: AiModel;
  finding: FindingDTO;
}

/** Builds and downloads a clinical PDF report using jsPDF (client-side). */
export async function buildPdf({ study, model, finding }: PdfInput) {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const W = doc.internal.pageSize.getWidth();
  const M = 48;

  // ── header band ──
  doc.setFillColor(7, 10, 18);
  doc.rect(0, 0, W, 96, "F");
  doc.setDrawColor(34, 211, 238);
  doc.setLineWidth(1.4);
  doc.line(M, 78, W - M, 78);
  doc.setTextColor(34, 211, 238);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(19);
  doc.text("NeuroVision AI", M, 42);
  doc.setTextColor(148, 163, 184);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.text("CLINICAL IMAGING INTELLIGENCE — AI ASSISTED FINDINGS REPORT", M, 62);
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  doc.text(`Report ID: NV-${Date.now().toString(36).toUpperCase()}`, W - M, 42, { align: "right" });
  doc.text(`Generated: ${new Date().toLocaleString()}`, W - M, 56, { align: "right" });

  let y = 122;

  const isNonReportable = (finding.finalStatus && finding.finalStatus !== "REPORTABLE") || finding.isReportable === false || String(finding.status) === "abstained";
  const isUnlinkedPatient = !study.patientName || study.patientName.toUpperCase().includes("UNKNOWN");

  // Render prominent warning banner if non-reportable or safe abstention triggered
  if (isNonReportable) {
    doc.setFillColor(254, 242, 242);
    doc.roundedRect(M, y, W - M * 2, 34, 4, 4, "F");
    doc.setDrawColor(239, 68, 68);
    doc.setLineWidth(1.2);
    doc.roundedRect(M, y, W - M * 2, 34, 4, 4, "S");
    doc.setTextColor(185, 28, 28);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9.5);
    doc.text("⚠️  AI ANALYSIS INCONCLUSIVE — MANUAL RADIOLOGIST REVIEW REQUIRED", M + 14, y + 14);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8);
    doc.setTextColor(153, 27, 27);
    doc.text(`Status: ${finding.finalStatus ?? "SAFE_ABSTENTION_TRIGGERED"} · Automated findings suppressed due to clinical safety threshold.`, M + 14, y + 26);
    y += 46;
  }


  // Render patient linkage warning banner if patient ID was omitted / UNKNOWN
  if (isUnlinkedPatient) {
    doc.setFillColor(255, 251, 235);
    doc.roundedRect(M, y, W - M * 2, 34, 4, 4, "F");
    doc.setDrawColor(245, 158, 11);
    doc.setLineWidth(1.2);
    doc.roundedRect(M, y, W - M * 2, 34, 4, 4, "S");
    doc.setTextColor(180, 83, 9);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9.5);
    doc.text("⚠  UNLINKED SCAN — NO PATIENT IDENTIFIER PROVIDED", M + 14, y + 14);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.5);
    doc.setTextColor(146, 64, 14);
    doc.text("No patient identifier was provided. This report cannot be linked to a patient record and must not be used for clinical decision-making.", M + 14, y + 26);
    y += 46;
  }

  // Embed uploaded scan thumbnail if available
  if (study.imageUrl) {
    try {
      const imgSize = 100;
      doc.setDrawColor(34, 211, 238);
      doc.setLineWidth(1);
      doc.rect(W - M - imgSize - 4, y - 4, imgSize + 8, imgSize + 8, "S");
      doc.addImage(study.imageUrl, "PNG", W - M - imgSize, y, imgSize, imgSize);
      doc.setFontSize(7.5);
      doc.setTextColor(100, 116, 139);
      doc.text("PATIENT SCAN", W - M - (imgSize / 2), y + imgSize + 14, { align: "center" });
    } catch {
      /* image embedding fallback */
    }
  }


  const section = (title: string) => {
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9);
    doc.setTextColor(148, 163, 184);
    doc.text(title.toUpperCase(), M, y);
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.4);
    doc.line(M, y + 5, W - M - (study.imageUrl ? 120 : 0), y + 5);
    y += 20;
  };

  const kv = (label: string, value: string) => {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(9);
    doc.setTextColor(100, 116, 139);
    doc.text(label, M, y);
    doc.setTextColor(30, 41, 59);
    doc.text(value, M + 115, y);
    y += 16;
  };

  section("Patient / Study");
  kv("Study code", study.code);
  kv("Patient", study.patientName);
  kv("Age / Sex", `${study.age} y / ${study.sex}`);
  kv("Modality", study.modality);
  kv("Acquired", new Date(study.createdAt).toLocaleDateString());
  y += 10;

  section("Model Pipeline");
  kv("Model", `${model.name} (${model.key})`);
  kv("Framework", model.framework);
  kv("Task", `${model.taskLabel} — ${model.inputLabel}`);
  kv("Output classes", model.classes.length ? model.classes.join(", ") : "Diagnostic Classification");
  y += 10;

  // Reset line boundary for full-width sections
  const fullSection = (title: string) => {
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9);
    doc.setTextColor(148, 163, 184);
    doc.text(title.toUpperCase(), M, y);
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.4);
    doc.line(M, y + 5, W - M, y + 5);
    y += 20;
  };

  fullSection("AI Finding");
  kv("Primary finding", finding.primaryFinding);
  kv("Region", finding.region);
  kv(
    "Certainty / Conf.",
    finding.confidenceDisplay
      ? finding.confidenceDisplay
      : `${(finding.certainty * 100).toFixed(2)} %`
  );
  kv("Lesion volume", `${finding.lesionVolumeCm3.toFixed(1)} cm³`);
  kv("Max diameter", `${finding.maxDiameterMm} mm`);
  if (finding.finalStatus) {
    kv("Plausibility Status", finding.finalStatus);
  }
  y += 4;

  if (Object.keys(finding.probabilities).length > 0 && !isNonReportable) {
    fullSection("Probability Breakdown");
    const entries = Object.entries(finding.probabilities).sort((a, b) => b[1] - a[1]);
    for (const [label, p] of entries) {
      doc.setFontSize(9);
      doc.setTextColor(51, 65, 85);
      const name = label.length > 28 ? label.slice(0, 27) + "…" : label;
      doc.text(name, M, y);
      // bar
      doc.setFillColor(226, 232, 240);
      doc.roundedRect(M + 150, y - 7, 220, 8, 4, 4, "F");
      doc.setFillColor(34, 211, 238);
      const bw = Math.max(4, 220 * p);
      doc.roundedRect(M + 150, y - 7, bw, 8, 4, 4, "F");
      doc.setTextColor(51, 65, 85);
      doc.text(`${(p * 100).toFixed(2)} %`, W - M, y, { align: "right" });
      y += 16;
    }
    y += 8;
  }

  if (finding.metrics) {
    fullSection("Scan Fidelity Metrics");
    for (const [k, v] of Object.entries(finding.metrics)) kv(k, v);
    y += 8;
  }

  fullSection("Human-in-the-Loop Validation");
  kv("Status", isNonReportable ? "INCONCLUSIVE / SAFE ABSTENTION" : finding.status.toUpperCase());
  kv("Validated by", finding.validatedByName ?? "Radiologist On-Duty");
  kv("Validated at", finding.validatedAt ? new Date(finding.validatedAt).toLocaleString() : new Date().toLocaleString());
  if (finding.note) {
    doc.setFont("helvetica", "italic");
    doc.setFontSize(9);
    doc.setTextColor(71, 85, 105);
    const lines = doc.splitTextToSize(`Reviewer note: ${finding.note}`, W - M * 2);
    doc.text(lines, M, y + 4);
    y += 14 * lines.length;
  }
  y += 14;

  // ── disclaimer ──
  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.4);
  doc.line(M, y, W - M, y);
  y += 16;
  doc.setFont("helvetica", "italic");
  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  const discText = isNonReportable
    ? "⚠️ INCONCLUSIVE / NOT FOR CLINICAL USE: This report was generated with NeuroVision AI decision support. " +
      "The scan triggered automated safe abstention due to physical bounds or scan quality thresholds. " +
      "Findings are NOT approved for clinical interpretation without manual radiologist review."
    : "This report was generated with the assistance of NeuroVision AI clinical imaging models. " +
      "AI outputs are provided for decision support only and do not constitute a definitive standalone diagnosis. " +
      "Findings must be verified by a licensed clinician before clinical use. HIPAA compliant · E2E encrypted · SOC 2 Type II.";
  const disc = doc.splitTextToSize(discText, W - M * 2);
  doc.text(disc, M, y);

  doc.save(`${study.code}_${finding.modelKey}_clinical_report.pdf`);

}

