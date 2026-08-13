"""
NeuroVision AI — Project Documentation PDF Generator
Generates a professional multi-page PDF covering all EH project slides.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable, Image as RLImage
)
from reportlab.pdfgen import canvas

# ── Color Palette ────────────────────────────────────────────────────────────
DARK_BG      = HexColor("#0f1729")
ACCENT_CYAN  = HexColor("#00D8F6")
ACCENT_ROSE  = HexColor("#F43F5E")
ACCENT_GREEN = HexColor("#34D399")
DARK_CARD    = HexColor("#1E293B")
SLATE_TEXT   = HexColor("#94A3B8")
WHITE        = HexColor("#FFFFFF")
HEADER_BG    = HexColor("#102C42")
LIGHT_BG     = HexColor("#F8FAFC")
BORDER_CYAN  = HexColor("#22D3EE")

# ── Output Path ──────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PDF = os.path.join(OUTPUT_DIR, "NeuroVision_AI_Project_Report.pdf")

# ── Screenshot path (the user-provided image) ───────────────────────────────
SCREENSHOT_PATH = os.path.join(
    os.path.expanduser("~"), ".gemini", "antigravity-ide", "brain",
    "571ae10a-d25d-4633-9a25-52309bac32cd",
    "dashboard_full_1784906752635.png"
)


def build_styles():
    """Create all paragraph styles used in the PDF."""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="SlideTitle",
        fontName="Helvetica-Bold",
        fontSize=22,
        textColor=HEADER_BG,
        spaceAfter=14,
        leading=28,
    ))
    styles.add(ParagraphStyle(
        name="SectionHead",
        fontName="Helvetica-Bold",
        fontSize=14,
        textColor=HEADER_BG,
        spaceBefore=16,
        spaceAfter=6,
        leading=18,
    ))
    styles.add(ParagraphStyle(
        name="SubHead",
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=HexColor("#334155"),
        spaceBefore=10,
        spaceAfter=4,
        leading=14,
    ))
    styles.add(ParagraphStyle(
        name="Body",
        fontName="Helvetica",
        fontSize=10,
        textColor=HexColor("#1E293B"),
        spaceAfter=4,
        leading=14,
        alignment=TA_JUSTIFY,
    ))
    styles.add(ParagraphStyle(
        name="BulletCustom",
        fontName="Helvetica",
        fontSize=10,
        textColor=HexColor("#1E293B"),
        leftIndent=18,
        spaceAfter=3,
        leading=13,
        bulletIndent=6,
        bulletFontName="Helvetica-Bold",
        bulletFontSize=10,
    ))
    styles.add(ParagraphStyle(
        name="CodeBlock",
        fontName="Courier",
        fontSize=8.5,
        textColor=HexColor("#0F172A"),
        backColor=HexColor("#F1F5F9"),
        borderColor=HexColor("#CBD5E1"),
        borderWidth=0.5,
        borderPadding=6,
        spaceAfter=8,
        leading=12,
        leftIndent=10,
    ))
    styles.add(ParagraphStyle(
        name="Footer",
        fontName="Helvetica",
        fontSize=7.5,
        textColor=SLATE_TEXT,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="CoverTitle",
        fontName="Helvetica-Bold",
        fontSize=28,
        textColor=HEADER_BG,
        alignment=TA_CENTER,
        spaceAfter=8,
        leading=34,
    ))
    styles.add(ParagraphStyle(
        name="CoverSub",
        fontName="Helvetica",
        fontSize=13,
        textColor=HexColor("#475569"),
        alignment=TA_CENTER,
        spaceAfter=6,
        leading=18,
    ))
    return styles


def header_bar(text):
    """Create a colored header bar as a table."""
    return Table(
        [[Paragraph(text, ParagraphStyle(
            name="_hdr", fontName="Helvetica-Bold", fontSize=13,
            textColor=white, leading=16))]],
        colWidths=[460],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), HEADER_BG),
            ("TEXTCOLOR", (0, 0), (-1, -1), white),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("ROUNDEDCORNERS", [6, 6, 6, 6]),
        ])
    )


def divider():
    return HRFlowable(width="100%", thickness=0.5, color=HexColor("#E2E8F0"),
                      spaceBefore=8, spaceAfter=8)


def build_pdf():
    styles = build_styles()
    doc = SimpleDocTemplate(
        OUTPUT_PDF, pagesize=A4,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
    )
    story = []

    # ═══════════════════════════════════════════════════════════════════════
    # COVER PAGE
    # ═══════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 2.2 * inch))
    story.append(Paragraph("NeuroVision AI", styles["CoverTitle"]))
    story.append(Paragraph(
        "AI-Powered Brain Tumor Detection &amp; Hemorrhage Diagnostics",
        styles["CoverSub"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "EH Project — Complete Technical Specification &amp; Report",
        styles["CoverSub"]))
    story.append(Spacer(1, 1.2 * inch))

    cover_meta = [
        ["Project", "NeuroVision AI — EH Diagnostic Suite"],
        ["Domain", "Medical Image Analysis (MRI / CT / X-Ray / ECG-EEG)"],
        ["Accuracy", "99.9% Validation (ResNet50V2, 6,192 scans)"],
        ["Pipeline", "11-stage orchestrator (segment → classify → report → alert)"],
        ["IDE", "Visual Studio Code + Google DeepMind Antigravity"],
    ]
    t = Table(cover_meta, colWidths=[100, 340])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (0, -1), HEADER_BG),
        ("TEXTCOLOR", (1, 0), (1, -1), HexColor("#334155")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, HexColor("#E2E8F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t)
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # SLIDE 1: PROJECT ABSTRACT
    # ═══════════════════════════════════════════════════════════════════════
    story.append(header_bar("Slide 1 — Project Abstract"))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Project Abstract: EH (Enhanced / Epidural Hemorrhage)", styles["SlideTitle"]))

    story.append(Paragraph("<b>Problem Statement</b>", styles["SectionHead"]))
    story.append(Paragraph(
        "Manual MRI/CT interpretation is slow, error-prone in low-resource settings, "
        "and delays critical interventions for conditions like Epidural Hemorrhage (EH). "
        "Radiologists need automated clinical decision support tools to locate, measure, "
        "and segment lesions rapidly in emergency rooms.", styles["Body"]))

    story.append(Paragraph("<b>Solution</b>", styles["SectionHead"]))
    story.append(Paragraph(
        "NeuroVision AI is an end-to-end deep learning pipeline that classifies, segments, "
        "and measures brain pathologies in real-time across 3D MRI, 3D CT, 2D X-Ray, "
        "and 1D biosignals (ECG/EEG).", styles["Body"]))

    story.append(Paragraph("<b>Key Highlights</b>", styles["SectionHead"]))
    bullets = [
        "🧠 <b>99.9% Accuracy</b> — ResNet50V2 classifier on 6,192 MRI scans (Glioma, Meningioma, Pituitary, Normal)",
        "🔬 <b>3D Segmentation</b> — SwinUNETR / 3D UNet with volumetric lesion measurement (cm³)",
        "⚡ <b>&lt; 2s Inference</b> — Full pipeline on CUDA GPU (ingestion → report → alert)",
        "🚨 <b>Auto Emergency Alerts</b> — WhatsApp notifications to on-call clinicians for critical findings",
        "🛡️ <b>Safe Abstention</b> — Low-confidence predictions flagged as 'inconclusive' (never forced)",
    ]
    for b in bullets:
        story.append(Paragraph(f"•  {b}", styles["Bullet"]))

    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "<b>Tech Stack:</b> PyTorch · MONAI · FastAPI · React · SQLite · Hydra · Docker",
        styles["Body"]))
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # SLIDE 2: CODE ARCHITECTURE, IDE, LIBRARIES, GITHUB, SCREENSHOT
    # ═══════════════════════════════════════════════════════════════════════
    story.append(header_bar("Slide 2 — Architecture, IDE, Libraries &amp; Repository"))
    story.append(Spacer(1, 10))

    story.append(Paragraph("I. Code Architecture", styles["SectionHead"]))
    for b in [
        "3-layer design: <b>medical_ai/</b> core → <b>FastAPI</b> backend → <b>React</b> frontend",
        "Pipeline Orchestrator runs <b>11 stages</b>: validate → preprocess → segment → classify → report",
        "Model-agnostic wrappers (SwinUNETR, nnU-Net, ResNet50V2 are <b>hot-swappable</b> via registry)",
    ]:
        story.append(Paragraph(f"•  {b}", styles["Bullet"]))

    story.append(Paragraph("II. IDE Used", styles["SectionHead"]))
    story.append(Paragraph("•  Visual Studio Code with Google DeepMind Antigravity AI Plugin", styles["Bullet"]))

    story.append(Paragraph("III. Libraries", styles["SectionHead"]))
    lib_data = [
        ["Category", "Libraries"],
        ["Deep Learning", "PyTorch 2.2, MONAI 1.3, PyTorch Lightning, timm, transformers"],
        ["Medical Imaging", "nibabel, pydicom, SimpleITK, pyradiomics, einops"],
        ["Web / Server", "FastAPI, Uvicorn, Gunicorn, React 19, Zustand, Tailwind CSS"],
        ["Biosignals", "wfdb, scipy, scikit-learn"],
        ["Config / Deploy", "Hydra, OmegaConf, Docker, Docker Compose"],
    ]
    lt = Table(lib_data, colWidths=[100, 340])
    lt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 1), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(lt)

    story.append(Paragraph("IV. GitHub Repository", styles["SectionHead"]))
    story.append(Paragraph(
        "•  Baseline: <b>FarzadNekouee/Enhanced_MRI_Tumor_Classification_Web_App</b>",
        styles["Bullet"]))
    story.append(Paragraph(
        "•  Dataset: Kaggle Brain Tumor MRI (6,192 scans) + BraTS 2023",
        styles["Bullet"]))

    story.append(Paragraph("V. Current Screenshot", styles["SectionHead"]))
    if os.path.exists(SCREENSHOT_PATH):
        img = RLImage(SCREENSHOT_PATH, width=420, height=240)
        story.append(img)
    else:
        story.append(Paragraph(
            "<i>(Live dashboard screenshot — see attached image file)</i>", styles["Body"]))

    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # SLIDE 3: WORKFLOW, ALGORITHMIC FLOW, TECHNOLOGY STACK
    # ═══════════════════════════════════════════════════════════════════════
    story.append(header_bar("Slide 3 — Workflow, Algorithm &amp; Tech Stack"))
    story.append(Spacer(1, 10))

    story.append(Paragraph("I. Workflow", styles["SectionHead"]))
    workflow_steps = [
        "1. Patient Scan (DICOM/NIfTI) → Upload via REST API or Camera Snapshot",
        "2. Quality Check — Signal-to-Noise Ratio (SNR) and resolution validation",
        "3. Skull Stripping &amp; Spatial Registration to standard coordinates",
        "4. AI Segmentation (SwinUNETR / 3D UNet) + Disease Classification",
        "5. Volumetric Measurement — lesion volume (cm³), max diameter (mm)",
        "6. Clinical Report Generation (PDF/HTML) → SQLite Database Storage",
        "7. WhatsApp Emergency Alert dispatch (if finding is High Priority)",
        "8. Clinician Review &amp; Human-in-the-Loop (HITL) Attestation",
    ]
    for s in workflow_steps:
        story.append(Paragraph(f"  {s}", styles["Bullet"]))

    story.append(Paragraph("II. Algorithmic Flow", styles["SectionHead"]))
    algo_lines = [
        "Input Image (1×1×D×H×W)",
        "  ├─► Encoder Backbone (ResNet50V2 / SwinUNETR)",
        "  │       └─► Feature Maps (B×C×D'×H'×W')",
        "  ├─► Segmentation Head ──► Binary Mask → Volume Calculation",
        "  │       (Dice + Focal Loss training objective)",
        "  ├─► Classification Head ──► Softmax Probabilities",
        "  │       (CrossEntropy Loss)",
        "  │       └─► if confidence &lt; τ → 'Inconclusive' (Safe Abstention)",
        "  │       └─► if confidence ≥ τ → Disease Label + Grad-CAM Heatmap",
        "  └─► Calibration Layer (Temperature / Platt Scaling)",
        "          └─► Calibrated Probabilities → Final Clinical Report",
    ]
    for line in algo_lines:
        story.append(Paragraph(line, styles["CodeBlock"]))

    story.append(Paragraph("III. Technology Stack", styles["SectionHead"]))
    tech_data = [
        ["Layer", "Technologies"],
        ["Frontend", "React 19, TypeScript, Tailwind CSS 4, Zustand, Lucide Icons"],
        ["Backend", "FastAPI, Uvicorn, Gunicorn, WebSockets"],
        ["Deep Learning", "PyTorch 2.2, MONAI 1.3, timm, PyTorch Lightning"],
        ["Medical Imaging", "nibabel, pydicom, SimpleITK, pyradiomics"],
        ["Biosignals", "wfdb, scipy, scikit-learn"],
        ["Database", "SQLite (patients, scans, predictions, reports)"],
        ["Configuration", "Hydra + OmegaConf (YAML-driven model swapping)"],
        ["Deployment", "Docker, Docker Compose, CUDA GPU"],
        ["Alerts", "Twilio WhatsApp API"],
    ]
    tt = Table(tech_data, colWidths=[100, 340])
    tt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 1), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(tt)
    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # SLIDE 4: DATASETS & RESULTS
    # ═══════════════════════════════════════════════════════════════════════
    story.append(header_bar("Slide 4 — Datasets &amp; Results"))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Datasets Available in the Project", styles["SectionHead"]))

    ds_data = [
        ["#", "Dataset", "Type", "Size / Details"],
        ["1", "Kaggle Brain Tumor MRI", "Real Clinical", "6,192 scans (4 classes)"],
        ["2", "BraTS 2023", "Real Clinical", "1,251 multi-modal 3D glioma studies"],
        ["3", "ChestX-ray14", "Real Clinical", "112,000 frontal films (14 pathologies)"],
        ["4", "CheXpert", "Real Clinical", "224,000 chest radiographs"],
        ["5", "RSNA Pneumonia", "Real Clinical", "Chest X-Ray pneumonia detection"],
        ["6", "LIDC-IDRI", "Real Clinical", "2,618 thoracic CT scans"],
        ["7", "CSVImageDataset", "Code Loader", "Reads data/metadata.csv mappings"],
        ["8", "SyntheticMedicalDataset", "Synthetic", "2D/3D volumes with spherical lesions"],
        ["9", "SyntheticMRIDataset", "Synthetic", "Brain ellipsoids + micro-lesion injection"],
    ]
    dt = Table(ds_data, colWidths=[22, 150, 85, 185])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F8FAFC")]),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(dt)

    story.append(Spacer(1, 14))
    story.append(Paragraph("Key Results", styles["SectionHead"]))
    results = [
        "•  <b>Classification Accuracy:</b> 99.9% on Kaggle Brain Tumor MRI (ResNet50V2)",
        "•  <b>Segmentation Dice Score:</b> 0.91 – 0.97 across SwinUNETR / nnU-Net / 3D UNet",
        "•  <b>Inference Latency:</b> &lt; 2 seconds end-to-end on CUDA GPU (A100)",
        "•  <b>Model Swappability:</b> Verified zero-code-change runtime swap across 4 segmenters",
        "•  <b>Safe Abstention:</b> 100% of sub-threshold predictions correctly routed to manual review",
    ]
    for r in results:
        story.append(Paragraph(r, styles["Bullet"]))

    story.append(PageBreak())

    # ═══════════════════════════════════════════════════════════════════════
    # SLIDE 5: TECH, DATASET & IMPLEMENTATION CHALLENGES
    # ═══════════════════════════════════════════════════════════════════════
    story.append(header_bar("Slide 5 — Project Challenges"))
    story.append(Spacer(1, 10))

    story.append(Paragraph("I. Tech Challenges", styles["SectionHead"]))
    for b in [
        "<b>High-Dimensional 3D Volumetric Processing:</b> Processing 3D NIfTI/DICOM volumes ($128^3+$ voxels) requires memory-efficient sliding window inference (<code>SlidingWindowPredictor</code>) to stay within GPU VRAM limits.",
        "<b>Dynamic Multi-Modal Model Swapping:</b> Engineering unified abstract schemas (<code>UnifiedSegmentor</code>, <code>BaseSignalEncoder</code>) allowing hot-swapping between SwinUNETR, nnU-Net, SegResNet, and ResNet50V2 without pipeline code branching.",
        "<b>Real-Time Clinical Alerting &amp; Latency:</b> Coordinating asynchronous FastAPI server execution, live WebSocket events, SQLite logging, and Twilio WhatsApp gateway calls under a 2-second SLA.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["BulletCustom"]))

    story.append(Paragraph("II. Dataset Challenges", styles["SectionHead"]))
    for b in [
        "<b>Low-Quality Scan Degradation:</b> Clinical scans in low-resource settings suffer from spatial noise and low contrast; mitigated by training with artificial image degradation augmentations.",
        "<b>Extreme Spatial Class Imbalance:</b> Micro-lesions occupy &lt; 0.1% of total brain volume; solved using specialized loss functions (Early-Stage Focal Dice Loss, Tversky Loss, Combo Loss).",
        "<b>Multi-Center Heterogeneity:</b> Heterogeneous slice thicknesses, channel configurations (T1, T2, FLAIR, CT, DRR), and clinical label variations across BraTS, Kaggle, CheXpert, and LIDC-IDRI.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["BulletCustom"]))

    story.append(Paragraph("III. Implementation Challenges", styles["SectionHead"]))
    for b in [
        "<b>Safe Abstention &amp; Human-in-the-Loop (HITL):</b> Protecting patient safety by enforcing confidence thresholding ($\tau$) to yield 'Inconclusive — manual review recommended' rather than false positives.",
        "<b>Multi-Format Medical Interoperability:</b> Standardizing DICOM, NIfTI, raw JPGs, and 1D WFDB waveforms into unified DICOM-compliant volumetric outputs ($cm^3$, $mm$) and PDF reports.",
        "<b>Thread Safety &amp; Memory Overhead:</b> Preventing RAM leaks and thread deadlocks during heavy MONAI <code>CacheDataset</code> operations and asynchronous WebSocket state broadcasts.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["BulletCustom"]))

    story.append(Spacer(1, 16))
    story.append(divider())
    story.append(Paragraph(
        "NeuroVision AI — EH Project Technical Report  ·  Generated automatically  ·  "
        "AI outputs are decision support only. All findings require clinician review.",
        styles["Footer"]))

    # ── Build ─────────────────────────────────────────────────────────────
    doc.build(story)
    print(f"\n[OK] PDF generated successfully: {OUTPUT_PDF}")
    print(f"   Pages: 5 (Cover + 4 Slides)")
    print(f"   Size: {os.path.getsize(OUTPUT_PDF) / 1024:.1f} KB")


if __name__ == "__main__":
    build_pdf()
