"""
Clinical Diagnostic Report Generator for NeuroVision AI.
Generates structured Markdown, HTML, and JSON reports summarizing model predictions,
radiomics features, lesion volume statistics, and visual diagnostic overlays.
"""

from typing import Dict, Any, List, Optional
import os
import json
import time
import logging

logger = logging.getLogger(__name__)


class ClinicalReportGenerator:
    """
    Generates formatted medical AI diagnostic reports for clinical decision support.
    """

    def __init__(self, institution_name: str = "NeuroVision AI Medical Center"):
        self.institution_name = institution_name

    def generate_report_dict(
        self,
        patient_id: str,
        modality: str,
        class_predictions: Dict[str, float],
        segmentation_stats: Optional[Dict[str, Any]] = None,
        radiomics_features: Optional[Dict[str, float]] = None,
        notes: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate structured JSON payload for diagnostic findings.
        """
        top_condition = max(class_predictions.items(), key=lambda x: x[1]) if class_predictions else ("Normal", 0.0)

        report = {
            "metadata": {
                "institution": self.institution_name,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "patient_id": patient_id,
                "modality": modality.upper(),
            },
            "findings": {
                "primary_diagnosis": top_condition[0],
                "confidence": round(float(top_condition[1]), 4),
                "classification_scores": {k: round(float(v), 4) for k, v in class_predictions.items()},
            },
            "segmentation_summary": segmentation_stats or {
                "lesion_volume_cm3": 0.0,
                "affected_slices": 0,
                "max_diameter_mm": 0.0
            },
            "radiomics_summary": radiomics_features or {},
            "clinical_notes": notes or "Automated AI-assisted preliminary screening report. Verification required by certified radiologist."
        }
        return report

    def render_markdown_report(self, report_data: Dict[str, Any]) -> str:
        """
        Render diagnostic findings as GitHub-Flavored Markdown report.
        """
        meta = report_data["metadata"]
        find = report_data["findings"]
        seg = report_data["segmentation_summary"]
        rad = report_data["radiomics_summary"]

        md = f"""# 🏥 Diagnostic Medical AI Report
**Institution:** {meta['institution']}  
**Patient ID:** `{meta['patient_id']}` | **Modality:** {meta['modality']} | **Generated:** {meta['timestamp']}  

---

### 🔬 Primary Diagnostic Finding
- **Predicted Condition:** **{find['primary_diagnosis']}**
- **Confidence Score:** `{find['confidence'] * 100:.2f}%`

#### Disease Probability Breakdown
"""
        for cond, prob in find['classification_scores'].items():
            bar = "█" * int(prob * 20)
            md += f"- **{cond}:** `{prob * 100:.1f}%` {bar}\n"

        md += f"""
---

### 📐 3D Volumetric Segmentation Analysis
- **Total Lesion Volume:** `{seg.get('lesion_volume_cm3', 0.0):.2f} cm³`
- **Affected Axial Slices:** `{seg.get('affected_slices', 0)}`
- **Maximum Diameter:** `{seg.get('max_diameter_mm', 0.0):.1f} mm`

---

### 📊 Radiomics Biomarker Summary
"""
        if rad:
            for feat, val in list(rad.items())[:6]:
                md += f"- **{feat}:** `{val:.4f}`\n"
        else:
            md += "- *No radiomic shape/texture features extracted.*\n"

        md += f"""
---

> [!IMPORTANT]
> **Clinical Disclaimer:** {report_data['clinical_notes']}
"""
        return md

    def render_html_report(self, report_data: Dict[str, Any]) -> str:
        """
        Render HTML print-ready report page.
        """
        meta = report_data["metadata"]
        find = report_data["findings"]
        seg = report_data["segmentation_summary"]

        rows_html = "".join(
            f"<tr><td><strong>{k}</strong></td><td>{(v * 100):.1f}%</td></tr>"
            for k, v in find["classification_scores"].items()
        )

        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Medical AI Report - {meta['patient_id']}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; color: #1e293b; background: #f8fafc; }}
        .header {{ border-bottom: 3px solid #2563eb; padding-bottom: 12px; margin-bottom: 24px; }}
        .card {{ background: white; border-radius: 8px; padding: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 20px; }}
        .primary {{ font-size: 24px; color: #1d4ed8; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ padding: 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
        th {{ background: #eff6ff; }}
        .footer {{ font-size: 12px; color: #64748b; margin-top: 30px; font-style: italic; }}
    </style>
</head>
<body>
    <div class="header">
        <h2>{meta['institution']} - Clinical AI Report</h2>
        <p>Patient ID: <strong>{meta['patient_id']}</strong> | Modality: <strong>{meta['modality']}</strong> | Date: {meta['timestamp']}</p>
    </div>

    <div class="card">
        <h3>Primary Diagnostic Impression</h3>
        <div class="primary">{find['primary_diagnosis']} (Confidence: {(find['confidence'] * 100):.1f}%)</div>
    </div>

    <div class="card">
        <h3>Disease Probability Distribution</h3>
        <table>
            <thead><tr><th>Condition</th><th>Probability</th></tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>

    <div class="card">
        <h3>Volumetric & Radiomics Metrics</h3>
        <p>Total Lesion Volume: <strong>{seg.get('lesion_volume_cm3', 0.0):.2f} cm³</strong></p>
        <p>Max Transverse Diameter: <strong>{seg.get('max_diameter_mm', 0.0):.1f} mm</strong></p>
    </div>

    <div class="footer">
        {report_data['clinical_notes']}
    </div>
</body>
</html>"""
        return html
