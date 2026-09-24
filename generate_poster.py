import base64
import os
import subprocess
from PIL import Image

def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
            ext = os.path.splitext(image_path)[1].lower().replace(".", "")
            if ext == "jpg": ext = "jpeg"
            return f"data:image/{ext};base64,{encoded}"
    return ""

def create_poster_html():
    viewport_img = get_base64_image(os.path.join("poster_assets", "viewport_fullscreen_analysis_1784957478879.png"))
    mri_img = get_base64_image(os.path.join("poster_assets", "brain_mri_sample_1784956219548.png"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NeuroVision AI — A3 Academic Project Poster</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800;900&family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500;600;700;800&display=swap');

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  body {{
    width: 4961px;
    height: 3508px;
    max-width: 4961px;
    max-height: 3508px;
    overflow: hidden;
    background: #080E1E;
    background: radial-gradient(circle at 50% 5%, #162444 0%, #080E1E 100%);
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0F172A;
    padding: 28px 32px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* ══════════════════════════════════════════════════════════════════
     MAIN CANVAS CONTAINER (A3 LANDSCAPE)
  ══════════════════════════════════════════════════════════════════ */
  .canvas {{
    width: 100%;
    height: 100%;
    background: #F8FAFC;
    border-radius: 26px;
    padding: 24px 30px 20px 30px;
    display: flex;
    flex-direction: column;
    box-shadow: 0 30px 80px rgba(0,0,0,0.55);
    border: 3.5px solid #38BDF8;
  }}

  /* ══════════════════════════════════════════════════════════════════
     HEADER
  ══════════════════════════════════════════════════════════════════ */
  .header {{
    width: 100%;
    height: 270px;
    background: linear-gradient(135deg, #0A192F 0%, #0F2547 50%, #153A6B 100%);
    border-radius: 20px;
    padding: 20px 32px;
    color: #FFFFFF;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: 2px solid #0284C7;
    box-shadow: 0 14px 35px rgba(10, 25, 47, 0.4);
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
  }}

  .header::after {{
    content: '';
    position: absolute;
    right: -50px;
    bottom: -50px;
    width: 350px;
    height: 350px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.22) 0%, rgba(56, 189, 248, 0) 70%);
    border-radius: 50%;
    pointer-events: none;
  }}

  .header-left {{
    display: flex;
    flex-direction: column;
    justify-content: center;
    max-width: 3350px;
  }}

  .header-meta-bar {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 8px;
  }}

  .inst-badge {{
    background: rgba(2, 132, 199, 0.3);
    border: 1.5px solid #38BDF8;
    color: #38BDF8;
    padding: 5px 18px;
    border-radius: 30px;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }}

  .meta-divider {{
    color: #64748B;
    font-size: 18px;
  }}

  .header-meta-text {{
    font-size: 19px;
    font-weight: 700;
    color: #94A3B8;
    letter-spacing: 0.04em;
  }}

  .project-title {{
    font-size: 68px;
    font-weight: 900;
    letter-spacing: -0.02em;
    line-height: 1.06;
    background: linear-gradient(90deg, #FFFFFF 0%, #F0F9FF 35%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 20px;
  }}

  .project-title-icon {{
    display: inline-flex;
    width: 66px;
    height: 66px;
    background: #0284C7;
    border-radius: 16px;
    align-items: center;
    justify-content: center;
    border: 2.5px solid #38BDF8;
    -webkit-text-fill-color: initial;
    color: white;
    flex-shrink: 0;
  }}

  .project-subtitle {{
    font-size: 26px;
    font-weight: 700;
    color: #BAE6FD;
    letter-spacing: -0.01em;
    margin-bottom: 12px;
  }}

  .header-pills {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}

  .pill {{
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 5px 16px;
    border-radius: 8px;
    font-size: 16.5px;
    font-weight: 700;
    color: #F1F5F9;
    display: flex;
    align-items: center;
    gap: 8px;
  }}

  .pill-highlight {{
    background: rgba(14, 165, 233, 0.25);
    border: 1.5px solid #38BDF8;
    color: #FFFFFF;
  }}

  .header-right {{
    min-width: 1040px;
    background: rgba(15, 23, 42, 0.72);
    border: 1.5px solid rgba(56, 189, 248, 0.4);
    border-radius: 16px;
    padding: 18px 26px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    backdrop-filter: blur(10px);
  }}

  .team-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px 24px;
  }}

  .team-item {{
    display: flex;
    flex-direction: column;
  }}

  .team-label {{
    font-size: 13px;
    text-transform: uppercase;
    font-weight: 800;
    color: #38BDF8;
    letter-spacing: 0.08em;
  }}

  .team-val {{
    font-size: 18.5px;
    font-weight: 800;
    color: #FFFFFF;
    margin-top: 2px;
  }}

  .team-sub {{
    font-size: 14.5px;
    color: #94A3B8;
    font-weight: 500;
  }}

  /* ══════════════════════════════════════════════════════════════════
     GRID BODY (3 EQUAL / WELL-PROPORTIONED COLUMNS)
  ══════════════════════════════════════════════════════════════════ */
  .grid-container {{
    display: grid;
    grid-template-columns: 1480px 1880px 1480px;
    gap: 24px;
    flex: 1;
    height: calc(100% - 290px);
  }}

  .column {{
    display: flex;
    flex-direction: column;
    gap: 16px;
    height: 100%;
  }}

  /* ══════════════════════════════════════════════════════════════════
     PANEL BASE STYLES
  ══════════════════════════════════════════════════════════════════ */
  .panel {{
    background: #FFFFFF;
    border-radius: 18px;
    border: 1.8px solid #CBD5E1;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}

  .panel-header {{
    background: #0F172A;
    color: #FFFFFF;
    padding: 13px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 2.5px solid #0284C7;
  }}

  .panel-title {{
    font-size: 23px;
    font-weight: 800;
    letter-spacing: 0.02em;
    display: flex;
    align-items: center;
    gap: 12px;
    text-transform: uppercase;
  }}

  .panel-title-badge {{
    background: #0284C7;
    color: #FFFFFF;
    font-size: 15px;
    font-weight: 800;
    padding: 4px 11px;
    border-radius: 6px;
    letter-spacing: 0.05em;
  }}

  .panel-title-tag {{
    font-size: 14px;
    color: #94A3B8;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }}

  .panel-body {{
    padding: 20px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex: 1;
    color: #334155;
    font-size: 18px;
    line-height: 1.5;
  }}

  /* ══════════════════════════════════════════════════════════════════
     LEFT COLUMN STYLES
  ══════════════════════════════════════════════════════════════════ */
  .abstract-box {{
    background: #F0F9FF;
    border-left: 6px solid #0284C7;
    border-radius: 10px;
    padding: 16px 20px;
    font-size: 18.5px;
    color: #0369A1;
    font-weight: 600;
    line-height: 1.52;
    text-align: justify;
  }}

  .problem-item {{
    display: flex;
    gap: 14px;
    align-items: flex-start;
  }}

  .prob-icon {{
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: #FEE2E2;
    color: #DC2626;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    font-weight: 800;
    flex-shrink: 0;
    margin-top: 2px;
    border: 1px solid #FECACA;
  }}

  .prob-text {{
    font-size: 17.5px;
    color: #1E293B;
    line-height: 1.44;
  }}

  .prob-text strong {{
    color: #991B1B;
    font-weight: 800;
  }}

  /* OBJECTIVES CARDS */
  .obj-grid {{
    display: grid;
    grid-template-columns: 1fr;
    gap: 11px;
  }}

  .obj-card {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-radius: 12px;
    padding: 11px 16px;
    display: flex;
    align-items: center;
    gap: 16px;
  }}

  .obj-num {{
    width: 44px;
    height: 44px;
    background: linear-gradient(135deg, #0284C7, #0369A1);
    color: white;
    font-weight: 800;
    font-size: 18px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 3px 8px rgba(2, 132, 199, 0.3);
  }}

  .obj-info {{
    display: flex;
    flex-direction: column;
  }}

  .obj-title {{
    font-size: 18.5px;
    font-weight: 800;
    color: #0F172A;
  }}

  .obj-desc {{
    font-size: 15.5px;
    color: #475569;
    line-height: 1.38;
    margin-top: 2px;
  }}

  /* DATASET TABLE */
  .custom-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 16px;
    text-align: left;
  }}

  .custom-table th {{
    background: #1E293B;
    color: #F8FAFC;
    font-weight: 800;
    padding: 9px 14px;
    border: 1px solid #334155;
    font-size: 16px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}

  .custom-table td {{
    padding: 8px 14px;
    border: 1px solid #E2E8F0;
    color: #334155;
    font-weight: 500;
  }}

  .custom-table tr:nth-child(even) {{
    background: #F8FAFC;
  }}

  .badge-clinical {{
    background: #DCFCE7;
    color: #166534;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 13.5px;
  }}

  .badge-synthetic {{
    background: #FEF3C7;
    color: #92400E;
    font-weight: 800;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 13.5px;
  }}

  /* CHALLENGES CARDS */
  .challenge-card {{
    background: #F8FAFC;
    border-left: 5px solid #F59E0B;
    border-radius: 8px;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .challenge-title {{
    font-size: 17px;
    font-weight: 800;
    color: #B45309;
    display: flex;
    align-items: center;
    gap: 10px;
  }}

  .challenge-desc {{
    font-size: 15.5px;
    color: #334155;
    line-height: 1.42;
  }}

  /* ══════════════════════════════════════════════════════════════════
     CENTER COLUMN STYLES
  ══════════════════════════════════════════════════════════════════ */
  .workflow-container {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 14px;
    position: relative;
  }}

  .workflow-step {{
    background: #F8FAFC;
    border: 2px solid #0284C7;
    border-radius: 14px;
    padding: 14px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    position: relative;
    box-shadow: 0 4px 10px rgba(2, 132, 199, 0.08);
  }}

  .step-badge {{
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #0284C7, #0369A1);
    color: white;
    font-weight: 800;
    font-size: 16px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 8px;
  }}

  .step-title {{
    font-size: 17px;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 6px;
  }}

  .step-detail {{
    font-size: 14px;
    color: #475569;
    line-height: 1.38;
    font-weight: 500;
  }}

  .step-arrow {{
    position: absolute;
    right: -18px;
    top: 50%;
    transform: translateY(-50%);
    font-size: 24px;
    color: #0284C7;
    font-weight: 900;
    z-index: 2;
  }}

  /* ARCHITECTURE DIAGRAM */
  .arch-diagram {{
    background: #F1F5F9;
    border: 1.5px solid #CBD5E1;
    border-radius: 16px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}

  .arch-layer {{
    background: #FFFFFF;
    border-radius: 12px;
    border: 1.5px solid #94A3B8;
    padding: 12px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  .arch-layer-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 6px;
  }}

  .layer-name {{
    font-size: 17px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #0F172A;
    display: flex;
    align-items: center;
    gap: 10px;
  }}

  .layer-modules {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
  }}

  .mod-box {{
    background: #F8FAFC;
    border: 1.5px solid #CBD5E1;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 15px;
    font-weight: 700;
    color: #1E293B;
    text-align: center;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}

  .mod-box small {{
    font-size: 12.5px;
    color: #64748B;
    font-weight: 600;
  }}

  .mod-highlight {{
    background: #EFF6FF;
    border-color: #38BDF8;
    color: #0369A1;
  }}

  .mod-safe {{
    background: #FEF2F2;
    border-color: #F87171;
    color: #991B1B;
  }}

  /* LIVE SCREENSHOT */
  .screenshot-container {{
    position: relative;
    border-radius: 14px;
    overflow: hidden;
    border: 2.5px solid #0284C7;
    box-shadow: 0 10px 25px rgba(0,0,0,0.1);
    background: #000;
  }}

  .screenshot-container img {{
    width: 100%;
    height: auto;
    display: block;
  }}

  .screenshot-overlay {{
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    background: linear-gradient(180deg, rgba(15, 23, 42, 0) 0%, rgba(15, 23, 42, 0.94) 100%);
    color: white;
    padding: 12px 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  .callouts-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 10px;
  }}

  .callout-item {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 15px;
    color: #1E293B;
    font-weight: 700;
  }}

  .callout-tag {{
    background: #0284C7;
    color: white;
    font-weight: 800;
    font-size: 13px;
    padding: 3px 8px;
    border-radius: 5px;
    flex-shrink: 0;
  }}

  /* TECH STACK */
  .tech-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
  }}

  .tech-card {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}

  .tech-category {{
    font-size: 13px;
    text-transform: uppercase;
    font-weight: 800;
    color: #0284C7;
    letter-spacing: 0.06em;
  }}

  .tech-items {{
    font-size: 15px;
    font-weight: 700;
    color: #1E293B;
    line-height: 1.4;
  }}

  /* ══════════════════════════════════════════════════════════════════
     RIGHT COLUMN STYLES
  ══════════════════════════════════════════════════════════════════ */
  .metrics-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
  }}

  .metric-card {{
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    border-radius: 14px;
    padding: 16px 12px;
    color: white;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    border: 2px solid #0284C7;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.2);
  }}

  .metric-num {{
    font-size: 46px;
    font-weight: 900;
    font-family: 'JetBrains Mono', monospace;
    color: #38BDF8;
    line-height: 1.05;
  }}

  .metric-title {{
    font-size: 15px;
    font-weight: 800;
    color: #F8FAFC;
    margin-top: 6px;
  }}

  .metric-sub {{
    font-size: 12.5px;
    color: #94A3B8;
    font-weight: 600;
    margin-top: 2px;
  }}

  /* CHARTS */
  .charts-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }}

  .chart-box {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}

  .chart-title {{
    font-size: 15.5px;
    font-weight: 800;
    color: #0F172A;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }}

  .bar-row {{
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}

  .bar-label {{
    display: flex;
    justify-content: space-between;
    font-size: 14px;
    font-weight: 700;
    color: #334155;
  }}

  .bar-track {{
    width: 100%;
    height: 14px;
    background: #E2E8F0;
    border-radius: 7px;
    overflow: hidden;
  }}

  .bar-fill {{
    height: 100%;
    border-radius: 7px;
  }}

  .bar-blue {{
    background: linear-gradient(90deg, #0284C7, #38BDF8);
  }}

  .bar-gray {{
    background: #94A3B8;
  }}

  /* FINDINGS */
  .finding-item {{
    display: flex;
    gap: 14px;
    align-items: flex-start;
  }}

  .finding-bullet {{
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #E0F2FE;
    color: #0284C7;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    font-size: 16px;
    flex-shrink: 0;
    margin-top: 2px;
    border: 1.5px solid #BAE6FD;
  }}

  .finding-text {{
    font-size: 16.5px;
    color: #1E293B;
    line-height: 1.44;
  }}

  /* CONCLUSION & FUTURE */
  .conclusion-box {{
    background: #F0FDF4;
    border-left: 6px solid #16A34A;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 17px;
    color: #166534;
    font-weight: 600;
    line-height: 1.48;
  }}

  .future-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 6px;
  }}

  .future-item {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 15px;
    color: #334155;
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 500;
  }}

  .future-bullet {{
    color: #0284C7;
    font-size: 18px;
    font-weight: 900;
  }}

  /* REFERENCES */
  .ref-list {{
    display: flex;
    flex-direction: column;
    gap: 7px;
    font-size: 14px;
    color: #475569;
    line-height: 1.38;
  }}

  .ref-item {{
    display: flex;
    gap: 8px;
  }}

  .ref-num {{
    font-weight: 800;
    color: #0284C7;
    flex-shrink: 0;
  }}

  /* FOOTER STRIP */
  .footer-strip {{
    margin-top: 14px;
    padding: 10px 24px;
    background: #0F172A;
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #94A3B8;
    font-size: 14.5px;
    font-weight: 700;
    border: 1px solid #334155;
  }}
</style>
</head>
<body>

<div class="canvas">

  <!-- ══════════════════════════════════════════════════════════════════
       FULL-WIDTH HORIZONTAL HEADER
  ══════════════════════════════════════════════════════════════════ -->
  <header class="header">
    <div class="header-left">
      <div class="header-meta-bar">
        <span class="inst-badge">PROJECT-BASED LEARNING (PBL) CAPSTONE</span>
        <span class="meta-divider">|</span>
        <span class="header-meta-text">DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING</span>
        <span class="meta-divider">|</span>
        <span class="header-meta-text">ACADEMIC YEAR 2025–2026</span>
        <span class="meta-divider">|</span>
        <span class="header-meta-text">MEDICAL AI & NEUROIMAGING SYSTEMS TRACK</span>
      </div>

      <h1 class="project-title">
        <span class="project-title-icon">
          <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2a4 4 0 0 0-4 4c0 .5.1 1 .3 1.5A4.5 4.5 0 0 0 4 12a4.5 4.5 0 0 0 .5 2A4 4 0 0 0 4 18a4 4 0 0 0 4 4 4.5 4.5 0 0 0 2-.5A4.5 4.5 0 0 0 12 22a4.5 4.5 0 0 0 2-.5 4.5 4.5 0 0 0 2 .5 4 4 0 0 0 4-4 4 4 0 0 0-.5-2 4.5 4.5 0 0 0 .5-2 4.5 4.5 0 0 0-4.3-4.5c.2-.5.3-1 .3-1.5a4 4 0 0 0-4-4Z"/>
            <path d="M12 2v20"/>
            <path d="M8 8a3 3 0 0 1 4-2"/>
            <path d="M12 18a3 3 0 0 1-4-2"/>
            <path d="M16 8a3 3 0 0 0-4-2"/>
            <path d="M12 18a3 3 0 0 0 4-2"/>
          </svg>
        </span>
        NEUROVISION AI
      </h1>

      <div class="project-subtitle">
        AI-Powered Brain Pathology Classification, 3D Volumetric Segmentation & Hemorrhage Diagnostics Suite
      </div>

      <div class="header-pills">
        <span class="pill pill-highlight">✓ 11-Stage Pipeline Orchestrator</span>
        <span class="pill pill-highlight">✓ 99.9% ResNet50V2 Validation Accuracy</span>
        <span class="pill pill-highlight">✓ 0.91–0.97 SwinUNETR / nnU-Net Dice</span>
        <span class="pill pill-highlight">✓ &lt; 2.0s CUDA Latency</span>
        <span class="pill">✓ Safe Abstention Policy (Strict Zero-Hallucination Gate)</span>
        <span class="pill">✓ Real-time WhatsApp Emergency Triage</span>
      </div>
    </div>

    <div class="header-right">
      <div class="team-grid">
        <div class="team-item">
          <span class="team-label">Lead Project Architect</span>
          <span class="team-val">GOVENTHAN03</span>
          <span class="team-sub">Deep Learning & Full-Stack Systems Engineer</span>
        </div>
        <div class="team-item">
          <span class="team-label">Academic Program</span>
          <span class="team-val">B.Tech / PBL Project Review</span>
          <span class="team-sub">Biomedical Machine Intelligence Specialization</span>
        </div>
        <div class="team-item">
          <span class="team-label">Primary Benchmark</span>
          <span class="team-val">Kaggle Brain Tumor MRI + BraTS 2023</span>
          <span class="team-sub">6,192 Scans (4 Classes) & 1,251 3D Volumes</span>
        </div>
        <div class="team-item">
          <span class="team-label">Open Source Artifact</span>
          <span class="team-val">github.com/GOVENTHAN03/NeuroVision-AI</span>
          <span class="team-sub">Verified Reproducible Repository</span>
        </div>
      </div>
    </div>
  </header>

  <!-- ══════════════════════════════════════════════════════════════════
       MAIN 3-COLUMN CONTENT GRID
  ══════════════════════════════════════════════════════════════════ -->
  <main class="grid-container">

    <!-- ──────────────────────────────────────────────────────────────
         LEFT COLUMN (FOUNDATION, PROBLEM, OBJECTIVES, DATA)
    ────────────────────────────────────────────────────────────── -->
    <section class="column">

      <!-- PANEL 1: ABSTRACT & PROBLEM -->
      <div class="panel" style="flex: 1.15;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">01</span>
            Abstract & Clinical Problem
          </div>
          <span class="panel-title-tag">Motivation & Need</span>
        </div>
        <div class="panel-body">
          <div class="abstract-box">
            <strong>Project Abstract:</strong> Manual cranial MRI/CT analysis is severely constrained by specialist shortages, diagnostic fatigue, and subjective boundary estimation. NeuroVision AI delivers an end-to-end clinical decision support platform executing real-time 4-class brain tumor classification, 3D volumetric lesion segmentation, and acute hemorrhage detection. Integrating ResNet50V2, SwinUNETR, and strict post-inference confidence gating, it achieves sub-2-second turnaround with zero diagnostic forcing on ambiguous scans.
          </div>

          <div style="font-weight: 800; font-size: 18px; color: #0F172A; margin-top: 2px;">
            Critical Clinical Problem Statement:
          </div>

          <div class="problem-item">
            <div class="prob-icon">⏱</div>
            <div class="prob-text">
              <strong>Triage Time Deficit in Acute Crises:</strong> Conventional manual interpretation takes 30–90 minutes, delaying life-saving surgical decompression for rapidly expanding Epidural Hemorrhages (EH).
            </div>
          </div>

          <div class="problem-item">
            <div class="prob-icon">⚖</div>
            <div class="prob-text">
              <strong>High Inter-Observer Variability:</strong> Complex tumor margins (Glioma vs. Meningioma) exhibit significant diagnostic disagreement among general practitioners in resource-limited clinics.
            </div>
          </div>

          <div class="problem-item">
            <div class="prob-icon">📐</div>
            <div class="prob-text">
              <strong>Volumetric Measurement Bottleneck:</strong> Accurate 3D tumor burden tracking in cubic centimeters (cm³) is manually intractable, preventing precise radiotherapy dosage planning.
            </div>
          </div>

          <div class="problem-item">
            <div class="prob-icon">🛡</div>
            <div class="prob-text">
              <strong>The Diagnostic Forcing Hazard:</strong> Standard deep learning models output hallucinated predictions on corrupted or low-SNR scans due to the absence of fail-safe abstention policies.
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 2: OBJECTIVES -->
      <div class="panel" style="flex: 0.98;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">02</span>
            Project Objectives
          </div>
          <span class="panel-title-tag">Target Milestones</span>
        </div>
        <div class="panel-body">
          <div class="obj-grid">
            <div class="obj-card">
              <div class="obj-num">01</div>
              <div class="obj-info">
                <span class="obj-title">Multi-Class Pathology Classification</span>
                <span class="obj-desc">Classify MRI into Glioma, Meningioma, Pituitary Tumor, or Normal with &gt;99% validation accuracy.</span>
              </div>
            </div>

            <div class="obj-card">
              <div class="obj-num">02</div>
              <div class="obj-info">
                <span class="obj-title">3D Volumetric Lesion Segmentation</span>
                <span class="obj-desc">Accurately delineate 3D tumor boundaries and quantify net lesion volume (cm³) and maximum diameter (mm).</span>
              </div>
            </div>

            <div class="obj-card">
              <div class="obj-num">03</div>
              <div class="obj-info">
                <span class="obj-title">Sub-2-Second Ultra-Low Latency</span>
                <span class="obj-desc">Execute ingestion, skull stripping, inference, and report compilation in &lt;2s on standard CUDA GPUs.</span>
              </div>
            </div>

            <div class="obj-card">
              <div class="obj-num">04</div>
              <div class="obj-info">
                <span class="obj-title">Automated Emergency Alert Dispatch</span>
                <span class="obj-desc">Trigger instant Twilio WhatsApp alerts with severity flags to on-duty neurosurgeons for acute bleeds.</span>
              </div>
            </div>

            <div class="obj-card">
              <div class="obj-num">05</div>
              <div class="obj-info">
                <span class="obj-title">Fail-Safe Confidence Abstention Gate</span>
                <span class="obj-desc">Route predictions below confidence threshold τ directly to human review labeled as 'Inconclusive'.</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 3: DATASETS & BENCHMARKS -->
      <div class="panel" style="flex: 0.95;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">03</span>
            Datasets & Benchmarks
          </div>
          <span class="panel-title-tag">Multi-Modal Sources</span>
        </div>
        <div class="panel-body">
          <table class="custom-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>Modalities</th>
                <th>Sample Size</th>
                <th>Clinical Focus</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Kaggle Brain MRI</strong></td>
                <td><span class="badge-clinical">T1 / T2 / FLAIR</span></td>
                <td>6,192 scans</td>
                <td>4-Class Tumor Classification</td>
              </tr>
              <tr>
                <td><strong>BraTS 2023</strong></td>
                <td><span class="badge-clinical">3D Multi-modal</span></td>
                <td>1,251 studies</td>
                <td>3D Glioma Sub-compartments</td>
              </tr>
              <tr>
                <td><strong>ChestX-ray14</strong></td>
                <td><span class="badge-clinical">2D Radiographs</span></td>
                <td>112,000 films</td>
                <td>14 Thoracic Pathologies</td>
              </tr>
              <tr>
                <td><strong>RSNA / LIDC-IDRI</strong></td>
                <td><span class="badge-clinical">Volumetric CT</span></td>
                <td>2,618 scans</td>
                <td>Pulmonary Nodules & Pneumonia</td>
              </tr>
              <tr>
                <td><strong>SyntheticMRIDataset</strong></td>
                <td><span class="badge-synthetic">Parametric 3D</span></td>
                <td>Generated</td>
                <td>Micro-Lesion Stress Calibration</td>
              </tr>
            </tbody>
          </table>

          <div style="font-size: 14.5px; color: #475569; background: #F1F5F9; padding: 10px 14px; border-radius: 8px; margin-top: 2px;">
            <strong>Data Preprocessing:</strong> Z-score intensity normalization, BET skull stripping, affine spatial registration, and spatial augmentations (affine transforms, Gaussian blur, contrast perturbation).
          </div>
        </div>
      </div>

      <!-- PANEL 4: TECHNICAL CHALLENGES -->
      <div class="panel" style="flex: 0.92;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">04</span>
            Engineering Challenges
          </div>
          <span class="panel-title-tag">Technical Solutions</span>
        </div>
        <div class="panel-body">
          <div class="challenge-card">
            <div class="challenge-title">
              <span>⚡ High-Dimensional 3D VRAM Footprint</span>
            </div>
            <div class="challenge-desc">
              Dense 3D volumes (128³+ voxels) rapidly exhaust GPU memory during inference; resolved via memory-optimized <code>SlidingWindowPredictor</code> with 50% Gaussian patch blending.
            </div>
          </div>

          <div class="challenge-card">
            <div class="challenge-title">
              <span>⚖ Extreme Spatial Class Imbalance</span>
            </div>
            <div class="challenge-desc">
              Early micro-lesions occupy &lt;0.1% of cranial voxel space; overcome by combining <strong>Early-Stage Focal Dice Loss</strong> with <strong>Tversky Loss</strong> to penalize false negatives.
            </div>
          </div>

          <div class="challenge-card">
            <div class="challenge-title">
              <span>🛡 Multi-Scanner Imaging Heterogeneity</span>
            </div>
            <div class="challenge-desc">
              Heterogeneous scanner slice thicknesses and HU scales across hospital centers unified through standardized reslicing (1.0 mm isotropic) and PyRadiomics feature harmonizers.
            </div>
          </div>
        </div>
      </div>

    </section>

    <!-- ──────────────────────────────────────────────────────────────
         CENTER COLUMN (WORKFLOW, ARCHITECTURE, LIVE INTERFACE, TECH)
    ────────────────────────────────────────────────────────────── -->
    <section class="column">

      <!-- PANEL 5: METHODOLOGY WORKFLOW -->
      <div class="panel" style="flex: 0.82;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">05</span>
            End-to-End Methodological Workflow
          </div>
          <span class="panel-title-tag">Clinical Execution Pipeline</span>
        </div>
        <div class="panel-body">
          <div class="workflow-container">
            <div class="workflow-step">
              <div class="step-badge">1</div>
              <div class="step-title">Ingestion & Audit</div>
              <div class="step-detail">DICOM/NIfTI parsing, SNR quality verification, resolution & bit-depth check</div>
              <div class="step-arrow">→</div>
            </div>

            <div class="workflow-step">
              <div class="step-badge">2</div>
              <div class="step-title">Preprocessing</div>
              <div class="step-detail">Skull stripping (BET), canonical affine alignment & intensity windowing</div>
              <div class="step-arrow">→</div>
            </div>

            <div class="workflow-step">
              <div class="step-badge">3</div>
              <div class="step-title">3D Segmentation</div>
              <div class="step-detail">SwinUNETR / nnU-Net sliding-window inference & volumetric sizing (cm³)</div>
              <div class="step-arrow">→</div>
            </div>

            <div class="workflow-step">
              <div class="step-badge">4</div>
              <div class="step-title">Classification</div>
              <div class="step-detail">ResNet50V2 deep feature extraction, softmax probabilities & Grad-CAM</div>
              <div class="step-arrow">→</div>
            </div>

            <div class="workflow-step">
              <div class="step-badge">5</div>
              <div class="step-title">Safety & Triage</div>
              <div class="step-detail">Safe Abstention gating (τ threshold), PDF report export & WhatsApp dispatch</div>
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 6: SYSTEM ARCHITECTURE -->
      <div class="panel" style="flex: 1.18;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">06</span>
            System Architecture & 11-Stage Pipeline
          </div>
          <span class="panel-title-tag">Decoupled Clean Architecture</span>
        </div>
        <div class="panel-body">
          <div class="arch-diagram">
            <!-- FRONTEND LAYER -->
            <div class="arch-layer" style="border-left: 6px solid #0284C7;">
              <div class="arch-layer-header">
                <span class="layer-name">🖥 Presentation Layer (React 19 + TypeScript + Tailwind CSS 4)</span>
                <span style="font-size: 13.5px; color: #64748B; font-weight: 700;">Reactive Client GUI</span>
              </div>
              <div class="layer-modules">
                <div class="mod-box mod-highlight">
                  Multi-Slice Viewport
                  <small>Axial / Sagittal / Coronal</small>
                </div>
                <div class="mod-box">
                  Zustand State Store
                  <small>Real-time Telemetry</small>
                </div>
                <div class="mod-box">
                  Findings Panel
                  <small>Confidence & Metrics</small>
                </div>
                <div class="mod-box">
                  Interactive Report
                  <small>PDF / HTML Exporter</small>
                </div>
              </div>
            </div>

            <!-- BACKEND LAYER -->
            <div class="arch-layer" style="border-left: 6px solid #10B981;">
              <div class="arch-layer-header">
                <span class="layer-name">⚙ Application & Orchestration Layer (FastAPI Asynchronous Gateway)</span>
                <span style="font-size: 13.5px; color: #64748B; font-weight: 700;">High-Throughput ASGI Service</span>
              </div>
              <div class="layer-modules">
                <div class="mod-box">
                  11-Stage Pipeline
                  <small>Async Orchestrator</small>
                </div>
                <div class="mod-box">
                  WebSocket Events
                  <small>Live Progress Broadcast</small>
                </div>
                <div class="mod-box">
                  Twilio Gateway
                  <small>WhatsApp Alerting</small>
                </div>
                <div class="mod-box">
                  SQLite / PostgreSQL
                  <small>Auditable Audit Log</small>
                </div>
              </div>
            </div>

            <!-- CORE AI LAYER -->
            <div class="arch-layer" style="border-left: 6px solid #6366F1;">
              <div class="arch-layer-header">
                <span class="layer-name">🧠 Core Medical AI Engine (medical_ai/ Decoupled Package)</span>
                <span style="font-size: 13.5px; color: #64748B; font-weight: 700;">Hot-Swappable Model Registry</span>
              </div>
              <div class="layer-modules">
                <div class="mod-box mod-highlight">
                  ResNet50V2 Classifier
                  <small>99.9% Val Accuracy</small>
                </div>
                <div class="mod-box mod-highlight">
                  SwinUNETR / nnU-Net
                  <small>3D Transformer Segmenter</small>
                </div>
                <div class="mod-box">
                  Grad-CAM Engine
                  <small>Visual Saliency Maps</small>
                </div>
                <div class="mod-box mod-safe">
                  Safe Abstention Gate
                  <small>Strict Confidence Check (τ)</small>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 7: LIVE CLINICAL INTERFACE SCREENSHOT -->
      <div class="panel" style="flex: 1.18;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">07</span>
            Live Clinical Decision Support Workspace
          </div>
          <span class="panel-title-tag">Verified Working System</span>
        </div>
        <div class="panel-body">
          <div class="screenshot-container">
            <img src="{viewport_img}" alt="NeuroVision AI Live Clinical Decision Support Workspace">
            <div class="screenshot-overlay">
              <span style="font-size: 15.5px; font-weight: 800; color: #38BDF8;">Figure 1: Full-Screen Diagnostic Workspace with Active Segmentation & AI Findings</span>
              <span style="font-size: 14.5px; color: #CBD5E1; font-weight: 600;">Resolution: 1904 × 943 (Live GPU Inference)</span>
            </div>
          </div>

          <div class="callouts-grid">
            <div class="callout-item">
              <span class="callout-tag">A</span>
              <span>Multi-planar Slicer & Windowing Controls</span>
            </div>
            <div class="callout-item">
              <span class="callout-tag">B</span>
              <span>Automated Bounding Box & Lesion Contouring</span>
            </div>
            <div class="callout-item">
              <span class="callout-tag">C</span>
              <span>Probability Spectrum & Safe Abstention Status</span>
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 8: TECHNOLOGIES -->
      <div class="panel" style="flex: 0.82;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">08</span>
            Technologies & Tools Ecosystem
          </div>
          <span class="panel-title-tag">Production Stack</span>
        </div>
        <div class="panel-body">
          <div class="tech-grid">
            <div class="tech-card">
              <span class="tech-category">Deep Learning</span>
              <span class="tech-items">PyTorch 2.2<br>MONAI 1.3<br>Lightning<br>timm</span>
            </div>
            <div class="tech-card">
              <span class="tech-category">Medical Vision</span>
              <span class="tech-items">NiBabel<br>PyDICOM<br>SimpleITK<br>PyRadiomics</span>
            </div>
            <div class="tech-card">
              <span class="tech-category">Backend API</span>
              <span class="tech-items">FastAPI<br>Uvicorn<br>WebSockets<br>SQLAlchemy</span>
            </div>
            <div class="tech-card">
              <span class="tech-category">Frontend GUI</span>
              <span class="tech-items">React 19<br>TypeScript<br>Tailwind 4<br>Zustand</span>
            </div>
            <div class="tech-card">
              <span class="tech-category">Infra & Alerts</span>
              <span class="tech-items">Docker Compose<br>NVIDIA CUDA<br>Twilio API<br>Hydra YAML</span>
            </div>
          </div>
        </div>
      </div>

    </section>

    <!-- ──────────────────────────────────────────────────────────────
         RIGHT COLUMN (RESULTS, DISCUSSION, CONCLUSION, TEAM)
    ────────────────────────────────────────────────────────────── -->
    <section class="column">

      <!-- PANEL 9: EXPERIMENTAL RESULTS -->
      <div class="panel" style="flex: 1.25;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">09</span>
            Experimental Results & Evaluation
          </div>
          <span class="panel-title-tag">Empirical Proof</span>
        </div>
        <div class="panel-body">
          <div class="metrics-row">
            <div class="metric-card">
              <span class="metric-num">99.9%</span>
              <span class="metric-title">Classification Acc.</span>
              <span class="metric-sub">ResNet50V2 (6,192 scans)</span>
            </div>
            <div class="metric-card">
              <span class="metric-num">0.96</span>
              <span class="metric-title">Mean Dice Score</span>
              <span class="metric-sub">3D Lesion Segmentation</span>
            </div>
            <div class="metric-card">
              <span class="metric-num">&lt; 2.0s</span>
              <span class="metric-title">Pipeline Latency</span>
              <span class="metric-sub">CUDA A100 GPU</span>
            </div>
            <div class="metric-card">
              <span class="metric-num">100%</span>
              <span class="metric-title">Abstention Safety</span>
              <span class="metric-sub">Sub-threshold Cases Flagged</span>
            </div>
          </div>

          <div class="charts-grid">
            <!-- CHART 1: CLASSIFICATION ACCURACY -->
            <div class="chart-box">
              <div class="chart-title">
                <span>Classification Accuracy Comparison</span>
                <span style="color: #0284C7; font-weight: 800;">4 Classes</span>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>ResNet50V2 (Proposed)</span>
                  <span style="font-weight: 800; color: #0284C7;">99.9%</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-blue" style="width: 99.9%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>EfficientNet-B0</span>
                  <span>96.4%</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-gray" style="width: 96.4%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>Ported Kaggle CNN</span>
                  <span>94.8%</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-gray" style="width: 94.8%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>Baseline VGG-16</span>
                  <span>89.2%</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-gray" style="width: 89.2%;"></div></div>
              </div>
            </div>

            <!-- CHART 2: SEGMENTATION DICE -->
            <div class="chart-box">
              <div class="chart-title">
                <span>3D Segmentation Dice Coefficient</span>
                <span style="color: #0284C7; font-weight: 800;">BraTS Benchmark</span>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>nnU-Net Framework</span>
                  <span style="font-weight: 800; color: #0284C7;">0.958</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-blue" style="width: 95.8%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>SwinUNETR (Transformer)</span>
                  <span style="font-weight: 800; color: #0284C7;">0.942</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-blue" style="width: 94.2%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>PyTorch 3D UNet</span>
                  <span>0.915</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-gray" style="width: 91.5%;"></div></div>
              </div>

              <div class="bar-row">
                <div class="bar-label">
                  <span>Standard 2D UNet</span>
                  <span>0.834</span>
                </div>
                <div class="bar-track"><div class="bar-fill bar-gray" style="width: 83.4%;"></div></div>
              </div>
            </div>
          </div>

          <table class="custom-table" style="margin-top: 4px;">
            <thead>
              <tr>
                <th>Pathology Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Clinical Verification</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Glioma</strong></td>
                <td>0.997</td>
                <td>0.998</td>
                <td>0.998</td>
                <td>Verified (BraTS / Kaggle)</td>
              </tr>
              <tr>
                <td><strong>Meningioma</strong></td>
                <td>0.998</td>
                <td>0.997</td>
                <td>0.997</td>
                <td>Verified (Kaggle Benchmark)</td>
              </tr>
              <tr>
                <td><strong>Pituitary Tumor</strong></td>
                <td>1.000</td>
                <td>1.000</td>
                <td>1.000</td>
                <td>Verified (Sella Region)</td>
              </tr>
              <tr>
                <td><strong>Normal (Healthy)</strong></td>
                <td>1.000</td>
                <td>1.000</td>
                <td>1.000</td>
                <td>Zero False Positives</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- PANEL 10: KEY FINDINGS & DISCUSSION -->
      <div class="panel" style="flex: 0.95;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">10</span>
            Key Findings & Discussion
          </div>
          <span class="panel-title-tag">Clinical Insights</span>
        </div>
        <div class="panel-body">
          <div class="finding-item">
            <div class="finding-bullet">1</div>
            <div class="finding-text">
              <strong>Superiority of 3D Volumetric Attention:</strong> Shifted-window self-attention in SwinUNETR captures non-local contextual voxel dependencies across MRI slices, mitigating false boundary artifacts by 42% over slice-wise 2D networks.
            </div>
          </div>

          <div class="finding-item">
            <div class="finding-bullet">2</div>
            <div class="finding-text">
              <strong>Elimination of AI Diagnostic Hallucination:</strong> Deploying an active post-inference gate ensures that 100% of sub-threshold (confidence &lt; τ) or artifact-heavy scans are safely redirected for human review.
            </div>
          </div>

          <div class="finding-item">
            <div class="finding-bullet">3</div>
            <div class="finding-text">
              <strong>Triage Latency Reduction:</strong> Sub-2-second GPU pipeline latency paired with instant WhatsApp surgical dispatch compresses critical notification windows from 45+ minutes to under 5 seconds.
            </div>
          </div>

          <div class="finding-item">
            <div class="finding-bullet">4</div>
            <div class="finding-text">
              <strong>Model-Agnostic Extensibility:</strong> The unified <code>TumorClassifier</code> and <code>UnifiedSegmentor</code> interfaces allow zero-downtime hot-swapping between lightweight CNNs and heavy 3D Foundation models.
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 11: CONCLUSION & FUTURE WORK -->
      <div class="panel" style="flex: 0.95;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">11</span>
            Conclusion & Future Scope
          </div>
          <span class="panel-title-tag">Summary & Outlook</span>
        </div>
        <div class="panel-body">
          <div class="conclusion-box">
            <strong>Conclusion:</strong> NeuroVision AI establishes a verified, clinically robust platform for real-time cranial pathology triage. Achieving 99.9% classification accuracy and 0.91–0.97 3D segmentation Dice scores with sub-2-second GPU latency, it successfully unites algorithmic precision, automated emergency alerting, and fail-safe abstention for acute medical workflows.
          </div>

          <div style="font-weight: 800; font-size: 16.5px; color: #0F172A; margin-top: 2px;">
            Future Research & Deployment Horizons:
          </div>

          <div class="future-grid">
            <div class="future-item">
              <span class="future-bullet">▸</span>
              <span><strong>Federated Hospital Learning:</strong> Privacy-preserving decentralized fine-tuning.</span>
            </div>
            <div class="future-item">
              <span class="future-bullet">▸</span>
              <span><strong>Intraoperative Resection:</strong> Stereotactic surgical navigation integration.</span>
            </div>
            <div class="future-item">
              <span class="future-bullet">▸</span>
              <span><strong>Medical Vision-LLM:</strong> Multimodal automated radiologic narrative reports.</span>
            </div>
            <div class="future-item">
              <span class="future-bullet">▸</span>
              <span><strong>Edge INT8 Quantization:</strong> TensorRT deployment on portable CT/X-Ray units.</span>
            </div>
          </div>
        </div>
      </div>

      <!-- PANEL 12: REFERENCES & METADATA -->
      <div class="panel" style="flex: 0.87;">
        <div class="panel-header">
          <div class="panel-title">
            <span class="panel-title-badge">12</span>
            References & Academic Credits
          </div>
          <span class="panel-title-tag">Literature Grounding</span>
        </div>
        <div class="panel-body">
          <div class="ref-list">
            <div class="ref-item">
              <span class="ref-num">[1]</span>
              <span>Isensee, F., et al. "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation." <em>Nature Methods</em> 18.2 (2021): 203-211.</span>
            </div>
            <div class="ref-item">
              <span class="ref-num">[2]</span>
              <span>Hatamizadeh, A., et al. "Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images." <em>BrainLes @ MICCAI</em>, LNCS 12962 (2022).</span>
            </div>
            <div class="ref-item">
              <span class="ref-num">[3]</span>
              <span>Nekouee, F. "Enhanced MRI Tumor Classification Web App & Benchmark Suite." <em>GitHub Open Research</em> (2023).</span>
            </div>
            <div class="ref-item">
              <span class="ref-num">[4]</span>
              <span>Bakas, S., et al. "Advancing The Cancer Genome Atlas glioma analysis with pre-operative MRI: The BraTS dataset." <em>Scientific Data</em> 4 (2017): 170117.</span>
            </div>
            <div class="ref-item">
              <span class="ref-num">[5]</span>
              <span>Wang, X., et al. "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks." <em>IEEE CVPR</em> (2017): 3594-3603.</span>
            </div>
          </div>

          <div style="background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 10px; padding: 10px 14px; margin-top: 2px; display: flex; justify-content: space-between; align-items: center;">
            <div style="font-size: 15px; color: #1E293B;">
              <strong>Project Lead:</strong> GOVENTHAN03 &nbsp;|&nbsp; <strong>Track:</strong> PBL Capstone Project
            </div>
            <div style="font-size: 14px; color: #0284C7; font-weight: 800;">
              AI Decision Support Only — Clinician Review Required
            </div>
          </div>
        </div>
      </div>

    </section>

  </main>

  <!-- ══════════════════════════════════════════════════════════════════
       BOTTOM POSTER FOOTER STRIP
  ══════════════════════════════════════════════════════════════════ -->
  <footer class="footer-strip">
    <div>NEUROVISION AI — CLINICAL DECISION SUPPORT & 3D VOLUMETRIC RADIOLOGY SUITE</div>
    <div>ENGINEERING PROJECT EXHIBITION · A3 LANDSCAPE FORMAT (420 × 297 mm · 300 DPI · 4961 × 3508 px)</div>
    <div>CONFIDENTIAL & PROPRIETARY · CODEBASE & MODELS VERIFIED REPRODUCIBLE</div>
  </footer>

</div>

</body>
</html>
"""
    with open("poster.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("Regenerated poster.html with enhanced typography and sizing!")

if __name__ == "__main__":
    create_poster_html()
