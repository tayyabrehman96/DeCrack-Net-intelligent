"""
RoadPav Desktop - Professional pavement assessment UI (Gradio).

  pip install gradio
  python roadpav_desktop.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
REPORT_DIR = ROOT / "results" / "desktop_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

from console_utils import configure_stdio, safe_print, patch_builtin_print

configure_stdio()
patch_builtin_print()

import cv2
import numpy as np
from PIL import Image

import config

try:
    import gradio as gr
except ImportError:
    print("Run:  pip install gradio")
    raise

from journal_engine import JournalEngine

_engine: PavementAssessmentSystem | None = None
MAX_SIDE_FAST = 640
MAX_SIDE_FULL = 1024

CUSTOM_CSS = """
.gradio-container { max-width: 1480px !important; font-family: 'Segoe UI', Inter, sans-serif !important; }
.rp-topbar {
  background: linear-gradient(90deg, #0c1929 0%, #1e3a5f 50%, #0c1929 100%);
  border-radius: 12px; padding: 1.1rem 1.5rem; margin-bottom: 1rem;
  border: 1px solid #2d4a6f; color: #f8fafc;
}
.rp-topbar h1 { margin: 0; font-size: 1.45rem; font-weight: 700; letter-spacing: 0.02em; }
.rp-topbar p { margin: 0.35rem 0 0; color: #94a3b8; font-size: 0.88rem; }
.rp-card {
  background: #0f172a; border-radius: 10px; padding: 1rem 1.2rem;
  border: 1px solid #334155; color: #e2e8f0; margin-bottom: 0.65rem;
}
.rp-card h3 { margin: 0 0 0.65rem; font-size: 0.78rem; color: #64748b;
  text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
.rp-kpi-row { display: flex; flex-wrap: wrap; gap: 0.55rem; }
.rp-kpi {
  flex: 1 1 110px; background: #1e293b; border-radius: 8px; padding: 0.7rem 0.85rem;
  border: 1px solid #475569; text-align: center;
}
.rp-kpi .val { font-size: 1.55rem; font-weight: 700; line-height: 1.15; }
.rp-kpi .lbl { font-size: 0.68rem; color: #94a3b8; margin-top: 0.2rem; text-transform: uppercase; }
.rp-bar-wrap { margin: 0.35rem 0; }
.rp-bar-label { display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 0.15rem; }
.rp-bar { height: 8px; background: #334155; border-radius: 4px; overflow: hidden; }
.rp-bar-fill { height: 100%; border-radius: 4px; }
.rp-badge { display: inline-block; padding: 0.25rem 0.65rem; border-radius: 4px;
  font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
.rp-critical { background: #991b1b; color: #fecaca; }
.rp-urgent { background: #9a3412; color: #fed7aa; }
.rp-moderate { background: #854d0e; color: #fef08a; }
.rp-routine { background: #166534; color: #bbf7d0; }
.rp-report {
  background: #fff; color: #1e293b; border-radius: 10px; padding: 1.5rem 1.75rem;
  border: 1px solid #cbd5e1; line-height: 1.55; font-size: 0.92rem;
}
.rp-report h2 { margin: 0 0 0.5rem; font-size: 1.15rem; color: #0f172a; border-bottom: 2px solid #1e3a5f; padding-bottom: 0.4rem; }
.rp-report h3 { margin: 1rem 0 0.4rem; font-size: 0.95rem; color: #334155; }
.rp-report table { width: 100%; border-collapse: collapse; margin: 0.5rem 0; font-size: 0.88rem; }
.rp-report th, .rp-report td { border: 1px solid #e2e8f0; padding: 0.45rem 0.65rem; text-align: left; }
.rp-report th { background: #f1f5f9; font-weight: 600; }
.rp-report .footer { margin-top: 1rem; font-size: 0.78rem; color: #64748b; }
"""

EMPTY = (
    '<div class="rp-card"><h3>Live metrics</h3><p style="color:#64748b;margin:0">Upload a pavement image to begin survey.</p></div>',
    "Ready. Upload a road image and click **Run pavement survey**.",
    None,
    "<div class='rp-report'><p>Assessment report will appear here after analysis.</p></div>",
    "*Technical report (engineer)* will appear after analysis.",
    "*Executive summary (management)* will appear after analysis.",
    None,
)


def _check_models():
    missing = [str(p) for p in (config.YOLO_WEIGHT, config.SEG_WEIGHT, config.SEG_CONFIG) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n  " + "\n".join(missing)
            + "\n\nWeights belong in the weights/ folder next to desktop/."
        )


def get_engine(fast: bool = True) -> JournalEngine:
    global _engine
    configure_stdio()
    if _engine is None:
        safe_print("Loading YOLO11-s and SegFormer-B2...")
        _engine = JournalEngine()
        safe_print("Models ready.")
    return _engine


def preload_models():
    try:
        get_engine(fast=True)
    except Exception as exc:
        safe_print(f"Model preload skipped: {exc}")


def _to_pil(image) -> Image.Image | None:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, dict):
        image = image.get("image") or image.get("background")
        if image is None:
            return None
        return _to_pil(image)
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    return None


def _resize(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    if max(w, h) <= max_side:
        return pil
    scale = max_side / max(w, h)
    return pil.resize((int(w * scale), int(h * scale)), Image.BILINEAR)


def _pci_band(pci: float) -> tuple[str, str]:
    if pci >= 70:
        return "Good", "#16a34a"
    if pci >= 55:
        return "Fair", "#ca8a04"
    if pci >= 40:
        return "Poor", "#ea580c"
    return "Critical", "#dc2626"


def _urgency_class(urgency: str) -> str:
    u = (urgency or "").lower()
    if "critical" in u:
        return "rp-critical"
    if "urgent" in u:
        return "rp-urgent"
    if "moderate" in u:
        return "rp-moderate"
    return "rp-routine"


def _bar_row(label: str, pct: float, color: str, bold: bool = False) -> str:
    w = max(0.0, min(100.0, float(pct)))
    style = "font-weight:600;color:#fff" if bold else ""
    shown = f"{w:.1f}%" if bold else "—"
    width = w if bold else 0.0
    return f"""<div class="rp-bar-wrap"><div class="rp-bar-label">
<span style="{style}">{label}</span><span>{shown}</span></div>
<div class="rp-bar"><div class="rp-bar-fill" style="width:{width}%;background:{color}"></div></div></div>"""


def build_metrics_html(c: dict, g: dict, m: dict, seg: dict, elapsed: float) -> str:
    pci = float(g.get("pci", 0))
    cond, pci_color = _pci_band(pci)
    cov = float(seg.get("coverage_pct", 0))
    conf = float(c.get("confidence_pct", 0))
    sev = int(g.get("severity_level", 1))
    probs = c.get("probabilities_pct") or {c.get("class", ""): conf}
    pred = c.get("class", "")
    colors = {"alligator": "#f97316", "longitudinal": "#3b82f6", "transverse": "#a855f7"}
    bars = "".join(
        _bar_row(n.capitalize(), float(probs.get(n, 0)), colors.get(n, "#64748b"), n == pred)
        for n in config.CLASS_NAMES
    )
    urg = _urgency_class(m.get("urgency", ""))
    return f"""
<div class="rp-card"><h3>Live metrics</h3>
<div class="rp-kpi-row">
  <div class="rp-kpi"><div class="val" style="color:{pci_color}">{pci:.1f}</div><div class="lbl">PCI · {cond}</div></div>
  <div class="rp-kpi"><div class="val" style="color:#38bdf8">{conf:.1f}%</div><div class="lbl">{pred} confidence</div></div>
  <div class="rp-kpi"><div class="val" style="color:#f87171">{cov:.2f}%</div><div class="lbl">Distress area</div></div>
  <div class="rp-kpi"><div class="val" style="color:#fbbf24">L{sev}</div><div class="lbl">{g.get('severity_label','')}</div></div>
</div>
<p style="font-size:0.75rem;color:#64748b;margin:0.6rem 0 0">Analysis time: {elapsed:.1f}s</p></div>
<div class="rp-card"><h3>Highest YOLO box</h3>
<p style="font-size:0.75rem;color:#64748b;margin:0 0 0.4rem">The dash is not a score. Only the highest box is used.</p>
{bars}</div>
<div class="rp-card"><h3>Maintenance recommendation</h3>
<span class="rp-badge {urg}">{m.get('urgency','')}</span>
<p style="margin:0.5rem 0 0"><b>{m.get('maintenance_action','')}</b><br>
<span style="color:#94a3b8">Window: {m.get('time_window','')}</span></p>
<p style="font-size:0.82rem;margin:0.6rem 0 0">
Width {g.get('width_mm',0):.1f} mm · Length {g.get('length_m',0):.2f} m ·
Area {g.get('area_cm2',0):.1f} cm² · Density {g.get('density_m_per_m2',0):.2f} m/m²</p></div>"""


def build_report_html(c: dict, g: dict, m: dict, seg: dict, ts: str) -> str:
    pci = float(g.get("pci", 0))
    cond, _ = _pci_band(pci)
    ctype = c.get("class", "unknown").capitalize()
    return f"""
<div class="rp-report">
<h2>Pavement Condition Assessment Report</h2>
<p><b>Reference:</b> RoadPav automated survey · <b>Date:</b> {ts[:19].replace('T', ' ')}</p>
<h3>1. Executive summary</h3>
<p>The surveyed pavement section shows <b>{ctype}</b> cracking with
<b>{seg.get('coverage_pct', 0):.2f}%</b> distress coverage.
Automated PCI is <b>{pci:.1f}</b> ({cond}).
Recommended action: <b>{m.get('maintenance_action','')}</b>
({m.get('urgency','')}, {m.get('time_window','')}).</p>
<h3>2. Distress classification</h3>
<table>
<tr><th>Crack type</th><td>{ctype}</td></tr>
<tr><th>Model confidence</th><td>{c.get('confidence_pct',0):.1f}%</td></tr>
<tr><th>Alligator</th><td>{c.get('probabilities_pct',{}).get('alligator', '—')}</td></tr>
<tr><th>Longitudinal</th><td>{c.get('probabilities_pct',{}).get('longitudinal', '—')}</td></tr>
<tr><th>Transverse</th><td>{c.get('probabilities_pct',{}).get('transverse', '—')}</td></tr>
</table>
<h3>3. Geometric quantification</h3>
<table>
<tr><th>Max crack width</th><td>{g.get('width_mm',0):.2f} mm</td></tr>
<tr><th>Total crack length</th><td>{g.get('length_m',0):.2f} m</td></tr>
<tr><th>Crack area</th><td>{g.get('area_cm2',0):.1f} cm²</td></tr>
<tr><th>Coverage</th><td>{seg.get('coverage_pct',0):.2f} % of image</td></tr>
<tr><th>Crack density</th><td>{g.get('density_m_per_m2',0):.2f} m/m²</td></tr>
</table>
<h3>4. Condition index &amp; severity</h3>
<table>
<tr><th>PCI (automated)</th><td>{pci:.1f} - {cond}</td></tr>
<tr><th>Severity level</th><td>Level {g.get('severity_level','')} - {g.get('severity_label','')}</td></tr>
</table>
<h3>5. Maintenance action</h3>
<table>
<tr><th>Action</th><td>{m.get('maintenance_action','')}</td></tr>
<tr><th>Urgency</th><td>{m.get('urgency','')}</td></tr>
<tr><th>Planning window</th><td>{m.get('time_window','')}</td></tr>
</table>
<p class="footer">Automated assessment. Verify on site before a contractual decision.
TRACE-Pave v2: YOLO11-s type and boxes, SegFormer-B2 mask.
Width uses a fixed 1.5 mm/pixel scale and is not a surveyed calibration.</p>
</div>"""


def _pavement_survey_map(
    rgb: np.ndarray,
    mask: np.ndarray,
    pci: float,
    heatmap: np.ndarray | None = None,
) -> np.ndarray:
    """
    Professional pavement distress map:
      - Background: Grad-CAM heatmap (AI attention) blended into pavement
      - Sound surface: cool blue-grey tint (AI attention visible through it)
      - Distress zones: red overlay on top of heatmap
      - Crack contours: yellow boundary lines
      - Footer legend + PCI stamp
    """
    h, w = rgb.shape[:2]
    m = (mask > 127).astype(np.uint8)
    base = rgb.astype(np.float32)

    # --- Step 1: apply Grad-CAM heatmap as background tint ---
    if heatmap is not None:
        # heatmap is uint8 [H,W] 0-255; convert to JET colour map
        heat_u8 = np.clip(heatmap, 0, 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB).astype(np.float32)
        # Blend into base with 35% opacity — visible but subtle
        base = base * 0.65 + heat_color * 0.35

    # --- Step 2: sound surface — desaturate + cool tint ---
    sound = m == 0
    gray = base[sound].mean(axis=1, keepdims=True)
    cool_tint = np.array([180, 210, 230], dtype=np.float32)
    base[sound] = base[sound] * 0.55 + gray * 0.25 + cool_tint * 0.20

    # --- Step 3: distress zones — strong red overlay ---
    distress_rgb = np.array([230, 50, 40], dtype=np.float32)
    crack = m > 0
    base[crack] = base[crack] * 0.35 + distress_rgb * 0.65

    vis = np.clip(base, 0, 255).astype(np.uint8)

    # --- Step 4: crack contours in yellow ---
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        thickness = max(1, min(h, w) // 350)
        cv2.drawContours(vis, contours, -1, (255, 220, 0), thickness)

    # --- Step 5: legend footer bar ---
    cond, _ = _pci_band(pci)
    bar_h = max(48, h // 18)
    footer = np.full((bar_h, w, 3), (10, 20, 40), dtype=np.uint8)
    scale = max(0.38, min(w, 800) / 1000)
    th = max(1, round(scale))

    # Legend items
    lx = 10
    by = bar_h // 2 + 5
    cv2.rectangle(footer, (lx, bar_h // 4), (lx + 22, 3 * bar_h // 4), (230, 50, 40), -1)
    cv2.putText(footer, "Distress", (lx + 28, by), cv2.FONT_HERSHEY_SIMPLEX, scale, (230, 230, 230), th, cv2.LINE_AA)
    lx += 120
    cv2.rectangle(footer, (lx, bar_h // 4), (lx + 22, 3 * bar_h // 4), (80, 120, 160), -1)
    cv2.putText(footer, "Sound", (lx + 28, by), cv2.FONT_HERSHEY_SIMPLEX, scale, (200, 220, 230), th, cv2.LINE_AA)
    if heatmap is not None:
        lx += 100
        cv2.rectangle(footer, (lx, bar_h // 4), (lx + 22, 3 * bar_h // 4), (255, 100, 0), -1)
        cv2.putText(footer, "AI focus (Grad-CAM)", (lx + 28, by), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 180, 100), th, cv2.LINE_AA)

    # PCI stamp right-aligned
    pci_txt = f"PCI {pci:.1f}  ({cond})"
    (tw, _), _ = cv2.getTextSize(pci_txt, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.05, th)
    cv2.putText(footer, pci_txt, (max(w - tw - 12, w // 2), by), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 1.05, (255, 255, 255), th + 1, cv2.LINE_AA)

    # Title left top
    cv2.putText(footer, "ROADPAV DISTRESS MAP",
                (10, bar_h // 4 - 2), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8,
                (100, 140, 180), th, cv2.LINE_AA)

    return np.vstack([vis, footer])


def _save_report_file(stem: str, html: str, eng: str, mgt: str) -> str | None:
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = REPORT_DIR / f"{stem}_{ts}_report.html"
        path.write_text(html, encoding="utf-8")
        md_path = REPORT_DIR / f"{stem}_{ts}_full_report.md"
        md_path.write_text(
            f"# Pavement Assessment\n\n## Engineer\n\n{eng}\n\n## Management\n\n{mgt}\n",
            encoding="utf-8",
        )
        return str(path)
    except Exception:
        return None


def _draw_boxes(survey: np.ndarray, boxes: list, image_h: int) -> np.ndarray:
    vis = survey.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box["xyxy"]]
        y1 = max(0, min(y1, image_h - 1))
        y2 = max(0, min(y2, image_h - 1))
        x1 = max(0, min(x1, vis.shape[1] - 1))
        x2 = max(0, min(x2, vis.shape[1] - 1))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (14, 180, 190), 2)
        label = f"{box['class']} {box['confidence'] * 100:.0f}%"
        cv2.putText(
            vis, label, (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return vis


def analyze(image, mm_per_pixel, fast_mode, progress=gr.Progress(track_tqdm=False)):
    configure_stdio()
    if image is None:
        return EMPTY

    t0 = time.perf_counter()
    try:
        progress(0.08, desc="Preparing image...")
        pil = _to_pil(image)
        if pil is None:
            return (
                EMPTY[0], "Could not read image.", None, EMPTY[3], EMPTY[4], EMPTY[5], None,
            )

        progress(0.2, desc="Running YOLO11-s and SegFormer-B2...")
        engine = get_engine(fast=fast_mode)
        engine.mm_per_pixel = float(mm_per_pixel)
        report = engine.predict(pil)

        progress(0.72, desc="Building pavement distress map...")
        rgb = np.array(pil)
        mask = report["segmentation"]["mask"]
        if mask.shape[:2] != rgb.shape[:2]:
            mask = np.array(Image.fromarray(mask).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))

        g = report["geometry"]
        survey_map = _pavement_survey_map(rgb, mask, float(g.get("pci", 0)), heatmap=None)
        survey_map = _draw_boxes(survey_map, report.get("boxes") or [], rgb.shape[0])

        c = report["classification"]
        m = report["maintenance"]
        seg = report["segmentation"]
        ts = datetime.now().isoformat()
        elapsed = time.perf_counter() - t0

        metrics_html = build_metrics_html(c, g, m, seg, elapsed)
        report_html = build_report_html(c, g, m, seg, ts)

        report_payload = {
            "classification": c,
            "segmentation": {"coverage_pct": seg["coverage_pct"], "threshold": seg["threshold"]},
            "geometry": g,
            "maintenance": m,
            "mm_per_pixel": float(mm_per_pixel),
            "source": "desktop_upload",
            "timestamp": ts,
        }

        progress(0.92, desc="Writing professional reports...")
        from report_narrator import narrate_audience

        eng_md = narrate_audience(report_payload, "engineer", use_ollama=False)
        mgt_md = narrate_audience(report_payload, "management", use_ollama=False)

        dl = _save_report_file("survey", report_html, eng_md, mgt_md)

        status = (
            f"**Survey complete** in {elapsed:.1f}s · "
            f"**{c['class'].capitalize()}** · PCI **{g['pci']:.1f}** · "
            f"Coverage **{seg['coverage_pct']:.2f}%**"
        )
        progress(1.0, desc="Done")
        return (metrics_html, status, survey_map, report_html, eng_md, mgt_md, dl)

    except Exception as exc:
        err_msg = safe_str(str(exc))
        safe_print(traceback.format_exc())
        err = f"**Error:** {err_msg}"
        return (EMPTY[0], err, None, EMPTY[3], str(exc), "", None)


def build_ui():
    dev = "GPU" if config.DEVICE.type == "cuda" else "CPU"
    speed_hint = "~20-45s" if dev == "GPU" else "~45-90s (fast mode)"

    with gr.Blocks(title="RoadPav Pro") as app:
        gr.HTML(
            f'<div class="rp-topbar">'
            f'<h1>RoadPav · TRACE-Pave v2</h1>'
            f'<p>YOLO11-s type and boxes · SegFormer-B2 mask · {dev} · journal edition</p>'
            f'</div>'
        )

        with gr.Row():
            with gr.Column(scale=3, min_width=320):
                inp = gr.Image(label="Pavement image (JPG / PNG)", type="numpy", height=300)
                with gr.Accordion("Survey settings", open=True):
                    mm = gr.Slider(0.5, 5.0, value=float(config.MM_PER_PIXEL), step=0.1,
                                   label="Scale (mm per pixel)")
                    fast_mode = gr.Checkbox(value=True, label="Fast mode (recommended on CPU)")
                btn = gr.Button("Run pavement survey", variant="primary", size="lg")
                status_md = gr.Markdown("Upload image, then run survey.")

            with gr.Column(scale=5):
                metrics_html = gr.HTML(EMPTY[0])

            with gr.Column(scale=4):
                pavement_map = gr.Image(
                    label="Pavement distress map (full survey view)",
                    type="numpy",
                    height=420,
                )

        with gr.Tabs():
            with gr.Tab("Official report"):
                report_html = gr.HTML(EMPTY[3])
                report_file = gr.File(label="Download report (HTML)", interactive=False)
            with gr.Tab("Engineer memo"):
                engineer_md = gr.Markdown(EMPTY[4])
            with gr.Tab("Management summary"):
                management_md = gr.Markdown(EMPTY[5])

        btn.click(
            fn=analyze,
            inputs=[inp, mm, fast_mode],
            outputs=[metrics_html, status_md, pavement_map, report_html, engineer_md, management_md, report_file],
            show_progress="full",
        )

    return app


def main():
    configure_stdio()
    print("=" * 60)
    print("RoadPav · TRACE-Pave v2")
    print(f"Device: {config.DEVICE}")
    print("=" * 60)
    _check_models()
    preload_models()
    print("Opening browser...")
    print("=" * 60)

    app = build_ui()
    app.queue(default_concurrency_limit=1)
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    )
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    for try_port in range(port, port + 5):
        try:
            app.launch(
                server_name="127.0.0.1",
                server_port=try_port,
                share=False,
                inbrowser=True,
                show_error=True,
                theme=theme,
                css=CUSTOM_CSS,
            )
            break
        except OSError as exc:
            if "empty port" in str(exc).lower() and try_port < port + 4:
                print(f"Port {try_port} busy, trying {try_port + 1}...")
                continue
            raise


if __name__ == "__main__":
    main()
