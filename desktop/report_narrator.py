"""
Local text reports for engineers and management - free, no cloud API.

Uses Ollama (https://ollama.com) with open models you download once:

  ollama pull qwen3.5:4b          # recommended on CPU / 8 GB RAM (text only)
  ollama pull qwen3.5:9b          # better quality if you have 16 GB+ RAM or GPU
  ollama pull llama3.2:3b         # smaller alternative

Numbers (PCI, severity, maintenance) always come from RoadPav JSON.
The LLM only writes prose; if Ollama is offline, template reports are written instead.

Examples:
  python report_narrator.py --check
  python report_narrator.py --json results/assessments/sample_report.json
  python pavement_system.py --image sample.jpg --out results/assessments --narrate
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import config

OLLAMA_BASE = getattr(config, "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_TEXT_MODEL = getattr(config, "OLLAMA_TEXT_MODEL", "qwen3.5:4b")


def ollama_available(base_url: str = OLLAMA_BASE, timeout: float = 3.0) -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _ollama_generate(
    prompt: str,
    model: str = DEFAULT_TEXT_MODEL,
    system: str | None = None,
    base_url: str = OLLAMA_BASE,
    timeout: float = 180.0,
) -> str:
    url = f"{base_url.rstrip('/')}/api/generate"
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.25, "num_predict": 1400},
    }
    if system:
        body["system"] = system

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    text = (out.get("response") or "").strip()
    if not text:
        raise RuntimeError("Ollama returned empty response")
    return text


def facts_from_report(report: dict) -> dict[str, Any]:
    """Flatten RoadPav JSON into narrator-safe facts (no mask arrays)."""
    c = report.get("classification", {})
    g = report.get("geometry", {})
    m = report.get("maintenance", {})
    s = report.get("segmentation", {})
    expl = report.get("explainability", {})

    return {
        "source": report.get("source", ""),
        "timestamp": report.get("timestamp", ""),
        "crack_type": c.get("class", "unknown"),
        "confidence_pct": c.get("confidence_pct"),
        "coverage_pct": s.get("coverage_pct"),
        "width_mm": g.get("width_mm"),
        "length_m": g.get("length_m"),
        "area_cm2": g.get("area_cm2"),
        "severity_level": g.get("severity_level"),
        "severity_label": g.get("severity_label"),
        "pci": g.get("pci"),
        "maintenance_action": m.get("maintenance_action"),
        "urgency": m.get("urgency"),
        "time_window": m.get("time_window"),
        "pointing_game_iou": expl.get("pointing_game_iou"),
        "mm_per_pixel": report.get("mm_per_pixel"),
    }


def _pci_condition(pci: float | None) -> str:
    if pci is None:
        return "Unknown"
    if pci >= 70:
        return "Good"
    if pci >= 55:
        return "Fair"
    if pci >= 40:
        return "Poor"
    return "Critical"


def template_engineer_report(facts: dict) -> str:
    pci = facts.get("pci")
    cond = _pci_condition(pci if isinstance(pci, (int, float)) else None)
    expl = facts.get("pointing_game_iou")
    expl_line = (
        f"- Explainability (Grad-CAM vs mask IoU): **{expl:.3f}**\n"
        if isinstance(expl, (int, float))
        else ""
    )
    return f"""# Pavement Assessment - Technical Report (Engineer)

**Asset / source:** {facts.get('source') or 'N/A'}  
**Generated:** {facts.get('timestamp') or 'local run'}

## Automated detection (RoadPav · TRACE-Pave v2)

| Metric | Value |
|--------|-------|
| Crack type | **{facts.get('crack_type')}** ({facts.get('confidence_pct')}% model confidence) |
| Crack coverage | **{facts.get('coverage_pct')}%** of image area |
| Max width | **{facts.get('width_mm')}** mm |
| Total length | **{facts.get('length_m')}** m |
| Crack area | **{facts.get('area_cm2')}** cm² |
| Severity | Level **{facts.get('severity_level')}** - {facts.get('severity_label')} |
| PCI (automated) | **{pci}** ({cond}) |
| Scale | {facts.get('mm_per_pixel') or 'default'} mm/pixel |

## Maintenance recommendation (rule-based AGMA)

- **Action:** {facts.get('maintenance_action')}
- **Urgency:** {facts.get('urgency')}
- **Planning window:** {facts.get('time_window')}

{expl_line}
## Notes for field verification

1. PCI and severity use mask geometry and configured mm/pixel; verify GSD or manual measure on site.
2. Segmentation model validated ~83% Dice on held-out real masks; review overlay before contractual decisions.
3. This document supports inspection planning; final treatment design remains engineer-of-record responsibility.

---
*Automated report - RoadPav + local template (no cloud LLM).*
"""


def template_management_report(facts: dict) -> str:
    pci = facts.get("pci")
    cond = _pci_condition(pci if isinstance(pci, (int, float)) else None)
    return f"""# Pavement Condition - Executive Summary (Management)

**Location / file:** {facts.get('source') or 'Road section image'}  
**Date:** {facts.get('timestamp') or 'N/A'}

## Condition at a glance

| Item | Summary |
|------|---------|
| Overall condition | **{cond}** (PCI **{pci}**) |
| Main issue | **{facts.get('crack_type')}** cracking |
| Distress extent | **{facts.get('coverage_pct')}%** of surveyed area |
| Priority | **{facts.get('urgency')}** |
| Recommended work | **{facts.get('maintenance_action')}** |
| Target timing | **{facts.get('time_window')}** |

## What this means for operations

Automated analysis indicates **{facts.get('severity_label') or 'elevated'}** distress. 
Schedule **{facts.get('maintenance_action').lower() if facts.get('maintenance_action') else 'follow-up inspection'}** 
within **{facts.get('time_window')}** unless field staff identify higher risk (ponding, loose material, high traffic).

## Budget / planning hint

- **Routine** (seal/fill): lower cost, short lane closure  
- **Urgent** (mill & overlay): medium capital, plan traffic control  
- **Critical** (reclamation): major project - escalate to asset management  

## Disclaimer

Scores are AI-assisted from a single image; confirm with a qualified engineer before awarding contracts.

---
*Automated summary - RoadPav + local template.*
"""


ENGINEER_SYSTEM = """You write pavement engineering inspection memos.
Use ONLY the JSON facts given. Never invent or change numbers, PCI, severity, or maintenance action.
Write clear Markdown with sections: Summary, Measurements, Condition (PCI), Recommended action, Field verification notes.
Keep under 400 words."""

MANAGEMENT_SYSTEM = """You write short executive summaries for road agency management.
Use ONLY the JSON facts given. Never invent numbers.
No jargon (no Dice, no IoU). Use plain language, bullet points, max 250 words.
Include: condition, priority, recommended work, timing, one-line disclaimer."""


def _prompt_for_audience(facts: dict, audience: str) -> tuple[str, str]:
    blob = json.dumps(facts, indent=2)
    if audience == "engineer":
        return (
            ENGINEER_SYSTEM,
            f"Write a technical pavement report in Markdown from these facts:\n\n```json\n{blob}\n```",
        )
    return (
        MANAGEMENT_SYSTEM,
        f"Write an executive summary in Markdown for management from these facts:\n\n```json\n{blob}\n```",
    )


def narrate_audience(
    report: dict,
    audience: str,
    model: str = DEFAULT_TEXT_MODEL,
    use_ollama: bool = True,
    base_url: str = OLLAMA_BASE,
) -> str:
    facts = facts_from_report(report)
    if audience not in ("engineer", "management"):
        raise ValueError("audience must be 'engineer' or 'management'")

    if use_ollama and ollama_available(base_url):
        system, prompt = _prompt_for_audience(facts, audience)
        try:
            text = _ollama_generate(prompt, model=model, system=system, base_url=base_url)
            footer = f"\n\n---\n*Local LLM ({model}) - facts from RoadPav JSON.*"
            return text + footer
        except Exception as exc:
            print(f"  Ollama {audience} report failed ({exc}); using template.")

    if audience == "engineer":
        return template_engineer_report(facts)
    return template_management_report(facts)


def write_narrative_reports(
    report: dict,
    out_dir: Path,
    stem: str | None = None,
    model: str = DEFAULT_TEXT_MODEL,
    use_ollama: bool = True,
) -> dict[str, Path]:
    """Write engineer + management Markdown next to assessment JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if stem is None:
        src = report.get("source", "assessment")
        stem = Path(str(src)).stem if src else "assessment"

    paths = {}
    for audience in ("engineer", "management"):
        md = narrate_audience(report, audience, model=model, use_ollama=use_ollama)
        path = out_dir / f"{stem}_report_{audience}.md"
        path.write_text(md, encoding="utf-8")
        paths[audience] = path
        print(f"  [OK] {path.name}")
    return paths


def load_report_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Local Ollama reports (free, no Regolo)")
    parser.add_argument("--json", type=str, help="Path to *_report.json from pavement_system")
    parser.add_argument("--model", type=str, default=DEFAULT_TEXT_MODEL,
                        help=f"Ollama model tag (default: {DEFAULT_TEXT_MODEL})")
    parser.add_argument("--out", type=str, default=None, help="Output folder (default: same as JSON)")
    parser.add_argument("--no-ollama", action="store_true",
                        help="Template-only Markdown (no LLM)")
    parser.add_argument("--check", action="store_true", help="Test Ollama connection")
    args = parser.parse_args()

    if args.check:
        ok = ollama_available()
        print(f"Ollama at {OLLAMA_BASE}: {'OK' if ok else 'NOT RUNNING'}")
        if not ok:
            print("Install: https://ollama.com  then:  ollama pull qwen3.5:4b")
        return

    if not args.json:
        parser.print_help()
        return

    jpath = Path(args.json)
    report = load_report_json(jpath)
    out_dir = Path(args.out) if args.out else jpath.parent
    write_narrative_reports(
        report,
        out_dir,
        stem=jpath.stem.replace("_report", ""),
        model=args.model,
        use_ollama=not args.no_ollama,
    )


if __name__ == "__main__":
    main()
