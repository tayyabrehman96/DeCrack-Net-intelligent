"""
Automated geometry + severity + PCI from segmentation masks (no engineer labels).
"""

from __future__ import annotations

import numpy as np
import cv2

import config


def width_to_severity(width_mm: float) -> tuple[int, str]:
    """Map crack width (mm) to level 1-5 and label."""
    bands = getattr(config, "SEVERITY_WIDTH_MM", [(0, 0.5), (0.5, 2), (2, 5), (5, 12), (12, 1e6)])
    labels = getattr(config, "SEVERITY_LABELS", ["Hairline", "Low", "Moderate", "High", "Severe"])
    for i, (lo, hi) in enumerate(bands):
        if lo <= width_mm < hi:
            return i + 1, labels[i]
    return 5, labels[-1]


def analyze_mask(mask: np.ndarray, image_shape: tuple[int, int],
                 mm_per_pixel: float | None = None) -> dict:
    """
    mask: uint8 0/255 or float 0/1, any size (original image resolution).
    image_shape: (H, W) of full image for density.
    """
    mm_per_pixel = mm_per_pixel or getattr(config, "MM_PER_PIXEL", 1.5)
    m = (mask > 127).astype(np.uint8) if mask.max() > 1 else (mask > 0.5).astype(np.uint8)
    h, w = image_shape[:2]
    panel_area_m2 = (h * w) * (mm_per_pixel ** 2) / 1e6

    if m.sum() == 0:
        return {
            "crack_detected": False,
            "width_mm": 0.0,
            "length_m": 0.0,
            "area_cm2": 0.0,
            "coverage_pct": 0.0,
            "density_m_per_m2": 0.0,
            "severity_level": 1,
            "severity_label": config.SEVERITY_LABELS[0],
            "pci": 100.0,
        }

    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    width_mm = float(2.0 * dist.max() * mm_per_pixel)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    length_px = sum(cv2.arcLength(c, False) for c in contours)
    length_m = float(length_px * mm_per_pixel / 1000.0)

    area_cm2 = float(m.sum() * (mm_per_pixel ** 2) / 100.0)
    coverage_pct = float(m.sum() / max(h * w, 1) * 100.0)
    density = float(length_m / max(panel_area_m2, 1e-6))

    sev_level, sev_label = width_to_severity(width_mm)
    pci = compute_pci(sev_level, coverage_pct)

    return {
        "crack_detected": True,
        "width_mm": round(width_mm, 3),
        "length_m": round(length_m, 3),
        "area_cm2": round(area_cm2, 2),
        "coverage_pct": round(coverage_pct, 3),
        "density_m_per_m2": round(density, 3),
        "severity_level": sev_level,
        "severity_label": sev_label,
        "pci": round(pci, 1),
        "mm_per_pixel": mm_per_pixel,
    }


def compute_pci(severity_level: int, coverage_pct: float) -> float:
    """Simplified PCI: 100 minus severity + coverage deducts."""
    deduct_map = getattr(config, "PCI_SEVERITY_DEDUCT", {1: 5, 2: 12, 3: 22, 4: 38, 5: 55})
    base = deduct_map.get(int(severity_level), 20)
    extra = min(25.0, coverage_pct * 1.5)
    return max(0.0, 100.0 - base - extra)
