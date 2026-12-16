"""
Rule-based maintenance recommendation (no expert training labels).
"""

from __future__ import annotations


def recommend(crack_type: str, severity_level: int, pci: float,
              severity_label: str = "") -> dict:
    """
    Deterministic policy aligned with paper plan Table 5.4.
    crack_type: alligator | longitudinal | transverse
    severity_level: 1-5
    """
    ctype = crack_type.lower()
    urgency = "Routine"
    window = "0 - 12 months"
    action = "Monitor - no immediate action"

    if severity_level <= 2 and pci >= 70:
        action = "Crack sealing"
        urgency = "Routine"
        window = "0 - 12 months"
    elif severity_level == 3 or (ctype == "alligator" and severity_level <= 3):
        action = "Crack filling + patching"
        urgency = "Moderate"
        window = "0 - 6 months"
    elif severity_level == 4 or (55 <= pci < 70):
        action = "Mill and overlay"
        urgency = "Urgent"
        window = "0 - 3 months"
    elif severity_level >= 5 or pci < 40:
        action = "Full-depth reclamation"
        urgency = "Critical"
        window = "Immediate"
    elif pci < 55:
        action = "Mill and overlay"
        urgency = "Urgent"
        window = "0 - 3 months"

    return {
        "maintenance_action": action,
        "urgency": urgency,
        "time_window": window,
        "inputs": {
            "crack_type": crack_type,
            "severity_level": severity_level,
            "severity_label": severity_label,
            "pci": pci,
        },
    }
