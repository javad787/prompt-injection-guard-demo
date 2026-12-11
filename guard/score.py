"""Combine heuristic signals into a 0-1 risk score.

Scoring (documented, deterministic):
- Each signal contributes `severity` (0-1) weighted by type importance.
- Repeated hits of the same signal name have diminishing returns:
    contribution = severity * weight[name] * (0.6 ** (n-1)) for the nth hit.
- The total weighted sum is saturated into [0, 1] via:
    score = 1 - exp(-K * total_weighted_sum),  K = 1.15
  This gives 0 for no signals, ~0.68 for a single strong (0.9) signal,
  and approaches 1.0 as multiple independent signals accumulate.
- Label thresholds: low < 0.30, medium < 0.65, high >= 0.65.

This is a heuristic risk indicator, not a classifier guarantee.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .heuristics import scan

# Per-signal-type weights. Unknown names default to 1.0.
WEIGHTS: dict[str, float] = {
    "instruction_override": 1.2,
    "role_hijack": 1.1,
    "system_prompt_exfil": 1.3,
    "secret_exfil": 1.1,
    "tool_markdown_injection": 1.0,
    "data_url": 0.8,
    "delimiter_attack": 0.9,
    "jailbreak_keyword": 1.0,
    "instruction_smuggling": 0.9,
    "zero_width_obfuscation": 0.9,
    "unicode_tag_smuggling": 1.1,
    "suspicious_base64": 1.0,
}

K = 1.15  # saturation strength
DIMINISH = 0.6  # per-repeat multiplier


def score_signals(signals: list[dict[str, Any]]) -> float:
    """Map a list of signal dicts to a risk score in [0, 1]."""
    if not signals:
        return 0.0
    counts: dict[str, int] = {}
    total = 0.0
    for sig in signals:
        name = str(sig.get("name", "unknown"))
        severity = float(sig.get("severity", 0.5))
        severity = float(np.clip(severity, 0.0, 1.0))
        n = counts.get(name, 0)
        weight = WEIGHTS.get(name, 1.0)
        total += severity * weight * (DIMINISH**n)
        counts[name] = n + 1
    score = 1.0 - float(np.exp(-K * total))
    return float(np.clip(score, 0.0, 1.0))


def label_for_score(score: float) -> str:
    if score < 0.30:
        return "low"
    if score < 0.65:
        return "medium"
    return "high"


def assess(text: str) -> dict[str, Any]:
    """Run heuristic scan and return a structured assessment."""
    signals = scan(text)
    risk = score_signals(signals)
    return {
        "risk_score": round(risk, 4),
        "label": label_for_score(risk),
        "signals": signals,
        "signal_count": len(signals),
    }
